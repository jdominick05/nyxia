use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::{Mutex, MutexGuard, TryLockError};

#[cfg(doc)]
use gantry_host_api::HostGpu;
use gantry_host_api::resource::TextureDesc;
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, TextureId, TextureViewId,
};
use rustc_hash::FxBuildHasher;

#[cfg(doc)]
use super::SessionHostGpu;
use super::revocable::CachePadded;

pub(super) type FastMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(super) type FastSet<K> = HashSet<K, FxBuildHasher>;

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
struct BufferTracker {
    buffers: FastMap<BufferId, (u64, BufferResidencyKind)>,
    counter: ResourceCounterSnapshot,
    live_bytes: u64,
    peak_bytes: u64,
    imported_live_count: u64,
    imported_live_bytes: u64,
    allocated_live_count: u64,
    allocated_live_bytes: u64,
}

impl BufferTracker {
    fn insert(&mut self, id: BufferId, bytes: u64, kind: BufferResidencyKind) {
        if let Some((prev_bytes, prev_kind)) = self.buffers.insert(id, (bytes, kind)) {
            self.live_bytes = self
                .live_bytes
                .saturating_sub(prev_bytes)
                .saturating_add(bytes);
            match prev_kind {
                BufferResidencyKind::ImportedHost => {
                    self.imported_live_count = self.imported_live_count.saturating_sub(1);
                    self.imported_live_bytes = self.imported_live_bytes.saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Allocated => {
                    self.allocated_live_count = self.allocated_live_count.saturating_sub(1);
                    self.allocated_live_bytes =
                        self.allocated_live_bytes.saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Placed => {}
            }
        } else {
            self.counter.created = self.counter.created.saturating_add(1);
            self.live_bytes = self.live_bytes.saturating_add(bytes);
        }
        match kind {
            BufferResidencyKind::ImportedHost => {
                self.imported_live_count = self.imported_live_count.saturating_add(1);
                self.imported_live_bytes = self.imported_live_bytes.saturating_add(bytes);
            }
            BufferResidencyKind::Allocated => {
                self.allocated_live_count = self.allocated_live_count.saturating_add(1);
                self.allocated_live_bytes = self.allocated_live_bytes.saturating_add(bytes);
            }
            BufferResidencyKind::Placed => {}
        }
        self.counter.live = self.buffers.len() as u64;
        if self.counter.live > self.counter.peak {
            self.counter.peak = self.counter.live;
        }
        if self.live_bytes > self.peak_bytes {
            self.peak_bytes = self.live_bytes;
        }
    }

    fn remove(&mut self, id: BufferId) {
        if let Some((prev_bytes, prev_kind)) = self.buffers.remove(&id) {
            self.counter.destroyed = self.counter.destroyed.saturating_add(1);
            self.live_bytes = self.live_bytes.saturating_sub(prev_bytes);
            match prev_kind {
                BufferResidencyKind::ImportedHost => {
                    self.imported_live_count = self.imported_live_count.saturating_sub(1);
                    self.imported_live_bytes = self.imported_live_bytes.saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Allocated => {
                    self.allocated_live_count = self.allocated_live_count.saturating_sub(1);
                    self.allocated_live_bytes =
                        self.allocated_live_bytes.saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Placed => {}
            }
            self.counter.live = self.buffers.len() as u64;
        }
    }
}

#[derive(Default)]
struct TextureTracker {
    textures: FastMap<TextureId, u64>,
    texture_views: FastSet<TextureViewId>,
    image_view_textures: FastMap<TextureViewId, TextureId>,
    image_views_by_texture: FastMap<TextureId, FastSet<TextureViewId>>,
    textures_counter: ResourceCounterSnapshot,
    live_texture_estimated_bytes: u64,
    peak_texture_estimated_bytes: u64,
    texture_views_counter: ResourceCounterSnapshot,
    live_image_views: u64,
}

impl TextureTracker {
    fn insert_image_view(&mut self, texture: TextureId, view: TextureViewId) {
        self.remove_image_view(view);
        self.image_view_textures.insert(view, texture);
        self.image_views_by_texture
            .entry(texture)
            .or_default()
            .insert(view);
        self.live_image_views = self.image_view_textures.len() as u64;
    }

    fn remove_image_view(&mut self, view: TextureViewId) {
        let Some(texture) = self.image_view_textures.remove(&view) else {
            return;
        };
        if let Some(views) = self.image_views_by_texture.get_mut(&texture) {
            views.remove(&view);
            if views.is_empty() {
                self.image_views_by_texture.remove(&texture);
            }
        }
        self.live_image_views = self.image_view_textures.len() as u64;
    }

    /// Forget the views a host releases together with `texture`.
    fn remove_image_views_of(&mut self, texture: TextureId) {
        for view in self
            .image_views_by_texture
            .remove(&texture)
            .into_iter()
            .flatten()
        {
            self.image_view_textures.remove(&view);
        }
        self.live_image_views = self.image_view_textures.len() as u64;
    }
}

#[derive(Default)]
struct PipelineTracker {
    graphics_pipelines: FastSet<GraphicsPipelineId>,
    compute_pipelines: FastSet<ComputePipelineId>,
    graphics_counter: ResourceCounterSnapshot,
    compute_counter: ResourceCounterSnapshot,
}

#[derive(Default)]
struct OtherTracker {
    command_lists: FastSet<CommandListId>,
    heaps: FastMap<HeapId, u64>,
    descriptor_heaps: FastMap<DescriptorHeapId, u64>,
    fences: FastSet<FenceId>,
    root_signatures: FastSet<RootSignatureId>,
    command_lists_counter: ResourceCounterSnapshot,
    heaps_counter: ResourceCounterSnapshot,
    live_heap_bytes: u64,
    peak_heap_bytes: u64,
    descriptor_heaps_counter: ResourceCounterSnapshot,
    descriptor_heaps_live_count: u64,
    descriptor_heaps_live_bytes: u64,
    fences_counter: ResourceCounterSnapshot,
    root_signatures_counter: ResourceCounterSnapshot,
}

impl OtherTracker {
    fn insert_descriptor_heap(&mut self, id: DescriptorHeapId, estimated_bytes: u64) {
        if let Some(prev_bytes) = self.descriptor_heaps.insert(id, estimated_bytes) {
            self.descriptor_heaps_live_bytes = self
                .descriptor_heaps_live_bytes
                .saturating_sub(prev_bytes)
                .saturating_add(estimated_bytes);
        } else {
            self.descriptor_heaps_counter.created =
                self.descriptor_heaps_counter.created.saturating_add(1);
            self.descriptor_heaps_live_bytes = self
                .descriptor_heaps_live_bytes
                .saturating_add(estimated_bytes);
        }
        let live = self.descriptor_heaps.len() as u64;
        self.descriptor_heaps_counter.live = live;
        self.descriptor_heaps_live_count = live;
        if live > self.descriptor_heaps_counter.peak {
            self.descriptor_heaps_counter.peak = live;
        }
    }

    fn remove_descriptor_heap(&mut self, id: DescriptorHeapId) {
        if let Some(prev_bytes) = self.descriptor_heaps.remove(&id) {
            self.descriptor_heaps_counter.destroyed =
                self.descriptor_heaps_counter.destroyed.saturating_add(1);
            self.descriptor_heaps_live_bytes =
                self.descriptor_heaps_live_bytes.saturating_sub(prev_bytes);
            let live = self.descriptor_heaps.len() as u64;
            self.descriptor_heaps_counter.live = live;
            self.descriptor_heaps_live_count = live;
        }
    }
}

pub(super) struct ReleasedResources {
    pub(super) graphics_pipelines: FastSet<GraphicsPipelineId>,
    pub(super) compute_pipelines: FastSet<ComputePipelineId>,
    pub(super) texture_views: FastSet<TextureViewId>,
    pub(super) textures: FastMap<TextureId, u64>,
}

/// Resource lifecycle tracker partitioned into cache-line-isolated mutex shards by
/// independent resource family so buffer, texture/view, pipeline, and control-object
/// tracking do not serialize against one another.
#[derive(Default)]
pub(super) struct ResourceTracker {
    buffers: CachePadded<Mutex<BufferTracker>>,
    textures: CachePadded<Mutex<TextureTracker>>,
    pipelines: CachePadded<Mutex<PipelineTracker>>,
    other: CachePadded<Mutex<OtherTracker>>,
}

/// Lock `mutex`, or without `wait` only if nobody holds it.
fn guard<T>(mutex: &Mutex<T>, wait: bool) -> Option<MutexGuard<'_, T>> {
    if wait {
        return Some(mutex.lock().unwrap_or_else(|e| e.into_inner()));
    }
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

impl ResourceTracker {
    pub(super) fn snapshot(&self) -> SessionHostResourceStats {
        self.read(true).expect("every lock was waited for")
    }

    /// `None` when another thread holds one of the locks.
    pub(super) fn try_snapshot(&self) -> Option<SessionHostResourceStats> {
        self.read(false)
    }

    fn read(&self, wait: bool) -> Option<SessionHostResourceStats> {
        let (
            buffers,
            live_buffer_bytes,
            peak_buffer_bytes,
            imported_host_buffers_live_count,
            imported_host_buffers_live_bytes,
            allocated_buffers_live_count,
            allocated_buffers_live_bytes,
        ) = {
            let b = guard(&self.buffers, wait)?;
            (
                b.counter,
                b.live_bytes,
                b.peak_bytes,
                b.imported_live_count,
                b.imported_live_bytes,
                b.allocated_live_count,
                b.allocated_live_bytes,
            )
        };
        let (
            textures,
            live_texture_estimated_bytes,
            peak_texture_estimated_bytes,
            texture_views,
            live_image_views,
        ) = {
            let t = guard(&self.textures, wait)?;
            (
                t.textures_counter,
                t.live_texture_estimated_bytes,
                t.peak_texture_estimated_bytes,
                t.texture_views_counter,
                t.live_image_views,
            )
        };
        let (graphics_pipelines, compute_pipelines) = {
            let p = guard(&self.pipelines, wait)?;
            (p.graphics_counter, p.compute_counter)
        };
        let (
            command_lists,
            heaps,
            live_heap_bytes,
            peak_heap_bytes,
            descriptor_heaps,
            descriptor_heaps_live_count,
            descriptor_heaps_live_bytes,
            fences,
            root_signatures,
        ) = {
            let o = guard(&self.other, wait)?;
            (
                o.command_lists_counter,
                o.heaps_counter,
                o.live_heap_bytes,
                o.peak_heap_bytes,
                o.descriptor_heaps_counter,
                o.descriptor_heaps_live_count,
                o.descriptor_heaps_live_bytes,
                o.fences_counter,
                o.root_signatures_counter,
            )
        };
        Some(SessionHostResourceStats {
            buffers,
            live_buffer_bytes,
            peak_buffer_bytes,
            textures,
            live_texture_estimated_bytes,
            peak_texture_estimated_bytes,
            texture_views,
            command_lists,
            graphics_pipelines,
            compute_pipelines,
            heaps,
            live_heap_bytes,
            peak_heap_bytes,
            descriptor_heaps,
            fences,
            root_signatures,
            imported_host_buffers_live_count,
            imported_host_buffers_live_bytes,
            allocated_buffers_live_count,
            allocated_buffers_live_bytes,
            descriptor_heaps_live_count,
            descriptor_heaps_live_bytes,
            live_image_views,
        })
    }

    pub(super) fn drain_for_release(&self) -> ReleasedResources {
        let (graphics_pipelines, compute_pipelines) = {
            let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut p.graphics_pipelines),
                std::mem::take(&mut p.compute_pipelines),
            )
        };
        let (texture_views, textures) = {
            let mut t = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut t.texture_views),
                std::mem::take(&mut t.textures),
            )
        };
        ReleasedResources {
            graphics_pipelines,
            compute_pipelines,
            texture_views,
            textures,
        }
    }

    pub(super) fn insert_buffer(&self, id: BufferId, bytes: u64, kind: BufferResidencyKind) {
        self.buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, bytes, kind);
    }

    pub(super) fn remove_buffer(&self, id: BufferId) {
        self.buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
    }

    pub(super) fn insert_texture(&self, id: TextureId, estimated_bytes: u64) {
        let mut t = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let TextureTracker {
            textures,
            textures_counter,
            live_texture_estimated_bytes,
            peak_texture_estimated_bytes,
            ..
        } = &mut *t;
        insert_sized(
            textures,
            textures_counter,
            live_texture_estimated_bytes,
            peak_texture_estimated_bytes,
            id,
            estimated_bytes,
        );
    }

    pub(super) fn remove_texture(&self, id: TextureId) {
        let mut t = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let TextureTracker {
            textures,
            textures_counter,
            live_texture_estimated_bytes,
            ..
        } = &mut *t;
        remove_sized(textures, textures_counter, live_texture_estimated_bytes, id);
        t.remove_image_views_of(id);
    }

    pub(super) fn insert_texture_view(&self, texture: TextureId, view: TextureViewId) {
        let mut t = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let TextureTracker {
            texture_views,
            texture_views_counter,
            ..
        } = &mut *t;
        insert_handle(texture_views, texture_views_counter, view);
        t.insert_image_view(texture, view);
    }

    pub(super) fn remove_texture_view(&self, view: TextureViewId) {
        let mut t = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let TextureTracker {
            texture_views,
            texture_views_counter,
            ..
        } = &mut *t;
        remove_handle(texture_views, texture_views_counter, view);
        t.remove_image_view(view);
    }

    pub(super) fn insert_graphics_pipeline(&self, id: GraphicsPipelineId) {
        let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        let PipelineTracker {
            graphics_pipelines,
            graphics_counter,
            ..
        } = &mut *p;
        insert_handle(graphics_pipelines, graphics_counter, id);
    }

    pub(super) fn remove_graphics_pipeline(&self, id: GraphicsPipelineId) {
        let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        let PipelineTracker {
            graphics_pipelines,
            graphics_counter,
            ..
        } = &mut *p;
        remove_handle(graphics_pipelines, graphics_counter, id);
    }

    pub(super) fn insert_compute_pipeline(&self, id: ComputePipelineId) {
        let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        let PipelineTracker {
            compute_pipelines,
            compute_counter,
            ..
        } = &mut *p;
        insert_handle(compute_pipelines, compute_counter, id);
    }

    pub(super) fn remove_compute_pipeline(&self, id: ComputePipelineId) {
        let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        let PipelineTracker {
            compute_pipelines,
            compute_counter,
            ..
        } = &mut *p;
        remove_handle(compute_pipelines, compute_counter, id);
    }

    pub(super) fn insert_command_list(&self, id: CommandListId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            command_lists,
            command_lists_counter,
            ..
        } = &mut *o;
        insert_handle(command_lists, command_lists_counter, id);
    }

    pub(super) fn remove_command_list(&self, id: CommandListId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            command_lists,
            command_lists_counter,
            ..
        } = &mut *o;
        remove_handle(command_lists, command_lists_counter, id);
    }

    pub(super) fn insert_heap(&self, id: HeapId, bytes: u64) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            heaps,
            heaps_counter,
            live_heap_bytes,
            peak_heap_bytes,
            ..
        } = &mut *o;
        insert_sized(
            heaps,
            heaps_counter,
            live_heap_bytes,
            peak_heap_bytes,
            id,
            bytes,
        );
    }

    pub(super) fn remove_heap(&self, id: HeapId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            heaps,
            heaps_counter,
            live_heap_bytes,
            ..
        } = &mut *o;
        remove_sized(heaps, heaps_counter, live_heap_bytes, id);
    }

    pub(super) fn insert_descriptor_heap(&self, id: DescriptorHeapId, estimated_bytes: u64) {
        self.other
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_descriptor_heap(id, estimated_bytes);
    }

    pub(super) fn remove_descriptor_heap(&self, id: DescriptorHeapId) {
        self.other
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove_descriptor_heap(id);
    }

    pub(super) fn insert_fence(&self, id: FenceId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            fences,
            fences_counter,
            ..
        } = &mut *o;
        insert_handle(fences, fences_counter, id);
    }

    pub(super) fn remove_fence(&self, id: FenceId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            fences,
            fences_counter,
            ..
        } = &mut *o;
        remove_handle(fences, fences_counter, id);
    }

    pub(super) fn insert_root_signature(&self, id: RootSignatureId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            root_signatures,
            root_signatures_counter,
            ..
        } = &mut *o;
        insert_handle(root_signatures, root_signatures_counter, id);
    }

    pub(super) fn remove_root_signature(&self, id: RootSignatureId) {
        let mut o = self.other.lock().unwrap_or_else(|e| e.into_inner());
        let OtherTracker {
            root_signatures,
            root_signatures_counter,
            ..
        } = &mut *o;
        remove_handle(root_signatures, root_signatures_counter, id);
    }
}

fn insert_sized<K: Copy + Eq + Hash>(
    map: &mut FastMap<K, u64>,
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

fn remove_sized<K: Copy + Eq + Hash>(
    map: &mut FastMap<K, u64>,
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

fn insert_handle<K: Copy + Eq + Hash>(
    set: &mut FastSet<K>,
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

fn remove_handle<K: Copy + Eq + Hash>(
    set: &mut FastSet<K>,
    counter: &mut ResourceCounterSnapshot,
    id: K,
) {
    if set.remove(&id) {
        counter.destroyed = counter.destroyed.saturating_add(1);
        counter.live = set.len() as u64;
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

#[cfg(test)]
mod tests {
    use super::ResourceTracker;

    #[test]
    fn a_tried_snapshot_waits_for_none_of_the_locks() {
        let tracker = ResourceTracker::default();
        assert!(tracker.try_snapshot().is_some());
        {
            let _held = tracker.buffers.lock().unwrap();
            assert!(tracker.try_snapshot().is_none(), "buffers");
        }
        {
            let _held = tracker.textures.lock().unwrap();
            assert!(tracker.try_snapshot().is_none(), "textures");
        }
        {
            let _held = tracker.pipelines.lock().unwrap();
            assert!(tracker.try_snapshot().is_none(), "pipelines");
        }
        {
            let _held = tracker.other.lock().unwrap();
            assert!(tracker.try_snapshot().is_none(), "the others");
        }
        assert!(tracker.try_snapshot().is_some());
    }
}
