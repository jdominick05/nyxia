//! Revocable [`HostGpu`] proxy for deterministic session teardown.
//!
//! [`SessionHostGpu`] wraps a session's `Arc<dyn HostGpu>` so a session owner
//! (such as `--boot-probe` or a future GUI launcher) can revoke future GPU calls,
//! optionally quiesce via `wait_idle()`, and drop the underlying `VkHost`
//! (`vkDestroyDevice`) on every exit path — even if guest code leaks D3D12 COM
//! objects that hold `Arc<SessionHostGpu>` references.

use std::collections::HashSet;
use std::collections::hash_map::{Entry, HashMap};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs,
    RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor, ScissorRect, SubmitDesc,
    TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features, MemoryBudgetUsage};
use gantry_host_api::execution::{GlobalBarrier, MemoryCopy, ValueWait, ValueWrite};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MemoryHeapDesc, MemoryRequirements, SubresourceRange, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, HostToken, MappedRange, QueryHeapId, RootSignatureId,
    SwapchainId, TextureId, TextureViewId, TilePoolId,
};

static NEXT_SESSION_HOST_TOKEN: AtomicU64 = AtomicU64::new(0x5345_5353_0000_0001);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MappingKey {
    buffer: BufferId,
    offset: u64,
    len: u64,
    address: usize,
}

struct ActiveMapping {
    inner: Arc<dyn HostGpu>,
    inner_token: HostToken,
}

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
}

#[derive(Default)]
struct ResourceTracker {
    buffers: HashMap<BufferId, u64>,
    textures: HashMap<TextureId, u64>,
    texture_views: HashSet<TextureViewId>,
    command_lists: HashSet<CommandListId>,
    graphics_pipelines: HashSet<GraphicsPipelineId>,
    compute_pipelines: HashSet<ComputePipelineId>,
    heaps: HashMap<HeapId, u64>,
    descriptor_heaps: HashSet<DescriptorHeapId>,
    fences: HashSet<FenceId>,
    root_signatures: HashSet<RootSignatureId>,
    stats: SessionHostResourceStats,
}

impl ResourceTracker {
    fn insert_sized<K: Copy + Eq + Hash>(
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

    fn remove_sized<K: Copy + Eq + Hash>(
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

    fn insert_handle<K: Copy + Eq + Hash>(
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

    fn remove_handle<K: Copy + Eq + Hash>(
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

/// Revocable wrapper around an `Arc<dyn HostGpu>`.
///
/// While active, every [`HostGpu`] method forwards directly to the inner host
/// without holding any internal mutex across the forwarded call. Once
/// [`shutdown`](Self::shutdown) or [`shutdown_quiesce`](Self::shutdown_quiesce)
/// is called:
/// - metadata getters (`adapter_info`, `features`, `device_info`) return cached
///   snapshots without failing or panicking;
/// - `host_memory_import_alignment` and `memory_budget_usage` return `None`;
/// - `destroy_*` and `descriptors_written` become no-ops;
/// - every `GpuResult<T>` method returns `Err(GpuError::DeviceLost)`;
/// - [`resource_stats`](Self::resource_stats) continues returning the final
///   live, peak, and cumulative handle counters and byte estimates;
/// - any previously returned [`MappedRange`] keeps its inner `Arc<dyn HostGpu>`
///   alive until `unmap_buffer` completes, preventing use-after-free across a
///   concurrent shutdown.
struct InFlightCompileGuard<'a>(&'a AtomicU64);

impl<'a> InFlightCompileGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightCompileGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct SessionHostGpu {
    revoked: AtomicBool,
    inner: Mutex<Option<Arc<dyn HostGpu>>>,
    adapter_info: AdapterInfo,
    features: Features,
    cached_device_info: DeviceInfo,
    session_token: HostToken,
    active_mappings: Mutex<HashMap<MappingKey, ActiveMapping>>,
    resources: Mutex<ResourceTracker>,
    pipeline_creations: Arc<AtomicU64>,
    in_flight_compiles: Arc<AtomicU64>,
}

impl SessionHostGpu {
    /// Wrap `inner`, caching static metadata (`adapter_info`, `features`, and
    /// fallback `device_info`) and assigning a unique [`HostToken`].
    #[must_use]
    pub fn new(inner: Arc<dyn HostGpu>) -> Self {
        let adapter_info = inner.adapter_info().clone();
        let features = *inner.features();
        let cached_device_info = inner.device_info();
        let session_token = HostToken::new(NEXT_SESSION_HOST_TOKEN.fetch_add(1, Ordering::Relaxed));
        Self {
            revoked: AtomicBool::new(false),
            inner: Mutex::new(Some(inner)),
            adapter_info,
            features,
            cached_device_info,
            session_token,
            active_mappings: Mutex::new(HashMap::new()),
            resources: Mutex::new(ResourceTracker::default()),
            pipeline_creations: Arc::new(AtomicU64::new(0)),
            in_flight_compiles: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Return a shared counter incremented on every successful host pipeline creation.
    ///
    /// Used by persistent `VkPipelineCache` savers to skip redundant multi-GiB
    /// `vkGetPipelineCacheData` serialization on clean exits where no new
    /// pipelines were created since seeding.
    #[must_use]
    pub fn pipeline_creations_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.pipeline_creations)
    }

    /// Return a shared counter of host pipeline creations currently in flight for this session.
    #[must_use]
    pub fn in_flight_compiles_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.in_flight_compiles)
    }

    /// Return the number of host pipeline creations currently in flight for this session.
    #[must_use]
    pub fn in_flight_compiles(&self) -> u64 {
        self.in_flight_compiles.load(Ordering::Acquire)
    }

    /// Return a snapshot of live, peak, and cumulative host resource counters
    /// and byte estimates tracked by this session.
    ///
    /// Remains readable after [`shutdown`](Self::shutdown) or
    /// [`shutdown_quiesce`](Self::shutdown_quiesce).
    #[must_use]
    pub fn resource_stats(&self) -> SessionHostResourceStats {
        self.resources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
    }

    fn track_resources<F>(&self, f: F)
    where
        F: FnOnce(&mut ResourceTracker),
    {
        let mut tracker = self.resources.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut tracker);
    }

    /// Returns `true` after [`shutdown`](Self::shutdown) or
    /// [`shutdown_quiesce`](Self::shutdown_quiesce) has revoked the session.
    #[must_use]
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

    /// Revoke future calls, attempt `wait_idle()` (ignoring errors), and drop
    /// the session's reference to the inner [`HostGpu`].
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown(&self) -> bool {
        self.shutdown_quiesce(true)
    }

    /// Revoke future calls and drop the session's reference to the inner
    /// [`HostGpu`].
    ///
    /// When `quiesce` is `true`, calls `inner.wait_idle()` (ignoring any `Err`)
    /// before dropping `inner`. When `quiesce` is `false` (for example on a
    /// timeout or when a detached worker may still be blocked inside `inner`),
    /// skips `wait_idle()` so shutdown is strictly non-blocking.
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown_quiesce(&self, quiesce: bool) -> bool {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = guard.take();
            if inner.is_some() {
                self.revoked.store(true, Ordering::Release);
            }
            inner
        };
        let Some(inner) = taken else {
            return false;
        };
        if quiesce {
            let _ = inner.wait_idle();
        }
        drop(inner);
        true
    }

    /// Revoke future calls, release tracked opaque GPU-only objects directly on
    /// the inner [`HostGpu`], and drop the session's reference to `inner`.
    ///
    /// Used before persisting a `VkPipelineCache` while another holder still
    /// keeps `Arc<VkHost>` alive: destroying live pipelines, texture views, and
    /// textures reclaims driver commit memory before `vkGetPipelineCacheData`
    /// allocates its output buffer while keeping compiled pipeline cache blobs
    /// intact.
    ///
    /// - When `quiesce` is `true`, calls `inner.wait_idle()` (ignoring any
    ///   `Err`) first so completed submissions allow immediate driver
    ///   reclamation rather than deferred retirement.
    /// - Drains only `graphics_pipelines`, `compute_pipelines`,
    ///   `texture_views`, and `textures` without mutating
    ///   [`resource_stats`](Self::resource_stats), preserving exact
    ///   pre-teardown live, peak, and cumulative counts and byte estimates.
    /// - Leaves `buffers` and `heaps` untouched because detached guest CPU
    ///   threads may still hold mapped pointers.
    /// - Destroys drained handles in strict dependency order:
    ///   `graphics_pipelines`, `compute_pipelines`, `texture_views`, then
    ///   `textures`.
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown_and_release_resources(&self, quiesce: bool) -> bool {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = guard.take();
            if inner.is_some() {
                self.revoked.store(true, Ordering::Release);
            }
            inner
        };
        let Some(inner) = taken else {
            return false;
        };
        if quiesce {
            let _ = inner.wait_idle();
        }
        let (graphics_pipelines, compute_pipelines, texture_views, textures) = {
            let mut tracker = self.resources.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut tracker.graphics_pipelines),
                std::mem::take(&mut tracker.compute_pipelines),
                std::mem::take(&mut tracker.texture_views),
                std::mem::take(&mut tracker.textures),
            )
        };
        for pipeline in graphics_pipelines {
            inner.destroy_graphics_pipeline(pipeline);
        }
        for pipeline in compute_pipelines {
            inner.destroy_compute_pipeline(pipeline);
        }
        for view in texture_views {
            inner.destroy_texture_view(view);
        }
        for texture in textures.into_keys() {
            inner.destroy_texture(texture);
        }
        drop(inner);
        true
    }

    #[cfg(test)]
    pub(crate) fn active_mapping_count(&self) -> usize {
        self.active_mappings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn inner_arc(&self) -> Option<Arc<dyn HostGpu>> {
        if self.revoked.load(Ordering::Acquire) {
            return None;
        }
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn require_inner(&self) -> GpuResult<Arc<dyn HostGpu>> {
        self.inner_arc().ok_or(GpuError::DeviceLost)
    }
}

impl HostGpu for SessionHostGpu {
    // ── device ──────────────────────────────────────────────────────────────

    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    fn device_info(&self) -> DeviceInfo {
        self.inner_arc()
            .map_or(self.cached_device_info, |h| h.device_info())
    }

    fn features(&self) -> &Features {
        &self.features
    }

    // ── buffers ─────────────────────────────────────────────────────────────

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.require_inner()?.create_buffer(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.buffers,
                &mut t.stats.buffers,
                &mut t.stats.live_buffer_bytes,
                &mut t.stats.peak_buffer_bytes,
                id,
                desc.size,
            );
        });
        Ok(id)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_buffer(buffer);
            self.track_resources(|t| {
                ResourceTracker::remove_sized(
                    &mut t.buffers,
                    &mut t.stats.buffers,
                    &mut t.stats.live_buffer_bytes,
                    buffer,
                );
            });
        }
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.require_inner()?.buffer_desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.require_inner()?.buffer_address(buffer)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let inner = self.require_inner()?;
        let inner_range = inner.map_buffer(buffer, offset, size)?;
        let key = MappingKey {
            buffer: inner_range.buffer(),
            offset: inner_range.offset(),
            len: inner_range.len(),
            address: inner_range.address(),
        };
        let inner_token = inner_range.host();
        let _ = inner_range;
        let inserted = {
            let mut mappings = self
                .active_mappings
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match mappings.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(ActiveMapping { inner, inner_token });
                    None
                }
                Entry::Occupied(_) => Some(inner),
            }
        };
        if let Some(dup_inner) = inserted {
            // SAFETY: `dup_inner` just returned this exact range with `inner_token`.
            let dup_range = unsafe {
                MappedRange::new(key.buffer, key.offset, key.len, key.address, inner_token)
            };
            dup_inner.unmap_buffer(dup_range);
            return Err(GpuError::InvalidArgument("duplicate active buffer mapping"));
        }
        // SAFETY: `ActiveMapping` retains `inner` until `unmap_buffer` removes `key`,
        // keeping `key.address..key.address + key.len` valid even across a concurrent
        // `shutdown()`. `self.session_token` is unique to this `SessionHostGpu`.
        Ok(unsafe {
            MappedRange::new(
                key.buffer,
                key.offset,
                key.len,
                key.address,
                self.session_token,
            )
        })
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        if range.host() != self.session_token {
            return;
        }
        let key = MappingKey {
            buffer: range.buffer(),
            offset: range.offset(),
            len: range.len(),
            address: range.address(),
        };
        let entry = {
            let mut mappings = self
                .active_mappings
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            mappings.remove(&key)
        };
        let Some(entry) = entry else {
            return;
        };
        // SAFETY: `entry` was inserted by `map_buffer` on this `SessionHostGpu` with the
        // matching `entry.inner` and `entry.inner_token` that minted the mapping.
        let inner_range = unsafe {
            MappedRange::new(
                key.buffer,
                key.offset,
                key.len,
                key.address,
                entry.inner_token,
            )
        };
        entry.inner.unmap_buffer(inner_range);
        drop(entry.inner);
    }

    // ── textures and views ───────────────────────────────────────────────────

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let id = self.require_inner()?.create_texture(desc)?;
        let estimated_bytes = estimate_texture_bytes(desc);
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                estimated_bytes,
            );
        });
        Ok(id)
    }

    fn destroy_texture(&self, texture: TextureId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture(texture);
            self.track_resources(|t| {
                ResourceTracker::remove_sized(
                    &mut t.textures,
                    &mut t.stats.textures,
                    &mut t.stats.live_texture_estimated_bytes,
                    texture,
                );
            });
        }
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.require_inner()?.texture_desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let id = self.require_inner()?.create_texture_view(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.texture_views, &mut t.stats.texture_views, id);
        });
        Ok(id)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture_view(view);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.texture_views,
                    &mut t.stats.texture_views,
                    view,
                );
            });
        }
    }

    // ── descriptors ──────────────────────────────────────────────────────────

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let id = self.require_inner()?.create_descriptor_heap(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.descriptor_heaps,
                &mut t.stats.descriptor_heaps,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_descriptor_heap(heap);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.descriptor_heaps,
                    &mut t.stats.descriptor_heaps,
                    heap,
                );
            });
        }
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.require_inner()?
            .write_descriptors(heap, first, descriptors)
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.require_inner()?.copy_descriptors(copies)
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        if let Some(inner) = self.inner_arc() {
            inner.descriptors_written(range);
        }
    }

    // ── pipelines ────────────────────────────────────────────────────────────

    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let id = self.require_inner()?.create_root_signature(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.root_signatures,
                &mut t.stats.root_signatures,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_root_signature(signature);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.root_signatures,
                    &mut t.stats.root_signatures,
                    signature,
                );
            });
        }
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner()?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let id = inner.create_graphics_pipeline(desc)?;
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_graphics_pipeline(pipeline);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.graphics_pipelines,
                    &mut t.stats.graphics_pipelines,
                    pipeline,
                );
            });
        }
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let inner = self.require_inner()?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let id = inner.create_compute_pipeline(desc)?;
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.compute_pipelines,
                &mut t.stats.compute_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_compute_pipeline(pipeline);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.compute_pipelines,
                    &mut t.stats.compute_pipelines,
                    pipeline,
                );
            });
        }
    }

    // ── command lists ────────────────────────────────────────────────────────

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.require_inner()?.create_command_list(kind)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.command_lists, &mut t.stats.command_lists, id);
        });
        Ok(id)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_command_list(list);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(
                    &mut t.command_lists,
                    &mut t.stats.command_lists,
                    list,
                );
            });
        }
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.require_inner()?.begin_command_list(list)
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.require_inner()?.end_command_list(list)
    }

    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.require_inner()?.reset_command_list(list)
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.require_inner()?.barriers(list, barriers)
    }

    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.require_inner()?.copy_buffer(list, copy)
    }

    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.require_inner()?.copy_texture(list, copy)
    }

    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.require_inner()?.copy_buffer_to_texture(list, copy)
    }

    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.require_inner()?.copy_texture_to_buffer(list, copy)
    }

    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.require_inner()?.clear_render_target(list, view, color)
    }

    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.require_inner()?
            .clear_depth_stencil(list, view, depth, stencil)
    }

    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.require_inner()?.begin_render_pass(list, desc)
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.require_inner()?.end_render_pass(list)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.require_inner()?.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.require_inner()?.set_scissors(list, scissors)
    }

    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.require_inner()?.bind_graphics_pipeline(list, pipeline)
    }

    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.require_inner()?.bind_compute_pipeline(list, pipeline)
    }

    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.require_inner()?.set_root_constants(list, constants)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.require_inner()?.set_root_descriptor(list, descriptor)
    }

    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.require_inner()?.set_descriptor_table(list, table)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.require_inner()?
            .set_vertex_buffers(list, first_slot, views)
    }

    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.require_inner()?.set_index_buffer(list, view)
    }

    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.require_inner()?.draw(list, args)
    }

    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.require_inner()?.draw_indexed(list, args)
    }

    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.require_inner()?.dispatch(list, args)
    }

    // ── fences and submission ────────────────────────────────────────────────

    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        let id = self.require_inner()?.create_fence(initial_value)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(&mut t.fences, &mut t.stats.fences, id);
        });
        Ok(id)
    }

    fn destroy_fence(&self, fence: FenceId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_fence(fence);
            self.track_resources(|t| {
                ResourceTracker::remove_handle(&mut t.fences, &mut t.stats.fences, fence);
            });
        }
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.require_inner()?.fence_value(fence)
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.require_inner()?.submit(desc)
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.require_inner()?.wait_fence(fence, value, timeout_ns)
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.require_inner()?.wait_idle()
    }

    // ── swapchain ────────────────────────────────────────────────────────────

    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.require_inner()?.create_swapchain(desc)
    }

    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_swapchain(swapchain);
        }
    }

    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.require_inner()?.swapchain_info(swapchain)
    }

    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.require_inner()?
            .acquire_next_image(swapchain, timeout_ns)
    }

    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.require_inner()?.present(swapchain, image)
    }

    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.require_inner()?
            .resize_swapchain(swapchain, width, height)
    }

    // ── indirect draws (RFC 0009) ────────────────────────────────────────────

    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.require_inner()?.draw_indirect(list, args)
    }

    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.require_inner()?.draw_indexed_indirect(list, args)
    }

    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.require_inner()?.dispatch_indirect(list, address)
    }

    // ── queries and timestamps (RFC 0009) ────────────────────────────────────

    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.require_inner()?.create_query_heap(desc)
    }

    fn destroy_query_heap(&self, heap: QueryHeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_query_heap(heap);
        }
    }

    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.require_inner()?.reset_queries(list, range)
    }

    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner()?.begin_query(list, heap, index)
    }

    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner()?.end_query(list, heap, index)
    }

    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.require_inner()?
            .resolve_queries(list, range, destination)
    }

    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.require_inner()?.write_timestamp(list, heap, index)
    }

    // ── mesh shaders (RFC 0009 / RFC 0014) ───────────────────────────────────

    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner()?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let id = inner.create_mesh_pipeline(desc)?;
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.require_inner()?.draw_mesh_tasks(list, args)
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner()?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let id = inner.create_mesh_pipeline_ex(desc)?;
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.require_inner()?.draw_mesh_tasks_indirect(list, args)
    }

    // ── sparse resources (RFC 0009) ──────────────────────────────────────────

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.require_inner()?.create_reserved_buffer(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.buffers,
                &mut t.stats.buffers,
                &mut t.stats.live_buffer_bytes,
                &mut t.stats.peak_buffer_bytes,
                id,
                desc.size,
            );
        });
        Ok(id)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let id = self.require_inner()?.create_reserved_texture(desc)?;
        let estimated_bytes = estimate_texture_bytes(desc);
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                estimated_bytes,
            );
        });
        Ok(id)
    }

    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.require_inner()?.create_tile_pool(desc)
    }

    fn destroy_tile_pool(&self, pool: TilePoolId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_tile_pool(pool);
        }
    }

    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        self.require_inner()?.update_tile_mappings(mappings)
    }

    // ── global barriers (RFC 0010) ───────────────────────────────────────────

    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.require_inner()?.global_barriers(list, barriers)
    }

    // ── memory commands (RFC 0010) ───────────────────────────────────────────

    fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
        self.require_inner()?.copy_memory(list, copy)
    }

    fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
        self.require_inner()?.write_value(list, write)
    }

    // ── value waits (RFC 0010) ───────────────────────────────────────────────

    fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
        self.require_inner()?.wait_value(list, wait)
    }

    // ── selective depth/stencil clears ──────────────────────────────────────

    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        self.require_inner()?
            .clear_depth_stencil_planes(list, view, depth, stencil)
    }

    // ── extended samplers (RFC 0012) ─────────────────────────────────────────

    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        let id = self.require_inner()?.create_root_signature_ex(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.root_signatures,
                &mut t.stats.root_signatures,
                id,
            );
        });
        Ok(id)
    }

    // ── descriptor heap roots (RFC 0013) ─────────────────────────────────────

    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.require_inner()?.set_descriptor_heaps(list, heaps)
    }

    // ── stencil reference ────────────────────────────────────────────────────

    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.require_inner()?.set_stencil_reference(list, reference)
    }

    // ── depth bounds ─────────────────────────────────────────────────────────

    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.require_inner()?
            .set_depth_bounds(list, min_depth, max_depth)
    }

    // ── graphics subgroup-size pinning ───────────────────────────────────────

    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let inner = self.require_inner()?;
        let _in_flight = InFlightCompileGuard::enter(&self.in_flight_compiles);
        let id = inner.create_graphics_pipeline_ex(desc)?;
        self.pipeline_creations.fetch_add(1, Ordering::Release);
        self.track_resources(|t| {
            ResourceTracker::insert_handle(
                &mut t.graphics_pipelines,
                &mut t.stats.graphics_pipelines,
                id,
            );
        });
        Ok(id)
    }

    // ── blend factor, sparse render targets, multi/counted indirect dispatch ──

    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.require_inner()?.set_blend_factor(list, factor)
    }

    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        self.require_inner()?.begin_render_pass_ex(list, desc)
    }

    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.require_inner()?.dispatch_indirect_ex(list, args)
    }

    // ── host memory import ───────────────────────────────────────────────────

    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.inner_arc()
            .and_then(|h| h.host_memory_import_alignment())
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let inner = self.require_inner()?;
        // SAFETY: caller upholds `HostGpu::import_host_buffer` preconditions.
        let id = unsafe { inner.import_host_buffer(desc, host_ptr)? };
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.buffers,
                &mut t.stats.buffers,
                &mut t.stats.live_buffer_bytes,
                &mut t.stats.peak_buffer_bytes,
                id,
                desc.size,
            );
        });
        Ok(id)
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner()?.buffer_memory_requirements(desc)
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner()?.texture_memory_requirements(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        let id = self.require_inner()?.create_heap(desc)?;
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.heaps,
                &mut t.stats.heaps,
                &mut t.stats.live_heap_bytes,
                &mut t.stats.peak_heap_bytes,
                id,
                desc.size,
            );
        });
        Ok(id)
    }

    fn destroy_heap(&self, heap: HeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_heap(heap);
            self.track_resources(|t| {
                ResourceTracker::remove_sized(
                    &mut t.heaps,
                    &mut t.stats.heaps,
                    &mut t.stats.live_heap_bytes,
                    heap,
                );
            });
        }
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        let id = self
            .require_inner()?
            .create_placed_buffer(heap, offset, desc)?;
        // Placed buffers share backing memory with `heap` (already counted in `live_heap_bytes`).
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.buffers,
                &mut t.stats.buffers,
                &mut t.stats.live_buffer_bytes,
                &mut t.stats.peak_buffer_bytes,
                id,
                0,
            );
        });
        Ok(id)
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        let id = self
            .require_inner()?
            .create_placed_texture(heap, offset, desc)?;
        // Placed textures share backing memory with `heap` (already counted in `live_heap_bytes`).
        self.track_resources(|t| {
            ResourceTracker::insert_sized(
                &mut t.textures,
                &mut t.stats.textures,
                &mut t.stats.live_texture_estimated_bytes,
                &mut t.stats.peak_texture_estimated_bytes,
                id,
                0,
            );
        });
        Ok(id)
    }

    // ── transfer clears and resolve ──────────────────────────────────────────

    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.require_inner()?.resolve_texture(list, resolve)
    }

    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.require_inner()?.fill_buffer(list, fill)
    }

    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.require_inner()?
            .clear_color_texture(list, texture, subresource, color)
    }

    // ── live memory budget & usage ───────────────────────────────────────────

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.inner_arc().and_then(|h| h.memory_budget_usage())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;

    use gantry_host_api::command::BufferFill;
    use gantry_host_api::device::Api;
    use gantry_host_api::query::{QueryHeapDesc, QueryKind};
    use gantry_host_api::resource::{BufferUsage, MemoryClass, ResourceState};

    use super::*;

    struct CountingMockHost {
        adapter: AdapterInfo,
        features: Features,
        device_info: DeviceInfo,
        token: HostToken,
        wait_idle_calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
        import_alignment: Option<u64>,
        memory_budget_usage: Option<MemoryBudgetUsage>,
        mapping_buf: Mutex<Vec<u8>>,
        wait_fence_entered: Option<mpsc::Sender<()>>,
        wait_fence_release: Option<Mutex<mpsc::Receiver<()>>>,
        destroy_calls: Arc<AtomicUsize>,
        unmap_calls: Arc<AtomicUsize>,
    }

    impl CountingMockHost {
        fn new(
            token: HostToken,
            wait_idle_calls: Arc<AtomicUsize>,
            dropped: Arc<AtomicBool>,
        ) -> Self {
            Self {
                adapter: AdapterInfo::new("Synthetic Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
                features: Features {
                    indirect_draws: true,
                    queries: true,
                    ..Features::default()
                },
                device_info: DeviceInfo {
                    api_version: (1, 3),
                    driver_version: (1, 0),
                    unified_memory: false,
                    memory_budget: 1024 * 1024,
                },
                token,
                wait_idle_calls,
                dropped,
                import_alignment: Some(4096),
                memory_budget_usage: Some(MemoryBudgetUsage {
                    device_local_usage: 256 * 1024,
                    device_local_budget: 1024 * 1024,
                }),
                mapping_buf: Mutex::new(vec![0u8; 64]),
                wait_fence_entered: None,
                wait_fence_release: None,
                destroy_calls: Arc::new(AtomicUsize::new(0)),
                unmap_calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl Drop for CountingMockHost {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl HostGpu for CountingMockHost {
        fn adapter_info(&self) -> &AdapterInfo {
            &self.adapter
        }

        fn device_info(&self) -> DeviceInfo {
            self.device_info
        }

        fn features(&self) -> &Features {
            &self.features
        }

        fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
            Ok(BufferId::new(1, 0))
        }

        fn destroy_buffer(&self, _buffer: BufferId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
            Err(GpuError::InvalidHandle)
        }

        fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
            Ok(0x1000)
        }

        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            let mut buf = self.mapping_buf.lock().unwrap();
            let end = (offset + size) as usize;
            if end > buf.len() {
                buf.resize(end, 0);
            }
            let addr = buf.as_mut_ptr() as usize + offset as usize;
            Ok(unsafe { MappedRange::new(buffer, offset, size, addr, self.token) })
        }

        fn unmap_buffer(&self, range: MappedRange<'_>) {
            if range.host() == self.token {
                self.unmap_calls.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
            Ok(TextureId::new(1, 0))
        }

        fn destroy_texture(&self, _texture: TextureId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
            Err(GpuError::InvalidHandle)
        }

        fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            Ok(TextureViewId::new(1, 0))
        }

        fn destroy_texture_view(&self, _view: TextureViewId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn create_descriptor_heap(
            &self,
            _desc: &DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            Ok(DescriptorHeapId::new(1, 0))
        }

        fn destroy_descriptor_heap(&self, _heap: DescriptorHeapId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn write_descriptors(
            &self,
            _heap: DescriptorHeapId,
            _first: u32,
            _descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
            Ok(())
        }

        fn descriptors_written(&self, _range: DescriptorRange) {}

        fn create_root_signature(
            &self,
            _desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            Ok(RootSignatureId::new(1, 0))
        }

        fn destroy_root_signature(&self, _signature: RootSignatureId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn create_graphics_pipeline(
            &self,
            _desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(1, 0))
        }

        fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn create_compute_pipeline(
            &self,
            _desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            Ok(ComputePipelineId::new(1, 0))
        }

        fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
            Ok(CommandListId::new(1, 0))
        }

        fn destroy_command_list(&self, _list: CommandListId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
            Ok(())
        }

        fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
            Ok(())
        }

        fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
            Ok(())
        }

        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn copy_texture_to_buffer(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn clear_render_target(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _color: [f32; 4],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _depth: f32,
            _stencil: u8,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn begin_render_pass(
            &self,
            _list: CommandListId,
            _desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn set_viewports(&self, _list: CommandListId, _viewports: &[Viewport]) -> GpuResult<()> {
            Ok(())
        }

        fn set_scissors(&self, _list: CommandListId, _scissors: &[ScissorRect]) -> GpuResult<()> {
            Ok(())
        }

        fn bind_graphics_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn bind_compute_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_root_constants(
            &self,
            _list: CommandListId,
            _constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_root_descriptor(
            &self,
            _list: CommandListId,
            _descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_descriptor_table(
            &self,
            _list: CommandListId,
            _table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_vertex_buffers(
            &self,
            _list: CommandListId,
            _first_slot: u32,
            _views: &[VertexBufferView],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_index_buffer(&self, _list: CommandListId, _view: IndexBufferView) -> GpuResult<()> {
            Ok(())
        }

        fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
            Ok(())
        }

        fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
            Ok(())
        }

        fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
            Ok(())
        }

        fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
            Ok(FenceId::new(1, 0))
        }

        fn destroy_fence(&self, _fence: FenceId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
            Ok(7)
        }

        fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
            Ok(())
        }

        fn wait_fence(
            &self,
            _fence: FenceId,
            _value: u64,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            if let Some(entered) = &self.wait_fence_entered {
                let _ = entered.send(());
            }
            if let Some(release) = &self.wait_fence_release {
                let _ = release.lock().unwrap().recv();
            }
            Ok(())
        }

        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            Ok(SwapchainId::new(1, 0))
        }

        fn destroy_swapchain(&self, _swapchain: SwapchainId) {
            self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }

        fn acquire_next_image(
            &self,
            _swapchain: SwapchainId,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            Err(GpuError::InvalidHandle)
        }

        fn present(
            &self,
            _swapchain: SwapchainId,
            _image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            Ok(PresentResult {
                out_of_date: false,
                suboptimal: false,
            })
        }

        fn resize_swapchain(
            &self,
            _swapchain: SwapchainId,
            _width: u32,
            _height: u32,
        ) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }

        fn draw_indirect(&self, _list: CommandListId, _args: IndirectArgs) -> GpuResult<()> {
            Ok(())
        }

        fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
            Ok(QueryHeapId::new(1, 0))
        }

        fn global_barriers(
            &self,
            _list: CommandListId,
            _barriers: &[GlobalBarrier],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn clear_depth_stencil_planes(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _depth: Option<f32>,
            _stencil: Option<u8>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn host_memory_import_alignment(&self) -> Option<u64> {
            self.import_alignment
        }

        fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
            self.memory_budget_usage
        }

        fn fill_buffer(&self, _list: CommandListId, _fill: &BufferFill) -> GpuResult<()> {
            Ok(())
        }
    }

    fn test_buffer_desc() -> BufferDesc {
        BufferDesc {
            size: 64,
            usage: BufferUsage {
                copy_dest: true,
                ..BufferUsage::default()
            },
            memory: MemoryClass::Upload,
            initial_state: ResourceState::Common,
        }
    }

    #[test]
    fn session_host_forwards_metadata_and_methods_then_revokes() {
        let wait_idle_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(CountingMockHost::new(
            HostToken::new(1),
            Arc::clone(&wait_idle_calls),
            Arc::clone(&dropped),
        ));
        let destroy_calls = Arc::clone(&mock.destroy_calls);
        let session = Arc::new(SessionHostGpu::new(mock));
        let leaked_com_ref: Arc<dyn HostGpu> = Arc::clone(&session) as Arc<dyn HostGpu>;

        // Metadata matches before shutdown.
        assert_eq!(session.adapter_info().name, "Synthetic Test Adapter");
        assert!(session.features().indirect_draws);
        assert!(session.features().queries);
        assert_eq!(session.device_info().memory_budget, 1024 * 1024);
        assert_eq!(session.host_memory_import_alignment(), Some(4096));
        assert_eq!(
            session.memory_budget_usage(),
            Some(MemoryBudgetUsage {
                device_local_usage: 256 * 1024,
                device_local_budget: 1024 * 1024,
            })
        );
        assert!(!session.is_revoked());

        // Forwarded calls succeed before shutdown (including overridden growth methods).
        let buf = session.create_buffer(&test_buffer_desc()).unwrap();
        let fence = session.create_fence(0).unwrap();
        let list = session
            .create_command_list(CommandListKind::Graphics)
            .unwrap();
        session
            .submit(&SubmitDesc {
                command_lists: &[list],
                wait: None,
                signal: None,
            })
            .unwrap();
        assert!(
            session
                .draw_indirect(list, IndirectArgs::draws(0x1000, 1))
                .is_ok()
        );
        assert!(
            session
                .create_query_heap(&QueryHeapDesc {
                    kind: QueryKind::Occlusion,
                    count: 4,
                })
                .is_ok()
        );
        assert!(session.global_barriers(list, &[]).is_ok());
        assert!(
            session
                .clear_depth_stencil_planes(list, TextureViewId::new(1, 0), Some(1.0), None)
                .is_ok()
        );
        assert!(
            session
                .fill_buffer(
                    list,
                    &BufferFill {
                        buffer: buf,
                        offset: 0,
                        size: 4,
                        data: 0,
                    },
                )
                .is_ok()
        );
        assert_eq!(destroy_calls.load(Ordering::Relaxed), 0);

        // Shutdown revokes and drops inner immediately even while `leaked_com_ref` stays alive.
        assert!(session.shutdown());
        assert!(session.is_revoked());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
        assert!(dropped.load(Ordering::Acquire));

        // Second shutdown is an idempotent no-op.
        assert!(!session.shutdown());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);

        // Metadata remains readable without panicking after shutdown.
        assert_eq!(leaked_com_ref.adapter_info().name, "Synthetic Test Adapter");
        assert!(leaked_com_ref.features().indirect_draws);
        assert_eq!(leaked_com_ref.device_info().memory_budget, 1024 * 1024);
        assert_eq!(leaked_com_ref.host_memory_import_alignment(), None);
        assert_eq!(leaked_com_ref.memory_budget_usage(), None);

        // All `GpuResult` methods return `Err(GpuError::DeviceLost)` once revoked.
        assert!(matches!(
            leaked_com_ref.create_buffer(&test_buffer_desc()),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.create_fence(0),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.wait_idle(),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.draw_indirect(list, IndirectArgs::draws(0x1000, 1)),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.create_query_heap(&QueryHeapDesc {
                kind: QueryKind::Occlusion,
                count: 4,
            }),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.global_barriers(list, &[]),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.clear_depth_stencil_planes(
                list,
                TextureViewId::new(1, 0),
                Some(1.0),
                None
            ),
            Err(GpuError::DeviceLost)
        ));
        assert!(matches!(
            leaked_com_ref.fill_buffer(
                list,
                &BufferFill {
                    buffer: buf,
                    offset: 0,
                    size: 4,
                    data: 0,
                },
            ),
            Err(GpuError::DeviceLost)
        ));

        // Destroy calls become no-ops after revocation.
        leaked_com_ref.destroy_buffer(buf);
        leaked_com_ref.destroy_fence(fence);
        leaked_com_ref.destroy_command_list(list);
        assert_eq!(destroy_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn session_host_memory_budget_usage_forwards_live_and_returns_none_after_revocation() {
        let expected = MemoryBudgetUsage {
            device_local_usage: 512 * 1024 * 1024,
            device_local_budget: 8 * 1024 * 1024 * 1024,
        };
        let mut mock = CountingMockHost::new(
            HostToken::new(1),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
        );
        mock.memory_budget_usage = Some(expected);
        let session = SessionHostGpu::new(Arc::new(mock));

        assert_eq!(session.memory_budget_usage(), Some(expected));
        assert!(session.shutdown());
        assert_eq!(session.memory_budget_usage(), None);

        // When the inner host reports `None` (extension unavailable), forwarding preserves `None`.
        let mut none_mock = CountingMockHost::new(
            HostToken::new(2),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
        );
        none_mock.memory_budget_usage = None;
        let none_session = SessionHostGpu::new(Arc::new(none_mock));
        assert_eq!(none_session.memory_budget_usage(), None);
        assert!(none_session.shutdown());
        assert_eq!(none_session.memory_budget_usage(), None);
    }

    #[test]
    fn session_host_shutdown_no_quiesce_skips_wait_idle_and_does_not_deadlock() {
        let wait_idle_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut mock = CountingMockHost::new(
            HostToken::new(1),
            Arc::clone(&wait_idle_calls),
            Arc::clone(&dropped),
        );
        mock.wait_fence_entered = Some(entered_tx);
        mock.wait_fence_release = Some(Mutex::new(release_rx));
        let session = Arc::new(SessionHostGpu::new(Arc::new(mock)));

        let worker_session = Arc::clone(&session);
        let worker =
            std::thread::spawn(move || worker_session.wait_fence(FenceId::new(1, 0), 1, None));
        entered_rx.recv().unwrap();

        // Must return immediately without blocking on the in-flight `wait_fence`.
        assert!(session.shutdown_quiesce(false));
        assert!(session.is_revoked());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 0);
        // Inner host stays alive while the worker is still executing inside it.
        assert!(!dropped.load(Ordering::Acquire));

        // New calls from another thread immediately observe `DeviceLost`.
        assert!(matches!(session.create_fence(0), Err(GpuError::DeviceLost)));

        // Releasing the blocked call drops the final inner `Arc`.
        release_tx.send(()).unwrap();
        assert!(worker.join().unwrap().is_ok());
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn session_host_map_unmap_survives_concurrent_shutdown_and_rejects_foreign_token() {
        let wait_idle_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(CountingMockHost::new(
            HostToken::new(1),
            Arc::clone(&wait_idle_calls),
            Arc::clone(&dropped),
        ));
        let unmap_calls = Arc::clone(&mock.unmap_calls);
        let session = Arc::new(SessionHostGpu::new(mock));

        let buf = session.create_buffer(&test_buffer_desc()).unwrap();
        let mut range = session.map_buffer(buf, 0, 16).unwrap();
        assert_eq!(session.active_mapping_count(), 1);

        // Concurrent shutdown while `range` is live must NOT drop `inner`.
        assert!(session.shutdown_quiesce(false));
        assert!(session.is_revoked());
        assert!(!dropped.load(Ordering::Acquire));

        // Live mapping remains sound to read/write after shutdown.
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        range.write(0, &payload).unwrap();
        let mut readback = [0u8; 4];
        range.read(0, &mut readback).unwrap();
        assert_eq!(readback, payload);

        // Foreign token is ignored and leaves the active mapping intact.
        let foreign = unsafe {
            MappedRange::new(
                range.buffer(),
                range.offset(),
                range.len(),
                range.address(),
                HostToken::new(0xDEAD_BEEF),
            )
        };
        session.unmap_buffer(foreign);
        assert_eq!(session.active_mapping_count(), 1);
        assert_eq!(unmap_calls.load(Ordering::Relaxed), 0);
        assert!(!dropped.load(Ordering::Acquire));

        // Real range unmaps cleanly and drops the final inner `Arc`.
        session.unmap_buffer(range);
        assert_eq!(session.active_mapping_count(), 0);
        assert_eq!(unmap_calls.load(Ordering::Relaxed), 1);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn session_host_rejects_duplicate_active_mapping_and_preserves_first() {
        let wait_idle_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(CountingMockHost::new(
            HostToken::new(1),
            Arc::clone(&wait_idle_calls),
            Arc::clone(&dropped),
        ));
        let unmap_calls = Arc::clone(&mock.unmap_calls);
        let session = Arc::new(SessionHostGpu::new(mock));

        let buf = session.create_buffer(&test_buffer_desc()).unwrap();
        let first = session.map_buffer(buf, 0, 16).unwrap();
        assert_eq!(session.active_mapping_count(), 1);

        // Second mapping with the exact same `(buffer, offset, len, address)` fails,
        // unmaps the duplicate inner range, and keeps the first mapping active.
        let err = session.map_buffer(buf, 0, 16).unwrap_err();
        assert!(matches!(
            err,
            GpuError::InvalidArgument("duplicate active buffer mapping")
        ));
        assert_eq!(unmap_calls.load(Ordering::Relaxed), 1);
        assert_eq!(session.active_mapping_count(), 1);

        // Shutdown does not drop `inner` while `first` remains live.
        assert!(session.shutdown_quiesce(false));
        assert!(!dropped.load(Ordering::Acquire));

        // Unmapping `first` clears the table, calls inner `unmap_buffer`, and drops `inner`.
        session.unmap_buffer(first);
        assert_eq!(session.active_mapping_count(), 0);
        assert_eq!(unmap_calls.load(Ordering::Relaxed), 2);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TrackingHostEvent {
        WaitIdle,
        DestroyBuffer(BufferId),
        DestroyTexture(TextureId),
        DestroyTextureView(TextureViewId),
        DestroyDescriptorHeap(DescriptorHeapId),
        DestroyRootSignature(RootSignatureId),
        DestroyGraphicsPipeline(GraphicsPipelineId),
        DestroyComputePipeline(ComputePipelineId),
        DestroyCommandList(CommandListId),
        DestroyFence(FenceId),
        DestroyHeap(HeapId),
    }

    struct TrackingMockHost {
        adapter: AdapterInfo,
        features: Features,
        device_info: DeviceInfo,
        next_id: std::sync::atomic::AtomicU32,
        fail_creates: AtomicBool,
        reuse_id: std::sync::atomic::AtomicU32,
        events: Mutex<Vec<TrackingHostEvent>>,
        dropped: Arc<AtomicBool>,
    }

    impl TrackingMockHost {
        fn new() -> Self {
            Self::with_dropped(Arc::new(AtomicBool::new(false)))
        }

        fn with_dropped(dropped: Arc<AtomicBool>) -> Self {
            Self {
                adapter: AdapterInfo::new("Tracking Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
                features: Features::default(),
                device_info: DeviceInfo {
                    api_version: (1, 3),
                    driver_version: (1, 0),
                    unified_memory: false,
                    memory_budget: 64 * 1024 * 1024,
                },
                next_id: std::sync::atomic::AtomicU32::new(1),
                fail_creates: AtomicBool::new(false),
                reuse_id: std::sync::atomic::AtomicU32::new(0),
                events: Mutex::new(Vec::new()),
                dropped,
            }
        }

        fn record(&self, event: TrackingHostEvent) {
            self.events.lock().unwrap().push(event);
        }

        fn clear_events(&self) {
            self.events.lock().unwrap().clear();
        }

        fn snapshot_events(&self) -> Vec<TrackingHostEvent> {
            self.events.lock().unwrap().clone()
        }

        fn alloc_id(&self) -> GpuResult<u32> {
            if self.fail_creates.load(Ordering::Relaxed) {
                return Err(GpuError::OutOfMemory);
            }
            let reused = self.reuse_id.load(Ordering::Relaxed);
            if reused != 0 {
                return Ok(reused);
            }
            Ok(self.next_id.fetch_add(1, Ordering::Relaxed))
        }
    }

    impl Drop for TrackingMockHost {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl HostGpu for TrackingMockHost {
        fn adapter_info(&self) -> &AdapterInfo {
            &self.adapter
        }

        fn device_info(&self) -> DeviceInfo {
            self.device_info
        }

        fn features(&self) -> &Features {
            &self.features
        }

        fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
            Ok(BufferId::new(self.alloc_id()?, 0))
        }

        fn destroy_buffer(&self, buffer: BufferId) {
            self.record(TrackingHostEvent::DestroyBuffer(buffer));
        }

        fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
            Err(GpuError::InvalidHandle)
        }

        fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
            Ok(0x1000)
        }

        fn map_buffer(
            &self,
            _buffer: BufferId,
            _offset: u64,
            _size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            Err(GpuError::Unsupported("not used"))
        }

        fn unmap_buffer(&self, _range: MappedRange<'_>) {}

        fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
            Ok(TextureId::new(self.alloc_id()?, 0))
        }

        fn destroy_texture(&self, texture: TextureId) {
            self.record(TrackingHostEvent::DestroyTexture(texture));
        }

        fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
            Err(GpuError::InvalidHandle)
        }

        fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            Ok(TextureViewId::new(self.alloc_id()?, 0))
        }

        fn destroy_texture_view(&self, view: TextureViewId) {
            self.record(TrackingHostEvent::DestroyTextureView(view));
        }

        fn create_descriptor_heap(
            &self,
            _desc: &DescriptorHeapDesc,
        ) -> GpuResult<DescriptorHeapId> {
            Ok(DescriptorHeapId::new(self.alloc_id()?, 0))
        }

        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.record(TrackingHostEvent::DestroyDescriptorHeap(heap));
        }

        fn write_descriptors(
            &self,
            _heap: DescriptorHeapId,
            _first: u32,
            _descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
            Ok(())
        }

        fn descriptors_written(&self, _range: DescriptorRange) {}

        fn create_root_signature(
            &self,
            _desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            Ok(RootSignatureId::new(self.alloc_id()?, 0))
        }

        fn create_root_signature_ex(
            &self,
            _desc: &RootSignatureDescEx<'_>,
        ) -> GpuResult<RootSignatureId> {
            Ok(RootSignatureId::new(self.alloc_id()?, 0))
        }

        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.record(TrackingHostEvent::DestroyRootSignature(signature));
        }

        fn create_graphics_pipeline(
            &self,
            _desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
        }

        fn create_graphics_pipeline_ex(
            &self,
            _desc: &GraphicsPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
        }

        fn create_mesh_pipeline(
            &self,
            _desc: &MeshPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
        }

        fn create_mesh_pipeline_ex(
            &self,
            _desc: &MeshPipelineDescEx<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
        }

        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.record(TrackingHostEvent::DestroyGraphicsPipeline(pipeline));
        }

        fn create_compute_pipeline(
            &self,
            _desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            Ok(ComputePipelineId::new(self.alloc_id()?, 0))
        }

        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.record(TrackingHostEvent::DestroyComputePipeline(pipeline));
        }

        fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
            Ok(CommandListId::new(self.alloc_id()?, 0))
        }

        fn destroy_command_list(&self, list: CommandListId) {
            self.record(TrackingHostEvent::DestroyCommandList(list));
        }

        fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
            Ok(())
        }

        fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
            Ok(())
        }

        fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
            Ok(())
        }

        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn copy_texture_to_buffer(
            &self,
            _list: CommandListId,
            _copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn clear_render_target(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _color: [f32; 4],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn clear_depth_stencil(
            &self,
            _list: CommandListId,
            _view: TextureViewId,
            _depth: f32,
            _stencil: u8,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn begin_render_pass(
            &self,
            _list: CommandListId,
            _desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
            Ok(())
        }

        fn set_viewports(&self, _list: CommandListId, _viewports: &[Viewport]) -> GpuResult<()> {
            Ok(())
        }

        fn set_scissors(&self, _list: CommandListId, _scissors: &[ScissorRect]) -> GpuResult<()> {
            Ok(())
        }

        fn bind_graphics_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn bind_compute_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_root_constants(
            &self,
            _list: CommandListId,
            _constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_root_descriptor(
            &self,
            _list: CommandListId,
            _descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_descriptor_table(
            &self,
            _list: CommandListId,
            _table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_vertex_buffers(
            &self,
            _list: CommandListId,
            _first_slot: u32,
            _views: &[VertexBufferView],
        ) -> GpuResult<()> {
            Ok(())
        }

        fn set_index_buffer(&self, _list: CommandListId, _view: IndexBufferView) -> GpuResult<()> {
            Ok(())
        }

        fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
            Ok(())
        }

        fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
            Ok(())
        }

        fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
            Ok(())
        }

        fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
            Ok(FenceId::new(self.alloc_id()?, 0))
        }

        fn destroy_fence(&self, fence: FenceId) {
            self.record(TrackingHostEvent::DestroyFence(fence));
        }

        fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
            Ok(0)
        }

        fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
            Ok(())
        }

        fn wait_fence(
            &self,
            _fence: FenceId,
            _value: u64,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn wait_idle(&self) -> GpuResult<()> {
            self.record(TrackingHostEvent::WaitIdle);
            Ok(())
        }

        fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            Ok(SwapchainId::new(self.alloc_id()?, 0))
        }

        fn destroy_swapchain(&self, _swapchain: SwapchainId) {}

        fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }

        fn acquire_next_image(
            &self,
            _swapchain: SwapchainId,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            Err(GpuError::InvalidHandle)
        }

        fn present(
            &self,
            _swapchain: SwapchainId,
            _image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            Ok(PresentResult {
                out_of_date: false,
                suboptimal: false,
            })
        }

        fn resize_swapchain(
            &self,
            _swapchain: SwapchainId,
            _width: u32,
            _height: u32,
        ) -> GpuResult<SwapchainInfo> {
            Err(GpuError::InvalidHandle)
        }

        fn create_reserved_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
            Ok(BufferId::new(self.alloc_id()?, 0))
        }

        fn create_reserved_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
            Ok(TextureId::new(self.alloc_id()?, 0))
        }

        fn create_heap(&self, _desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            Ok(HeapId::new(self.alloc_id()?, 0))
        }

        fn destroy_heap(&self, heap: HeapId) {
            self.record(TrackingHostEvent::DestroyHeap(heap));
        }

        fn create_placed_buffer(
            &self,
            _heap: HeapId,
            _offset: u64,
            _desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            Ok(BufferId::new(self.alloc_id()?, 0))
        }

        fn create_placed_texture(
            &self,
            _heap: HeapId,
            _offset: u64,
            _desc: &TextureDesc,
        ) -> GpuResult<TextureId> {
            Ok(TextureId::new(self.alloc_id()?, 0))
        }

        unsafe fn import_host_buffer(
            &self,
            _desc: &BufferDesc,
            _host_ptr: usize,
        ) -> GpuResult<BufferId> {
            Ok(BufferId::new(self.alloc_id()?, 0))
        }
    }

    #[test]
    fn session_host_resource_stats_tracks_all_kinds_peaks_bytes_and_shutdown() {
        use gantry_host_api::descriptor::DescriptorKind;
        use gantry_host_api::pipeline::{
            DepthBias, DepthState, MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology,
            RasterState, ShaderCode, ShaderDesc, ShaderStage,
        };
        use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

        let mock = Arc::new(TrackingMockHost::new());
        let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

        assert_eq!(
            session.resource_stats(),
            SessionHostResourceStats::default()
        );

        // Buffers: committed (1024), imported (512), reserved (2048), placed (4096 -> 0 dedicated bytes).
        let buf_desc = |size| BufferDesc {
            size,
            usage: BufferUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let b1 = session.create_buffer(&buf_desc(1024)).unwrap();
        let b2 = unsafe { session.import_host_buffer(&buf_desc(512), 0x1000) }.unwrap();
        let b3 = session.create_reserved_buffer(&buf_desc(2048)).unwrap();
        let heap = session
            .create_heap(&MemoryHeapDesc {
                size: 65536,
                memory: MemoryClass::Device,
                alignment: 65536,
            })
            .unwrap();
        let b4 = session
            .create_placed_buffer(heap, 0, &buf_desc(4096))
            .unwrap();

        let stats = session.resource_stats();
        assert_eq!(
            stats.buffers,
            ResourceCounterSnapshot {
                live: 4,
                peak: 4,
                created: 4,
                destroyed: 0,
            }
        );
        assert_eq!(stats.live_buffer_bytes, 1024 + 512 + 2048);
        assert_eq!(stats.peak_buffer_bytes, 1024 + 512 + 2048);
        assert_eq!(
            stats.heaps,
            ResourceCounterSnapshot {
                live: 1,
                peak: 1,
                created: 1,
                destroyed: 0,
            }
        );
        assert_eq!(stats.live_heap_bytes, 65536);
        assert_eq!(stats.peak_heap_bytes, 65536);

        // Textures: committed 2D mip-chain (4x4, 3 mips, RGBA8, 2 layers, 4 samples),
        // reserved BC7 (6x5, 2 mips), placed (0 dedicated bytes).
        let tex_committed = TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 4,
            height: 4,
            depth: 1,
            mip_levels: 3,
            array_layers: 2,
            sample_count: 4,
            usage: TextureUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let tex_committed_expected = (16 + 4 + 1) * 4 * 2 * 4;
        let tex_bc7 = TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::Bc7Unorm,
            width: 6,
            height: 5,
            depth: 1,
            mip_levels: 2,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let tex_bc7_expected = (2 * 2 + 1) * 16;
        let t1 = session.create_texture(&tex_committed).unwrap();
        let t2 = session.create_reserved_texture(&tex_bc7).unwrap();
        let t3 = session
            .create_placed_texture(heap, 0, &tex_committed)
            .unwrap();
        let stats = session.resource_stats();
        assert_eq!(
            stats.textures,
            ResourceCounterSnapshot {
                live: 3,
                peak: 3,
                created: 3,
                destroyed: 0,
            }
        );
        assert_eq!(
            stats.live_texture_estimated_bytes,
            tex_committed_expected + tex_bc7_expected
        );
        assert_eq!(
            stats.peak_texture_estimated_bytes,
            tex_committed_expected + tex_bc7_expected
        );

        // Other handle kinds (including *_ex and mesh pipeline variants).
        let view = session
            .create_texture_view(&TextureViewDesc::level_zero(t1, Format::R8G8B8A8Unorm))
            .unwrap();
        let cl1 = session
            .create_command_list(CommandListKind::Graphics)
            .unwrap();
        let cl2 = session.create_command_list(CommandListKind::Copy).unwrap();
        let dh = session
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 8,
                shader_visible: true,
            })
            .unwrap();
        let fence = session.create_fence(0).unwrap();
        let rs1 = session
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .unwrap();
        let rs2 = session
            .create_root_signature_ex(&RootSignatureDescEx {
                parameters: &[],
                static_samplers: &[],
            })
            .unwrap();
        let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
        let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
        let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
        let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
        let gfx_desc = GraphicsPipelineDesc {
            root_signature: rs1,
            vertex: vs,
            fragment: ps,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let gp1 = session.create_graphics_pipeline(&gfx_desc).unwrap();
        let gp2 = session
            .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx_desc))
            .unwrap();
        let mesh_desc = MeshPipelineDesc {
            root_signature: rs1,
            task: None,
            mesh: ms,
            fragment: ps,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let gp3 = session.create_mesh_pipeline(&mesh_desc).unwrap();
        let gp4 = session
            .create_mesh_pipeline_ex(&MeshPipelineDescEx {
                base: mesh_desc,
                subgroup_size: None,
                fragment_subgroup_size: None,
                depth_bias: DepthBias::NONE,
                render_target_slots: None,
            })
            .unwrap();
        let cp = session
            .create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs1,
                shader: cs,
                subgroup_size: None,
            })
            .unwrap();

        // Failed creates must NOT change counts, bytes, or peaks.
        mock.fail_creates.store(true, Ordering::Relaxed);
        assert!(session.create_buffer(&buf_desc(9999)).is_err());
        assert!(session.create_texture(&tex_committed).is_err());
        assert!(
            session
                .create_texture_view(&TextureViewDesc::level_zero(t1, Format::R8G8B8A8Unorm))
                .is_err()
        );
        assert!(
            session
                .create_command_list(CommandListKind::Graphics)
                .is_err()
        );
        assert!(
            session
                .create_descriptor_heap(&DescriptorHeapDesc {
                    kind: DescriptorKind::ShaderResourceView,
                    count: 4,
                    shader_visible: false,
                })
                .is_err()
        );
        assert!(session.create_fence(0).is_err());
        assert!(
            session
                .create_heap(&MemoryHeapDesc {
                    size: 4096,
                    memory: MemoryClass::Device,
                    alignment: 4096,
                })
                .is_err()
        );
        assert!(
            session
                .create_root_signature(&RootSignatureDesc {
                    parameters: &[],
                    static_samplers: &[],
                })
                .is_err()
        );
        assert!(
            session
                .create_compute_pipeline(&ComputePipelineDesc {
                    root_signature: rs1,
                    shader: cs,
                    subgroup_size: None,
                })
                .is_err()
        );
        mock.fail_creates.store(false, Ordering::Relaxed);

        let stats = session.resource_stats();
        assert_eq!(stats.buffers.created, 4);
        assert_eq!(stats.buffers.peak, 4);
        assert_eq!(stats.peak_buffer_bytes, 1024 + 512 + 2048);
        assert_eq!(stats.textures.created, 3);
        assert_eq!(stats.texture_views.live, 1);
        assert_eq!(stats.command_lists.live, 2);
        assert_eq!(stats.descriptor_heaps.live, 1);
        assert_eq!(stats.fences.live, 1);
        assert_eq!(stats.root_signatures.live, 2);
        assert_eq!(stats.graphics_pipelines.live, 4);
        assert_eq!(stats.compute_pipelines.live, 1);

        // Destroying once decrements; double-destroy and unknown handles are ignored.
        session.destroy_buffer(b1);
        session.destroy_buffer(b1);
        session.destroy_buffer(BufferId::new(9999, 0));
        session.destroy_buffer(b4);
        session.destroy_texture(t2);
        session.destroy_texture(t2);
        session.destroy_texture(t3);
        session.destroy_texture_view(view);
        session.destroy_texture_view(view);
        session.destroy_command_list(cl1);
        session.destroy_command_list(cl1);
        session.destroy_graphics_pipeline(gp1);
        session.destroy_graphics_pipeline(gp1);
        session.destroy_graphics_pipeline(gp2);
        session.destroy_graphics_pipeline(gp3);
        session.destroy_graphics_pipeline(gp4);
        session.destroy_compute_pipeline(cp);
        session.destroy_compute_pipeline(cp);
        session.destroy_heap(heap);
        session.destroy_heap(heap);
        session.destroy_descriptor_heap(dh);
        session.destroy_descriptor_heap(dh);
        session.destroy_fence(fence);
        session.destroy_fence(fence);
        session.destroy_root_signature(rs1);
        session.destroy_root_signature(rs2);
        session.destroy_root_signature(RootSignatureId::new(9999, 0));

        let pre_shutdown = session.resource_stats();
        assert_eq!(
            pre_shutdown.buffers,
            ResourceCounterSnapshot {
                live: 2,
                peak: 4,
                created: 4,
                destroyed: 2,
            }
        );
        assert_eq!(pre_shutdown.live_buffer_bytes, 512 + 2048);
        assert_eq!(pre_shutdown.peak_buffer_bytes, 1024 + 512 + 2048);
        assert_eq!(
            pre_shutdown.textures,
            ResourceCounterSnapshot {
                live: 1,
                peak: 3,
                created: 3,
                destroyed: 2,
            }
        );
        assert_eq!(
            pre_shutdown.live_texture_estimated_bytes,
            tex_committed_expected
        );
        assert_eq!(
            pre_shutdown.peak_texture_estimated_bytes,
            tex_committed_expected + tex_bc7_expected
        );
        assert_eq!(pre_shutdown.texture_views.live, 0);
        assert_eq!(pre_shutdown.texture_views.peak, 1);
        assert_eq!(pre_shutdown.command_lists.live, 1);
        assert_eq!(pre_shutdown.command_lists.peak, 2);
        assert_eq!(pre_shutdown.graphics_pipelines.live, 0);
        assert_eq!(pre_shutdown.graphics_pipelines.peak, 4);
        assert_eq!(pre_shutdown.compute_pipelines.live, 0);
        assert_eq!(pre_shutdown.compute_pipelines.peak, 1);
        assert_eq!(pre_shutdown.heaps.live, 0);
        assert_eq!(pre_shutdown.heaps.peak, 1);
        assert_eq!(pre_shutdown.live_heap_bytes, 0);
        assert_eq!(pre_shutdown.peak_heap_bytes, 65536);
        assert_eq!(pre_shutdown.descriptor_heaps.live, 0);
        assert_eq!(pre_shutdown.fences.live, 0);
        assert_eq!(pre_shutdown.root_signatures.live, 0);
        assert_eq!(pre_shutdown.root_signatures.peak, 2);

        // Duplicate live handle returned by host replaces byte total without drifting `created`.
        mock.reuse_id.store(b2.index(), Ordering::Relaxed);
        let b2_dup = session.create_buffer(&buf_desc(100)).unwrap();
        assert_eq!(b2_dup, b2);
        let dup_stats = session.resource_stats();
        assert_eq!(dup_stats.buffers.live, 2);
        assert_eq!(dup_stats.buffers.created, 4);
        assert_eq!(dup_stats.live_buffer_bytes, 100 + 2048);
        mock.reuse_id.store(0, Ordering::Relaxed);

        // Post-shutdown: stats remain readable and destroy calls are no-ops.
        assert!(session.shutdown());
        session.destroy_buffer(b2);
        session.destroy_buffer(b3);
        session.destroy_command_list(cl2);
        assert_eq!(session.resource_stats(), dup_stats);
    }

    #[test]
    fn shutdown_and_release_resources_quiesce_releases_in_order_and_preserves_stats() {
        use gantry_host_api::descriptor::DescriptorKind;
        use gantry_host_api::pipeline::{
            DepthState, MeshPipelineDesc, PrimitiveTopology, RasterState, ShaderCode, ShaderDesc,
            ShaderStage,
        };
        use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

        let dropped = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(TrackingMockHost::with_dropped(Arc::clone(&dropped)));
        // Retain an external `Arc` simulating `PipelineCacheSaver` keeping `VkHost` alive
        // past `SessionHostGpu` revocation.
        let external_holder = Arc::clone(&mock);
        let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

        let buf_desc = BufferDesc {
            size: 1024,
            usage: BufferUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let tex_desc = TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 8,
            height: 8,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage::default(),
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };

        let heap = session
            .create_heap(&MemoryHeapDesc {
                size: 65536,
                memory: MemoryClass::Device,
                alignment: 65536,
            })
            .unwrap();
        let _buf_committed = session.create_buffer(&buf_desc).unwrap();
        let _buf_placed = session.create_placed_buffer(heap, 0, &buf_desc).unwrap();
        let _cl = session
            .create_command_list(CommandListKind::Graphics)
            .unwrap();
        let _dh = session
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .unwrap();
        let _fence = session.create_fence(0).unwrap();
        let rs = session
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .unwrap();

        let tex_live_committed = session.create_texture(&tex_desc).unwrap();
        let tex_live_placed = session.create_placed_texture(heap, 0, &tex_desc).unwrap();
        let tex_destroyed = session.create_reserved_texture(&tex_desc).unwrap();
        let view_live_a = session
            .create_texture_view(&TextureViewDesc::level_zero(
                tex_live_committed,
                Format::R8G8B8A8Unorm,
            ))
            .unwrap();
        let view_live_b = session
            .create_texture_view(&TextureViewDesc::level_zero(
                tex_live_placed,
                Format::R8G8B8A8Unorm,
            ))
            .unwrap();
        let view_destroyed = session
            .create_texture_view(&TextureViewDesc::level_zero(
                tex_destroyed,
                Format::R8G8B8A8Unorm,
            ))
            .unwrap();

        let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
        let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
        let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
        let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
        let gfx_desc = GraphicsPipelineDesc {
            root_signature: rs,
            vertex: vs,
            fragment: ps,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let gp_live_a = session.create_graphics_pipeline(&gfx_desc).unwrap();
        let gp_live_b = session
            .create_mesh_pipeline(&MeshPipelineDesc {
                root_signature: rs,
                task: None,
                mesh: ms,
                fragment: ps,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .unwrap();
        let gp_destroyed = session
            .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx_desc))
            .unwrap();
        let cp_live = session
            .create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs,
                shader: cs,
                subgroup_size: None,
            })
            .unwrap();
        let cp_destroyed = session
            .create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs,
                shader: cs,
                subgroup_size: None,
            })
            .unwrap();

        // Pre-destroy one handle of each release kind to ensure already-destroyed handles are not
        // re-destroyed during teardown.
        session.destroy_graphics_pipeline(gp_destroyed);
        session.destroy_compute_pipeline(cp_destroyed);
        session.destroy_texture_view(view_destroyed);
        session.destroy_texture(tex_destroyed);

        let pre_stats = session.resource_stats();
        assert_eq!(pre_stats.graphics_pipelines.live, 2);
        assert_eq!(pre_stats.compute_pipelines.live, 1);
        assert_eq!(pre_stats.texture_views.live, 2);
        assert_eq!(pre_stats.textures.live, 2);
        assert_eq!(pre_stats.buffers.live, 2);
        assert_eq!(pre_stats.heaps.live, 1);
        assert!(pre_stats.live_texture_estimated_bytes > 0);
        mock.clear_events();

        assert!(session.shutdown_and_release_resources(true));
        assert!(session.is_revoked());
        // External holder still keeps inner host alive, yet live pipelines/views/textures are
        // already destroyed on inner.
        assert!(!dropped.load(Ordering::Acquire));

        let events = mock.snapshot_events();
        assert_eq!(events.first(), Some(&TrackingHostEvent::WaitIdle));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, TrackingHostEvent::WaitIdle))
                .count(),
            1
        );

        let mut destroyed_gfx = HashSet::new();
        let mut destroyed_comp = HashSet::new();
        let mut destroyed_views = HashSet::new();
        let mut destroyed_tex = HashSet::new();
        let mut max_gfx_idx = 0usize;
        let mut min_comp_idx = usize::MAX;
        let mut max_comp_idx = 0usize;
        let mut min_view_idx = usize::MAX;
        let mut max_view_idx = 0usize;
        let mut min_tex_idx = usize::MAX;

        for (idx, event) in events.iter().enumerate() {
            match *event {
                TrackingHostEvent::WaitIdle => assert_eq!(idx, 0),
                TrackingHostEvent::DestroyGraphicsPipeline(id) => {
                    assert!(destroyed_gfx.insert(id), "duplicate destroy for {id:?}");
                    max_gfx_idx = max_gfx_idx.max(idx);
                }
                TrackingHostEvent::DestroyComputePipeline(id) => {
                    assert!(destroyed_comp.insert(id), "duplicate destroy for {id:?}");
                    min_comp_idx = min_comp_idx.min(idx);
                    max_comp_idx = max_comp_idx.max(idx);
                }
                TrackingHostEvent::DestroyTextureView(id) => {
                    assert!(destroyed_views.insert(id), "duplicate destroy for {id:?}");
                    min_view_idx = min_view_idx.min(idx);
                    max_view_idx = max_view_idx.max(idx);
                }
                TrackingHostEvent::DestroyTexture(id) => {
                    assert!(destroyed_tex.insert(id), "duplicate destroy for {id:?}");
                    min_tex_idx = min_tex_idx.min(idx);
                }
                other => panic!("unexpected destroy event during resource release: {other:?}"),
            }
        }

        assert_eq!(destroyed_gfx, HashSet::from([gp_live_a, gp_live_b]));
        assert_eq!(destroyed_comp, HashSet::from([cp_live]));
        assert_eq!(destroyed_views, HashSet::from([view_live_a, view_live_b]));
        assert_eq!(
            destroyed_tex,
            HashSet::from([tex_live_committed, tex_live_placed])
        );
        // Strict dependency ordering: graphics -> compute -> texture views -> textures.
        assert!(max_gfx_idx < min_comp_idx);
        assert!(max_comp_idx < min_view_idx);
        assert!(max_view_idx < min_tex_idx);

        // Pre-teardown resource stats remain completely unchanged.
        assert_eq!(session.resource_stats(), pre_stats);

        // Repeated calls are idempotent no-ops.
        assert!(!session.shutdown_and_release_resources(true));
        assert!(!session.shutdown_and_release_resources(false));
        assert!(!session.shutdown());
        assert!(!session.shutdown_quiesce(true));
        assert_eq!(mock.snapshot_events(), events);
        assert_eq!(session.resource_stats(), pre_stats);

        drop(mock);
        drop(external_holder);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn shutdown_and_release_resources_no_quiesce_skips_wait_idle_and_still_releases() {
        use gantry_host_api::pipeline::{
            DepthState, PrimitiveTopology, RasterState, ShaderCode, ShaderDesc, ShaderStage,
        };
        use gantry_host_api::resource::{Format, TextureDimension, TextureUsage};

        let mock = Arc::new(TrackingMockHost::new());
        let session = SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>);

        let heap = session
            .create_heap(&MemoryHeapDesc {
                size: 4096,
                memory: MemoryClass::Device,
                alignment: 4096,
            })
            .unwrap();
        let _buf = session.create_buffer(&test_buffer_desc()).unwrap();
        let tex = session
            .create_texture(&TextureDesc {
                dimension: TextureDimension::D2,
                format: Format::R8G8B8A8Unorm,
                width: 4,
                height: 4,
                depth: 1,
                mip_levels: 1,
                array_layers: 1,
                sample_count: 1,
                usage: TextureUsage::default(),
                memory: MemoryClass::Device,
                initial_state: ResourceState::Common,
            })
            .unwrap();
        let view = session
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .unwrap();
        let rs = session
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .unwrap();
        let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
        let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
        let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
        let gp = session
            .create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: rs,
                vertex: vs,
                fragment: ps,
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .unwrap();
        let cp = session
            .create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs,
                shader: cs,
                subgroup_size: None,
            })
            .unwrap();
        let _ = heap;

        let pre_stats = session.resource_stats();
        mock.clear_events();

        assert!(session.shutdown_and_release_resources(false));
        assert!(session.is_revoked());
        assert_eq!(
            mock.snapshot_events(),
            vec![
                TrackingHostEvent::DestroyGraphicsPipeline(gp),
                TrackingHostEvent::DestroyComputePipeline(cp),
                TrackingHostEvent::DestroyTextureView(view),
                TrackingHostEvent::DestroyTexture(tex),
            ]
        );
        assert_eq!(session.resource_stats(), pre_stats);

        assert!(!session.shutdown_and_release_resources(false));
        assert_eq!(mock.snapshot_events().len(), 4);
    }

    #[test]
    fn in_flight_compiles_tracks_all_five_pipeline_sites_errors_and_concurrency() {
        use gantry_host_api::pipeline::{
            DepthState, MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology, RasterState,
            ShaderCode, ShaderDesc, ShaderStage,
        };

        struct GatedPipelineHost {
            inner: TrackingMockHost,
            entered: mpsc::Sender<()>,
            release: Mutex<mpsc::Receiver<()>>,
            fail: AtomicBool,
            panic_on_create: AtomicBool,
        }

        impl GatedPipelineHost {
            fn gate(&self) -> GpuResult<()> {
                let _ = self.entered.send(());
                let _ = self.release.lock().unwrap().recv();
                if self.panic_on_create.load(Ordering::Acquire) {
                    panic!("simulated pipeline creation panic");
                }
                if self.fail.load(Ordering::Acquire) {
                    return Err(GpuError::InvalidArgument("synthetic compile error"));
                }
                Ok(())
            }
        }

        impl HostGpu for GatedPipelineHost {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn destroy_root_signature(&self, signature: RootSignatureId) {
                self.inner.destroy_root_signature(signature);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.gate()?;
                self.inner.create_graphics_pipeline(desc)
            }
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.gate()?;
                self.inner.create_graphics_pipeline_ex(desc)
            }
            fn create_mesh_pipeline(
                &self,
                desc: &MeshPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.gate()?;
                self.inner.create_mesh_pipeline(desc)
            }
            fn create_mesh_pipeline_ex(
                &self,
                desc: &MeshPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.gate()?;
                self.inner.create_mesh_pipeline_ex(desc)
            }
            fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(pipeline);
            }
            fn create_compute_pipeline(
                &self,
                desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.gate()?;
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissors)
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
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let gated = Arc::new(GatedPipelineHost {
            inner: TrackingMockHost::new(),
            entered: entered_tx,
            release: Mutex::new(release_rx),
            fail: AtomicBool::new(false),
            panic_on_create: AtomicBool::new(false),
        });
        let session = Arc::new(SessionHostGpu::new(Arc::clone(&gated) as Arc<dyn HostGpu>));
        let other_session = SessionHostGpu::new(Arc::new(TrackingMockHost::new()));
        assert_eq!(session.in_flight_compiles(), 0);
        assert_eq!(other_session.in_flight_compiles(), 0);

        let rs = session
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .unwrap();

        // Spawn all 5 pipeline creation sites concurrently and verify the counter reaches 5,
        // stays isolated to `session` (`other_session` stays 0), and returns to 0 after release.
        let barrier = Arc::new(std::sync::Barrier::new(5));
        let mut handles = Vec::new();
        for site in 0..5 {
            let s = Arc::clone(&session);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
                let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
                let ms = ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&[]), "main");
                let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
                let gfx = GraphicsPipelineDesc {
                    root_signature: rs,
                    vertex: vs,
                    fragment: ps,
                    vertices: &[],
                    topology: PrimitiveTopology::TriangleList,
                    render_targets: &[],
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                };
                let mesh = MeshPipelineDesc {
                    root_signature: rs,
                    task: None,
                    mesh: ms,
                    fragment: ps,
                    render_targets: &[],
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                };
                b.wait();
                match site {
                    0 => s.create_graphics_pipeline(&gfx).map(|_| ()),
                    1 => s
                        .create_graphics_pipeline_ex(&GraphicsPipelineDescEx::new(gfx))
                        .map(|_| ()),
                    2 => s.create_mesh_pipeline(&mesh).map(|_| ()),
                    3 => s
                        .create_mesh_pipeline_ex(&MeshPipelineDescEx::new(mesh))
                        .map(|_| ()),
                    _ => s
                        .create_compute_pipeline(&ComputePipelineDesc {
                            root_signature: rs,
                            shader: cs,
                            subgroup_size: None,
                        })
                        .map(|_| ()),
                }
            }));
        }

        for _ in 0..5 {
            entered_rx.recv().unwrap();
        }
        assert_eq!(session.in_flight_compiles(), 5);
        assert_eq!(
            session.in_flight_compiles_counter().load(Ordering::Acquire),
            5
        );
        assert_eq!(other_session.in_flight_compiles(), 0);

        for _ in 0..5 {
            release_tx.send(()).unwrap();
        }
        for h in handles {
            assert!(h.join().unwrap().is_ok());
        }
        assert_eq!(session.in_flight_compiles(), 0);
        assert_eq!(
            session.pipeline_creations_counter().load(Ordering::Acquire),
            5
        );

        // Error path returns counter to 0 without incrementing pipeline_creations.
        gated.fail.store(true, Ordering::Release);
        release_tx.send(()).unwrap();
        let err_res = session.create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs,
            shader: ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main"),
            subgroup_size: None,
        });
        assert!(err_res.is_err());
        let _ = entered_rx.recv().unwrap();
        assert_eq!(session.in_flight_compiles(), 0);
        assert_eq!(
            session.pipeline_creations_counter().load(Ordering::Acquire),
            5
        );

        // Panic path unwinds the RAII guard cleanly back to 0.
        gated.fail.store(false, Ordering::Release);
        gated.panic_on_create.store(true, Ordering::Release);
        release_tx.send(()).unwrap();
        let s_panic = Arc::clone(&session);
        let panic_res = std::thread::spawn(move || {
            let _ = s_panic.create_compute_pipeline(&ComputePipelineDesc {
                root_signature: rs,
                shader: ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main"),
                subgroup_size: None,
            });
        })
        .join();
        assert!(panic_res.is_err());
        let _ = entered_rx.recv().unwrap();
        assert_eq!(session.in_flight_compiles(), 0);
    }
}
