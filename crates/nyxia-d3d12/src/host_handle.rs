//! Device-scoped deferred destruction and RAII ownership wrappers for host
//! root signatures, compute/graphics pipelines, and shader-visible descriptor heaps.
//!
//! Titles legally release `ID3D12RootSignature`, `ID3D12PipelineState`, and
//! `ID3D12DescriptorHeap` COM objects while dependent PSOs or open,
//! closed-unsubmitted, or in-flight command lists still reference the underlying
//! host handles. Destroying those handles synchronously inside COM `Drop` poisons
//! host recording with `GpuError::InvalidHandle` or frees in-flight GPU objects.
//!
//! Each owned wrapper retires its handle into a shared [`DeferredHostHandleReaper`]
//! on final `Arc` drop instead of invoking `host.destroy_*` immediately. The reaper
//! deduplicates handles so every ID is destroyed at most once, drains under
//! `DeviceState::drop`'s single `host.wait_idle()` call (pipelines before root
//! signatures), and fails closed (destroying nothing) if quiescence fails.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs,
    RenderPassDesc, RenderPassDescEx, RootConstants, RootDescriptor, ScissorRect, SubmitDesc,
    TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::GpuResult;
use gantry_host_api::execution::{GlobalBarrier, MemoryCopy, ValueWait, ValueWrite};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, MemoryRequirements, SubresourceRange,
    TextureDesc, TextureViewDesc,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, HostGpu, QueryHeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    TilePoolId,
};

#[derive(Debug, Default)]
struct DeferredHostHandleReaperInner {
    graphics_pipelines: Vec<GraphicsPipelineId>,
    seen_graphics_pipelines: HashSet<GraphicsPipelineId>,
    compute_pipelines: Vec<ComputePipelineId>,
    seen_compute_pipelines: HashSet<ComputePipelineId>,
    descriptor_heaps: Vec<DescriptorHeapId>,
    seen_descriptor_heaps: HashSet<DescriptorHeapId>,
    root_signatures: Vec<RootSignatureId>,
    seen_root_signatures: HashSet<RootSignatureId>,
    closed: bool,
    device_draining: bool,
    quiesce_failed: bool,
}

impl DeferredHostHandleReaperInner {
    fn clear_pending(&mut self) {
        self.graphics_pipelines.clear();
        self.seen_graphics_pipelines.clear();
        self.compute_pipelines.clear();
        self.seen_compute_pipelines.clear();
        self.descriptor_heaps.clear();
        self.seen_descriptor_heaps.clear();
        self.root_signatures.clear();
        self.seen_root_signatures.clear();
    }

    fn take_drained(&mut self) -> DrainedHostHandles {
        self.seen_graphics_pipelines.clear();
        self.seen_compute_pipelines.clear();
        self.seen_descriptor_heaps.clear();
        self.seen_root_signatures.clear();
        DrainedHostHandles {
            graphics_pipelines: std::mem::take(&mut self.graphics_pipelines),
            compute_pipelines: std::mem::take(&mut self.compute_pipelines),
            descriptor_heaps: std::mem::take(&mut self.descriptor_heaps),
            root_signatures: std::mem::take(&mut self.root_signatures),
        }
    }

    fn push_graphics_pipeline(&mut self, id: GraphicsPipelineId) {
        if self.seen_graphics_pipelines.insert(id) {
            self.graphics_pipelines.push(id);
        }
    }

    fn push_compute_pipeline(&mut self, id: ComputePipelineId) {
        if self.seen_compute_pipelines.insert(id) {
            self.compute_pipelines.push(id);
        }
    }

    fn push_descriptor_heap(&mut self, id: DescriptorHeapId) {
        if self.seen_descriptor_heaps.insert(id) {
            self.descriptor_heaps.push(id);
        }
    }

    fn push_root_signature(&mut self, id: RootSignatureId) {
        if self.seen_root_signatures.insert(id) {
            self.root_signatures.push(id);
        }
    }
}

/// Batch of deduplicated host handles taken from [`DeferredHostHandleReaper`]
/// for quiescent teardown.
#[derive(Debug, Default)]
pub(crate) struct DrainedHostHandles {
    pub(crate) graphics_pipelines: Vec<GraphicsPipelineId>,
    pub(crate) compute_pipelines: Vec<ComputePipelineId>,
    pub(crate) descriptor_heaps: Vec<DescriptorHeapId>,
    pub(crate) root_signatures: Vec<RootSignatureId>,
}

impl DrainedHostHandles {
    /// Returns `true` when no handles are queued for destruction.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.graphics_pipelines.is_empty()
            && self.compute_pipelines.is_empty()
            && self.descriptor_heaps.is_empty()
            && self.root_signatures.is_empty()
    }

    /// Destroy all drained handles in dependency-safe order:
    /// pipelines first, then descriptor heaps, then root signatures last.
    ///
    /// Caller MUST have already confirmed host quiescence via [`HostGpu::wait_idle`].
    pub(crate) fn destroy_after_quiesce(self, host: &dyn HostGpu) {
        for id in self.graphics_pipelines {
            host.destroy_graphics_pipeline(id);
        }
        for id in self.compute_pipelines {
            host.destroy_compute_pipeline(id);
        }
        for id in self.descriptor_heaps {
            host.destroy_descriptor_heap(id);
        }
        for id in self.root_signatures {
            host.destroy_root_signature(id);
        }
    }
}

static NEXT_REAPER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_reaper_id() -> u64 {
    NEXT_REAPER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Device-scoped deferral queue for host root signatures, compute/graphics
/// pipelines, and descriptor heaps.
///
/// Mirrors [`crate::heap::DeferredTextureViewReaper`]: handles retired while the
/// parent device is alive remain live until `DeviceState::drop` quiesces via
/// [`HostGpu::wait_idle`] and destroys them once (pipelines before root
/// signatures). If a handle outlives its device (or belongs to a standalone
/// detached object), its drop observes `closed == true`, quiesces via
/// `wait_idle()`, and destroys once — failing closed if `wait_idle()` fails or
/// previously failed.
#[derive(Debug)]
pub struct DeferredHostHandleReaper {
    id: u64,
    inner: Mutex<DeferredHostHandleReaperInner>,
}

impl Default for DeferredHostHandleReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredHostHandleReaper {
    /// Create a new open device-scoped deferred host-handle reaper.
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: next_reaper_id(),
            inner: Mutex::new(DeferredHostHandleReaperInner::default()),
        }
    }

    /// Create an already-closed reaper for standalone objects constructed
    /// without a parent `DeviceState`.
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            id: next_reaper_id(),
            inner: Mutex::new(DeferredHostHandleReaperInner {
                closed: true,
                ..DeferredHostHandleReaperInner::default()
            }),
        }
    }

    /// Unique monotonic identity for this reaper (never reused after drop).
    #[must_use]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Total number of retired handles awaiting quiescent destruction.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.graphics_pipelines.len()
            + inner.compute_pipelines.len()
            + inner.descriptor_heaps.len()
            + inner.root_signatures.len()
    }

    /// Take all pending retired handles for device teardown and mark this reaper
    /// closed and actively draining.
    ///
    /// While `device_draining` is set, any concurrent retirement on another thread
    /// queues into this reaper instead of self-draining so a root signature cannot
    /// overtake and be destroyed before a dependent pipeline in the snapshot.
    /// The caller MUST call either [`Self::finish_device_drop`] (after destroying
    /// the snapshot under quiescence) or [`Self::mark_quiesce_failed`].
    pub(crate) fn take_for_device_drop(&self) -> DrainedHostHandles {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.closed = true;
        inner.device_draining = true;
        if inner.quiesce_failed {
            inner.clear_pending();
            return DrainedHostHandles::default();
        }
        inner.take_drained()
    }

    /// Finish device teardown after the snapshot from [`Self::take_for_device_drop`]
    /// has been destroyed, draining any handles that raced in while
    /// `device_draining` was active in strict pipelines-before-root-signatures order.
    pub(crate) fn finish_device_drop(&self, host: &dyn HostGpu) {
        loop {
            let late = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.quiesce_failed {
                    inner.clear_pending();
                    inner.device_draining = false;
                    return;
                }
                let late = inner.take_drained();
                if late.is_empty() {
                    inner.device_draining = false;
                    return;
                }
                late
            };
            if host.wait_idle().is_ok() {
                late.destroy_after_quiesce(host);
            } else {
                self.mark_quiesce_failed();
                return;
            }
        }
    }

    /// Record that [`HostGpu::wait_idle`] failed during teardown so any surviving
    /// owned handles fail closed rather than destroying potentially in-flight objects.
    pub(crate) fn mark_quiesce_failed(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.quiesce_failed = true;
        inner.device_draining = false;
        inner.clear_pending();
    }

    fn drain_if_closed(&self, host: &dyn HostGpu, drained: DrainedHostHandles) {
        if drained.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            drained.destroy_after_quiesce(host);
        } else {
            self.mark_quiesce_failed();
        }
    }

    /// Retire a [`RootSignatureId`] while the device is open, or quiesce-and-destroy
    /// it (along with any previously pending handles) if closed.
    pub(crate) fn retire_or_drain_root_signature(&self, host: &dyn HostGpu, id: RootSignatureId) {
        let drained = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.clear_pending();
                return;
            }
            inner.push_root_signature(id);
            if !inner.closed || inner.device_draining {
                return;
            }
            inner.take_drained()
        };
        self.drain_if_closed(host, drained);
    }

    /// Retire a [`ComputePipelineId`] while the device is open, or quiesce-and-destroy
    /// it (along with any previously pending handles) if closed.
    pub(crate) fn retire_or_drain_compute_pipeline(
        &self,
        host: &dyn HostGpu,
        id: ComputePipelineId,
    ) {
        let drained = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.clear_pending();
                return;
            }
            inner.push_compute_pipeline(id);
            if !inner.closed || inner.device_draining {
                return;
            }
            inner.take_drained()
        };
        self.drain_if_closed(host, drained);
    }

    /// Retire a [`GraphicsPipelineId`] while the device is open, or quiesce-and-destroy
    /// it (along with any previously pending handles) if closed.
    pub(crate) fn retire_or_drain_graphics_pipeline(
        &self,
        host: &dyn HostGpu,
        id: GraphicsPipelineId,
    ) {
        let drained = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.clear_pending();
                return;
            }
            inner.push_graphics_pipeline(id);
            if !inner.closed || inner.device_draining {
                return;
            }
            inner.take_drained()
        };
        self.drain_if_closed(host, drained);
    }

    /// Retire a [`DescriptorHeapId`] while the device is open, or quiesce-and-destroy
    /// it (along with any previously pending handles) if closed.
    pub(crate) fn retire_or_drain_descriptor_heap(&self, host: &dyn HostGpu, id: DescriptorHeapId) {
        let drained = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.clear_pending();
                return;
            }
            inner.push_descriptor_heap(id);
            if !inner.closed || inner.device_draining {
                return;
            }
            inner.take_drained()
        };
        self.drain_if_closed(host, drained);
    }
}

/// Weak side-table mapping live host [`RootSignatureId`] handles to their
/// [`OwnedRootSignature`] owner so `Create*PipelineState` can retain base root
/// signatures without modifying `root_sig.rs` (which is inside `TRANSLATOR_FILES`).
pub(crate) type RootSignatureOwnerMap = Mutex<HashMap<RootSignatureId, Weak<OwnedRootSignature>>>;

/// Owning RAII handle for a host [`RootSignatureId`] (base or augmented with
/// inline static samplers).
///
/// Retires into [`DeferredHostHandleReaper`] when the last `Arc` drops.
pub struct OwnedRootSignature {
    host: Arc<dyn HostGpu>,
    id: RootSignatureId,
    reaper: Arc<DeferredHostHandleReaper>,
    owner_registry: Option<Weak<RootSignatureOwnerMap>>,
    /// Session-independent content digest of the effective layout (base encoding plus any inline
    /// static samplers). Keys the persistent pipeline usage history so identities agree across
    /// launches even though `id` is a per-session handle.
    content_digest: Option<[u8; 32]>,
    /// Non-default per-parameter and per-sampler `D3D12_SHADER_VISIBILITY` values from the
    /// serialized blob, retained so augmented host root signatures (VA table, telemetry, inline
    /// samplers) disambiguate stage-disjoint registers identically to the base signature.
    visibilities: Option<crate::root_sig_host::RootSignatureVisibilities>,
}

impl OwnedRootSignature {
    /// Wrap a host [`RootSignatureId`] backed by `reaper`.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        id: RootSignatureId,
        reaper: Arc<DeferredHostHandleReaper>,
    ) -> Self {
        Self {
            host,
            id,
            reaper,
            owner_registry: None,
            content_digest: None,
            visibilities: None,
        }
    }

    /// Attach the session-independent content digest of this root signature's layout.
    #[must_use]
    pub(crate) fn with_content_digest(mut self, digest: [u8; 32]) -> Self {
        self.content_digest = Some(digest);
        self
    }

    /// Session-independent content digest of the effective layout, when known.
    #[must_use]
    pub(crate) const fn content_digest(&self) -> Option<[u8; 32]> {
        self.content_digest
    }

    /// Attach stage-restricted `D3D12_SHADER_VISIBILITY` metadata recovered from the source blob.
    #[must_use]
    pub(crate) fn with_visibilities(
        mut self,
        visibilities: crate::root_sig_host::RootSignatureVisibilities,
    ) -> Self {
        self.visibilities = Some(visibilities);
        self
    }

    /// Stage-restricted `D3D12_SHADER_VISIBILITY` metadata, when present.
    #[must_use]
    pub(crate) fn visibilities(&self) -> Option<&crate::root_sig_host::RootSignatureVisibilities> {
        self.visibilities.as_ref()
    }

    /// Attach a weak device owner-map reference so the dead entry is pruned on drop.
    pub(crate) fn with_owner_registry(mut self, registry: Weak<RootSignatureOwnerMap>) -> Self {
        self.owner_registry = Some(registry);
        self
    }

    /// Wrap a host [`RootSignatureId`] with a detached (immediately closed) reaper.
    #[must_use]
    pub fn new_detached(host: Arc<dyn HostGpu>, id: RootSignatureId) -> Self {
        Self::new(host, id, Arc::new(DeferredHostHandleReaper::new_detached()))
    }

    /// Return the underlying host [`RootSignatureId`].
    #[must_use]
    pub const fn id(&self) -> RootSignatureId {
        self.id
    }

    /// Borrow the backing [`HostGpu`] `Arc`.
    #[must_use]
    pub(crate) const fn host(&self) -> &Arc<dyn HostGpu> {
        &self.host
    }

    /// Borrow the backing [`DeferredHostHandleReaper`] `Arc`.
    #[must_use]
    pub(crate) const fn reaper(&self) -> &Arc<DeferredHostHandleReaper> {
        &self.reaper
    }
}

impl Drop for OwnedRootSignature {
    fn drop(&mut self) {
        if let Some(reg) = self.owner_registry.as_ref().and_then(Weak::upgrade) {
            let mut map = reg.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(map.get(&self.id), Some(w) if w.strong_count() == 0) {
                map.remove(&self.id);
            }
        }
        self.reaper
            .retire_or_drain_root_signature(&*self.host, self.id);
    }
}

/// Owning RAII handle for a host [`ComputePipelineId`].
///
/// Retires into [`DeferredHostHandleReaper`] when the last `Arc` drops.
pub struct OwnedComputePipeline {
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    reaper: Arc<DeferredHostHandleReaper>,
}

impl OwnedComputePipeline {
    /// Wrap a host [`ComputePipelineId`] backed by `reaper`.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        id: ComputePipelineId,
        reaper: Arc<DeferredHostHandleReaper>,
    ) -> Self {
        Self { host, id, reaper }
    }

    /// Wrap a host [`ComputePipelineId`] with a detached (immediately closed) reaper.
    #[must_use]
    pub fn new_detached(host: Arc<dyn HostGpu>, id: ComputePipelineId) -> Self {
        Self::new(host, id, Arc::new(DeferredHostHandleReaper::new_detached()))
    }

    /// Return the underlying host [`ComputePipelineId`].
    #[must_use]
    pub const fn id(&self) -> ComputePipelineId {
        self.id
    }
}

impl Drop for OwnedComputePipeline {
    fn drop(&mut self) {
        self.reaper
            .retire_or_drain_compute_pipeline(&*self.host, self.id);
    }
}

/// Owning RAII handle for a host [`GraphicsPipelineId`].
///
/// Retires into [`DeferredHostHandleReaper`] when the last `Arc` drops.
pub struct OwnedGraphicsPipeline {
    host: Arc<dyn HostGpu>,
    id: GraphicsPipelineId,
    reaper: Arc<DeferredHostHandleReaper>,
}

impl OwnedGraphicsPipeline {
    /// Wrap a host [`GraphicsPipelineId`] backed by `reaper`.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        id: GraphicsPipelineId,
        reaper: Arc<DeferredHostHandleReaper>,
    ) -> Self {
        Self { host, id, reaper }
    }

    /// Wrap a host [`GraphicsPipelineId`] with a detached (immediately closed) reaper.
    #[must_use]
    pub fn new_detached(host: Arc<dyn HostGpu>, id: GraphicsPipelineId) -> Self {
        Self::new(host, id, Arc::new(DeferredHostHandleReaper::new_detached()))
    }

    /// Return the underlying host [`GraphicsPipelineId`].
    #[must_use]
    pub const fn id(&self) -> GraphicsPipelineId {
        self.id
    }
}

impl Drop for OwnedGraphicsPipeline {
    fn drop(&mut self) {
        self.reaper
            .retire_or_drain_graphics_pipeline(&*self.host, self.id);
    }
}

/// Owning RAII handle for a shader-visible host [`DescriptorHeapId`].
///
/// Retires into [`DeferredHostHandleReaper`] when the last `Arc` drops.
pub struct OwnedDescriptorHeap {
    host: Arc<dyn HostGpu>,
    id: DescriptorHeapId,
    reaper: Arc<DeferredHostHandleReaper>,
    /// Set only on unexposed creation failure (`DescriptorRegistry::try_insert`
    /// error) so an unexposed host heap is destroyed synchronously instead of
    /// lingering in the device reaper.
    destroy_immediately_on_drop: std::sync::atomic::AtomicBool,
    /// Orders the polls of the write watch of this heap's guest memory, and keeps the slot
    /// ranges a poll found that did not reach the host ([`Self::lock_dirty_poll`]).
    dirty_poll: std::sync::Mutex<Vec<(u32, u32)>>,
    /// Lock-free written-slot bitmap/counter initialized on first access with the heap's
    /// descriptor capacity (`Self::written_slots`).
    written_slots: std::sync::OnceLock<crate::heap::WrittenSlotTracker>,
}

impl OwnedDescriptorHeap {
    /// Wrap a host [`DescriptorHeapId`] backed by `reaper`.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        id: DescriptorHeapId,
        reaper: Arc<DeferredHostHandleReaper>,
    ) -> Self {
        Self {
            host,
            id,
            reaper,
            destroy_immediately_on_drop: std::sync::atomic::AtomicBool::new(false),
            dirty_poll: std::sync::Mutex::new(Vec::new()),
            written_slots: std::sync::OnceLock::new(),
        }
    }

    /// Wrap a host [`DescriptorHeapId`] with a detached (immediately closed) reaper.
    #[must_use]
    pub fn new_detached(host: Arc<dyn HostGpu>, id: DescriptorHeapId) -> Self {
        Self::new(host, id, Arc::new(DeferredHostHandleReaper::new_detached()))
    }

    /// Return the underlying host [`DescriptorHeapId`].
    #[must_use]
    pub const fn id(&self) -> DescriptorHeapId {
        self.id
    }

    /// Held from a poll of the heap's write watch until what the poll found is
    /// in this host heap. The poll resets the watch, so a second submission that
    /// ran beside the first would find nothing and reach the host before the
    /// slots did.
    ///
    /// The `(first slot, count)` ranges under the lock are those a poll found
    /// that did not reach the host. The watch no longer reports them, so the
    /// next sync has to take them from here.
    pub(crate) fn lock_dirty_poll(&self) -> std::sync::MutexGuard<'_, Vec<(u32, u32)>> {
        self.dirty_poll.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Return the lock-free written-slot tracker for this host descriptor heap, initializing it
    /// once with `num_descriptors`.
    #[inline]
    pub(crate) fn written_slots(&self, num_descriptors: u32) -> &crate::heap::WrittenSlotTracker {
        self.written_slots
            .get_or_init(|| crate::heap::WrittenSlotTracker::new(num_descriptors))
    }

    /// Mark an unexposed heap (whose creation failed before returning to the
    /// caller) for synchronous destruction on drop.
    pub(crate) fn destroy_immediately_on_drop(&self) {
        self.destroy_immediately_on_drop
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for OwnedDescriptorHeap {
    fn drop(&mut self) {
        if self
            .destroy_immediately_on_drop
            .load(std::sync::atomic::Ordering::Acquire)
        {
            self.host.destroy_descriptor_heap(self.id);
            return;
        }
        self.reaper
            .retire_or_drain_descriptor_heap(&*self.host, self.id);
    }
}

/// Thin [`HostGpu`] adapter passed into `RootSignatureState` so
/// `RootSignatureState::drop` releases its `Arc<OwnedRootSignature>` share
/// instead of calling `inner.destroy_root_signature(id)` synchronously.
///
/// This keeps `src/root_sig.rs` completely untouched (zero `.spvcache`
/// fingerprint invalidation).
pub(crate) struct RetiringRootSignatureHost {
    inner: Arc<dyn HostGpu>,
    owned: Arc<OwnedRootSignature>,
}

impl RetiringRootSignatureHost {
    pub(crate) fn new(inner: Arc<dyn HostGpu>, owned: Arc<OwnedRootSignature>) -> Self {
        Self { inner, owned }
    }
}

impl HostGpu for RetiringRootSignatureHost {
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
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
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
    fn write_descriptor_runs(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        self.inner.write_descriptor_runs(heap, runs)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        if signature == self.owned.id() {
            // Ownership is held by `self.owned`; dropping this wrapper releases
            // the COM object's `Arc` share without destroying the host handle
            // while any PSO/template still references it (and otherwise retires
            // into `DeferredHostHandleReaper`).
            return;
        }
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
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
    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(fence, value)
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
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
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
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.inner.dispatch_indirect(list, address)
    }
    fn create_query_heap(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        self.inner.create_query_heap(desc)
    }
    fn destroy_query_heap(&self, heap: QueryHeapId) {
        self.inner.destroy_query_heap(heap);
    }
    fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
        self.inner.reset_queries(list, range)
    }
    fn begin_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.inner.begin_query(list, heap, index)
    }
    fn end_query(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.inner.end_query(list, heap, index)
    }
    fn resolve_queries(
        &self,
        list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.inner.resolve_queries(list, range, destination)
    }
    fn write_timestamp(&self, list: CommandListId, heap: QueryHeapId, index: u32) -> GpuResult<()> {
        self.inner.write_timestamp(list, heap, index)
    }
    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_mesh_pipeline(desc)
    }
    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.draw_mesh_tasks(list, args)
    }
    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_reserved_buffer(desc)
    }
    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_reserved_texture(desc)
    }
    fn create_tile_pool(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.inner.create_tile_pool(desc)
    }
    fn destroy_tile_pool(&self, pool: TilePoolId) {
        self.inner.destroy_tile_pool(pool);
    }
    fn update_tile_mappings(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        self.inner.update_tile_mappings(mappings)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.inner.global_barriers(list, barriers)
    }
    fn copy_memory(&self, list: CommandListId, copy: MemoryCopy) -> GpuResult<()> {
        self.inner.copy_memory(list, copy)
    }
    fn write_value(&self, list: CommandListId, write: ValueWrite) -> GpuResult<()> {
        self.inner.write_value(list, write)
    }
    fn wait_value(&self, list: CommandListId, wait: ValueWait) -> GpuResult<()> {
        self.inner.wait_value(list, wait)
    }
    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        self.inner
            .clear_depth_stencil_planes(list, view, depth, stencil)
    }
    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature_ex(desc)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_mesh_pipeline_ex(desc)
    }
    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_mesh_tasks_indirect(list, args)
    }
    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.inner.set_stencil_reference(list, reference)
    }
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.inner.set_depth_bounds(list, min_depth, max_depth)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline_ex(desc)
    }
    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.inner.set_blend_factor(list, factor)
    }
    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        self.inner.begin_render_pass_ex(list, desc)
    }
    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.dispatch_indirect_ex(list, args)
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.inner.host_memory_import_alignment()
    }
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        // SAFETY: Forwarded unchanged to `self.inner`.
        unsafe { self.inner.import_host_buffer(desc, host_ptr) }
    }
    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.inner.buffer_memory_requirements(desc)
    }
    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.inner.texture_memory_requirements(desc)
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
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Ev {
        Cs(ComputePipelineId),
        Rs(RootSignatureId),
    }

    struct OrderHost {
        inner: MockHost,
        events: Mutex<Vec<Ev>>,
        write_descriptor_runs_calls: Mutex<Vec<(DescriptorHeapId, Vec<(u32, usize)>)>>,
    }

    impl OrderHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                events: Mutex::new(Vec::new()),
                write_descriptor_runs_calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for OrderHost {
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
        fn write_descriptor_runs(
            &self,
            heap: DescriptorHeapId,
            runs: &[(u32, &[Descriptor])],
        ) -> GpuResult<()> {
            self.write_descriptor_runs_calls.lock().unwrap().push((
                heap,
                runs.iter().map(|&(first, d)| (first, d.len())).collect(),
            ));
            for &(first, descriptors) in runs {
                if !descriptors.is_empty() {
                    self.inner.write_descriptors(heap, first, descriptors)?;
                }
            }
            Ok(())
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
            self.events.lock().unwrap().push(Ev::Rs(signature));
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.events.lock().unwrap().push(Ev::Cs(pipeline));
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
    fn late_root_signature_during_device_drop_cannot_overtake_snapshot_pipeline_and_clears_seen() {
        let host = OrderHost::new();
        let reaper = DeferredHostHandleReaper::new();
        let cs = ComputePipelineId::new(1, 1);
        let rs = RootSignatureId::new(2, 1);

        reaper.retire_or_drain_compute_pipeline(&host, cs);
        let snapshot = reaper.take_for_device_drop();
        {
            let inner = reaper.inner.lock().unwrap();
            assert!(inner.closed);
            assert!(inner.device_draining);
            assert!(inner.seen_compute_pipelines.is_empty());
        }

        // Racing root-signature retirement during DeviceState::drop must queue, not self-drain.
        reaper.retire_or_drain_root_signature(&host, rs);
        assert!(host.events.lock().unwrap().is_empty());
        assert_eq!(reaper.pending_count(), 1);

        snapshot.destroy_after_quiesce(&host);
        reaper.finish_device_drop(&host);

        assert_eq!(*host.events.lock().unwrap(), vec![Ev::Cs(cs), Ev::Rs(rs)]);
        assert_eq!(reaper.pending_count(), 0);
        let inner = reaper.inner.lock().unwrap();
        assert!(inner.closed);
        assert!(!inner.device_draining);
        assert!(inner.seen_root_signatures.is_empty());
    }

    #[test]
    fn retiring_root_signature_host_forwards_signal_fence() {
        let mock: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let rs_id = mock
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .expect("create root signature");
        let reaper = Arc::new(DeferredHostHandleReaper::new());
        let owned = Arc::new(OwnedRootSignature::new(Arc::clone(&mock), rs_id, reaper));
        let retiring = RetiringRootSignatureHost::new(Arc::clone(&mock), owned);

        let fence = retiring.create_fence(0).expect("create fence");
        assert_eq!(retiring.signal_fence(fence, 42), Ok(()));
        assert_eq!(mock.fence_value(fence), Ok(42));

        // Stale handle error propagates cleanly through the forwarding wrapper.
        retiring.destroy_fence(fence);
        assert_eq!(
            retiring.signal_fence(fence, 43),
            Err(gantry_host_api::GpuError::InvalidHandle)
        );
    }

    #[test]
    fn retiring_root_signature_host_forwards_write_descriptor_runs() {
        use gantry_host_api::descriptor::BufferView;

        let inner = Arc::new(OrderHost::new());
        let host: Arc<dyn HostGpu> = Arc::clone(&inner) as Arc<dyn HostGpu>;
        let rs_id = host
            .create_root_signature(&RootSignatureDesc {
                parameters: &[],
                static_samplers: &[],
            })
            .expect("create root signature");
        let reaper = Arc::new(DeferredHostHandleReaper::new());
        let owned = Arc::new(OwnedRootSignature::new(Arc::clone(&host), rs_id, reaper));
        let retiring = RetiringRootSignatureHost::new(host, owned);

        let heap = retiring
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                16,
            ))
            .expect("heap");
        let buffer = retiring
            .create_buffer(&BufferDesc::new(
                256,
                gantry_host_api::resource::BufferUsage::CONSTANT,
            ))
            .expect("buffer");
        let address = retiring.buffer_address(buffer).expect("address");
        let d = Descriptor::Buffer(BufferView::raw(address, 16));
        let runs: [(u32, &[Descriptor]); 2] = [(1, &[d, d]), (6, &[d])];
        assert_eq!(retiring.write_descriptor_runs(heap, &runs), Ok(()));
        assert_eq!(
            *inner.write_descriptor_runs_calls.lock().unwrap(),
            vec![(heap, vec![(1, 2), (6, 1)])]
        );
    }
}
