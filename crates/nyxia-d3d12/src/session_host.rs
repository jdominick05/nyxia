//! Revocable [`HostGpu`] proxy for deterministic session teardown.
//!
//! [`SessionHostGpu`] wraps a session's `Arc<dyn HostGpu>` so a session owner
//! (such as `--boot-probe` or a future GUI launcher) can revoke future GPU calls,
//! optionally quiesce via `wait_idle()`, and drop the underlying `VkHost`
//! (`vkDestroyDevice`) on every exit path — even if guest code leaks D3D12 COM
//! objects that hold `Arc<SessionHostGpu>` references.

use std::collections::hash_map::{Entry, HashMap};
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
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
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

/// Revocable wrapper around an `Arc<dyn HostGpu>`.
///
/// While active, every [`HostGpu`] method forwards directly to the inner host
/// without holding any internal mutex across the forwarded call. Once
/// [`shutdown`](Self::shutdown) or [`shutdown_quiesce`](Self::shutdown_quiesce)
/// is called:
/// - metadata getters (`adapter_info`, `features`, `device_info`) return cached
///   snapshots without failing or panicking;
/// - `host_memory_import_alignment` returns `None`;
/// - `destroy_*` and `descriptors_written` become no-ops;
/// - every `GpuResult<T>` method returns `Err(GpuError::DeviceLost)`;
/// - any previously returned [`MappedRange`] keeps its inner `Arc<dyn HostGpu>`
///   alive until `unmap_buffer` completes, preventing use-after-free across a
///   concurrent shutdown.
pub struct SessionHostGpu {
    revoked: AtomicBool,
    inner: Mutex<Option<Arc<dyn HostGpu>>>,
    adapter_info: AdapterInfo,
    features: Features,
    cached_device_info: DeviceInfo,
    session_token: HostToken,
    active_mappings: Mutex<HashMap<MappingKey, ActiveMapping>>,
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
        }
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
        self.require_inner()?.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_buffer(buffer);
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
        self.require_inner()?.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture(texture);
        }
    }

    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.require_inner()?.texture_desc(texture)
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.require_inner()?.create_texture_view(desc)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_texture_view(view);
        }
    }

    // ── descriptors ──────────────────────────────────────────────────────────

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.require_inner()?.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_descriptor_heap(heap);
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
        self.require_inner()?.create_root_signature(desc)
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_root_signature(signature);
        }
    }

    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.require_inner()?.create_graphics_pipeline(desc)
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_graphics_pipeline(pipeline);
        }
    }

    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.require_inner()?.create_compute_pipeline(desc)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_compute_pipeline(pipeline);
        }
    }

    // ── command lists ────────────────────────────────────────────────────────

    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.require_inner()?.create_command_list(kind)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_command_list(list);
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
        self.require_inner()?.create_fence(initial_value)
    }

    fn destroy_fence(&self, fence: FenceId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_fence(fence);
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
        self.require_inner()?.create_mesh_pipeline(desc)
    }

    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.require_inner()?.draw_mesh_tasks(list, args)
    }

    fn create_mesh_pipeline_ex(
        &self,
        desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.require_inner()?.create_mesh_pipeline_ex(desc)
    }

    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.require_inner()?.draw_mesh_tasks_indirect(list, args)
    }

    // ── sparse resources (RFC 0009) ──────────────────────────────────────────

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.require_inner()?.create_reserved_buffer(desc)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.require_inner()?.create_reserved_texture(desc)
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
        self.require_inner()?.create_root_signature_ex(desc)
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
        self.require_inner()?.create_graphics_pipeline_ex(desc)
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
        unsafe { inner.import_host_buffer(desc, host_ptr) }
    }

    // ── placed resources & aliased heaps (RFC 0021) ──────────────────────────

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner()?.buffer_memory_requirements(desc)
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.require_inner()?.texture_memory_requirements(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.require_inner()?.create_heap(desc)
    }

    fn destroy_heap(&self, heap: HeapId) {
        if let Some(inner) = self.inner_arc() {
            inner.destroy_heap(heap);
        }
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        self.require_inner()?
            .create_placed_buffer(heap, offset, desc)
    }

    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.require_inner()?
            .create_placed_texture(heap, offset, desc)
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
}
