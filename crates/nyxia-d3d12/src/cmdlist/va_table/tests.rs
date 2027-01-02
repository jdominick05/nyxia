//! Deterministic unit tests for GPU VA->BDA snapshot building, LIFO priority, placed logical
//! extents, `UpdatePageMappingsX` sparse remap splitting, `max_buffer_bytes` chunk clamping,
//! sentinel fallback contracts, `DeferredBufferReaper` version retirement, and the interval vs.
//! 2-level page directory benchmark.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use super::*;
use crate::cmdlist::uma::BufferAddressRegistry;
use crate::exports::{BackingAlias, BackingAliasResolver, XboxPageMappingOp};
use crate::queue::ScratchBufferReaper;
use crate::resource::{DeferredBufferReaper, DeviceTimeline};

/// Test host wrapping `MockHost` with configurable `max_buffer_bytes`, `global_barriers`,
/// synthetic buffer sizes/BDAs, fence completion control, and destroy/barrier call logs.
struct VaTestHost {
    inner: MockHost,
    features: Features,
    virtual_sizes: Mutex<HashMap<BufferId, u64>>,
    virtual_bdas: Mutex<HashMap<BufferId, u64>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    recorded_global_barriers: Mutex<Vec<GlobalBarrier>>,
    recorded_barriers: Mutex<Vec<Barrier>>,
    copy_count: AtomicUsize,
    fence_overrides: Mutex<HashMap<FenceId, u64>>,
    hold_fences: AtomicBool,
    fail_global_barriers: AtomicBool,
    import_align: Mutex<Option<u64>>,
    import_calls: AtomicUsize,
}

impl VaTestHost {
    fn new(max_buffer_bytes: u64, global_barriers: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.max_buffer_bytes = max_buffer_bytes;
        features.global_barriers = global_barriers;
        Self {
            inner,
            features,
            virtual_sizes: Mutex::new(HashMap::new()),
            virtual_bdas: Mutex::new(HashMap::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            recorded_global_barriers: Mutex::new(Vec::new()),
            recorded_barriers: Mutex::new(Vec::new()),
            copy_count: AtomicUsize::new(0),
            fence_overrides: Mutex::new(HashMap::new()),
            hold_fences: AtomicBool::new(false),
            fail_global_barriers: AtomicBool::new(false),
            import_align: Mutex::new(None),
            import_calls: AtomicUsize::new(0),
        }
    }

    fn alloc_real(&self, size: u64) -> (BufferId, u64) {
        let id = self
            .inner
            .create_buffer(
                &BufferDesc::new(
                    size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::default()
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create real mock buffer");
        let bda = self.inner.buffer_address(id).expect("real buffer address");
        assert_ne!(bda, 0);
        (id, bda)
    }

    fn alloc_virtual(&self, logical_size: u64, bda: u64) -> BufferId {
        let id = self
            .inner
            .create_buffer(
                &BufferDesc::new(
                    256,
                    BufferUsage {
                        shader_read: true,
                        ..BufferUsage::default()
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .expect("create virtual mock buffer");
        self.virtual_sizes.lock().unwrap().insert(id, logical_size);
        self.virtual_bdas.lock().unwrap().insert(id, bda);
        id
    }

    fn set_fence_override(&self, fence: FenceId, val: u64) {
        self.fence_overrides.lock().unwrap().insert(fence, val);
    }

    fn was_destroyed(&self, id: BufferId) -> bool {
        self.destroyed_buffers.lock().unwrap().contains(&id)
    }
}

impl HostGpu for VaTestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        *self.import_align.lock().unwrap()
    }
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, _ptr: usize) -> GpuResult<BufferId> {
        self.import_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.create_buffer(desc)
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(id);
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        let mut desc = self.inner.buffer_desc(id)?;
        if let Some(&sz) = self.virtual_sizes.lock().unwrap().get(&id) {
            desc.size = sz;
        }
        Ok(desc)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        if let Some(&bda) = self.virtual_bdas.lock().unwrap().get(&id) {
            return Ok(bda);
        }
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id);
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn begin_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(cmd)
    }
    fn end_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(cmd)
    }
    fn reset_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(cmd)
    }
    fn barriers(&self, cmd: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.recorded_barriers
            .lock()
            .unwrap()
            .extend_from_slice(barriers);
        self.inner.barriers(cmd, barriers)
    }
    fn global_barriers(&self, _cmd: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        if !self.features.global_barriers {
            return Err(gantry_host_api::GpuError::Unsupported("global barriers"));
        }
        if self.fail_global_barriers.load(Ordering::Acquire) {
            return Err(gantry_host_api::GpuError::DeviceLost);
        }
        self.recorded_global_barriers
            .lock()
            .unwrap()
            .extend_from_slice(barriers);
        Ok(())
    }
    fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.copy_count.fetch_add(1, Ordering::Relaxed);
        self.inner.copy_buffer(cmd, copy)
    }
    fn copy_texture(&self, cmd: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(cmd, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        cmd: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(cmd, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        cmd: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(cmd, copy)
    }
    fn clear_render_target(
        &self,
        cmd: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(cmd, view, color)
    }
    fn clear_depth_stencil(
        &self,
        cmd: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(cmd, view, depth, stencil)
    }
    fn begin_render_pass(&self, cmd: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(cmd, desc)
    }
    fn end_render_pass(&self, cmd: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(cmd)
    }
    fn set_viewports(&self, cmd: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(cmd, viewports)
    }
    fn set_scissors(&self, cmd: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(cmd, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        cmd: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(cmd, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        cmd: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(cmd, pipeline)
    }
    fn set_root_constants(
        &self,
        cmd: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(cmd, constants)
    }
    fn set_root_descriptor(&self, cmd: CommandListId, desc: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(cmd, desc)
    }
    fn set_descriptor_table(
        &self,
        cmd: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(cmd, table)
    }
    fn set_vertex_buffers(
        &self,
        cmd: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(cmd, first_slot, views)
    }
    fn set_index_buffer(&self, cmd: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(cmd, view)
    }
    fn draw(&self, cmd: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(cmd, args)
    }
    fn draw_indexed(&self, cmd: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(cmd, args)
    }
    fn dispatch(&self, cmd: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(cmd, args)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        if self.hold_fences.load(Ordering::Acquire)
            && let Some(&v) = self.fence_overrides.lock().unwrap().get(&id)
        {
            return Ok(v);
        }
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(&self, id: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn acquire_next_image(
        &self,
        id: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(&self, id: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(id, image)
    }
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
}

#[test]
fn empty_table_snapshot_and_sentinel_fallback_never_pass_through_guest_va() {
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();
    let snap = build_va_table_snapshot(&reg, &host, 1);

    assert!(snap.entries.is_empty());
    assert_eq!(snap.stats.emitted_entries, 0);
    assert_eq!(snap.stats.table_byte_size, 32);
    assert_eq!(snap.to_gpu_bytes().len(), 32);

    assert_eq!(
        snap.lookup_guest_va(0, 4),
        VaLookupResult::Miss { probes: 0 }
    );
    assert_eq!(
        snap.lookup_guest_va(0x1_0000_0000, 4),
        VaLookupResult::Miss { probes: 0 }
    );

    let zero_bda = 0x5000_0000u64;
    let sink_bda = 0x6000_0000u64;
    let (load_bda, load_hit, _) =
        snap.lookup_or_sentinel(0xDEAD_BEEF_1237, 4, false, zero_bda, sink_bda);
    assert!(!load_hit);
    assert_eq!(load_bda, zero_bda + 0x1230);
    assert!(load_bda - zero_bda < VA_SENTINEL_WINDOW_BYTES);
    assert_eq!((load_bda - zero_bda) % 16, 0);

    let (store_bda, store_hit, _) =
        snap.lookup_or_sentinel(0xDEAD_BEEF_FFFF, 16, true, zero_bda, sink_bda);
    assert!(!store_hit);
    assert_eq!(store_bda, sink_bda + 0xFFF0);
    assert!(store_bda + 16 <= sink_bda + VA_SENTINEL_ALLOC_BYTES);
    assert_ne!(load_bda, store_bda);
}

#[test]
fn lifo_overlap_uma_slab_vs_committed_and_placed_extent_clamping() {
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    // Base UMA slab: [0x1000_0000 .. 0x1001_0000) (64 KiB)
    let (slab_id, slab_bda) = host.alloc_real(64 * 1024);
    reg.insert_uma_slab(0x1000_0000, 64 * 1024, slab_id);

    // Newer committed buffer shadowing middle [0x1000_4000 .. 0x1000_8000) (16 KiB)
    let (mid_id, mid_bda) = host.alloc_real(16 * 1024);
    reg.insert(0x1000_4000, 16 * 1024, mid_id);

    // Placed logical extent clamping [0x1000_1000 .. 0x1000_2000) (4 KiB) inside slab prefix
    let placed_tok = reg
        .insert_placed_extent(0x1000_1000, 4 * 1024)
        .expect("placed token");

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert_eq!(snap.stats.max_overlap_depth, 2);
    assert_eq!(snap.stats.placed_extent_count, 1);
    assert_eq!(snap.stats.placed_clamped_entries, 1);

    // Expected strictly non-overlapping sorted entries:
    // 0: [0x1000_0000 .. 0x1000_1000) -> slab + 0x0000 (UMA)
    // 1: [0x1000_1000 .. 0x1000_2000) -> slab + 0x1000 (UMA | PLACED_CLAMPED)
    // 2: [0x1000_2000 .. 0x1000_4000) -> slab + 0x2000 (UMA)
    // 3: [0x1000_4000 .. 0x1000_8000) -> mid  + 0x0000 (committed, NOT UMA)
    // 4: [0x1000_8000 .. 0x1001_0000) -> slab + 0x8000 (UMA)
    assert_eq!(snap.entries.len(), 5);
    assert_eq!(snap.entries[0].guest_va_start, 0x1000_0000);
    assert_eq!(snap.entries[0].byte_len, 0x1000);
    assert_eq!(snap.entries[0].host_bda_start, slab_bda);
    assert_eq!(snap.entries[0].flags, VA_ENTRY_FLAG_UMA_SLAB);

    assert_eq!(snap.entries[1].guest_va_start, 0x1000_1000);
    assert_eq!(snap.entries[1].byte_len, 0x1000);
    assert_eq!(snap.entries[1].host_bda_start, slab_bda + 0x1000);
    assert_eq!(
        snap.entries[1].flags,
        VA_ENTRY_FLAG_UMA_SLAB | VA_ENTRY_FLAG_PLACED_CLAMPED
    );

    assert_eq!(snap.entries[2].guest_va_start, 0x1000_2000);
    assert_eq!(snap.entries[2].byte_len, 0x2000);
    assert_eq!(snap.entries[2].host_bda_start, slab_bda + 0x2000);

    assert_eq!(snap.entries[3].guest_va_start, 0x1000_4000);
    assert_eq!(snap.entries[3].byte_len, 0x4000);
    assert_eq!(snap.entries[3].host_bda_start, mid_bda);
    assert_eq!(snap.entries[3].flags, 0);

    assert_eq!(snap.entries[4].guest_va_start, 0x1000_8000);
    assert_eq!(snap.entries[4].byte_len, 0x8000);
    assert_eq!(snap.entries[4].host_bda_start, slab_bda + 0x8000);

    // Exact placed boundary hit (4 bytes at end - 4) vs straddling miss (8 bytes at end - 4).
    assert!(matches!(
        snap.lookup_guest_va(0x1000_1FFC, 4),
        VaLookupResult::Hit {
            host_bda,
            remaining_bytes: 4,
            ..
        } if host_bda == slab_bda + 0x1FFC
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x1000_1FFC, 8),
        VaLookupResult::Miss { .. }
    ));
    // Middle shadowed range hits `mid_bda`, not `slab_bda`.
    assert!(matches!(
        snap.lookup_guest_va(0x1000_4100, 16),
        VaLookupResult::Hit { host_bda, .. } if host_bda == mid_bda + 0x100
    ));

    // Removing `mid_id` and `placed_tok` restores the single contiguous 64 KiB slab!
    reg.remove_by_id(mid_id);
    reg.remove_placed_extent(placed_tok);
    let snap2 = build_va_table_snapshot(&reg, &host, 2);
    assert_eq!(snap2.entries.len(), 1);
    assert_eq!(snap2.entries[0].guest_va_start, 0x1000_0000);
    assert_eq!(snap2.entries[0].byte_len, 64 * 1024);
    assert_eq!(snap2.entries[0].host_bda_start, slab_bda);

    let telem = reg.telemetry_snapshot();
    assert_eq!(telem.live_id_count, 1);
    assert_eq!(telem.live_entry_count, 1);
    assert_eq!(telem.live_placed_extent_count, 0);
    assert_eq!(telem.insert_count, 2);
    assert_eq!(telem.remove_count, 1);
    assert_eq!(telem.placed_insert_count, 1);
    assert_eq!(telem.placed_remove_count, 1);
    assert_eq!(telem.mutation_generation, 5);
}

#[test]
fn update_page_mappings_x_splits_non_contiguous_sparse_remaps_and_unmaps_holes() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    // Backing pool at 0x1_0000_0000 (4 pages = 256 KiB)
    let pool_id = host.alloc_virtual(4 * PAGE, 0x7000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 4 * PAGE, pool_id);

    // Map non-contiguous pages into destination 0x2_0000_0000:
    // dest page 0 -> pool page 3 (0x1_0003_0000)
    // dest page 1 -> pool page 1 (0x1_0001_0000)
    // dest page 2 -> pool page 2 (0x1_0002_0000) (contiguous with dest page 1 -> coalesces!)
    // dest page 3 -> unmapped hole
    reg.apply_page_mapping_ops(&[
        XboxPageMappingOp::Map {
            dest_va: 0x2_0000_0000,
            backing_va: 0x1_0003_0000,
            byte_len: PAGE,
        },
        XboxPageMappingOp::Map {
            dest_va: 0x2_0001_0000,
            backing_va: 0x1_0001_0000,
            byte_len: PAGE,
        },
        XboxPageMappingOp::Map {
            dest_va: 0x2_0002_0000,
            backing_va: 0x1_0002_0000,
            byte_len: PAGE,
        },
    ]);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    // Expected: pool (1 entry) + dest page 0 (1 entry) + coalesced dest pages 1..3 (1 entry) = 3.
    assert_eq!(snap.entries.len(), 3);
    assert_eq!(snap.stats.sparse_alias_run_count, 2);
    assert_eq!(snap.stats.sparse_aliased_entries, 2);

    // Dest page 0 -> host 0x7003_0000
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_0120, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7003_0120 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
    // Straddling across non-contiguous page 0 -> page 1 boundary MUST miss!
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_FFFC, 8),
        VaLookupResult::Miss { .. }
    ));
    // Dest page 1..2 contiguous backing run -> host 0x7001_0000..0x7003_0000
    assert!(matches!(
        snap.lookup_guest_va(0x2_0001_FFFC, 8),
        VaLookupResult::Hit { host_bda, .. } if host_bda == 0x7001_FFFC
    ));
    // Unmapped dest page 3 -> miss
    assert!(matches!(
        snap.lookup_guest_va(0x2_0003_0000, 4),
        VaLookupResult::Miss { .. }
    ));

    // Punch an unmap hole into dest page 1 -> splits coalesced run and removes page 1!
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Unmap {
        dest_va: 0x2_0001_0000,
        byte_len: PAGE,
    }]);
    let snap2 = build_va_table_snapshot(&reg, &host, 2);
    assert!(matches!(
        snap2.lookup_guest_va(0x2_0001_0000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap2.lookup_guest_va(0x2_0002_0010, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == 0x7002_0010
    ));
    let telem = reg.telemetry_snapshot();
    assert_eq!(telem.page_mapping_batches, 2);
    assert_eq!(telem.page_mapping_map_ops, 3);
    assert_eq!(telem.page_mapping_unmap_ops, 1);
    assert_eq!(telem.page_mapping_remapped_pages, 4);
}

#[test]
fn backing_alias_resolver_fallback_splits_non_contiguous_placed_sparse_region() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);

    // Install a BackingAliasResolver mapping 0x3_0000_0000 (page 0 -> pool+2P, page 1 -> unmapped,
    // page 2 -> pool+0P) without calling `apply_page_mapping_ops`.
    let resolver: BackingAliasResolver = Arc::new(move |va: u64, size: u64| {
        let end = va.saturating_add(size);
        let region_start = 0x3_0000_0000u64;
        let region_end = region_start + 3 * PAGE;
        if end <= region_start || va >= region_end {
            return BackingAlias::NotAliased;
        }
        if va >= region_start && end <= region_start + PAGE {
            BackingAlias::ContiguousBacking {
                backing_va: 0x1_0002_0000 + (va - region_start),
            }
        } else if va >= region_start + 2 * PAGE && end <= region_start + 3 * PAGE {
            BackingAlias::ContiguousBacking {
                backing_va: 0x1_0000_0000 + (va - (region_start + 2 * PAGE)),
            }
        } else {
            BackingAlias::NonContiguousOrUnmapped
        }
    });
    let reg = BufferAddressRegistry::with_backing_alias_resolver(Some(resolver));
    let pool_id = host.alloc_virtual(3 * PAGE, 0x8000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 3 * PAGE, pool_id);
    let _ = reg.insert_placed_extent(0x3_0000_0000, 3 * PAGE);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert!(matches!(
        snap.lookup_guest_va(0x3_0000_0040, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x8002_0040
                && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
                && (flags & VA_ENTRY_FLAG_PLACED_CLAMPED != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0001_0040, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0002_0040, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == 0x8000_0040
    ));
}

#[test]
fn max_buffer_bytes_chunk_boundary_clamping_uses_host_limit_never_hardcoded_2gib() {
    // Use a custom 512 MiB host `max_buffer_bytes` (NOT 2 GiB) and a 1.25 GiB buffer,
    // plus a 5 GiB buffer against a 2 GiB limit in a second check.
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let custom_cap = 512 * MIB;
    let host = VaTestHost::new(custom_cap, true);
    let reg = BufferAddressRegistry::default();

    let big_len = 2 * custom_cap + 256 * MIB; // 1.25 GiB -> 3 chunks (512M, 512M, 256M)
    let id = host.alloc_virtual(big_len, 0xA000_0000);
    reg.insert_uma_slab(0x10_0000_0000, big_len, id);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert_eq!(snap.chunk_cap_bytes, custom_cap);
    assert_eq!(snap.stats.entries_exceeding_max_buffer_bytes, 1);
    assert_eq!(snap.stats.chunk_split_count, 3);
    assert_eq!(snap.entries.len(), 3);

    for (i, expected_len) in [custom_cap, custom_cap, 256 * MIB].into_iter().enumerate() {
        let e = snap.entries[i];
        assert_eq!(e.guest_va_start, 0x10_0000_0000 + (i as u64) * custom_cap);
        assert_eq!(e.byte_len, expected_len);
        assert_eq!(e.host_bda_start, 0xA000_0000 + (i as u64) * custom_cap);
        assert!(e.byte_len <= custom_cap);
        assert_ne!(e.flags & VA_ENTRY_FLAG_CHUNK_SPLIT, 0);
    }

    // Access strictly before chunk boundary hits; access straddling the chunk boundary misses.
    assert!(matches!(
        snap.lookup_guest_va(0x10_0000_0000 + custom_cap - 4, 4),
        VaLookupResult::Hit {
            remaining_bytes: 4,
            ..
        }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x10_0000_0000 + custom_cap - 4, 8),
        VaLookupResult::Miss { .. }
    ));

    // Also verify > 2 GiB (5 GiB with 2 GiB cap -> 3 chunks: 2 GiB, 2 GiB, 1 GiB).
    let host2 = VaTestHost::new(2 * GIB, true);
    let reg2 = BufferAddressRegistry::default();
    let id2 = host2.alloc_virtual(5 * GIB, 0x20_0000_0000);
    reg2.insert_uma_slab(0x40_0000_0000, 5 * GIB, id2);
    let snap2 = build_va_table_snapshot(&reg2, &host2, 1);
    assert_eq!(snap2.entries.len(), 3);
    assert_eq!(snap2.entries[0].byte_len, 2 * GIB);
    assert_eq!(snap2.entries[1].byte_len, 2 * GIB);
    assert_eq!(snap2.entries[2].byte_len, GIB);
}

#[test]
fn binary_search_boundary_conditions_exhaustive() {
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    let (b0, bda0) = host.alloc_real(4096);
    let (b1, bda1) = host.alloc_real(4096);
    let (b2, bda2) = host.alloc_real(4096);
    // Disjoint intervals with gaps:
    // [0x10000 .. 0x11000), [0x20000 .. 0x21000), [0x30000 .. 0x31000)
    reg.insert(0x30000, 4096, b2);
    reg.insert(0x10000, 4096, b0);
    reg.insert(0x20000, 4096, b1);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert_eq!(snap.entries.len(), 3);
    // Verify strictly sorted order independent of insertion order.
    assert_eq!(snap.entries[0].guest_va_start, 0x10000);
    assert_eq!(snap.entries[1].guest_va_start, 0x20000);
    assert_eq!(snap.entries[2].guest_va_start, 0x30000);

    // Below first entry
    assert!(matches!(
        snap.lookup_guest_va(0xFFFF, 1),
        VaLookupResult::Miss { .. }
    ));
    // Exact start
    assert!(matches!(
        snap.lookup_guest_va(0x10000, 4),
        VaLookupResult::Hit { host_bda, remaining_bytes: 4096, entry_index: 0, .. }
            if host_bda == bda0
    ));
    // Exact end - 1 (1 byte ok, 2 bytes straddles)
    assert!(matches!(
        snap.lookup_guest_va(0x10FFF, 1),
        VaLookupResult::Hit { host_bda, remaining_bytes: 1, entry_index: 0, .. }
            if host_bda == bda0 + 0xFFF
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x10FFF, 2),
        VaLookupResult::Miss { .. }
    ));
    // Exact end -> miss
    assert!(matches!(
        snap.lookup_guest_va(0x11000, 1),
        VaLookupResult::Miss { .. }
    ));
    // Unmapped gap between b0 and b1
    assert!(matches!(
        snap.lookup_guest_va(0x18000, 4),
        VaLookupResult::Miss { .. }
    ));
    // Middle and last entries
    assert!(matches!(
        snap.lookup_guest_va(0x20800, 8),
        VaLookupResult::Hit { host_bda, remaining_bytes: 2048, entry_index: 1, .. }
            if host_bda == bda1 + 0x800
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x30000, 4096),
        VaLookupResult::Hit { host_bda, remaining_bytes: 4096, entry_index: 2, .. }
            if host_bda == bda2
    ));
    // Above last entry and u64::MAX
    assert!(matches!(
        snap.lookup_guest_va(0x31000, 1),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(u64::MAX, 16),
        VaLookupResult::Miss { .. }
    ));
}

#[test]
fn gpu_owner_retires_superseded_versions_via_deferred_buffer_reaper_without_mutating_inflight() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    // Simulate a live queue timeline fence held at value 0 while ticket 1 is in flight.
    let fence = host.create_fence(0).expect("fence");
    host.hold_fences.store(true, Ordering::Release);
    host.set_fence_override(fence, 0);
    let queue_reaper = Arc::new(ScratchBufferReaper::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        fence,
    ));
    timeline.register_queue(&queue_reaper);

    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        Arc::clone(&reaper),
    );
    assert!(owner.current_va_table_binding().is_none());

    // Version 1: one buffer registered.
    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);
    let b1 = owner.sync_snapshot().expect("sync v1");
    assert_eq!(b1.header.version, 1);
    assert_eq!(b1.header.entry_count, 1);
    assert_ne!(b1.zero_sentinel_buffer, b1.sink_sentinel_buffer);
    assert_ne!(b1.header.zero_sentinel_bda, b1.header.sink_sentinel_bda);

    // Calling sync_snapshot again with no mutations reuses v1 without allocating a new buffer.
    let b1_again = owner.sync_snapshot().expect("sync v1 cached");
    assert_eq!(b1_again, b1);

    // Simulate submission ticket 1 referencing v1 still in flight on the GPU!
    queue_reaper.record_submitted(1);

    // Mutate registry and publish Version 2 -> must allocate a DISTINCT immutable buffer and
    // retire v1 into `DeferredBufferReaper` WITHOUT destroying v1 while ticket 1 is in flight!
    let (buf2, _) = host.alloc_real(4096);
    reg.insert(0x2000_0000, 4096, buf2);
    let b2 = owner.sync_snapshot().expect("sync v2");
    assert_eq!(b2.header.version, 2);
    assert_eq!(b2.header.entry_count, 2);
    assert_ne!(b2.table_buffer, b1.table_buffer);
    assert_ne!(b2.header.table_bda, b1.header.table_bda);
    // Sentinels remain stable across table versions.
    assert_eq!(b2.zero_sentinel_buffer, b1.zero_sentinel_buffer);
    assert_eq!(b2.sink_sentinel_buffer, b1.sink_sentinel_buffer);

    assert!(
        !host.was_destroyed(b1.table_buffer),
        "v1 table buffer must NOT be destroyed while ticket 1 is still in flight"
    );
    assert_eq!(reaper.pending_count(), 1);

    // Advance GPU fence to ticket 1 -> non-blocking reap now destroys v1 cleanly!
    host.set_fence_override(fence, 1);
    let reaped = reaper.reap_completed(&*host);
    assert_eq!(reaped, 1);
    assert!(host.was_destroyed(b1.table_buffer));
    assert!(!host.was_destroyed(b2.table_buffer));

    // Also test `sync_snapshot_with_copy` emits GPU copy + GlobalBarrier and retires staging on drop!
    let cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host.begin_command_list(cmd).expect("begin");
    let epoch = timeline.pin_recording_epoch();
    let (buf3, _) = host.alloc_real(4096);
    reg.insert(0x3000_0000, 4096, buf3);
    let upload = owner
        .sync_snapshot_with_copy(cmd, CommandListKind::Compute)
        .expect("sync with copy");
    assert!(upload.uploaded_new_version);
    assert_eq!(upload.binding.header.version, 3);
    assert_eq!(upload.binding.header.entry_count, 3);
    assert_eq!(host.copy_count.load(Ordering::Relaxed), 1);
    {
        let gbs = host.recorded_global_barriers.lock().unwrap();
        assert_eq!(gbs.len(), 1);
        assert_eq!(gbs[0].before, gantry_host_api::execution::SyncStages::COPY);
        assert_eq!(gbs[0].after, gantry_host_api::execution::SyncStages::ALL);
    }
    // Before `commit_after_submit()`, the owner's `current_va_table_binding()` MUST still report
    // `b2` (never the unsubmitted/uncopied v3!), and `b2` is NOT retired yet!
    assert_eq!(owner.current_va_table_binding(), Some(b2));
    assert!(!host.was_destroyed(b2.table_buffer));

    let v3_binding = upload.binding;
    host.end_command_list(cmd).expect("end");
    queue_reaper.record_submitted(2);
    timeline.transition_epoch_to_submitted(epoch, &queue_reaper, 2);
    upload.commit_after_submit();
    assert_eq!(owner.current_va_table_binding(), Some(v3_binding));
    assert!(!host.was_destroyed(b2.table_buffer));

    // Subsequent sync at the same generation hits the committed device-local fast path.
    let cmd_cached = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd_cached");
    host.begin_command_list(cmd_cached).expect("begin cached");
    let cached_upload = owner
        .sync_snapshot_with_copy(cmd_cached, CommandListKind::Compute)
        .expect("cached sync");
    assert!(!cached_upload.uploaded_new_version);
    assert_eq!(cached_upload.binding, v3_binding);
    cached_upload.commit_after_submit();
    host.end_command_list(cmd_cached).expect("end cached");
    host.destroy_command_list(cmd_cached);

    // Complete ticket 2 -> both v2 and the copy staging buffer reap cleanly!
    host.set_fence_override(fence, 2);
    let reaped2 = reaper.reap_completed(&*host);
    assert_eq!(reaped2, 2);
    assert!(host.was_destroyed(b2.table_buffer));

    host.destroy_command_list(cmd);
    drop(owner);
    let _ = reaper.reap_completed(&*host);
    host.destroy_fence(fence);
}

#[test]
fn unsubmitted_device_local_upload_never_pollutes_active_binding_and_self_heals() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        Arc::clone(&reaper),
    );

    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);

    let cmd1 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd1");
    host.begin_command_list(cmd1).expect("begin cmd1");
    let upload1 = owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("sync 1");
    assert!(upload1.uploaded_new_version);
    let abandoned_table_buf = upload1.binding.table_buffer;
    // Another queue inspecting `current_va_table_binding()` before submit sees `None`, never the
    // uncopied buffer!
    assert!(owner.current_va_table_binding().is_none());

    // Discard `cmd1` without submitting -> drops `upload1` without calling `commit_after_submit`.
    drop(upload1);
    host.end_command_list(cmd1).expect("end cmd1");
    host.destroy_command_list(cmd1);
    assert!(owner.current_va_table_binding().is_none());
    assert!(host.was_destroyed(abandoned_table_buf));

    // Next sync self-heals: records a fresh copy (`uploaded_new_version == true`) at the SAME
    // registry generation, and publishes cleanly once committed after submit!
    let cmd2 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd2");
    host.begin_command_list(cmd2).expect("begin cmd2");
    let upload2 = owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("sync 2");
    assert!(upload2.uploaded_new_version);
    assert_eq!(upload2.binding.header.version, 2);
    assert!(owner.current_va_table_binding().is_none());

    let committed_binding = upload2.binding;
    host.end_command_list(cmd2).expect("end cmd2");
    upload2.commit_after_submit();
    assert_eq!(owner.current_va_table_binding(), Some(committed_binding));
    assert_eq!(host.copy_count.load(Ordering::Relaxed), 2);
    host.destroy_command_list(cmd2);
}

#[test]
fn post_copy_barrier_failure_retires_buffers_through_reaper_instead_of_immediate_destroy() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        Arc::clone(&reaper),
    );

    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);

    let cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host.begin_command_list(cmd).expect("begin");
    // Pin an active recording epoch so `DeferredBufferReaper` must hold any retired buffers until
    // the command list resets/completes.
    let epoch = timeline.pin_recording_epoch();
    host.fail_global_barriers.store(true, Ordering::Release);

    let res = owner.sync_snapshot_with_copy(cmd, CommandListKind::Compute);
    assert!(res.is_err());
    assert_eq!(host.copy_count.load(Ordering::Relaxed), 1);
    assert!(owner.current_va_table_binding().is_none());
    // Both `table_buf` and `staging_buf` were retired into `DeferredBufferReaper`, NOT destroyed
    // synchronously while `cmd`'s recording epoch is pinned!
    assert_eq!(reaper.pending_count(), 2);
    assert!(host.destroyed_buffers.lock().unwrap().is_empty());

    // Release the unsubmitted recording epoch -> both buffers now reap cleanly!
    timeline.release_recording_epoch(epoch);
    assert_eq!(reaper.reap_completed(&*host), 2);
    assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
    host.end_command_list(cmd).expect("end");
    host.destroy_command_list(cmd);
}

#[test]
fn interval_vs_page_directory_benchmark_is_deterministic_and_reports_profiles() {
    let run1 = run_va_table_benchmark_suite();
    let run2 = run_va_table_benchmark_suite();
    assert_eq!(run1.len(), 4);
    assert_eq!(run1.len(), run2.len());

    for (a, b) in run1.iter().zip(run2.iter()) {
        assert_eq!(a.profile, b.profile);
        assert_eq!(a.emitted_intervals, b.emitted_intervals);
        assert_eq!(a.page_dir_l2_tables, b.page_dir_l2_tables);
        assert_eq!(
            a.interval_table.gpu_memory_bytes,
            b.interval_table.gpu_memory_bytes
        );
        assert_eq!(
            a.page_directory.gpu_memory_bytes,
            b.page_directory.gpu_memory_bytes
        );
        assert_eq!(
            a.interval_table.worst_lookup_hops,
            b.interval_table.worst_lookup_hops
        );
        assert_eq!(a.interval_table.hit_count, b.interval_table.hit_count);
        assert_eq!(a.interval_table.miss_count, b.interval_table.miss_count);
        assert_eq!(a.page_directory.hit_count, b.page_directory.hit_count);
        assert_eq!(a.page_directory.miss_count, b.page_directory.miss_count);
        // Both representations must agree 100% on hits and misses for every 64 KiB-aligned profile!
        assert_eq!(
            a.interval_table.hit_count, a.page_directory.hit_count,
            "hit count mismatch on {}",
            a.profile.name
        );
        assert_eq!(
            a.interval_table.miss_count, a.page_directory.miss_count,
            "miss count mismatch on {}",
            a.profile.name
        );
    }

    // Profile A-64: interval table is 100% L1-resident (<= 32 KiB) and far smaller than page dir.
    assert_eq!(run1[0].interval_table.l1_32k_residency, 1.0);
    assert!(run1[0].interval_table.gpu_memory_bytes < run1[0].page_directory.gpu_memory_bytes);

    // Profile B-16384: interval table remains bounded (<= 520 KiB, 100% RDNA3 4 MiB L2 resident).
    assert!(run1[3].emitted_intervals >= 16_000);
    assert_eq!(run1[3].interval_table.l2_4m_residency, 1.0);
    assert!(run1[3].interval_table.worst_lookup_hops <= 15);
    assert_eq!(run1[3].page_directory.worst_lookup_hops, 2);

    let md = format_benchmark_markdown_table(&run1);
    assert!(md.contains("Profile A-64"));
    assert!(md.contains("Profile B-16384"));
    println!("\n=== Interval Table vs. 2-Level 64 KiB Sparse Page Directory Benchmark ===\n{md}");
}

#[test]
fn device_state_va_table_is_lazy_and_tears_down_cleanly() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let dev = crate::device::create_device(Arc::clone(&host) as Arc<dyn HostGpu>);

    // Lazy initialization: before first sync, no binding and zero sentinel allocations exist.
    assert!(dev.state.current_va_table_binding().is_none());

    let (buf_id, bda) = host.alloc_real(4096);
    dev.state.buffer_addrs.insert(0x4000_0000, 4096, buf_id);
    let binding = dev.state.sync_va_table().expect("device sync_va_table");
    assert_eq!(binding.header.version, 1);
    assert_eq!(binding.header.entry_count, 1);
    assert_eq!(dev.state.current_va_table_binding(), Some(binding));

    let snap = dev.state.va_table.latest_snapshot().expect("snapshot");
    assert!(matches!(
        snap.lookup_guest_va(0x4000_0100, 4),
        VaLookupResult::Hit { host_bda, .. } if host_bda == bda + 0x100
    ));

    // Dropping DeviceState retires the table buffer and both sentinels cleanly.
    drop(dev);
    assert!(host.was_destroyed(binding.table_buffer));
    assert!(host.was_destroyed(binding.zero_sentinel_buffer));
    assert!(host.was_destroyed(binding.sink_sentinel_buffer));
}

#[test]
fn shadow_safe_snapshot_write_protects_unshadowed_uma_and_caches_separately() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));

    let (dev_buf, dev_bda) = host.alloc_real(4096);
    let (shadowed_slab, shadowed_bda) = host.alloc_real(4096);
    let (_shadow_chunk, shadow_chunk_bda) = host.alloc_real(4096);
    let (unshadowed_slab, unshadowed_bda) = host.alloc_real(4096);

    let dev_va = 0x1000_0000u64;
    let shadowed_va = 0x2000_0000u64;
    let unshadowed_va = 0x3000_0000u64;
    let sparse_to_unshadowed_va = 0x4000_0000u64;
    let sparse_to_shadowed_va = 0x5000_0000u64;

    buffer_addrs.insert(dev_va, 4096, dev_buf);
    buffer_addrs.insert_uma_slab(shadowed_va, 4096, shadowed_slab);
    buffer_addrs.insert_uma_slab(unshadowed_va, 4096, unshadowed_slab);
    buffer_addrs.apply_page_mapping_ops(&[
        XboxPageMappingOp::Map {
            dest_va: sparse_to_unshadowed_va,
            byte_len: 4096,
            backing_va: unshadowed_va,
        },
        XboxPageMappingOp::Map {
            dest_va: sparse_to_shadowed_va,
            byte_len: 4096,
            backing_va: shadowed_va,
        },
    ]);

    let shadowed_seq = buffer_addrs
        .lookup_backing_by_id(shadowed_slab)
        .expect("shadowed slab")
        .seq;
    let mut overrides = HashMap::new();
    overrides.insert(
        shadowed_slab,
        crate::cmdlist::shadow_arena::ShadowVaOverride {
            guest_base: shadowed_va,
            slab_size: 4096,
            slab_generation: shadowed_seq,
            slab_host_bda: shadowed_bda,
            chunks: vec![(0, 4096, shadow_chunk_bda)],
            shadow_ranges: vec![(0, 4096)],
        },
    );

    // Normal snapshot keeps everything readable and writable (VA_ENTRY_FLAG_WRITE_PROTECTED clear).
    let normal_snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        1,
        256 * 1024 * 1024,
        Some(&overrides),
        false,
    );
    assert!(matches!(
        normal_snap.lookup_guest_va(dev_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dev_bda + 16 && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        normal_snap.lookup_guest_va(shadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_chunk_bda + 16 && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        normal_snap.lookup_guest_va(unshadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda + 16 && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        normal_snap.lookup_guest_va(sparse_to_unshadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda + 16 && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // Shadow-safe snapshot retains non-UMA device buffer and shadowed UMA slab (+ its sparse
    // alias) as read-write (WRITE_PROTECTED cleared), while keeping unshadowed UMA slabs (+ their
    // sparse aliases) readable with `VA_ENTRY_FLAG_WRITE_PROTECTED` set so writes fail closed to
    // `sink_sentinel` (`#1051`).
    let safe_snap = build_va_table_snapshot_with_overrides(
        &buffer_addrs,
        &*host,
        2,
        256 * 1024 * 1024,
        Some(&overrides),
        true,
    );
    assert!(matches!(
        safe_snap.lookup_guest_va(dev_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dev_bda + 16
                && (flags & VA_ENTRY_FLAG_UMA_SLAB == 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(shadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_chunk_bda + 16
                && (flags & VA_ENTRY_FLAG_UMA_SLAB != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(sparse_to_shadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == shadow_chunk_bda + 16
                && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(unshadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda + 16
                && (flags & VA_ENTRY_FLAG_UMA_SLAB != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(matches!(
        safe_snap.lookup_guest_va(sparse_to_unshadowed_va + 16, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda + 16
                && (flags & VA_ENTRY_FLAG_UMA_SLAB != 0)
                && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));

    // Verify CPU reference `lookup_or_sentinel` matches GPU `F_va`: reads succeed on WP entries,
    // writes route fail-closed to `sink_sentinel`, and non-WP entries allow both reads & writes.
    let zero_bda = 0x5000_0000u64;
    let sink_bda = 0x6000_0000u64;
    let (r_bda, r_hit, _) =
        safe_snap.lookup_or_sentinel(unshadowed_va + 16, 4, false, zero_bda, sink_bda);
    assert!(r_hit);
    assert_eq!(r_bda, unshadowed_bda + 16);
    let (w_bda, w_hit, _) =
        safe_snap.lookup_or_sentinel(unshadowed_va + 16, 4, true, zero_bda, sink_bda);
    assert!(!w_hit);
    assert_eq!(w_bda, sentinel_store_bda(sink_bda, unshadowed_va + 16));

    let (sr_bda, sr_hit, _) =
        safe_snap.lookup_or_sentinel(sparse_to_unshadowed_va + 32, 4, false, zero_bda, sink_bda);
    assert!(sr_hit);
    assert_eq!(sr_bda, unshadowed_bda + 32);
    let (sw_bda, sw_hit, _) =
        safe_snap.lookup_or_sentinel(sparse_to_unshadowed_va + 32, 4, true, zero_bda, sink_bda);
    assert!(!sw_hit);
    assert_eq!(
        sw_bda,
        sentinel_store_bda(sink_bda, sparse_to_unshadowed_va + 32)
    );

    for (va, expected_bda) in [
        (dev_va + 16, dev_bda + 16),
        (shadowed_va + 16, shadow_chunk_bda + 16),
        (sparse_to_shadowed_va + 16, shadow_chunk_bda + 16),
    ] {
        let (lb, lh, _) = safe_snap.lookup_or_sentinel(va, 4, false, zero_bda, sink_bda);
        assert!(lh);
        assert_eq!(lb, expected_bda);
        let (sb, sh, _) = safe_snap.lookup_or_sentinel(va, 4, true, zero_bda, sink_bda);
        assert!(sh);
        assert_eq!(sb, expected_bda);
    }

    // GpuVaTableOwner caches normal and shadow-safe tables separately and retires both on drop.
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&buffer_addrs),
        reaper,
    );
    let normal_binding = owner.sync_snapshot().expect("normal sync");
    let safe_binding = owner.sync_shadow_safe_snapshot().expect("shadow-safe sync");
    assert_ne!(normal_binding.header.version, safe_binding.header.version);
    assert_ne!(normal_binding.table_buffer, safe_binding.table_buffer);
    assert_eq!(
        normal_binding.header.sink_sentinel_bda,
        safe_binding.header.sink_sentinel_bda
    );
    assert_eq!(owner.current_va_table_binding(), Some(normal_binding));
    assert_eq!(
        owner.current_shadow_safe_va_table_binding(),
        Some(safe_binding)
    );

    // Normal binding keeps unshadowed UMA writable; shadow-safe binding marks it WRITE_PROTECTED
    // while leaving non-UMA buffers writable.
    assert!(matches!(
        owner
            .latest_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
    assert!(matches!(
        owner
            .latest_shadow_safe_snapshot()
            .unwrap()
            .lookup_guest_va(unshadowed_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == unshadowed_bda && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(matches!(
        owner
            .latest_shadow_safe_snapshot()
            .unwrap()
            .lookup_guest_va(dev_va, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == dev_bda && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // Device-local copy path also caches independently.
    let cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host.begin_command_list(cmd).expect("begin");
    let normal_upload = owner
        .sync_snapshot_with_copy(cmd, CommandListKind::Compute)
        .expect("normal copy");
    let safe_upload = owner
        .sync_shadow_safe_snapshot_with_copy(cmd, CommandListKind::Compute)
        .expect("safe copy");
    host.end_command_list(cmd).expect("end");
    let normal_copy_binding = normal_upload.binding;
    let safe_copy_binding = safe_upload.binding;
    assert_ne!(
        normal_copy_binding.header.version,
        safe_copy_binding.header.version
    );
    normal_upload.commit_after_submit();
    safe_upload.commit_after_submit();
    assert_eq!(owner.current_va_table_binding(), Some(normal_copy_binding));
    assert_eq!(
        owner.current_shadow_safe_va_table_binding(),
        Some(safe_copy_binding)
    );

    drop(owner);
    assert!(host.was_destroyed(normal_copy_binding.table_buffer));
    assert!(host.was_destroyed(safe_copy_binding.table_buffer));
}

#[test]
fn shadow_safe_write_protected_preserves_placed_clamping_chunk_splits_and_mixed_sparse_runs() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    // Unshadowed UMA slab: [0x1_0000_0000 .. +256 KiB) (4 pages)
    let unshadowed_id = host.alloc_virtual(4 * PAGE, 0x8000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 4 * PAGE, unshadowed_id);

    // Shadowed UMA slab: [0x1_0004_0000 .. +64 KiB) (1 page, contiguous in guest VA)
    let shadowed_id = host.alloc_virtual(PAGE, 0x8100_0000);
    reg.insert_uma_slab(0x1_0004_0000, PAGE, shadowed_id);
    let shadowed_seq = reg
        .lookup_backing_by_id(shadowed_id)
        .expect("shadowed slab")
        .seq;
    let mut overrides = HashMap::new();
    overrides.insert(
        shadowed_id,
        crate::cmdlist::shadow_arena::ShadowVaOverride {
            guest_base: 0x1_0004_0000,
            slab_size: PAGE,
            slab_generation: shadowed_seq,
            slab_host_bda: 0x8100_0000,
            chunks: vec![(0, PAGE, 0x9000_0000)],
            shadow_ranges: vec![(0, PAGE)],
        },
    );

    // Non-UMA committed buffer overlapping page 1 of unshadowed UMA slab: must NOT get WP!
    let committed_id = host.alloc_virtual(PAGE, 0x8200_0000);
    reg.insert(0x1_0001_0000, PAGE, committed_id);

    // Placed logical extent clamping [0x1_0000_4000 .. +16 KiB) inside page 0 of unshadowed slab.
    let _ = reg.insert_placed_extent(0x1_0000_4000, 16 * 1024);

    // Sparse alias spanning across the unshadowed/shadowed boundary (page 3 unshadowed + page 4 shadowed).
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x2_0000_0000,
        backing_va: 0x1_0003_0000,
        byte_len: 2 * PAGE,
    }]);

    // Apply a 32 KiB chunk cap so unshadowed page 2 (64 KiB) splits into 2 WP chunks!
    let snap =
        build_va_table_snapshot_with_overrides(&reg, &host, 1, 32 * 1024, Some(&overrides), true);

    // 1. Placed-clamped slice inside unshadowed UMA slab carries UMA | PLACED_CLAMPED | WRITE_PROTECTED.
    assert!(matches!(
        snap.lookup_guest_va(0x1_0000_4000, 4),
        VaLookupResult::Hit { host_bda, flags, remaining_bytes: 16384, .. }
            if host_bda == 0x8000_4000
                && (flags & VA_ENTRY_FLAG_UMA_SLAB != 0)
                && (flags & VA_ENTRY_FLAG_PLACED_CLAMPED != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));

    // 2. Non-UMA committed buffer overlapping the unshadowed slab NEVER gets WRITE_PROTECTED.
    assert!(matches!(
        snap.lookup_guest_va(0x1_0001_0000, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x8200_0000
                && (flags & VA_ENTRY_FLAG_UMA_SLAB == 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));

    // 3. Chunk-split unshadowed UMA slab page 2 preserves WRITE_PROTECTED on BOTH chunks.
    for sub in [0u64, 32 * 1024] {
        assert!(matches!(
            snap.lookup_guest_va(0x1_0002_0000 + sub, 4),
            VaLookupResult::Hit { host_bda, flags, .. }
                if host_bda == 0x8002_0000 + sub
                    && (flags & VA_ENTRY_FLAG_UMA_SLAB != 0)
                    && (flags & VA_ENTRY_FLAG_CHUNK_SPLIT != 0)
                    && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
        ));
    }

    // 4. Sparse alias spanning unshadowed + shadowed stays split at the WP boundary:
    //    - first page -> unshadowed host BDA with SPARSE_ALIAS | WRITE_PROTECTED
    //    - second page -> shadow chunk BDA with SPARSE_ALIAS and WRITE_PROTECTED CLEARED!
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_0100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x8003_0100
                && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0001_0100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x9000_0100
                && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
                && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED == 0)
    ));
}

#[test]
fn va_table_upload_visibility_barrier_covers_all_stages_on_every_command_list_kind() {
    use gantry_host_api::execution::{MemoryAccess, SyncStages};

    let base = va_table_upload_visibility_barrier();
    assert_eq!(base.before, SyncStages::COPY);
    assert_eq!(base.before_access, MemoryAccess::COPY_WRITE);
    assert_eq!(base.after, SyncStages::ALL);
    assert_eq!(base.after_access, MemoryAccess::SHADER_READ);

    for kind in [
        CommandListKind::Graphics,
        CommandListKind::Compute,
        CommandListKind::Copy,
    ] {
        let adapted = va_table_upload_visibility_barrier_for_kind(kind);
        assert_eq!(adapted, base, "kind={kind:?}");
        assert!(
            adapted.check(kind).is_ok(),
            "VA table barrier must pass GlobalBarrier::check({kind:?})"
        );
    }

    // Both Compute and Graphics copy uploads emit `COPY / COPY_WRITE -> ALL / SHADER_READ`.
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        reaper,
    );

    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);
    let compute_cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("compute cmd");
    host.begin_command_list(compute_cmd).expect("begin compute");
    let compute_upload = owner
        .sync_snapshot_with_copy(compute_cmd, CommandListKind::Compute)
        .expect("compute sync");
    host.end_command_list(compute_cmd).expect("end compute");
    compute_upload.commit_after_submit();

    let (buf2, _) = host.alloc_real(4096);
    reg.insert(0x2000_0000, 4096, buf2);
    let gfx_cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("gfx cmd");
    host.begin_command_list(gfx_cmd).expect("begin gfx");
    let gfx_upload = owner
        .sync_snapshot_with_copy(gfx_cmd, CommandListKind::Graphics)
        .expect("gfx sync");
    host.end_command_list(gfx_cmd).expect("end gfx");
    gfx_upload.commit_after_submit();

    {
        let gbs = host.recorded_global_barriers.lock().unwrap();
        assert_eq!(gbs.len(), 2);
        for (idx, gb) in gbs.iter().enumerate() {
            assert_eq!(gb.before, SyncStages::COPY, "barrier {idx}");
            assert_eq!(gb.before_access, MemoryAccess::COPY_WRITE, "barrier {idx}");
            assert_eq!(gb.after, SyncStages::ALL, "barrier {idx}");
            assert_eq!(gb.after_access, MemoryAccess::SHADER_READ, "barrier {idx}");
        }
    }

    host.destroy_command_list(compute_cmd);
    host.destroy_command_list(gfx_cmd);
}

#[test]
fn va_table_build_counts_track_fresh_cached_repeat_unsubmitted_and_independent_slots() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        reaper,
    );

    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 0,
            repeat_generation: 0,
        }
    );

    // 1. First build of (gen1, shadow0) on normal slot increments total only; fast-path cache hits
    //    increment neither counter.
    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);
    let b1 = owner.sync_snapshot().expect("sync v1");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );
    assert_eq!(owner.sync_snapshot().expect("cached v1"), b1);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );

    // 2. Normal and shadow_safe tables track built generations independently: building
    //    shadow_safe at the same (gen1, shadow0) is fresh, while repeating it is a repeat.
    let _safe1 = owner.sync_shadow_safe_snapshot().expect("safe sync v1");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );
    let _safe1_cached = owner.sync_shadow_safe_snapshot().expect("safe cached v1");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );

    // 3. Cross-path cache hit: sync_snapshot followed by sync_snapshot_with_copy at the same
    //    generation reuses the cached CPU snapshot (still recording a fresh DeviceLocal copy).
    let cmd1 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd1");
    host.begin_command_list(cmd1).expect("begin cmd1");
    let unsub1 = owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("copy unsub1");
    assert!(unsub1.uploaded_new_version);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );

    // 4. Multiple unsubmitted sync_snapshot_with_copy calls at the same generation reuse the
    //    cached CPU snapshot while returning independent uploads.
    let cmd2 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd2");
    host.begin_command_list(cmd2).expect("begin cmd2");
    let unsub2 = owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("copy unsub2");
    assert!(unsub2.uploaded_new_version);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd1).expect("end cmd1");
    host.end_command_list(cmd2).expect("end cmd2");
    unsub1.discard();
    unsub2.commit_after_submit();

    // Fast-path cache hit on DeviceLocal copy increments neither counter.
    let cmd_hit = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd_hit");
    host.begin_command_list(cmd_hit).expect("begin cmd_hit");
    let hit = owner
        .sync_snapshot_with_copy(cmd_hit, CommandListKind::Compute)
        .expect("copy hit");
    assert!(!hit.uploaded_new_version);
    hit.commit_after_submit();
    host.end_command_list(cmd_hit).expect("end cmd_hit");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );

    // 5. force_rebuild_snapshot at the same generation bypasses the cache and increments both counters.
    let _forced = owner.force_rebuild_snapshot().expect("force rebuild");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 3,
            repeat_generation: 1,
        }
    );

    // 6. Advancing mutation_generation invalidates the cache and counts as a fresh build.
    let (buf2, _) = host.alloc_real(4096);
    reg.insert(0x2000_0000, 4096, buf2);
    let _b2 = owner.sync_snapshot().expect("sync v2");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 4,
            repeat_generation: 1,
        }
    );

    // 7. Advancing shadow_generation (same mutation_generation) counts as a fresh build, and
    //    repeating it counts as a repeat; slots stay independent.
    let mut_gen = reg.mutation_generation();
    assert!(!owner.record_build_for_test(false, mut_gen, 1));
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 5,
            repeat_generation: 1,
        }
    );
    assert!(!owner.record_build_for_test(true, mut_gen, 1));
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 6,
            repeat_generation: 1,
        }
    );
    assert!(owner.record_build_for_test(true, mut_gen, 1));
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 7,
            repeat_generation: 2,
        }
    );

    // 8. Bounded history evicts the oldest pair once more than capacity distinct pairs intervene.
    let base_gen = mut_gen + 100;
    assert!(!owner.record_build_for_test(false, base_gen, 0));
    for offset in 1..=gpu_owner::RECENT_BUILD_HISTORY_CAPACITY as u64 {
        assert!(!owner.record_build_for_test(false, base_gen + offset, 0));
    }
    // `base_gen` was evicted when the (capacity + 1)-th unique pair was recorded.
    assert!(!owner.record_build_for_test(false, base_gen, 0));

    host.destroy_command_list(cmd1);
    host.destroy_command_list(cmd2);
    host.destroy_command_list(cmd_hit);
}

#[test]
fn clear_sparse_aliases_for_ranges_trims_dest_and_backing_and_bumps_generation() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    // Backing pool at 0x1_0000_0000 (8 pages = 512 KiB).
    let pool_id = host.alloc_virtual(8 * PAGE, 0x7000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 8 * PAGE, pool_id);

    // Alias A: dest [0x2_0000_0000 .. +4P) -> backing [0x1_0000_0000 .. +4P)
    // Alias B: dest [0x3_0000_0000 .. +4P) -> backing [0x1_0004_0000 .. +4P)
    reg.apply_page_mapping_ops(&[
        XboxPageMappingOp::Map {
            dest_va: 0x2_0000_0000,
            backing_va: 0x1_0000_0000,
            byte_len: 4 * PAGE,
        },
        XboxPageMappingOp::Map {
            dest_va: 0x3_0000_0000,
            backing_va: 0x1_0004_0000,
            byte_len: 4 * PAGE,
        },
    ]);
    assert_eq!(reg.active_sparse_alias_count(), 2);
    let gen0 = reg.mutation_generation();

    // Empty, inverted, and non-overlapping ranges are no-ops and must NOT bump mutation_gen.
    assert_eq!(reg.clear_sparse_aliases_for_ranges(&[]), 0);
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x5_0000_0000, 0x5_0000_0000)]),
        0
    );
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x5_0001_0000, 0x5_0000_0000)]),
        0
    );
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x5_0000_0000, 0x5_0002_0000)]),
        0
    );
    assert_eq!(reg.mutation_generation(), gen0);
    assert_eq!(reg.active_sparse_alias_count(), 2);

    // 1. Middle split on Alias A by dest_va: punch dest page 1 -> [0..1P) and [2P..4P) survive.
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x2_0001_0000, 0x2_0002_0000)]),
        1
    );
    let gen1 = reg.mutation_generation();
    assert!(gen1 > gen0);
    assert_eq!(reg.active_sparse_alias_count(), 3);

    // 2. Prefix trim on Alias A's right piece [2P..4P): punch dest page 2 -> [3P..4P) survives.
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x2_0001_8000, 0x2_0003_0000)]),
        1
    );
    let gen2 = reg.mutation_generation();
    assert!(gen2 > gen1);

    // 3. Suffix trim on Alias A's left piece [0..1P): punch second half of page 0.
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x2_0000_8000, 0x2_0001_0000)]),
        1
    );
    let gen3 = reg.mutation_generation();
    assert!(gen3 > gen2);

    // 4. Middle split on Alias B by backing_va: punch backing page 5 (0x1_0005_0000..+1P).
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x1_0005_0000, 0x1_0006_0000)]),
        1
    );
    let gen4 = reg.mutation_generation();
    assert!(gen4 > gen3);

    // 5. Prefix trim on Alias B's right piece (backing [6P..8P)): punch backing [6P..7P).
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x1_0005_8000, 0x1_0007_0000)]),
        1
    );
    let gen5 = reg.mutation_generation();
    assert!(gen5 > gen4);

    // 6. Suffix trim on Alias B's left piece (backing [4P..5P)): punch second half of backing page 4.
    assert_eq!(
        reg.clear_sparse_aliases_for_ranges(&[(0x1_0004_8000, 0x1_0005_0000)]),
        1
    );
    let gen6 = reg.mutation_generation();
    assert!(gen6 > gen5);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    // Alias A: [0x2_0000_0000..+0x8000) -> 0x7000_0000, [0x2_0003_0000..+1P) -> 0x7003_0000.
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_0010, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7000_0010 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_8000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0001_0000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0002_0000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0003_0100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7003_0100 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));

    // Alias B: [0x3_0000_0000..+0x8000) -> 0x7004_0000, [0x3_0003_0000..+1P) -> 0x7007_0000.
    assert!(matches!(
        snap.lookup_guest_va(0x3_0000_0020, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7004_0020 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0000_8000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0001_0000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0002_0000, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x3_0003_0200, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7007_0200 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
}

#[test]
fn apply_page_mapping_ops_map_clears_aliases_whose_backing_overlaps_dest() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    let pool_a = host.alloc_virtual(2 * PAGE, 0x7000_0000);
    let pool_b = host.alloc_virtual(2 * PAGE, 0x8000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 2 * PAGE, pool_a);
    reg.insert_uma_slab(0x3_0000_0000, 2 * PAGE, pool_b);

    // dest 0x2_0000_0000..+2P aliases pool_a 0x1_0000_0000..+2P.
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x2_0000_0000,
        backing_va: 0x1_0000_0000,
        byte_len: 2 * PAGE,
    }]);

    // Invalid map (backing_va == 0) must not disturb existing aliases.
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x1_0000_0000,
        backing_va: 0,
        byte_len: PAGE,
    }]);
    assert_eq!(reg.active_sparse_alias_count(), 1);

    // Remap pool_a page 0 -> pool_b page 0. The prior alias whose backing_va was pool_a page 0
    // MUST be removed while pool_a page 1's alias survives.
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x1_0000_0000,
        backing_va: 0x3_0000_0000,
        byte_len: PAGE,
    }]);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_0040, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0001_0040, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7001_0040 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x1_0000_0040, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x8000_0040 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
}

#[test]
fn pin_releaser_clears_stale_sparse_aliases_so_new_direct_buffer_wins() {
    const PAGE: u64 = 64 * 1024;
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(crate::cmdlist::uma::UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&reg),
        None,
        None,
        true,
    ));
    let releaser = uma.pin_releaser();

    let old_backing = host.alloc_virtual(2 * PAGE, 0x7100_0000);
    reg.insert_uma_slab(0x1_0000_0000, 2 * PAGE, old_backing);
    reg.apply_page_mapping_ops(&[
        XboxPageMappingOp::Map {
            dest_va: 0x2_0000_0000,
            backing_va: 0x1_0000_0000,
            byte_len: PAGE,
        },
        XboxPageMappingOp::Map {
            dest_va: 0x3_0000_0000,
            backing_va: 0x1_0001_0000,
            byte_len: PAGE,
        },
    ]);

    let snap_before = build_va_table_snapshot(&reg, host.as_ref(), 1);
    assert!(matches!(
        snap_before.lookup_guest_va(0x2_0000_0100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7100_0100 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));

    // Even with zero slabs evicted, pin_releaser must clear stale aliases on dest_va and
    // backing_va ranges and bump mutation_generation.
    let gen_before = reg.mutation_generation();
    let evicted = releaser(
        &[
            (0x2_0000_0000, 0x2_0001_0000),
            (0x1_0001_0000, 0x1_0002_0000),
        ],
        crate::exports::PinReleaseScope::PhysicalOnly,
    );
    assert!(evicted.is_empty());
    assert_eq!(reg.active_sparse_alias_count(), 0);
    assert!(reg.mutation_generation() > gen_before);

    // Register a new direct buffer at the previously aliased dest_va and verify it is NOT
    // shadowed by the stale sparse alias.
    let new_buf = host.alloc_virtual(PAGE, 0x9200_0000);
    reg.insert(0x2_0000_0000, PAGE, new_buf);
    let snap_after = build_va_table_snapshot(&reg, host.as_ref(), 2);
    assert!(matches!(
        snap_after.lookup_guest_va(0x2_0000_0100, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x9200_0100 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS == 0)
    ));
    assert!(matches!(
        snap_after.lookup_guest_va(0x3_0000_0100, 4),
        VaLookupResult::Miss { .. }
    ));
}

#[test]
fn apply_page_mapping_ops_unmap_clears_aliases_whose_backing_overlaps_dest() {
    const PAGE: u64 = 64 * 1024;
    let host = VaTestHost::new(256 * 1024 * 1024, true);
    let reg = BufferAddressRegistry::default();

    let pool = host.alloc_virtual(3 * PAGE, 0x7000_0000);
    reg.insert_uma_slab(0x1_0000_0000, 3 * PAGE, pool);

    // Alias dest [0x2_0000_0000 .. +3P) -> backing pool [0x1_0000_0000 .. +3P).
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x2_0000_0000,
        backing_va: 0x1_0000_0000,
        byte_len: 3 * PAGE,
    }]);
    assert_eq!(reg.active_sparse_alias_count(), 1);

    // Unmap the middle backing page (0x1_0001_0000..+1P): MUST split/remove the alias pointing at
    // it while preserving pages 0 and 2 (matching `BackingAliasTable::clear_range` in HLE).
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Unmap {
        dest_va: 0x1_0001_0000,
        byte_len: PAGE,
    }]);
    assert_eq!(reg.active_sparse_alias_count(), 2);

    let snap = build_va_table_snapshot(&reg, &host, 1);
    assert!(matches!(
        snap.lookup_guest_va(0x2_0000_0040, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7000_0040 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0001_0040, 4),
        VaLookupResult::Miss { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(0x2_0002_0040, 4),
        VaLookupResult::Hit { host_bda, flags, .. }
            if host_bda == 0x7002_0040 && (flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0)
    ));
}

#[test]
fn sparse_alias_clearer_clears_aliases_bumps_generation_and_expires_on_drop() {
    const PAGE: u64 = 64 * 1024;
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(crate::cmdlist::uma::UmaAutoImporter::new(
        host.clone(),
        Arc::clone(&reg),
        None,
        None,
        true,
    ));
    let weak_clearer = uma.weak_sparse_alias_clearer();

    let backing = host.alloc_virtual(PAGE, 0x7300_0000);
    reg.insert_uma_slab(0x1_0000_0000, PAGE, backing);
    reg.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x2_0000_0000,
        backing_va: 0x1_0000_0000,
        byte_len: PAGE,
    }]);
    let gen_before = reg.mutation_generation();

    let clearer = weak_clearer.upgrade().expect("live clearer");
    clearer(&[(0x1_0000_0000, 0x1_0001_0000)]);
    assert_eq!(reg.active_sparse_alias_count(), 0);
    assert!(reg.mutation_generation() > gen_before);
    drop(clearer);

    drop(uma);
    assert!(weak_clearer.upgrade().is_none());
}

#[test]
fn va_table_owner_demand_imports_readable_miss_and_sparse_backing_with_cap_and_backoff() {
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use crate::rt_control::{FVA_MISS_KIND_NONZERO_READ_MISS, FvaMissSample};

    const PAGE: u64 = 64 * 1024;

    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}
    struct DummyPinner;
    impl GuestMemoryPinner for DummyPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
        fn pin_writable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            Some(Box::new(DummyPin))
        }
    }

    let backing = vec![0u8; 7 * PAGE as usize];
    let aligned_base = (backing.as_ptr() as usize).next_multiple_of(PAGE as usize);
    let direct_va = aligned_base as u64;
    // Leave an unmapped gap page so `UmaAutoImporter` cannot coalesce the pages into one slab.
    let sparse_backing_va = direct_va + 2 * PAGE;
    let late_readable_va = direct_va + 4 * PAGE;
    let sparse_dest_va = 0x5_0000_0000u64;
    let unsampled_dest_va = 0x5_1000_0000u64;
    let unsampled_backing_va = direct_va + 6 * PAGE;
    let unmapped_va = 0x6_0000_0000u64;

    let query_calls = Arc::new(AtomicUsize::new(0));
    let queried_pages = Arc::new(Mutex::new(std::collections::HashSet::new()));
    let query_calls_c = Arc::clone(&query_calls);
    let queried_pages_c = Arc::clone(&queried_pages);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        query_calls_c.fetch_add(1, Ordering::Relaxed);
        queried_pages_c
            .lock()
            .unwrap()
            .insert(addr & !(PAGE as usize - 1));
        for page_va in [
            direct_va,
            sparse_backing_va,
            late_readable_va,
            unsampled_backing_va,
        ] {
            if (page_va as usize..page_va as usize + PAGE as usize).contains(&addr) {
                return Some(GuestVirtualAllocation {
                    allocation_base: page_va as usize,
                    allocation_size: PAGE as usize,
                    region_base: page_va as usize,
                    region_size: PAGE as usize,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                });
            }
        }
        None
    });

    let import_host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    *import_host.import_align.lock().unwrap() = Some(PAGE);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&import_host) as Arc<dyn HostGpu>;
    let reg = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let uma = Arc::new(crate::cmdlist::uma::UmaAutoImporter::new(
        Arc::clone(&host_dyn),
        Arc::clone(&reg),
        Some(query),
        Some(Arc::new(DummyPinner)),
        true,
    ));
    let owner = GpuVaTableOwner::new(Arc::clone(&host_dyn), Arc::clone(&reg), reaper);
    owner.attach_uma_importer(Arc::downgrade(&uma));

    // Register one sampled sparse alias and one unsampled sparse alias (neither yet in `base_map`).
    reg.apply_page_mapping_ops(&[
        XboxPageMappingOp::Map {
            dest_va: sparse_dest_va,
            backing_va: sparse_backing_va,
            byte_len: PAGE,
        },
        XboxPageMappingOp::Map {
            dest_va: unsampled_dest_va,
            backing_va: unsampled_backing_va,
            byte_len: PAGE,
        },
    ]);

    // Empty / no read-miss samples are zero-overhead no-ops.
    assert_eq!(owner.demand_import_miss_samples(&[]), 0);
    assert_eq!(query_calls.load(Ordering::Relaxed), 0);

    // Demand-import a direct readable miss, a sparse alias backing miss, and an unimportable VA.
    let samples = [
        FvaMissSample {
            guest_va: direct_va + 64,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 16,
        },
        FvaMissSample {
            guest_va: sparse_dest_va + 128,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 16,
        },
        FvaMissSample {
            guest_va: unmapped_va + 32,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 16,
        },
    ];
    let imported = owner.demand_import_miss_samples(&samples);
    assert_eq!(imported, 2);
    assert_eq!(import_host.import_calls.load(Ordering::Relaxed), 2);

    // Subsequent snapshot sync hits for both the direct region and the sparse alias destination.
    let _binding = owner.sync_snapshot().expect("sync va table");
    let snap = owner.latest_snapshot().expect("snapshot");
    assert!(matches!(
        snap.lookup_guest_va(direct_va + 64, 16),
        VaLookupResult::Hit { .. }
    ));
    assert!(matches!(
        snap.lookup_guest_va(sparse_dest_va + 128, 16),
        VaLookupResult::Hit { .. }
    ));

    // Unsampled sparse alias must NOT have been speculatively imported.
    assert!(matches!(
        snap.lookup_guest_va(unsampled_dest_va + 64, 16),
        VaLookupResult::Miss { .. }
    ));

    // Immediate retry of the unimportable VA hits negative-cache backoff (zero extra queries).
    let queries_before = query_calls.load(Ordering::Relaxed);
    assert_eq!(owner.demand_import_miss_samples(&samples), 0);
    assert_eq!(query_calls.load(Ordering::Relaxed), queries_before);

    // Per-readback cap limits distinct unimportable sampled misses to exactly 8 pages.
    let many_bad_samples: Vec<FvaMissSample> = (0..10u64)
        .map(|i| FvaMissSample {
            guest_va: 0x8_0000_0000 + i * PAGE,
            kind: FVA_MISS_KIND_NONZERO_READ_MISS,
            access_bytes: 4,
        })
        .collect();
    queried_pages.lock().unwrap().clear();
    assert_eq!(owner.demand_import_miss_samples(&many_bad_samples), 0);
    assert_eq!(
        queried_pages.lock().unwrap().len(),
        8,
        "demand-import must cap per-readback probes to 8 distinct pages"
    );

    // Backoff non-starvation: with the first 8 bad pages in backoff, a trailing new readable page
    // MUST still be admitted into the candidate batch and imported (never starved behind them).
    let mut with_late_good = many_bad_samples;
    with_late_good.push(FvaMissSample {
        guest_va: late_readable_va + 16,
        kind: FVA_MISS_KIND_NONZERO_READ_MISS,
        access_bytes: 4,
    });
    assert_eq!(owner.demand_import_miss_samples(&with_late_good), 1);
    let _binding = owner.sync_snapshot().expect("sync va table");
    let snap2 = owner.latest_snapshot().expect("snapshot after late import");
    assert!(matches!(
        snap2.lookup_guest_va(late_readable_va + 16, 4),
        VaLookupResult::Hit { .. }
    ));
}

#[test]
fn va_table_copy_repeats_before_commit_reuse_cpu_snapshot_and_preserve_isolation() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        reaper,
    );

    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);

    let cmd1 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd1");
    let cmd2 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd2");
    let cmd3 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd3");
    host.begin_command_list(cmd1).expect("begin cmd1");
    host.begin_command_list(cmd2).expect("begin cmd2");
    host.begin_command_list(cmd3).expect("begin cmd3");

    let up1 = owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("copy up1");
    let up2 = owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("copy up2");

    // Repeated unsubmitted copy calls at the same generation must build the CPU snapshot once
    // while still returning independent valid uploads and keeping `active_binding` unpublished.
    assert!(up1.uploaded_new_version);
    assert!(up2.uploaded_new_version);
    assert_ne!(up1.binding.table_buffer, up2.binding.table_buffer);
    assert_ne!(up1.binding.header.version, up2.binding.header.version);
    assert_eq!(up1.binding.header.entry_count, 1);
    assert_eq!(up2.binding.header.entry_count, 1);
    assert_eq!(owner.current_va_table_binding(), None);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );

    host.end_command_list(cmd1).expect("end cmd1");
    host.end_command_list(cmd2).expect("end cmd2");

    // Discarding the first unsubmitted upload must leave `active_binding` untouched.
    let up2_binding = up2.binding;
    up1.discard();
    assert_eq!(owner.current_va_table_binding(), None);

    // Committing the second publishes it and makes the next copy call hit the fast path.
    up2.commit_after_submit();
    assert_eq!(owner.current_va_table_binding(), Some(up2_binding));

    let hit = owner
        .sync_snapshot_with_copy(cmd3, CommandListKind::Compute)
        .expect("copy hit");
    assert!(!hit.uploaded_new_version);
    assert_eq!(hit.binding, up2_binding);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );
    hit.commit_after_submit();
    host.end_command_list(cmd3).expect("end cmd3");

    // Advancing mutation_generation invalidates the CPU cache and forces a fresh build.
    let (buf2, _) = host.alloc_real(4096);
    reg.insert(0x2000_0000, 4096, buf2);
    let cmd4 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd4");
    host.begin_command_list(cmd4).expect("begin cmd4");
    let up4 = owner
        .sync_snapshot_with_copy(cmd4, CommandListKind::Compute)
        .expect("copy up4");
    assert!(up4.uploaded_new_version);
    assert_eq!(up4.binding.header.entry_count, 2);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd4).expect("end cmd4");
    up4.discard();
    // Active binding remains v2 after discarding v4.
    assert_eq!(owner.current_va_table_binding(), Some(up2_binding));

    // force_rebuild_snapshot still bypasses both active_binding and CPU cache.
    let forced = owner.force_rebuild_snapshot().expect("force rebuild");
    assert_eq!(forced.header.entry_count, 2);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 3,
            repeat_generation: 1,
        }
    );

    host.destroy_command_list(cmd1);
    host.destroy_command_list(cmd2);
    host.destroy_command_list(cmd3);
    host.destroy_command_list(cmd4);
}

#[test]
fn va_table_copy_concurrent_threads_deduplicate_without_blocking_binding_reader() {
    use std::sync::mpsc;
    use std::time::Duration;

    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        reaper,
    ));

    // Seed and commit an initial DeviceLocal binding so we can verify readers never block.
    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);
    let seed_cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("seed_cmd");
    host.begin_command_list(seed_cmd).expect("begin seed");
    let seed = owner
        .sync_snapshot_with_copy(seed_cmd, CommandListKind::Compute)
        .expect("seed copy");
    let seed_binding = seed.binding;
    host.end_command_list(seed_cmd).expect("end seed");
    seed.commit_after_submit();
    host.destroy_command_list(seed_cmd);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );

    // Advance generation so all concurrent workers miss `active_binding` and the CPU cache.
    let (buf2, _) = host.alloc_real(4096);
    reg.insert(0x2000_0000, 4096, buf2);

    let hook_calls = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let hook_calls_c = Arc::clone(&hook_calls);
    let release_rx_c = Arc::clone(&release_rx);
    owner.set_build_hook_for_test(Some(Arc::new(move || {
        hook_calls_c.fetch_add(1, Ordering::SeqCst);
        let _ = entered_tx.send(());
        let _ = release_rx_c
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5));
    })));

    const WORKERS: usize = 4;
    let cmds: Vec<CommandListId> = (0..WORKERS)
        .map(|_| {
            let cmd = host
                .create_command_list(CommandListKind::Compute)
                .expect("worker cmd");
            host.begin_command_list(cmd).expect("begin worker cmd");
            cmd
        })
        .collect();

    let mut handles = Vec::with_capacity(WORKERS);
    for &cmd in &cmds {
        let owner_c = Arc::clone(&owner);
        handles.push(std::thread::spawn(move || {
            owner_c
                .sync_snapshot_with_copy(cmd, CommandListKind::Compute)
                .expect("worker copy")
        }));
    }

    // Wait until the single-flight leader is paused inside the CPU snapshot build.
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("leader entered build");

    // While the leader is blocked inside the build, `current_va_table_binding()` must return
    // immediately with the previously committed binding.
    let (reader_tx, reader_rx) = mpsc::channel();
    let owner_reader = Arc::clone(&owner);
    std::thread::spawn(move || {
        let _ = reader_tx.send(owner_reader.current_va_table_binding());
    });
    assert_eq!(
        reader_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("current_va_table_binding must not block behind snapshot build"),
        Some(seed_binding)
    );

    // Give the remaining workers time to hit the single-flight gate, then release the leader.
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    release_tx.send(()).expect("release leader");

    let mut uploads: Vec<VaTableUpload> = handles
        .into_iter()
        .map(|h| h.join().expect("worker joined"))
        .collect();

    assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );

    // Still unpublished until commit_after_submit.
    assert_eq!(owner.current_va_table_binding(), Some(seed_binding));

    let mut table_bufs = std::collections::HashSet::new();
    let mut versions = std::collections::HashSet::new();
    for up in &uploads {
        assert!(up.uploaded_new_version);
        assert_eq!(up.binding.header.entry_count, 2);
        assert!(table_bufs.insert(up.binding.table_buffer));
        assert!(versions.insert(up.binding.header.version));
    }

    for &cmd in &cmds {
        host.end_command_list(cmd).expect("end worker cmd");
    }

    // Discard all but the highest-version upload, then commit it.
    uploads.sort_by_key(|u| u.binding.header.version);
    let winner = uploads.pop().expect("winner");
    let winner_binding = winner.binding;
    for up in uploads {
        up.discard();
    }
    assert_eq!(owner.current_va_table_binding(), Some(seed_binding));
    winner.commit_after_submit();
    assert_eq!(owner.current_va_table_binding(), Some(winner_binding));

    owner.set_build_hook_for_test(None);
    for cmd in cmds {
        host.destroy_command_list(cmd);
    }
}

#[test]
fn va_table_shadow_generation_change_invalidates_cpu_snapshot_cache() {
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::rt_control::{DiagPsbUmaMode, RtControlConfig, RtControlState};

    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let reg = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let shadow_arena = Arc::new(
        ShadowArenaOwner::new(Arc::clone(&host_dyn), Arc::clone(&reg), Arc::clone(&reaper))
            .with_device_timeline(Arc::clone(&timeline)),
    );
    let owner = GpuVaTableOwner::new(Arc::clone(&host_dyn), Arc::clone(&reg), reaper);
    owner.attach_shadow_arena(Arc::clone(&shadow_arena), Arc::clone(&rt_control));

    let (slab_buf, _) = host.alloc_real(64 * 1024);
    reg.insert_uma_slab(0x5000_0000, 64 * 1024, slab_buf);

    let create_open_cmd = || {
        let cmd = host
            .create_command_list(CommandListKind::Compute)
            .expect("cmd");
        host.begin_command_list(cmd).expect("begin");
        cmd
    };

    // First uncommitted copy builds (mut_gen, shadow_gen=0).
    let cmd1 = create_open_cmd();
    let up1 = owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("up1");
    assert_eq!(up1.binding.shadow_generation, 0);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd1).expect("end 1");
    up1.discard();

    // Repeat at same (mut_gen, shadow_gen=0) hits the CPU cache.
    let cmd2 = create_open_cmd();
    let up2 = owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("up2");
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd2).expect("end 2");
    up2.discard();

    // Creating a shadow advances shadow_generation WITHOUT bumping BufferAddressRegistry.
    let mut_gen_before = reg.mutation_generation();
    let shadow_res = shadow_arena.ensure_shadow(slab_buf).expect("ensure shadow");
    assert_eq!(reg.mutation_generation(), mut_gen_before);
    let shadow_gen_after = owner.active_shadow_generation();
    assert!(
        shadow_gen_after > 0,
        "expected shadow generation bump, got {shadow_gen_after} ({shadow_res:?})"
    );

    let cmd3 = create_open_cmd();
    let up3 = owner
        .sync_snapshot_with_copy(cmd3, CommandListKind::Compute)
        .expect("up3");
    assert_eq!(up3.binding.shadow_generation, shadow_gen_after);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 2,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd3).expect("end 3");
    up3.discard();

    // Toggling mode back to Off returns shadow_generation to 0 and invalidates the cache.
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::Off);
    assert_eq!(owner.active_shadow_generation(), 0);
    let cmd4 = create_open_cmd();
    let up4 = owner
        .sync_snapshot_with_copy(cmd4, CommandListKind::Compute)
        .expect("up4");
    assert_eq!(up4.binding.shadow_generation, 0);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 3,
            repeat_generation: 1,
        }
    );
    host.end_command_list(cmd4).expect("end 4");
    up4.discard();

    for cmd in [cmd1, cmd2, cmd3, cmd4] {
        host.destroy_command_list(cmd);
    }
}

#[test]
fn va_table_snapshot_cache_recovers_after_leader_panic() {
    let host = Arc::new(VaTestHost::new(256 * 1024 * 1024, true));
    let reg = Arc::new(BufferAddressRegistry::default());
    let reaper = Arc::new(DeferredBufferReaper::new_detached());
    let owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&reg),
        reaper,
    ));

    let (buf1, _) = host.alloc_real(4096);
    reg.insert(0x1000_0000, 4096, buf1);

    let panic_once = Arc::new(AtomicBool::new(true));
    let panic_once_c = Arc::clone(&panic_once);
    owner.set_build_hook_for_test(Some(Arc::new(move || {
        if panic_once_c.swap(false, Ordering::SeqCst) {
            panic!("synthetic snapshot build panic");
        }
    })));

    let cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host.begin_command_list(cmd).expect("begin");

    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = owner.sync_snapshot_with_copy(cmd, CommandListKind::Compute);
    }));
    assert!(panic_res.is_err());

    // Subsequent caller must not deadlock and must build successfully once.
    let up = owner
        .sync_snapshot_with_copy(cmd, CommandListKind::Compute)
        .expect("recovery copy");
    assert!(up.uploaded_new_version);
    assert_eq!(up.binding.header.entry_count, 1);
    assert_eq!(
        owner.build_counts(),
        VaTableBuildCounts {
            total: 1,
            repeat_generation: 0,
        }
    );
    host.end_command_list(cmd).expect("end");
    up.commit_after_submit();
    owner.set_build_hook_for_test(None);
    host.destroy_command_list(cmd);
}
