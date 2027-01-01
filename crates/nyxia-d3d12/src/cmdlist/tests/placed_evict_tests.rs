//! Regression tests for live placed buffers (`buffer-uma-alias` across all three creation paths
//! and `PlacedExternalImport::Evictable`) when backing `MEM_PHYSICAL` pages are evicted and either
//! unmapped or remapped to new pages while the placed `ID3D12Resource` remains live.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass, ResourceState,
    TextureDesc, TextureDimension, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use super::pipeline_wait_tests::{Limited, held_compute};
use super::{
    cmd_copy_buffer_region, cmd_copy_resource, cmd_copy_texture_region, cmd_resource_barrier,
    cmd_set_compute_root_signature, cmd_set_pipeline_state, xbox_cmdlist_ext_slot_146,
};
use crate::cmdlist::copy::cmd_clear_unordered_access_view_uint;
use crate::cmdlist::indirect::cmd_execute_indirect;
use crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline;
use crate::cmdlist::uma::{ShadowEvictTarget, UmaAutoImporter};
use crate::cmdlist::{cmd_close, cmd_reset};
use crate::com::{ComPtr, E_FAIL, IID_ID3D12DESCRIPTOR_HEAP, S_OK};
use crate::command_signature::{
    IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
};
use crate::device::{
    DeviceOrigin, ID3D12Device, create_device_with_callbacks_and_origin_and_rebar,
    dev_xbox_create_placed_resource_x,
};
use crate::enhanced_barriers::{
    D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_GROUP,
    D3D12_BARRIER_GROUP_UNION, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_TEXTURE_BARRIER,
};
use crate::exports::{
    BackingAlias, BackingAliasResolver, GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation,
    VirtualAllocationQueryCallback,
};
use crate::heap::ID3D12DescriptorHeap;
use crate::pipeline::new_compute_pipeline;
use crate::queue::ScratchBufferReaper;
use crate::resource::{
    ID3D12Resource, ResourceHandle, new_resource, snapshot_evicted_buffer_refusals,
};
use crate::root_sig::{NyrsRootSignature, new_root_signature};
use crate::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_BARRIER_UNION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_TRANSITION_BARRIER,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_UNION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
};

const ALIGN: usize = 64 * 1024;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_NOACCESS: u32 = 0x01;

/// `MockHost` wrapper auditing that no destroyed `BufferId` is ever passed back to `HostGpu`
/// after slab or placed-import eviction, while recording copies, barriers, descriptors, and
/// indirect compute dispatches.
struct EvictionAuditHost {
    inner: MockHost,
    features: Features,
    destroyed: Mutex<HashSet<BufferId>>,
    destroyed_uses: AtomicUsize,
    imported_ptrs: Mutex<HashMap<BufferId, usize>>,
    buffer_copies: Mutex<Vec<BufferCopy>>,
    barriers: Mutex<Vec<Barrier>>,
    indirect_dispatches: Mutex<Vec<GpuAddress>>,
    descriptor_writes: Mutex<Vec<Descriptor>>,
    texture_copy_sources: Mutex<Vec<BufferId>>,
}

impl EvictionAuditHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.indirect_draws = true;
        features.indirect_dispatch_multi = true;
        features.indirect_dispatch_count = true;
        Self {
            inner,
            features,
            destroyed: Mutex::new(HashSet::new()),
            destroyed_uses: AtomicUsize::new(0),
            imported_ptrs: Mutex::new(HashMap::new()),
            buffer_copies: Mutex::new(Vec::new()),
            barriers: Mutex::new(Vec::new()),
            indirect_dispatches: Mutex::new(Vec::new()),
            descriptor_writes: Mutex::new(Vec::new()),
            texture_copy_sources: Mutex::new(Vec::new()),
        }
    }

    fn note_buf_use(&self, id: BufferId) {
        if self
            .destroyed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&id)
        {
            self.destroyed_uses.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn was_destroyed(&self, id: BufferId) -> bool {
        self.destroyed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&id)
    }

    fn destroyed_uses(&self) -> usize {
        self.destroyed_uses.load(Ordering::Acquire)
    }

    fn imported_ptr(&self, id: BufferId) -> Option<usize> {
        self.imported_ptrs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&id)
            .copied()
    }

    fn take_copies(&self) -> Vec<BufferCopy> {
        std::mem::take(&mut *self.buffer_copies.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn take_barriers(&self) -> Vec<Barrier> {
        std::mem::take(&mut *self.barriers.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn take_indirect_dispatches(&self) -> Vec<GpuAddress> {
        std::mem::take(
            &mut *self
                .indirect_dispatches
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        )
    }

    fn take_descriptor_writes(&self) -> Vec<Descriptor> {
        std::mem::take(
            &mut *self
                .descriptor_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        )
    }
}

impl HostGpu for EvictionAuditHost {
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
        Some(ALIGN as u64)
    }
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let id = self.inner.create_buffer(desc)?;
        self.imported_ptrs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, host_ptr);
        Ok(id)
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.destroyed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id);
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.note_buf_use(id);
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.note_buf_use(id);
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.note_buf_use(id);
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
        self.descriptor_writes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(descriptors);
        self.inner.write_descriptors(heap, first, descriptors)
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
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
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
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn global_barriers(
        &self,
        _: CommandListId,
        _: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        Ok(())
    }
    fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        for b in barriers {
            if let BarrierTarget::Buffer(buf_id) = b.target {
                self.note_buf_use(buf_id);
            }
        }
        self.barriers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(barriers);
        self.inner.barriers(id, barriers)
    }
    fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.note_buf_use(copy.src.buffer);
        self.note_buf_use(copy.dst_buffer);
        self.buffer_copies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(*copy);
        self.inner.copy_buffer(id, copy)
    }
    fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(id, copy)
    }
    fn copy_buffer_to_texture(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        self.note_buf_use(copy.buffer);
        self.texture_copy_sources
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(copy.buffer);
        self.inner.copy_buffer_to_texture(id, copy)
    }
    fn copy_texture_to_buffer(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        self.note_buf_use(copy.buffer);
        self.inner.copy_texture_to_buffer(id, copy)
    }
    fn clear_render_target(
        &self,
        id: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(id, view, color)
    }
    fn clear_depth_stencil(
        &self,
        id: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(id, view, depth, stencil)
    }
    fn begin_render_pass(&self, id: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(id, desc)
    }
    fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(id)
    }
    fn set_viewports(&self, id: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(id, vps)
    }
    fn set_scissors(&self, id: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(id, scs)
    }
    fn bind_graphics_pipeline(&self, id: CommandListId, pipe: GraphicsPipelineId) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(id, pipe)
    }
    fn bind_compute_pipeline(&self, id: CommandListId, pipe: ComputePipelineId) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(id, pipe)
    }
    fn set_root_constants(&self, id: CommandListId, constants: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(id, constants)
    }
    fn set_root_descriptor(&self, id: CommandListId, descriptor: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(id, descriptor)
    }
    fn set_descriptor_table(&self, id: CommandListId, table: DescriptorTable<'_>) -> GpuResult<()> {
        self.inner.set_descriptor_table(id, table)
    }
    fn set_vertex_buffers(
        &self,
        id: CommandListId,
        slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(id, slot, views)
    }
    fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(id, view)
    }
    fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(id, args)
    }
    fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(id, args)
    }
    fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(id, args)
    }
    fn dispatch_indirect(&self, _id: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.indirect_dispatches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(address);
        Ok(())
    }
    fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(value)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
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
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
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
}

struct LivePin(Arc<AtomicUsize>);
impl Drop for LivePin {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
impl GuestMemoryPin for LivePin {}

struct SpaceState {
    pool_a_mapped: bool,
    pool_b_mapped: bool,
    alias_target: Option<usize>,
}

struct SpacePinner {
    pool_a: usize,
    pool_b: usize,
    state: Arc<Mutex<SpaceState>>,
    live_pins: Arc<AtomicUsize>,
}

impl GuestMemoryPinner for SpacePinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        let end = addr.checked_add(size)?;
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let ok = (st.pool_a_mapped && addr >= self.pool_a && end <= self.pool_a + ALIGN)
            || (st.pool_b_mapped && addr >= self.pool_b && end <= self.pool_b + ALIGN);
        if !ok {
            return None;
        }
        self.live_pins.fetch_add(1, Ordering::AcqRel);
        Some(Box::new(LivePin(Arc::clone(&self.live_pins))))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlacedKind {
    /// Review path 1: `UpdatePageMappingsX` contiguous alias `alias_va -> pool_a`.
    ContiguousAlias,
    /// Review path 2: static `MEM_PHYSICAL` reusing an existing `touches_physical` UMA slab.
    ExistingPhysicalSlab,
    /// Review path 3: unaligned static `MEM_PHYSICAL` importing a `touches_physical` UMA slab.
    UnalignedStaticPhysical,
    /// Path 4: aligned static `MEM_PHYSICAL` `PlacedExternalImport::Evictable`.
    EvictableDirectImport,
}

struct EvictHarness {
    host: Arc<EvictionAuditHost>,
    dev: ComPtr<ID3D12Device>,
    cl: ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
    dst_res: ComPtr<ID3D12Resource>,
    sig_dispatch: ComPtr<crate::command_signature::ID3D12CommandSignature>,
    rs: ComPtr<crate::root_sig::ID3D12RootSignature>,
    cs_pso: ComPtr<crate::pipeline::ID3D12PipelineState>,
    heap: ComPtr<ID3D12DescriptorHeap>,
    pool_a: usize,
    pool_b: usize,
    alias_va: usize,
    state: Arc<Mutex<SpaceState>>,
    live_pins: Arc<AtomicUsize>,
    _backing: Vec<u8>,
}

impl EvictHarness {
    fn new() -> Self {
        // Reserve three non-overlapping 64 KiB-aligned regions separated by 64 KiB gaps so
        // adjacent pages never coalesce into one UMA window.
        let mut backing = vec![0u8; 7 * ALIGN];
        let base = (backing.as_ptr() as usize).next_multiple_of(ALIGN);
        let pool_a = base;
        let pool_b = base + 2 * ALIGN;
        let alias_va = base + 4 * ALIGN;
        let off_a = pool_a - backing.as_ptr() as usize;
        let off_b = pool_b - backing.as_ptr() as usize;
        backing[off_a..off_a + ALIGN].fill(0xA5);
        backing[off_b..off_b + ALIGN].fill(0x5A);

        let state = Arc::new(Mutex::new(SpaceState {
            pool_a_mapped: true,
            pool_b_mapped: true,
            alias_target: Some(pool_a),
        }));
        let live_pins = Arc::new(AtomicUsize::new(0));

        let query_state = Arc::clone(&state);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
            let st = query_state.lock().unwrap_or_else(|p| p.into_inner());
            if (pool_a..pool_a + ALIGN).contains(&addr) {
                return Some(GuestVirtualAllocation {
                    allocation_base: pool_a,
                    allocation_size: ALIGN,
                    region_base: pool_a,
                    region_size: ALIGN,
                    committed: st.pool_a_mapped,
                    protection: if st.pool_a_mapped {
                        PAGE_READWRITE
                    } else {
                        PAGE_NOACCESS
                    },
                    is_physical: true,
                });
            }
            if (pool_b..pool_b + ALIGN).contains(&addr) {
                return Some(GuestVirtualAllocation {
                    allocation_base: pool_b,
                    allocation_size: ALIGN,
                    region_base: pool_b,
                    region_size: ALIGN,
                    committed: st.pool_b_mapped,
                    protection: if st.pool_b_mapped {
                        PAGE_READWRITE
                    } else {
                        PAGE_NOACCESS
                    },
                    is_physical: true,
                });
            }
            if (alias_va..alias_va + ALIGN).contains(&addr) {
                return Some(GuestVirtualAllocation {
                    allocation_base: alias_va,
                    allocation_size: ALIGN,
                    region_base: alias_va,
                    region_size: ALIGN,
                    committed: false,
                    protection: PAGE_NOACCESS,
                    is_physical: true,
                });
            }
            None
        });

        let alias_state = Arc::clone(&state);
        let alias_resolver: BackingAliasResolver = Arc::new(move |va: u64, size: u64| {
            let end = va.saturating_add(size);
            let a_start = alias_va as u64;
            let a_end = (alias_va + ALIGN) as u64;
            if va >= a_start && end <= a_end {
                let st = alias_state.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(target) = st.alias_target {
                    return BackingAlias::ContiguousBacking {
                        backing_va: (target as u64) + (va - a_start),
                    };
                }
            }
            BackingAlias::NotAliased
        });

        let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SpacePinner {
            pool_a,
            pool_b,
            state: Arc::clone(&state),
            live_pins: Arc::clone(&live_pins),
        });

        let host = Arc::new(EvictionAuditHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device_with_callbacks_and_origin_and_rebar(
            Arc::clone(&host_dyn),
            None,
            Some(query),
            None,
            None,
            Some(pinner),
            None,
            None,
            Some(alias_resolver),
            None,
            None,
            DeviceOrigin::Xbox,
        );

        let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host_dyn),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            None,
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox command list");

        let dst_buf = host_dyn
            .create_buffer(
                &BufferDesc::new(
                    ALIGN as u64,
                    BufferUsage {
                        copy_dest: true,
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .expect("dst buffer");
        let dst_res = new_resource(
            Arc::clone(&host_dyn),
            ResourceHandle::Buffer(dst_buf),
            make_buf_desc(ALIGN as u64),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &dev.state.upload_tracker,
        );

        let rs_meta = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host_dyn).expect("rs");
        let rs = new_root_signature(
            Arc::clone(&host_dyn),
            rs_id,
            rs_meta.parameters,
            rs_meta.static_samplers,
        );
        let cs_id = host_dyn
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203]),
                    "main",
                ),
            ))
            .expect("cs pipeline");
        let cs_pso = new_compute_pipeline(Arc::clone(&host_dyn), cs_id);
        let sig_dispatch = new_command_signature(
            dev.clone(),
            ValidatedCommandSignature {
                byte_stride: 12,
                node_mask: 0,
                arguments: vec![IndirectArgumentDesc::Dispatch],
                root_signature: None,
            },
        );

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid device, heap desc, IID, and output pointer.
        let hr = unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev.as_void_ptr(),
                &heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        // SAFETY: `create_descriptor_heap` returned a fresh live `ID3D12DescriptorHeap`.
        let heap = unsafe { ComPtr::<ID3D12DescriptorHeap>::from_raw_owned(heap_ptr.cast()) };

        Self {
            host,
            dev,
            cl,
            dst_res,
            sig_dispatch,
            rs,
            cs_pso,
            heap,
            pool_a,
            pool_b,
            alias_va,
            state,
            live_pins,
            _backing: backing,
        }
    }

    fn new_cmdlist(&self) -> ComPtr<crate::cmdlist::ID3D12GraphicsCommandList> {
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&self.host) as Arc<dyn HostGpu>;
        new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            host_dyn,
            Arc::clone(&self.dev.state.descriptors),
            Arc::clone(&self.dev.state.buffer_addrs),
            Arc::clone(&self.dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&self.dev.state.uma_importer)),
            None,
            Arc::clone(&self.dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&self.dev.state.device_timeline)),
            Some(Arc::clone(&self.dev.state.va_table)),
            Arc::clone(&self.dev.state.rt_control),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("fresh xbox command list")
    }

    fn create_placed(&self, kind: PlacedKind) -> (ComPtr<ID3D12Resource>, BufferId, u64) {
        let (va, size, expected_offset) = match kind {
            PlacedKind::ContiguousAlias => (self.alias_va, 4096u64, 0u64),
            PlacedKind::ExistingPhysicalSlab => {
                // Pre-populate a `touches_physical` UMA slab over `pool_a`.
                self.dev
                    .state
                    .uma_importer
                    .resolve_or_auto_import_buffer(self.pool_a as u64, 128)
                    .expect("pre-import physical slab");
                (self.pool_a, 4096u64, 0u64)
            }
            PlacedKind::UnalignedStaticPhysical => (self.pool_a + 256, 4096u64, 256u64),
            PlacedKind::EvictableDirectImport => (self.pool_a, ALIGN as u64, 0u64),
        };
        let desc = make_buf_desc(size);
        let mut out_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid Xbox device, resource descriptor, and output pointer.
        let hr = unsafe {
            dev_xbox_create_placed_resource_x(
                self.dev.as_void_ptr(),
                va,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                0,
                (&mut out_ptr as *mut *mut c_void) as usize,
                0,
                0,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK, "CreatePlacedResourceX failed for {kind:?}");
        assert!(!out_ptr.is_null());
        // SAFETY: `CreatePlacedResourceX` returned a fresh live `ID3D12Resource`.
        let res = unsafe { ComPtr::<ID3D12Resource>::from_raw_owned(out_ptr.cast()) };
        assert!(
            res.state.inner.has_dynamic_import(),
            "{kind:?} must carry dynamic eviction tracking"
        );
        match kind {
            PlacedKind::EvictableDirectImport => {
                assert!(res.state.inner.has_evictable_import());
            }
            PlacedKind::ContiguousAlias
            | PlacedKind::ExistingPhysicalSlab
            | PlacedKind::UnalignedStaticPhysical => {
                assert!(!res.state.inner.has_evictable_import());
            }
        }
        let initial = res
            .state
            .inner
            .current_live_buffer_no_import()
            .expect("initial live host buffer");
        assert_eq!(initial.host_offset, expected_offset);
        (res, initial.buf_id, expected_offset)
    }

    fn evict_pool(&self, pool: usize) -> Vec<(u64, u64)> {
        let releaser = self.dev.state.uma_importer.pin_releaser();
        releaser(
            &[(pool as u64, (pool + ALIGN) as u64)],
            crate::exports::PinReleaseScope::PhysicalOnly,
        )
    }

    fn evict_pool_a(&self) -> Vec<(u64, u64)> {
        self.evict_pool(self.pool_a)
    }

    fn unmap_pool_a(&self) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.pool_a_mapped = false;
        st.alias_target = None;
    }

    fn remap_to_pool(&self, kind: PlacedKind, next_pool: usize, pattern: u8) {
        // SAFETY: `next_pool..next_pool + ALIGN` belongs to `self._backing` and holds no import
        // pin after eviction of the active pool.
        unsafe {
            std::ptr::write_bytes(next_pool as *mut u8, pattern, ALIGN);
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match kind {
            PlacedKind::ContiguousAlias => {
                st.pool_a_mapped = next_pool == self.pool_a;
                st.pool_b_mapped = next_pool == self.pool_b;
                st.alias_target = Some(next_pool);
            }
            PlacedKind::ExistingPhysicalSlab
            | PlacedKind::UnalignedStaticPhysical
            | PlacedKind::EvictableDirectImport => {
                st.pool_a_mapped = true;
            }
        }
    }

    fn map_resource(&self, res: &ComPtr<ID3D12Resource>) -> (i32, *mut c_void) {
        let sentinel = 0xDEADusize as *mut c_void;
        let mut mapped = sentinel;
        // SAFETY: Valid live `ID3D12Resource` and writable `mapped` output pointer.
        let hr = unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped) };
        (hr, mapped)
    }

    fn unmap_resource(&self, res: &ComPtr<ID3D12Resource>) {
        // SAFETY: Valid live `ID3D12Resource`.
        unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };
    }

    fn copy_from_placed_on(
        &self,
        cl: &ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
        res: &ComPtr<ID3D12Resource>,
    ) {
        // SAFETY: Valid live command list and resources.
        unsafe {
            cmd_copy_buffer_region(
                cl.as_void_ptr(),
                self.dst_res.as_void_ptr(),
                0,
                res.as_void_ptr(),
                0,
                64,
            );
        }
    }

    fn copy_from_placed(&self, res: &ComPtr<ID3D12Resource>) {
        self.copy_from_placed_on(&self.cl, res);
    }

    fn indirect_dispatch_from_placed_on(
        &self,
        cl: &ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
        res: &ComPtr<ID3D12Resource>,
    ) {
        // Bound here, not when the list is made: a recorded call pins the list's epoch, and an
        // import that an open list may use is not destroyed at once.
        // SAFETY: Valid live command list, pipeline, dispatch command signature, and buffer.
        unsafe {
            cmd_set_compute_root_signature(cl.as_void_ptr(), self.rs.as_void_ptr());
            cmd_set_pipeline_state(cl.as_void_ptr(), self.cs_pso.as_void_ptr());
            cmd_execute_indirect(
                cl.as_void_ptr(),
                self.sig_dispatch.as_void_ptr(),
                1,
                res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
    }

    fn indirect_dispatch_from_placed(&self, res: &ComPtr<ID3D12Resource>) {
        self.indirect_dispatch_from_placed_on(&self.cl, res);
    }

    fn create_srv_for_placed(&self, res: &ComPtr<ID3D12Resource>) {
        // SAFETY: Valid live descriptor heap and device.
        let cpu_handle = unsafe { ((*self.heap.vtbl).get_cpu_handle)(self.heap.as_void_ptr()) };
        // SAFETY: Valid live device, resource, and CPU descriptor handle.
        unsafe {
            ((*self.dev.vtbl).create_shader_resource_view)(
                self.dev.as_void_ptr(),
                res.as_void_ptr(),
                std::ptr::null(),
                cpu_handle,
            );
        }
    }

    fn transition_barrier_for_placed_on(
        &self,
        cl: &ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
        res: &ComPtr<ID3D12Resource>,
    ) {
        let barrier = D3D12_RESOURCE_BARRIER {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource: res.as_void_ptr(),
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
                },
            },
        };
        // SAFETY: Valid live command list and 1-element barrier pointer.
        unsafe { cmd_resource_barrier(cl.as_void_ptr(), 1, &barrier) };
    }

    fn transition_barrier_for_placed(&self, res: &ComPtr<ID3D12Resource>) {
        self.transition_barrier_for_placed_on(&self.cl, res);
    }
}

fn make_buf_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    }
}

fn assert_unmapped_after_eviction_refuses_all_uses(kind: PlacedKind) {
    let h = EvictHarness::new();
    let (res, old_buf_id, _expected_off) = h.create_placed(kind);
    assert_eq!(h.live_pins.load(Ordering::Acquire), 1);

    let evicted = h.evict_pool_a();
    assert_eq!(evicted, vec![(h.pool_a as u64, ALIGN as u64)]);
    assert!(h.host.was_destroyed(old_buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    h.unmap_pool_a();
    let global_before = snapshot_evicted_buffer_refusals();

    // 1. Map must fail closed with E_FAIL and leave *pp_data untouched (never S_OK to unmapped VA).
    let (hr, mapped) = h.map_resource(&res);
    assert_eq!(hr, E_FAIL, "{kind:?}: Map must refuse unmapped memory");
    assert_eq!(mapped, 0xDEADusize as *mut c_void);

    // 2. CopyBufferRegion must refuse without passing destroyed `old_buf_id` to HostGpu.
    h.copy_from_placed(&res);
    assert!(
        h.host.take_copies().is_empty(),
        "{kind:?}: CopyBufferRegion must not emit a copy after unmap"
    );
    let holds_epoch = |cl: &ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>| {
        let rec = cl.state.recording.lock().unwrap();
        rec.recording_epoch.is_some()
    };
    assert!(
        !holds_epoch(&h.cl),
        "{kind:?}: a refused copy on an empty list must not hold up later mappings"
    );

    // 3. ExecuteIndirect (compute dispatch) must refuse without touching destroyed `old_buf_id`.
    h.indirect_dispatch_from_placed(&res);
    assert!(
        h.host.take_indirect_dispatches().is_empty(),
        "{kind:?}: ExecuteIndirect must not emit dispatch_indirect after unmap"
    );

    // 4. CreateShaderResourceView and ResourceBarrier must refuse cleanly too.
    h.create_srv_for_placed(&res);
    assert!(
        h.host.take_descriptor_writes().is_empty(),
        "{kind:?}: CreateShaderResourceView must not write a descriptor after unmap"
    );
    let empty = h.new_cmdlist();
    h.transition_barrier_for_placed_on(&empty, &res);
    assert!(
        h.host.take_barriers().is_empty(),
        "{kind:?}: ResourceBarrier must not emit a barrier after unmap"
    );
    assert!(
        !holds_epoch(&empty),
        "{kind:?}: a refused barrier on an empty list must not hold up later mappings"
    );

    assert_eq!(
        h.host.destroyed_uses(),
        0,
        "{kind:?}: destroyed BufferId must never reach HostGpu"
    );
    assert_eq!(res.state.inner.evicted_refusal_count(), 5);
    let global_after = snapshot_evicted_buffer_refusals();
    assert!(
        global_after.unmapped_or_uncommitted >= global_before.unmapped_or_uncommitted + 5,
        "{kind:?}: global unmapped_or_uncommitted refusal counter must advance"
    );
}

fn assert_remapped_after_eviction_reacquires_for_all_uses(kind: PlacedKind) {
    let h = EvictHarness::new();
    let (res, old_buf_id, expected_off) = h.create_placed(kind);
    assert_eq!(h.live_pins.load(Ordering::Acquire), 1);

    let next_pool_for = |cur_pool: usize| -> usize {
        if kind == PlacedKind::ContiguousAlias {
            if cur_pool == h.pool_a {
                h.pool_b
            } else {
                h.pool_a
            }
        } else {
            h.pool_a
        }
    };

    // 1. Evict #1 + remap, then `Map` as the first post-eviction use.
    let mut active_pool = h.pool_a;
    assert_eq!(
        h.evict_pool(active_pool),
        vec![(active_pool as u64, ALIGN as u64)]
    );
    assert!(h.host.was_destroyed(old_buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    active_pool = next_pool_for(active_pool);
    h.remap_to_pool(kind, active_pool, 0x5A);

    let (hr, mapped) = h.map_resource(&res);
    assert_eq!(hr, S_OK, "{kind:?}: Map must succeed after remap");
    let expected_map_addr = active_pool + expected_off as usize;
    assert_eq!(
        mapped as usize, expected_map_addr,
        "{kind:?}: Map pointer must point to the newly mapped memory"
    );
    // SAFETY: `mapped` points into live pinned backing memory in `h._backing`.
    assert_eq!(
        unsafe { std::ptr::read_volatile(mapped as *const u8) },
        0x5A
    );
    h.unmap_resource(&res);

    let buf_after_map = res
        .state
        .inner
        .current_live_buffer_no_import()
        .expect("reacquired live host buffer after Map");
    assert_ne!(buf_after_map.buf_id, old_buf_id);
    assert_eq!(buf_after_map.host_offset, expected_off);
    assert_eq!(h.host.imported_ptr(buf_after_map.buf_id), Some(active_pool));

    // 2. Evict #2 + remap, then `CopyBufferRegion` as the first post-eviction use.
    assert_eq!(
        h.evict_pool(active_pool),
        vec![(active_pool as u64, ALIGN as u64)]
    );
    assert!(h.host.was_destroyed(buf_after_map.buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    active_pool = next_pool_for(active_pool);
    h.remap_to_pool(kind, active_pool, 0x6B);

    let cl_copy = h.new_cmdlist();
    h.copy_from_placed_on(&cl_copy, &res);
    let copies = h.host.take_copies();
    assert_eq!(copies.len(), 1, "{kind:?}: CopyBufferRegion must succeed");
    let buf_after_copy = res
        .state
        .inner
        .current_live_buffer_no_import()
        .expect("reacquired live host buffer after CopyBufferRegion");
    assert_ne!(buf_after_copy.buf_id, buf_after_map.buf_id);
    assert_eq!(copies[0].src.buffer, buf_after_copy.buf_id);
    assert_eq!(copies[0].src.offset, expected_off);
    assert_eq!(
        h.host.imported_ptr(buf_after_copy.buf_id),
        Some(active_pool)
    );
    drop(cl_copy);

    // 3. Evict #3 + remap, then `ExecuteIndirect` (compute dispatch) as the first use.
    assert_eq!(
        h.evict_pool(active_pool),
        vec![(active_pool as u64, ALIGN as u64)]
    );
    assert!(h.host.was_destroyed(buf_after_copy.buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    active_pool = next_pool_for(active_pool);
    h.remap_to_pool(kind, active_pool, 0x7C);

    let cl_ind = h.new_cmdlist();
    h.indirect_dispatch_from_placed_on(&cl_ind, &res);
    let dispatches = h.host.take_indirect_dispatches();
    assert_eq!(
        dispatches.len(),
        1,
        "{kind:?}: ExecuteIndirect must emit dispatch_indirect with the live buffer"
    );
    let buf_after_ind = res
        .state
        .inner
        .current_live_buffer_no_import()
        .expect("reacquired live host buffer after ExecuteIndirect");
    assert_ne!(buf_after_ind.buf_id, buf_after_copy.buf_id);
    let expected_bda = h
        .host
        .buffer_address(buf_after_ind.buf_id)
        .expect("live bda")
        + expected_off;
    assert_eq!(dispatches[0], expected_bda);
    drop(cl_ind);

    // 4. Evict #4 + remap, then `CreateShaderResourceView` and `ResourceBarrier`.
    assert_eq!(
        h.evict_pool(active_pool),
        vec![(active_pool as u64, ALIGN as u64)]
    );
    assert!(h.host.was_destroyed(buf_after_ind.buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    active_pool = next_pool_for(active_pool);
    h.remap_to_pool(kind, active_pool, 0x8D);

    h.create_srv_for_placed(&res);
    let buf_after_srv = res
        .state
        .inner
        .current_live_buffer_no_import()
        .expect("reacquired live host buffer after SRV");
    assert_ne!(buf_after_srv.buf_id, buf_after_ind.buf_id);
    let srv_bda = h
        .host
        .buffer_address(buf_after_srv.buf_id)
        .expect("srv live bda")
        + expected_off;
    let writes = h.host.take_descriptor_writes();
    assert_eq!(writes.len(), 1, "{kind:?}: SRV write must succeed");
    match writes[0] {
        Descriptor::Buffer(bv) => assert_eq!(bv.address, srv_bda),
        other => panic!("{kind:?}: expected buffer descriptor, got {other:?}"),
    }

    // 5. Evict #5 + remap, then `ResourceBarrier` as the first post-eviction use.
    assert_eq!(
        h.evict_pool(active_pool),
        vec![(active_pool as u64, ALIGN as u64)]
    );
    assert!(h.host.was_destroyed(buf_after_srv.buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);

    active_pool = next_pool_for(active_pool);
    h.remap_to_pool(kind, active_pool, 0x9E);

    let cl_bar = h.new_cmdlist();
    h.transition_barrier_for_placed_on(&cl_bar, &res);
    let buf_after_bar = res
        .state
        .inner
        .current_live_buffer_no_import()
        .expect("reacquired live host buffer after barrier");
    assert_ne!(buf_after_bar.buf_id, buf_after_srv.buf_id);
    let barriers = h.host.take_barriers();
    assert_eq!(barriers.len(), 1, "{kind:?}: barrier must emit");
    assert_eq!(
        barriers[0].target,
        BarrierTarget::Buffer(buf_after_bar.buf_id)
    );
    drop(cl_bar);

    assert_eq!(
        h.host.destroyed_uses(),
        0,
        "{kind:?}: destroyed BufferId must never reach HostGpu"
    );
    assert_eq!(res.state.inner.evicted_refusal_count(), 0);
}

#[test]
fn placed_contiguous_alias_unmapped_and_remapped_after_eviction() {
    assert_unmapped_after_eviction_refuses_all_uses(PlacedKind::ContiguousAlias);
    assert_remapped_after_eviction_reacquires_for_all_uses(PlacedKind::ContiguousAlias);
}

#[test]
fn placed_existing_physical_slab_unmapped_and_remapped_after_eviction() {
    assert_unmapped_after_eviction_refuses_all_uses(PlacedKind::ExistingPhysicalSlab);
    assert_remapped_after_eviction_reacquires_for_all_uses(PlacedKind::ExistingPhysicalSlab);
}

#[test]
fn placed_unaligned_static_physical_unmapped_and_remapped_after_eviction() {
    assert_unmapped_after_eviction_refuses_all_uses(PlacedKind::UnalignedStaticPhysical);
    assert_remapped_after_eviction_reacquires_for_all_uses(PlacedKind::UnalignedStaticPhysical);
}

#[test]
fn placed_evictable_direct_import_unmapped_and_remapped_after_eviction() {
    assert_unmapped_after_eviction_refuses_all_uses(PlacedKind::EvictableDirectImport);
    assert_remapped_after_eviction_reacquires_for_all_uses(PlacedKind::EvictableDirectImport);
}

#[test]
fn an_enhanced_barrier_that_changes_nothing_pins_no_epoch() {
    let h = EvictHarness::new();
    let (res, ..) = h.create_placed(PlacedKind::ExistingPhysicalSlab);
    let barrier = D3D12_BUFFER_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_ALL,
        sync_after: D3D12_BARRIER_SYNC_ALL,
        access_before: D3D12_BARRIER_ACCESS_COMMON,
        access_after: D3D12_BARRIER_ACCESS_COMMON,
        p_resource: res.as_void_ptr(),
        offset: 0,
        size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        ty: D3D12_BARRIER_TYPE_BUFFER,
        num_barriers: 1,
        u: D3D12_BARRIER_GROUP_UNION {
            p_buffer_barriers: &barrier,
        },
    };
    // SAFETY: Valid live command list, and one group with one barrier on a live resource.
    let hr = unsafe {
        xbox_cmdlist_ext_slot_146(
            h.cl.as_void_ptr(),
            1,
            std::ptr::from_ref(&group) as usize,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(h.host.take_barriers().is_empty());
    let rec = h.cl.state.recording.lock().unwrap();
    assert!(rec.recording_epoch.is_none());
}

#[test]
fn open_cmdlist_epoch_defers_evicted_slab_destroy_while_new_uses_refuse_unmapped() {
    let h = EvictHarness::new();
    let (res, old_buf_id, _) = h.create_placed(PlacedKind::UnalignedStaticPhysical);

    // Record a copy on the open command list so it pins a recording epoch referencing `old_buf_id`.
    h.copy_from_placed(&res);
    let copies = h.host.take_copies();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].src.buffer, old_buf_id);

    // Evict while the command list is still open: `evicted` flips immediately, but `old_buf_id`
    // and its pin remain deferred on `DeferredBufferReaper` until the recording epoch finishes.
    let evicted = h.evict_pool_a();
    assert_eq!(evicted, vec![(h.pool_a as u64, ALIGN as u64)]);
    assert!(!h.host.was_destroyed(old_buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 1);

    // Meanwhile, once `pool_a` is marked uncommitted, a new `Map` must already refuse rather than
    // reusing the evicted slab.
    h.unmap_pool_a();
    let (hr, _) = h.map_resource(&res);
    assert_eq!(hr, E_FAIL);

    // Drop the open command list (releasing its recording epoch) and run the releaser again to
    // reap the deferred buffer and release the pin.
    let EvictHarness {
        host,
        dev,
        cl,
        pool_a,
        live_pins,
        _backing,
        ..
    } = h;
    drop(cl);
    let releaser = dev.state.uma_importer.pin_releaser();
    assert!(
        releaser(
            &[(pool_a as u64, (pool_a + ALIGN) as u64)],
            crate::exports::PinReleaseScope::PhysicalOnly,
        )
        .is_empty()
    );
    assert!(host.was_destroyed(old_buf_id));
    assert_eq!(live_pins.load(Ordering::Acquire), 0);
    assert_eq!(host.destroyed_uses(), 0);
    drop(res);
    drop(_backing);
}

#[test]
fn a_refused_barrier_beside_one_that_records_nothing_pins_no_epoch() {
    let h = EvictHarness::new();
    let (res, ..) = h.create_placed(PlacedKind::ExistingPhysicalSlab);
    h.evict_pool_a();
    h.unmap_pool_a();
    let transition = |resource: *mut c_void| D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        u: D3D12_RESOURCE_BARRIER_UNION {
            transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                resource,
                subresource: 0,
                state_before: D3D12_RESOURCE_STATE_COMMON,
                state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
        },
    };
    let barriers = [
        transition(res.as_void_ptr()),
        transition(std::ptr::null_mut()),
    ];
    let cl = h.new_cmdlist();
    // SAFETY: Valid live command list and two barriers.
    unsafe { cmd_resource_barrier(cl.as_void_ptr(), 2, barriers.as_ptr()) };
    assert!(h.host.take_barriers().is_empty());
    let holds_epoch = |cl: &ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>| {
        cl.state.recording.lock().unwrap().recording_epoch.is_some()
    };
    assert!(!holds_epoch(&cl));

    // A barrier that is recorded keeps it, also when a refused one follows.
    let global = D3D12_RESOURCE_BARRIER {
        ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        u: D3D12_RESOURCE_BARRIER_UNION {
            uav: D3D12_RESOURCE_UAV_BARRIER {
                resource: std::ptr::null_mut(),
            },
        },
    };
    let barriers = [global, transition(res.as_void_ptr())];
    // SAFETY: Valid live command list and two barriers.
    unsafe { cmd_resource_barrier(cl.as_void_ptr(), 2, barriers.as_ptr()) };
    assert!(holds_epoch(&cl));
}

#[test]
fn a_refused_enhanced_barrier_beside_a_texture_group_of_nothing_pins_no_epoch() {
    let h = EvictHarness::new();
    let (res, ..) = h.create_placed(PlacedKind::ExistingPhysicalSlab);
    h.evict_pool_a();
    h.unmap_pool_a();
    // SAFETY: Plain data; all zero names no resource.
    let texture: D3D12_TEXTURE_BARRIER = unsafe { std::mem::zeroed() };
    let buffer = D3D12_BUFFER_BARRIER {
        sync_before: D3D12_BARRIER_SYNC_ALL,
        sync_after: D3D12_BARRIER_SYNC_ALL,
        access_before: D3D12_BARRIER_ACCESS_COMMON,
        access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        p_resource: res.as_void_ptr(),
        offset: 0,
        size: u64::MAX,
    };
    let groups = [
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_TEXTURE,
            num_barriers: 1,
            u: D3D12_BARRIER_GROUP_UNION {
                p_texture_barriers: &texture,
            },
        },
        D3D12_BARRIER_GROUP {
            ty: D3D12_BARRIER_TYPE_BUFFER,
            num_barriers: 1,
            u: D3D12_BARRIER_GROUP_UNION {
                p_buffer_barriers: &buffer,
            },
        },
    ];
    let cl = h.new_cmdlist();
    // SAFETY: Valid live command list and two groups with one barrier each.
    let hr = unsafe { xbox_cmdlist_ext_slot_146(cl.as_void_ptr(), 2, groups.as_ptr() as usize, 0) };
    assert_eq!(hr, S_OK);
    assert!(h.host.take_barriers().is_empty());
    assert!(cl.state.recording.lock().unwrap().recording_epoch.is_none());
}

/// A buffer in device memory, as `new_resource` makes one.
fn device_buffer(h: &EvictHarness, size: u64) -> (ComPtr<ID3D12Resource>, BufferId) {
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&h.host) as Arc<dyn HostGpu>;
    let usage = BufferUsage {
        copy_dest: true,
        copy_source: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let id = host_dyn
        .create_buffer(&BufferDesc::new(size, usage).in_memory(MemoryClass::Device))
        .expect("device buffer");
    let address = host_dyn.buffer_address(id).expect("device address");
    let resource = new_resource(
        host_dyn,
        ResourceHandle::Buffer(id),
        make_buf_desc(size),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        address,
        &h.dev.state.upload_tracker,
    );
    (resource, id)
}

/// The CPU and GPU handles of the harness heap's first slot.
fn first_slot(h: &EvictHarness) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
    // SAFETY: Valid live descriptor heap.
    let cpu = unsafe { ((*h.heap.vtbl).get_cpu_handle)(h.heap.as_void_ptr()) };
    (cpu, crate::heap::encode_gpu_handle(h.heap.state.heap_id, 0))
}

/// A UAV of 16 words from byte 128 of `res`, in the harness heap's first slot.
fn create_uav(h: &EvictHarness, res: &ComPtr<ID3D12Resource>) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: 1,
        first_element_or_mip: 32,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    // SAFETY: Valid live device, resource, description and descriptor handle.
    unsafe {
        ((*h.dev.vtbl).create_unordered_access_view)(
            h.dev.as_void_ptr(),
            res.as_void_ptr(),
            std::ptr::null_mut(),
            &desc,
            first_slot(h).0,
        );
    }
}

fn clear_uav(h: &EvictHarness, res: &ComPtr<ID3D12Resource>) {
    let (cpu, gpu) = first_slot(h);
    let values = [7u32; 4];
    // SAFETY: Valid live list and resource, and handles of the harness heap.
    unsafe {
        cmd_clear_unordered_access_view_uint(
            h.cl.as_void_ptr(),
            gpu,
            cpu,
            res.as_void_ptr(),
            &values,
            0,
            std::ptr::null(),
        );
    }
}

fn close_list(h: &EvictHarness) {
    // SAFETY: Valid live command list.
    assert_eq!(unsafe { cmd_close(h.cl.as_void_ptr()) }, S_OK);
}

fn reset_list(list: *mut c_void) {
    let none = std::ptr::null_mut();
    // SAFETY: A live command list, reset without an allocator or a pipeline of its own.
    assert_eq!(unsafe { cmd_reset(list, none, none) }, S_OK);
}

/// What holds a released owner's import in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Busy {
    OpenList,
    GpuWork,
}

/// The second buffer lies inside the first, which has an import of its own, and is lent it. The
/// first is released while the import is in use, so no other import can be made there: the
/// second has to keep this one, for every kind of use.
fn assert_a_lent_import_outlives_its_owner(busy: Busy) {
    let h = EvictHarness::new();
    let (owner, buf_id, _) = h.create_placed(PlacedKind::EvictableDirectImport);
    let (lent, lent_buf, offset) = h.create_placed(PlacedKind::UnalignedStaticPhysical);
    assert_eq!((lent_buf, offset), (buf_id, 256), "{busy:?}: lent");
    // The first one is live and goes on using the import it no longer owns.
    let (hr, mapped) = h.map_resource(&owner);
    assert_eq!(
        (hr, mapped as usize),
        (S_OK, h.pool_a),
        "{busy:?}: owner's Map"
    );
    h.unmap_resource(&owner);
    h.copy_from_placed(&owner);
    let copies = h.host.take_copies();
    assert_eq!(copies.len(), 1, "{busy:?}: owner's copy");
    assert_eq!((copies[0].src.buffer, copies[0].src.offset), (buf_id, 0));
    close_list(&h);
    reset_list(h.cl.as_void_ptr());
    let fence = match busy {
        Busy::OpenList => {
            h.copy_from_placed(&owner);
            assert_eq!(h.host.take_copies().len(), 1);
            assert!(
                h.cl.state
                    .recording
                    .lock()
                    .unwrap()
                    .recording_epoch
                    .is_some()
            );
            None
        }
        Busy::GpuWork => {
            let gpu: Arc<dyn HostGpu> = h.host.clone();
            let fence = gpu.create_fence(0).expect("fence");
            let queue = Arc::new(ScratchBufferReaper::new(gpu, fence));
            h.dev.state.device_timeline.register_queue(&queue);
            queue.record_submitted(1);
            let running = h.dev.state.device_timeline.inflight_sample().tickets;
            assert_eq!(running, Some(1));
            Some((queue, fence))
        }
    };
    drop(owner);
    assert!(!h.host.was_destroyed(buf_id), "{busy:?}: in use");
    let address = (h.pool_a + 256) as u64;
    let listed = h.dev.state.buffer_addrs.resolve(address);
    assert_eq!(listed.map(|found| found.0), Some(buf_id), "{busy:?}");

    let (hr, mapped) = h.map_resource(&lent);
    assert_eq!((hr, mapped as u64), (S_OK, address), "{busy:?}: Map");
    h.unmap_resource(&lent);

    h.copy_from_placed(&lent);
    let copies = h.host.take_copies();
    assert_eq!(copies.len(), 1, "{busy:?}: CopyBufferRegion");
    assert_eq!((copies[0].src.buffer, copies[0].src.offset), (buf_id, 256));

    let (whole, _) = device_buffer(&h, 4096);
    // SAFETY: Valid live list and two buffers of one size.
    unsafe { cmd_copy_resource(h.cl.as_void_ptr(), whole.as_void_ptr(), lent.as_void_ptr()) };
    let copies = h.host.take_copies();
    assert_eq!(copies.len(), 1, "{busy:?}: CopyResource");
    assert_eq!(copies[0].src.buffer, buf_id);

    let texture_desc = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 4,
        height: 4,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        usage: TextureUsage {
            copy_dest: true,
            sampled: true,
            ..TextureUsage::NONE
        },
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let texture_id = h.host.create_texture(&texture_desc).expect("texture");
    let mut texture_rd = make_buf_desc(4);
    texture_rd.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texture_rd.height = 4;
    texture_rd.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let texture = new_resource(
        Arc::clone(&h.host) as Arc<dyn HostGpu>,
        ResourceHandle::Texture {
            id: texture_id,
            format: Format::R8G8B8A8Unorm,
        },
        texture_rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &h.dev.state.upload_tracker,
    );
    let into = D3D12_TEXTURE_COPY_LOCATION {
        resource: texture.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        resource: lent.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
        },
    };
    // SAFETY: Valid live list, and two locations that outlive the call.
    unsafe {
        cmd_copy_texture_region(h.cl.as_void_ptr(), &into, 0, 0, 0, &from, std::ptr::null());
    }
    assert_eq!(
        *h.host.texture_copy_sources.lock().unwrap(),
        vec![buf_id],
        "{busy:?}: CopyTextureRegion"
    );

    create_uav(&h, &lent);
    let writes = h.host.take_descriptor_writes();
    let bda = h.host.buffer_address(buf_id).expect("live") + 256;
    let [Descriptor::Buffer(view)] = writes[..] else {
        panic!("{busy:?}: CreateUnorderedAccessView wrote {writes:?}");
    };
    assert_eq!(view.address, bda + 128);
    // Upload memory has nothing to clear; it must still count as there.
    clear_uav(&h, &lent);

    h.transition_barrier_for_placed(&lent);
    let barriers = h.host.take_barriers();
    assert_eq!(barriers.len(), 1, "{busy:?}: ResourceBarrier");
    assert_eq!(barriers[0].target, BarrierTarget::Buffer(buf_id));

    h.indirect_dispatch_from_placed(&lent);
    assert_eq!(h.host.take_indirect_dispatches(), vec![bda], "{busy:?}");

    h.create_srv_for_placed(&lent);
    let writes = h.host.take_descriptor_writes();
    let [Descriptor::Buffer(view)] = writes[..] else {
        panic!("{busy:?}: CreateShaderResourceView wrote {writes:?}");
    };
    assert_eq!(view.address, bda);

    // Also place a UAV covering `bda + 128` in slot 1 so both `bda` and `bda + 128` are live in
    // the shader-visible descriptor heap at eviction time.
    let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: first_slot(&h).0.ptr + crate::heap::DESCRIPTOR_HANDLE_INCREMENT,
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: 1,
        first_element_or_mip: 32,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    // SAFETY: Valid live device, resource, description, and slot 1 CPU descriptor handle.
    unsafe {
        ((*h.dev.vtbl).create_unordered_access_view)(
            h.dev.as_void_ptr(),
            lent.as_void_ptr(),
            std::ptr::null_mut(),
            &uav_desc,
            slot1,
        );
    }
    let writes = h.host.take_descriptor_writes();
    let [Descriptor::Buffer(view1)] = writes[..] else {
        panic!("{busy:?}: slot 1 CreateUnorderedAccessView wrote {writes:?}");
    };
    assert_eq!(view1.address, bda + 128);

    assert_eq!(lent.state.inner.evicted_refusal_count(), 0, "{busy:?}");
    assert_eq!(h.host.destroyed_uses(), 0);
    assert!(!h.host.was_destroyed(buf_id));
    assert_eq!(h.live_pins.load(Ordering::Acquire), 1);

    // The title takes the memory back: the import goes once, when its users are done.
    close_list(&h);
    reset_list(h.cl.as_void_ptr());
    if let Some((_, fence)) = &fence {
        h.host.inner.signal_fence(*fence, 1).expect("signal");
    }
    assert_eq!(h.evict_pool_a(), vec![(h.pool_a as u64, ALIGN as u64)]);
    assert!(h.host.was_destroyed(buf_id), "{busy:?}: released");
    assert_eq!(h.live_pins.load(Ordering::Acquire), 0);
    assert!(h.dev.state.buffer_addrs.resolve(address).is_none());

    // Both shader-visible host descriptor heap slots previously holding `bda` and `bda + 128`
    // must be scrubbed to null and cannot be resurrected by `CopyDescriptors` or dirty re-sync.
    let null_desc = Descriptor::Buffer(gantry_host_api::descriptor::BufferView::raw(0, 0));
    let null_slot = crate::heap::CpuDescriptorSlot::Shader(null_desc);
    let scrub_writes = h.host.take_descriptor_writes();
    assert!(
        scrub_writes.contains(&null_desc),
        "{busy:?}: expected null descriptor scrub write after eviction, got {scrub_writes:?}"
    );
    {
        let slots = h.heap.state.entry.slots.read().unwrap();
        assert_eq!(slots[0], null_slot, "{busy:?}: slot 0 must be scrubbed");
        assert_eq!(slots[1], null_slot, "{busy:?}: slot 1 must be scrubbed");
    }
    assert!(
        h.heap
            .state
            .entry
            .buffer_bda_slots
            .read()
            .unwrap()
            .is_empty(),
        "{busy:?}: buffer_bda_slots must be cleared after eviction"
    );
    assert!(h.dev.state.descriptors.is_buffer_bda_dead(bda));
    assert!(h.dev.state.descriptors.is_buffer_bda_dead(bda + 128));
    assert!(h.dev.state.descriptors.sync_heap_range(
        &*h.host,
        &h.heap.state.entry,
        0,
        2,
        "post_evict_resync",
    ));
    {
        let slots = h.heap.state.entry.slots.read().unwrap();
        assert_eq!(
            slots[0], null_slot,
            "{busy:?}: resync must not resurrect slot 0"
        );
        assert_eq!(
            slots[1], null_slot,
            "{busy:?}: resync must not resurrect slot 1"
        );
    }
    let dst = crate::heap::new_test_heap_entry(&(Arc::clone(&h.host) as Arc<dyn HostGpu>), 2);
    h.dev.state.descriptors.insert(Arc::clone(&dst)).unwrap();
    // Seed a stale slot holding `bda + 128` in `dst` and copy into slot 0 to verify
    // `CopyDescriptors` masks dead BDAs instead of resurrecting them.
    dst.set_slot_tracked(
        1,
        crate::heap::CpuDescriptorSlot::Shader(Descriptor::Buffer(
            gantry_host_api::descriptor::BufferView::raw(bda + 128, 64),
        )),
    );
    let copy_chunk = vec![crate::device::descriptors::DescriptorCopyChunk {
        dst_entry: Arc::clone(&dst),
        dst_slot: 0,
        src_entry: Arc::clone(&dst),
        src_slot: 1,
        count: 1,
    }];
    assert!(crate::device::descriptors::copy_host_descriptor_chunks(
        &*h.host,
        &h.dev.state.descriptors,
        DeviceOrigin::Windows,
        &copy_chunk,
        1,
    ));
    assert_eq!(
        dst.slots.read().unwrap()[0],
        null_slot,
        "{busy:?}: CopyDescriptors must not resurrect dead BDA"
    );
}

#[test]
fn a_lent_import_outlives_its_owner_under_an_open_list() {
    assert_a_lent_import_outlives_its_owner(Busy::OpenList);
}

#[test]
fn a_lent_import_outlives_its_owner_while_gpu_work_runs() {
    assert_a_lent_import_outlives_its_owner(Busy::GpuWork);
}

/// Asks for the import again at the moment its shadow entries are told to go.
struct LendOnEvict {
    importer: Arc<UmaAutoImporter>,
    address: u64,
    /// The buffer that is going, and the one that is lent.
    seen: Mutex<Vec<(BufferId, Option<BufferId>)>>,
}

impl ShadowEvictTarget for LendOnEvict {
    fn evict_slab(&self, going: BufferId) {
        let lent = self.importer.resolve_or_import_slab_lease(self.address, 64);
        let lent = lent.ok().map(|lease| lease.buf_id);
        self.seen.lock().unwrap().push((going, lent));
    }
}

#[test]
fn an_import_that_goes_with_its_owner_is_lent_to_nobody_meanwhile() {
    let h = EvictHarness::new();
    let (owner, buf_id, _) = h.create_placed(PlacedKind::EvictableDirectImport);
    let address = (h.pool_a + 256) as u64;
    let other = Arc::new(LendOnEvict {
        importer: Arc::clone(&h.dev.state.uma_importer),
        address,
        seen: Mutex::new(Vec::new()),
    });
    let hook: Weak<dyn ShadowEvictTarget> = Arc::downgrade(&other) as _;
    h.dev.state.buffer_addrs.attach_shadow_evict_hook(hook);
    drop(owner);
    let seen = other.seen.lock().unwrap();
    assert!(!seen.is_empty(), "its shadow entries were told to go");
    for &(going, lent) in seen.iter() {
        assert_eq!(going, buf_id);
        assert_ne!(lent, Some(buf_id), "lent while it goes");
    }
    let listed = h.dev.state.buffer_addrs.resolve(address);
    assert_ne!(listed.map(|found| found.0), Some(buf_id));
}

#[test]
fn a_uav_clear_on_a_closed_list_records_nothing_after_a_reset() {
    let h = EvictHarness::new();
    let (res, _) = device_buffer(&h, ALIGN as u64);
    create_uav(&h, &res);
    let holds_epoch = || {
        h.cl.state
            .recording
            .lock()
            .unwrap()
            .recording_epoch
            .is_some()
    };
    close_list(&h);
    // Another thread's `Reset`, right after the clear has found the list closed.
    let list = h.cl.as_void_ptr();
    crate::cmdlist::epoch_pin::AFTER_CLOSED.set(Some(Box::new(move || reset_list(list))));
    clear_uav(&h, &res);
    assert!(
        crate::cmdlist::epoch_pin::AFTER_CLOSED.take().is_none(),
        "the reset came in"
    );
    assert!(!holds_epoch(), "nothing was recorded");
    clear_uav(&h, &res);
    assert!(holds_epoch(), "an open list takes the clear");
}

#[test]
fn a_uav_clear_asks_the_host_about_no_destroyed_buffer() {
    let h = EvictHarness::new();
    let (res, _) = device_buffer(&h, ALIGN as u64);
    create_uav(&h, &res);
    // As after an eviction: the view still names the buffer that was destroyed.
    let (_, gone) = device_buffer(&h, 4096);
    h.host.destroy_buffer(gone);
    let cpu = first_slot(&h).0;
    let resolved = h
        .dev
        .state
        .descriptors
        .resolve_cpu_handle(cpu)
        .expect("slot");
    let mut meta = resolved
        .entry
        .get_buffer_view_meta(resolved.slot)
        .expect("view");
    meta.slab_id = Some(gone);
    resolved
        .entry
        .set_buffer_view_meta(resolved.slot, Some(meta));
    clear_uav(&h, &res);
    assert!(
        h.cl.state
            .recording
            .lock()
            .unwrap()
            .recording_epoch
            .is_some(),
        "the clear was recorded"
    );
    assert_eq!(h.host.destroyed_uses(), 0);
}

/// The argument buffer of an indirect dispatch is given up while the call waits for its
/// pipeline. `remapped`: other memory takes its place, else nothing does.
fn assert_an_indirect_dispatch_looks_again_after_its_wait(remapped: bool) {
    let _limited = Limited::new(4_000_000);
    let h = EvictHarness::new();
    let (res, old_buf_id, offset) = h.create_placed(PlacedKind::ContiguousAlias);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&h.host) as Arc<dyn HostGpu>;
    let (pso, _template, release) = held_compute(&host_dyn, 4_100);
    let list = h.cl.as_void_ptr();
    // SAFETY: Valid live command list, root signature and pipeline.
    unsafe {
        cmd_set_compute_root_signature(list, h.rs.as_void_ptr());
        cmd_set_pipeline_state(list, pso.as_void_ptr());
    }
    h.host.take_indirect_dispatches();

    let releaser = h.dev.state.uma_importer.pin_releaser();
    let (host, state) = (Arc::clone(&h.host), Arc::clone(&h.state));
    let (pool_a, pool_b) = (h.pool_a, h.pool_b);
    let released_at_once = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&released_at_once);
    crate::cmdlist::recording::BEFORE_WAIT.set(Some(Box::new(move || {
        releaser(
            &[(pool_a as u64, (pool_a + ALIGN) as u64)],
            crate::exports::PinReleaseScope::PhysicalOnly,
        );
        *seen.lock().unwrap() = Some(host.was_destroyed(old_buf_id));
        {
            let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
            st.pool_a_mapped = false;
            st.alias_target = remapped.then_some(pool_b);
        }
        release.send(()).expect("compile thread");
    })));
    // SAFETY: Valid live command list, command signature and argument buffer.
    unsafe {
        cmd_execute_indirect(
            list,
            h.sig_dispatch.as_void_ptr(),
            1,
            res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    // Nothing was recorded that could name the buffer, so no epoch held it through the wait.
    assert_eq!(*released_at_once.lock().unwrap(), Some(true), "{remapped}");

    let dispatched = h.host.take_indirect_dispatches();
    if remapped {
        let now = res
            .state
            .inner
            .current_live_buffer_no_import()
            .expect("looked again");
        assert_ne!(now.buf_id, old_buf_id);
        assert_eq!(h.host.imported_ptr(now.buf_id), Some(pool_b));
        assert_eq!(now.host_offset, offset);
        let address = h.host.buffer_address(now.buf_id).expect("live") + offset;
        assert_eq!(dispatched, vec![address]);
    } else {
        assert!(dispatched.is_empty(), "{dispatched:?}");
        assert_eq!(res.state.inner.evicted_refusal_count(), 1);
    }
    assert_eq!(h.host.destroyed_uses(), 0);
}

#[test]
fn an_indirect_dispatch_uses_the_memory_mapped_after_its_wait() {
    assert_an_indirect_dispatch_looks_again_after_its_wait(true);
}

#[test]
fn an_indirect_dispatch_is_refused_when_its_arguments_went_away_during_its_wait() {
    assert_an_indirect_dispatch_looks_again_after_its_wait(false);
}

/// An `ExecuteIndirect` of `arguments`, read from a placed buffer, that leaves nothing in the
/// list: the memory can be taken back at once and not only when the list is done.
fn assert_a_skipped_indirect_call_holds_no_memory(
    arguments: Vec<IndirectArgumentDesc>,
    byte_stride: u32,
    compiling: bool,
) {
    let case = format!("{arguments:?}, compiling: {compiling}");
    let _limited = Limited::new(4_010_000);
    let h = EvictHarness::new();
    let (res, buf_id, _) = h.create_placed(PlacedKind::ContiguousAlias);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&h.host) as Arc<dyn HostGpu>;
    let list = h.cl.as_void_ptr();
    let held = compiling.then(|| held_compute(&host_dyn, 4_200));
    if let Some((pso, ..)) = &held {
        // SAFETY: Valid live command list, root signature and pipeline.
        unsafe {
            cmd_set_compute_root_signature(list, h.rs.as_void_ptr());
            cmd_set_pipeline_state(list, pso.as_void_ptr());
        }
    }
    let signature = new_command_signature(
        h.dev.clone(),
        ValidatedCommandSignature {
            byte_stride,
            node_mask: 0,
            arguments,
            root_signature: None,
        },
    );
    let recorded = || {
        let rec = h.cl.state.recording.lock().unwrap();
        (rec.segments.len(), rec.replay_op_len())
    };
    let before = recorded();
    // SAFETY: Valid live command list, command signature and argument buffer.
    unsafe {
        cmd_execute_indirect(
            list,
            signature.as_void_ptr(),
            1,
            res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert_eq!(recorded(), before, "{case}: nothing recorded");
    let epoch = h.cl.state.recording.lock().unwrap().recording_epoch;
    assert_eq!(epoch, None, "{case}");
    let releaser = h.dev.state.uma_importer.pin_releaser();
    releaser(
        &[(h.pool_a as u64, (h.pool_a + ALIGN) as u64)],
        crate::exports::PinReleaseScope::PhysicalOnly,
    );
    assert!(h.host.was_destroyed(buf_id), "{case}: given up at once");
    if let Some((_, _, release)) = held {
        release.send(()).expect("compile thread");
    }
}

#[test]
fn an_indirect_call_that_is_skipped_or_refused_holds_no_memory() {
    use IndirectArgumentDesc::{Dispatch, Draw, VertexBufferView};
    let check = assert_a_skipped_indirect_call_holds_no_memory;
    // Its pipeline is still compiling when the wait ends.
    check(vec![Dispatch], 12, true);
    // No pipeline at all.
    check(vec![Dispatch], 12, false);
    check(vec![Draw], 16, false);
    check(vec![VertexBufferView { slot: 0 }, Draw], 32, false);
}
