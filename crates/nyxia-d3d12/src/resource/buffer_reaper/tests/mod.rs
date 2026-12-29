mod tiled_upload_tests;

use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::RwLock;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::cmdlist::BufferAddressRegistry;
use crate::device::{TextureAddressRegistry, TextureVaEntry};
use crate::exports::{
    DirtyPagePoll, GuestAllocationOutcome, GuestResourceAllocator, GuestVirtualAllocation,
    VirtualAllocationQueryCallback, WatchedBufferMemory,
};
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DescriptorRegistry, HeapCpuBacking, HeapEntry,
    OwnedHeapBacking,
};
use crate::resource::{
    ActiveHostImportRegistry, DEFAULT_PENDING_TILED_BUDGET_BYTES, DeferredTextureReaper,
    LINEAR_COLD_STREAK_THRESHOLD, ResourceHandle, RetiredTexture, UploadTracker,
    XboxTextureGuestBacking, compute_xbox_texture_layout, new_resource_with_xbox_texture_backing,
    parse_upload_pending_budget_bytes,
};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_SAMPLE_DESC,
};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass,
    ResourceState as GpuResourceState, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedTexCopy {
    texture: TextureId,
    mip: u32,
    layer: u32,
    row_pitch: u32,
    slice_pitch: u32,
    bytes: Vec<u8>,
}

struct CountingHost {
    inner: MockHost,
    submits: AtomicUsize,
    wait_idles: AtomicUsize,
    wait_fences: AtomicUsize,
    fail_next_submit: AtomicBool,
    fail_wait_idle: AtomicBool,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    destroyed_textures: Mutex<Vec<TextureId>>,
    fence_overrides: Mutex<HashMap<FenceId, u64>>,
    hold_fence_at_override: AtomicBool,
    record_tex_copies: AtomicBool,
    recorded_tex_copies: Mutex<Vec<RecordedTexCopy>>,
}

impl CountingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            submits: AtomicUsize::new(0),
            wait_idles: AtomicUsize::new(0),
            wait_fences: AtomicUsize::new(0),
            fail_next_submit: AtomicBool::new(false),
            fail_wait_idle: AtomicBool::new(false),
            destroyed_buffers: Mutex::new(Vec::new()),
            destroyed_textures: Mutex::new(Vec::new()),
            fence_overrides: Mutex::new(HashMap::new()),
            hold_fence_at_override: AtomicBool::new(false),
            record_tex_copies: AtomicBool::new(false),
            recorded_tex_copies: Mutex::new(Vec::new()),
        }
    }

    fn take_recorded_tex_copies(&self) -> Vec<RecordedTexCopy> {
        std::mem::take(&mut *self.recorded_tex_copies.lock().unwrap())
    }

    fn advance_fence(&self, fence: FenceId, value: u64) {
        self.fence_overrides.lock().unwrap().insert(fence, value);
    }
}

impl HostGpu for CountingHost {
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
    fn destroy_buffer(&self, id: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(id);
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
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
        self.destroyed_textures.lock().unwrap().push(id);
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
        self.inner.barriers(cmd, barriers)
    }
    fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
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
        if self.record_tex_copies.load(Ordering::Acquire) {
            let copy_len = u64::from(copy.slice_pitch) * u64::from(copy.extent.depth);
            let mut bytes = vec![0u8; copy_len as usize];
            if copy_len > 0 {
                let mut mapped =
                    self.inner
                        .map_buffer(copy.buffer, copy.buffer_offset, copy_len)?;
                let read_res = mapped.read(0, &mut bytes);
                self.inner.unmap_buffer(mapped);
                read_res?;
            }
            self.recorded_tex_copies
                .lock()
                .unwrap()
                .push(RecordedTexCopy {
                    texture: copy.texture.texture,
                    mip: copy.texture.subresource.base_mip,
                    layer: copy.texture.subresource.base_layer,
                    row_pitch: copy.row_pitch,
                    slice_pitch: copy.slice_pitch,
                    bytes,
                });
        }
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
    fn set_viewports(&self, cmd: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(cmd, vps)
    }
    fn set_scissors(&self, cmd: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(cmd, scs)
    }
    fn bind_graphics_pipeline(&self, cmd: CommandListId, pso: GraphicsPipelineId) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(cmd, pso)
    }
    fn bind_compute_pipeline(&self, cmd: CommandListId, pso: ComputePipelineId) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(cmd, pso)
    }
    fn set_root_constants(&self, cmd: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(cmd, rc)
    }
    fn set_root_descriptor(&self, cmd: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(cmd, rd)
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
        first: u32,
        vbs: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(cmd, first, vbs)
    }
    fn set_index_buffer(&self, cmd: CommandListId, ib: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(cmd, ib)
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
        if self.hold_fence_at_override.load(Ordering::Acquire) {
            return Ok(*self.fence_overrides.lock().unwrap().get(&id).unwrap_or(&0));
        }
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_fences.fetch_add(1, Ordering::AcqRel);
        if self.hold_fence_at_override.load(Ordering::Acquire) {
            let cur = *self.fence_overrides.lock().unwrap().get(&id).unwrap_or(&0);
            return if cur >= value {
                Ok(())
            } else {
                Err(GpuError::Timeout)
            };
        }
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.submits.fetch_add(1, Ordering::AcqRel);
        if self.fail_next_submit.swap(false, Ordering::AcqRel) {
            return Err(GpuError::DeviceLost);
        }
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idles.fetch_add(1, Ordering::AcqRel);
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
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
}

struct TrackingPin(Arc<AtomicUsize>);
impl GuestMemoryPin for TrackingPin {}
impl Drop for TrackingPin {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

struct TrackingAllocator(Arc<AtomicUsize>);
impl GuestResourceAllocator for TrackingAllocator {
    fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
        GuestAllocationOutcome::Skipped
    }
    fn free(&self, _address: usize, _attributes: u64) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

const TEST_XBOX_TILED_LAYOUT: u32 = 0x105;

fn make_query_for_box(base: usize, len: usize) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr| {
        if addr >= base && addr < base + len {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    })
}

#[test]
fn buffer_registry_overlapping_lifo_and_10k_zero_leak() {
    let host = MockHost::new();
    let reg = BufferAddressRegistry::default();
    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            vertex: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);
    let a = host.create_buffer(&buf_desc).unwrap();
    let b = host.create_buffer(&buf_desc).unwrap();
    let c = host.create_buffer(&buf_desc).unwrap();
    let giant = host.create_buffer(&buf_desc).unwrap();

    // Smaller base `c` inserted AFTER `b` must win LIFO resolution over `b` at 0x2500.
    reg.insert(0x1000, 0x1000, a);
    reg.insert(0x2000, 0x1000, b);
    reg.insert(0x1000, 0x4000, c);
    assert_eq!(reg.resolve(0x2500), Some((c, 0x1500, 0x2B00)));
    // `resolve_covering` skips a newer entry that is too short.
    let d = host.create_buffer(&buf_desc).unwrap();
    reg.insert(0x2400, 0x200, d);
    assert_eq!(reg.resolve(0x2500), Some((d, 0x100, 0x100)));
    assert_eq!(
        reg.resolve_covering(0x2500, 0x400),
        Some((c, 0x1500, 0x2B00))
    );

    // Large slab (> 16 MiB) overlaps small entries and respects LIFO ordering.
    reg.insert(0x1000, 64 * 1024 * 1024, giant);
    assert_eq!(reg.resolve(0x2500).map(|x| x.0), Some(giant));
    reg.remove_by_id(giant);
    assert_eq!(reg.resolve(0x2500), Some((d, 0x100, 0x100)));

    reg.remove_by_id(a);
    reg.remove_by_id(b);
    reg.remove_by_id(c);
    reg.remove_by_id(d);
    assert_eq!(reg.live_id_count(), 0);
    assert_eq!(reg.live_entry_count(), 0);

    // 10,000 create/insert/drop cycles leave zero leaked IDs or buckets.
    for i in 0..10_000u64 {
        let id = host.create_buffer(&buf_desc).unwrap();
        let va = 0x1000_0000 + i * 0x1000;
        reg.insert(va, 0x1000, id);
        assert_eq!(reg.resolve(va).map(|x| x.0), Some(id));
        reg.remove_by_id(id);
        host.destroy_buffer(id);
    }
    assert_eq!(reg.live_id_count(), 0);
    assert_eq!(reg.live_entry_count(), 0);
}

#[test]
fn texture_registry_exact_va_lifo_and_bucket_cleanup() {
    let host = MockHost::new();
    let tex_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );
    let t1 = host.create_texture(&tex_desc).unwrap();
    let t2 = host.create_texture(&tex_desc).unwrap();
    let reg = TextureAddressRegistry::default();
    let entry = |texture_id| TextureVaEntry {
        texture_id,
        format: Format::R8G8B8A8Unorm,
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 4,
        height: 4,
        depth_or_array: 1,
        mip_levels: 1,
    };
    reg.insert(0x4000, entry(t1));
    reg.insert(0x4000, entry(t2));
    assert_eq!(reg.resolve(0x4000).unwrap().texture_id, t2);
    reg.remove(0x4000, t2);
    assert_eq!(reg.resolve(0x4000).unwrap().texture_id, t1);
    reg.remove(0x4000, t1);
    assert_eq!(reg.resolve(0x4000), None);
    assert_eq!(reg.bucket_count(), 0);
}

#[test]
fn upload_pending_budget_parser_matches_contract() {
    assert_eq!(
        parse_upload_pending_budget_bytes(None),
        DEFAULT_PENDING_TILED_BUDGET_BYTES
    );
    assert_eq!(
        parse_upload_pending_budget_bytes(Some(OsStr::new(""))),
        DEFAULT_PENDING_TILED_BUDGET_BYTES
    );
    assert_eq!(
        parse_upload_pending_budget_bytes(Some(OsStr::new("0"))),
        DEFAULT_PENDING_TILED_BUDGET_BYTES
    );
    assert_eq!(
        parse_upload_pending_budget_bytes(Some(OsStr::new("invalid"))),
        DEFAULT_PENDING_TILED_BUDGET_BYTES
    );
    assert_eq!(
        parse_upload_pending_budget_bytes(Some(OsStr::new(" 4096 "))),
        4096
    );
}

#[test]
fn dormant_placed_tiled_texture_drops_from_active_and_wakes_on_map() {
    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: TEST_XBOX_TILED_LAYOUT,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("tiled layout");
    let mut guest = vec![0u8; layout.total_size];
    let base = guest.as_mut_ptr() as usize;
    let query = make_query_for_box(base, guest.len());
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        base,
        layout,
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(tracker.staging_reaper()),
    ));
    let res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    // No pending unpopulated subresources -> starts directly in dormant and stays unvisited.
    assert_eq!(tracker.tracked_active_upload_count(), 0);
    assert_eq!(tracker.tracked_dormant_upload_count(), 1);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_active_upload_count(), 0);
    assert_eq!(tracker.tracked_dormant_upload_count(), 1);
    assert_eq!(tracker.last_walk_stats().total_visited(), 0);

    // Call Map() via vtable to wake the dormant placed texture and write non-zero bytes.
    let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let hr = unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped_ptr) };
    assert_eq!(hr, crate::com::S_OK);
    guest[0] = 0xAA;
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_active_upload_count(), 1);
    assert_eq!(tracker.tracked_dormant_upload_count(), 0);
    assert_eq!(host.submits.load(Ordering::Acquire), 1);

    // Zero double detiling: updating a dirty tiled texture detiles each subresource ONCE.
    let before = backing.detile_count();
    guest[16] = 0x55;
    let uploaded = backing.upload_dirty_subresources(&host_dyn).unwrap();
    assert!(uploaded > 0);
    assert_eq!(backing.detile_count() - before, 1);
}

#[test]
fn linear_uploads_stage_every_change_from_one_reused_copy() {
    use super::super::xbox_texture::{POOL_IDLE, SPARE_IDLE};

    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
    let len = layout.total_size;
    let (row, pitch) = (16 * 4usize, layout.subresources[0].row_pitch as usize);
    let mut guest = vec![1u8; len];
    let base = guest.as_mut_ptr() as usize;
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        base,
        layout,
        make_query_for_box(base, len),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(tracker.staging_reaper()),
    ));
    let _res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    host.record_tex_copies.store(true, Ordering::Release);
    // Flush and compare what reached the staging buffer with the guest's texels.
    let uploaded = |guest: &[u8]| {
        tracker.flush_all_mapped().unwrap();
        let copies = host.take_recorded_tex_copies();
        for copy in &copies {
            for y in 0..16 {
                let at = y * copy.row_pitch as usize;
                assert_eq!(
                    copy.bytes[at..at + row],
                    guest[y * pitch..y * pitch + row],
                    "row {y}"
                );
            }
        }
        copies.len()
    };
    let baseline = || {
        let state = backing.upload_state.lock().unwrap();
        let bytes = state.last_flushed.as_ref().expect("baseline");
        (bytes.as_ptr() as usize, bytes.to_vec())
    };

    assert_eq!(uploaded(&guest), 1);
    for at in [0, len / 2, len - 1, 0] {
        // A change, and the same byte changed back.
        for _ in 0..2 {
            guest[at] ^= 0x5a;
            assert_eq!(uploaded(&guest), 1, "change at {at}");
            assert_eq!(baseline().1, guest);
            assert_eq!(uploaded(&guest), 0, "unchanged after {at}");
        }
    }

    // The two buffers change places: no allocation and no second copy.
    let (old_baseline, old_spare) = (baseline().0, backing.spare_address().expect("spare"));
    guest[1] ^= 1;
    assert_eq!(uploaded(&guest), 1);
    assert_eq!(baseline().0, old_spare);
    assert_eq!(backing.spare_address(), Some(old_baseline));
    let baselines = Arc::clone(tracker.staging_reaper().baselines());
    assert_eq!(baselines.spare_bytes(), len as u64);

    // A failed submission keeps the change pending.
    guest[2] ^= 1;
    host.fail_next_submit.store(true, Ordering::Release);
    assert!(tracker.flush_all_mapped().is_err());
    host.take_recorded_tex_copies();
    assert_eq!(uploaded(&guest), 1);

    // Many clean scans in a row do not drop it: a frame can hold hundreds of submissions.
    for _ in 0..200 {
        assert_eq!(uploaded(&guest), 0);
    }
    assert!(backing.spare_address().is_some());
    // Unused for a while: the spare goes, and the next change is still found.
    backing.age_spare(SPARE_IDLE);
    assert_eq!(uploaded(&guest), 0);
    assert_eq!(backing.spare_address(), None);
    assert_eq!(baselines.spare_bytes(), 0);
    guest[3] ^= 1;
    assert_eq!(uploaded(&guest), 1);

    // So do the pooled staging buffers, later.
    let reaper = tracker.staging_reaper();
    for _ in 0..1000 {
        tracker.flush_all_mapped().unwrap();
    }
    assert!(reaper.pooled_staging_count() > 0);
    reaper.age_pool(POOL_IDLE);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(reaper.pooled_staging_count(), 0);
    assert!(!host.destroyed_buffers.lock().unwrap().is_empty());
    guest[4] ^= 1;
    assert_eq!(uploaded(&guest), 1);
}

#[test]
fn linear_uploads_of_several_subresources_copy_into_the_baseline() {
    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
    let len = layout.total_size;
    let subs: Vec<(usize, usize)> = layout
        .subresources
        .iter()
        .map(|sub| (sub.offset, sub.size))
        .collect();
    assert_eq!(subs.len(), 2);
    let mut guest = vec![1u8; len];
    let base = guest.as_mut_ptr() as usize;
    let mut texture = TextureDesc::texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            copy_dest: true,
            sampled: true,
            ..TextureUsage::NONE
        },
    );
    texture.mip_levels = 2;
    let tex_id = host.create_texture(&texture).unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        base,
        layout,
        make_query_for_box(base, len),
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(tracker.staging_reaper()),
    ));
    let _res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        base as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    host.record_tex_copies.store(true, Ordering::Release);
    let flush = |guest: &[u8]| {
        tracker.flush_all_mapped().unwrap();
        let copies = host.take_recorded_tex_copies();
        if !copies.is_empty() {
            let state = backing.upload_state.lock().unwrap();
            let baseline = state.last_flushed.as_ref().expect("baseline");
            for &(offset, size) in &subs {
                assert_eq!(
                    baseline[offset..offset + size],
                    guest[offset..offset + size]
                );
            }
        }
        copies
    };

    assert!(!flush(&guest).is_empty());
    for (mip, &(offset, size)) in subs.iter().enumerate() {
        for at in [offset, offset + size - 1] {
            guest[at] ^= 0x5a;
            let copies = flush(&guest);
            let copy = copies
                .iter()
                .find(|copy| copy.mip == mip as u32)
                .unwrap_or_else(|| panic!("mip {mip} not uploaded for byte {at}"));
            assert!(copy.bytes.contains(&(1 ^ 0x5a)));
            assert!(flush(&guest).is_empty(), "unchanged after byte {at}");
        }
    }
    let baselines = tracker.staging_reaper().baselines();
    assert!(baselines.spare_bytes() > 0 && baselines.spare_bytes() <= len as u64);
}

#[test]
fn batched_upload_emits_one_submit_invalidates_on_error_and_budgets_pending() {
    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

    let make_linear_tex = |fill: u8| {
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
        let mut guest = vec![fill; layout.total_size];
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        (res, backing, guest)
    };

    let (r1, b1, mut g1) = make_linear_tex(1);
    let (r2, b2, mut g2) = make_linear_tex(2);
    let (r3, b3, mut g3) = make_linear_tex(3);
    // 3 dirty textures -> EXACTLY 1 HostGpu::submit!
    tracker.flush_all_mapped().unwrap();
    assert_eq!(host.submits.load(Ordering::Acquire), 1);
    assert!(b1.has_last_flushed() && b2.has_last_flushed() && b3.has_last_flushed());

    // Fail batched submit -> commit-nothing: prior `last_flushed` snapshots stay intact (so
    // zeroed subresources remain dirty) and the next flush retries all 3 in one submit!
    g1[0] = 10;
    g2[0] = 20;
    g3[0] = 30;
    host.fail_next_submit.store(true, Ordering::Release);
    assert!(tracker.flush_all_mapped().is_err());
    assert!(b1.has_last_flushed() && b2.has_last_flushed() && b3.has_last_flushed());
    let submits_after_fail = host.submits.load(Ordering::Acquire);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(host.submits.load(Ordering::Acquire), submits_after_fail + 1);
    // Memory ledger: linear baselines survive the failed submit and die with their backings.
    let baselines = Arc::clone(tracker.staging_reaper().baselines());
    let linear = 3 * b1.layout.total_size as u64;
    assert_eq!(baselines.bytes(), (linear, 0));
    drop((r1, r2, r3));
    drop((b1, b2, b3));
    assert_eq!(baselines.bytes(), (0, 0));

    // Byte budget defers excess background pending_tiled discovery without deferring mapped.
    let tiled_rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: TEST_XBOX_TILED_LAYOUT,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let make_pending_tiled = |fill: u8, mapped: bool| {
        let layout = compute_xbox_texture_layout(&tiled_rd).unwrap();
        let mut guest = vec![fill; layout.total_size];
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                64,
                64,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        backing.mark_pending_for_test(vec![0]);
        if mapped {
            backing.ever_mapped.store(true, Ordering::Release);
        }
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            tiled_rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        (res, backing, guest)
    };
    let tracker2 = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
    // Replace with fresh tracker so earlier textures aren't mixed in.
    let _ = tracker2;
    tracker.set_pending_budget_bytes(1024); // smaller than 1 tiled texture -> max 1 bg scan
    let (p1, pb1, _pg1) = make_pending_tiled(7, false);
    let (p2, pb2, _pg2) = make_pending_tiled(8, false);
    let (pm, pbm, _pgm) = make_pending_tiled(9, true); // explicitly mapped bypasses cap!
    tracker.flush_all_mapped().unwrap();
    // Mapped texture MUST have flushed, and only 1 of the 2 background pending textures.
    assert!(!pbm.has_pending_unpopulated());
    assert_eq!(
        usize::from(pb1.has_pending_unpopulated()) + usize::from(pb2.has_pending_unpopulated()),
        1
    );
    // Next submit picks up the remaining background texture.
    tracker.flush_all_mapped().unwrap();
    assert!(!pb1.has_pending_unpopulated() && !pb2.has_pending_unpopulated());
    drop((p1, p2, pm));

    // Combined hot + cold pending budget on a fresh tracker:
    // hot gets priority, cold receives only the remainder, at most ONE oversized entry is
    // admitted across hot+cold combined per submit, cold oversized runs when hot is empty,
    // and cursors advance strictly by admitted count with zero starvation.
    let tiled_layout = compute_xbox_texture_layout(&tiled_rd).unwrap();
    let tiled_size = tiled_layout.total_size as u64;
    let make_pending_on = |trk: &UploadTracker, fill: u8| {
        let mut guest = vec![fill; tiled_layout.total_size];
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                64,
                64,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            tiled_layout.clone(),
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(trk.staging_reaper()),
        ));
        backing.mark_pending_for_test(vec![0]);
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            tiled_rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            trk,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        (res, backing, guest)
    };

    // 1) Hot priority with cold receiving only the remainder.
    let budget_trk = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
    budget_trk.set_pending_budget_bytes(tiled_size * 4);
    let (cr1, cb1, mut cg1) = make_pending_on(&budget_trk, 0);
    let (cr2, cb2, mut cg2) = make_pending_on(&budget_trk, 0);
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        budget_trk.flush_all_mapped().unwrap();
    }
    assert!(cb1.has_pending_unpopulated() && cb2.has_pending_unpopulated());
    cg1[0] = 0x11;
    cg2[0] = 0x22;
    let (hr1, hb1, _hg1) = make_pending_on(&budget_trk, 0x33);
    budget_trk.set_pending_budget_bytes(tiled_size * 2);
    budget_trk.flush_all_mapped().unwrap();
    assert!(
        !hb1.has_pending_unpopulated(),
        "hot pending texture must be admitted first"
    );
    assert_eq!(
        usize::from(cb1.has_pending_unpopulated()) + usize::from(cb2.has_pending_unpopulated()),
        1,
        "cold queue receives only the remaining budget (1 of 2 textures)"
    );
    // Next submit picks up the remaining cold texture.
    budget_trk.flush_all_mapped().unwrap();
    assert!(!cb1.has_pending_unpopulated() && !cb2.has_pending_unpopulated());
    drop((cr1, cr2, hr1));

    // 2) Full hot budget leaves cold waiting until next submit.
    let (cr3, cb3, mut cg3) = make_pending_on(&budget_trk, 0);
    budget_trk.set_pending_budget_bytes(tiled_size * 4);
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        budget_trk.flush_all_mapped().unwrap();
    }
    cg3[0] = 0x44;
    let (hr2, hb2, _hg2) = make_pending_on(&budget_trk, 0x55);
    let (hr3, hb3, _hg3) = make_pending_on(&budget_trk, 0x66);
    budget_trk.set_pending_budget_bytes(tiled_size * 2);
    budget_trk.flush_all_mapped().unwrap();
    assert!(!hb2.has_pending_unpopulated() && !hb3.has_pending_unpopulated());
    assert!(
        cb3.has_pending_unpopulated(),
        "cold must not spend beyond the shared budget when hot fills it"
    );
    budget_trk.flush_all_mapped().unwrap();
    assert!(!cb3.has_pending_unpopulated());
    drop((cr3, hr2, hr3));

    // 3) Single oversized admission across hot + cold combined, and cold oversized when hot
    // is empty.
    let (oc1, ocb1, mut ocg1) = make_pending_on(&budget_trk, 0);
    budget_trk.set_pending_budget_bytes(tiled_size * 4);
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        budget_trk.flush_all_mapped().unwrap();
    }
    ocg1[0] = 0x77;
    let (oh1, ohb1, _ohg1) = make_pending_on(&budget_trk, 0x88);
    budget_trk.set_pending_budget_bytes(1024); // smaller than 1 tiled texture
    budget_trk.flush_all_mapped().unwrap();
    assert!(
        !ohb1.has_pending_unpopulated(),
        "hot oversized entry admitted first"
    );
    assert!(
        ocb1.has_pending_unpopulated(),
        "at most one oversized entry may be admitted across hot+cold combined"
    );
    // Hot is now empty: cold oversized entry must be admitted for guaranteed forward progress.
    budget_trk.flush_all_mapped().unwrap();
    assert!(
        !ocb1.has_pending_unpopulated(),
        "cold oversized entry must be admitted when hot is empty"
    );
    drop((oc1, oh1));

    // 4) Cursor no-starvation across successive submits with a hot blocker and a persistent
    // zero cold entry.
    let rr_trk = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
    rr_trk.set_pending_budget_bytes(tiled_size * 4);
    let (sc0, scb0, _scg0) = make_pending_on(&rr_trk, 0);
    let (sc1, scb1, mut scg1) = make_pending_on(&rr_trk, 0);
    let (sc2, scb2, mut scg2) = make_pending_on(&rr_trk, 0);
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        rr_trk.flush_all_mapped().unwrap();
    }
    scg1[0] = 0x99;
    scg2[0] = 0xAA;
    let (sh0, shb0, _shg0) = make_pending_on(&rr_trk, 0xBB);
    rr_trk.set_pending_budget_bytes(tiled_size);
    // Submit 1: hot takes the full budget; cold cursor must NOT advance.
    rr_trk.flush_all_mapped().unwrap();
    assert!(!shb0.has_pending_unpopulated());
    assert!(scb1.has_pending_unpopulated() && scb2.has_pending_unpopulated());
    // Submit 2..=5: cold round-robin reaches every entry despite sc0 remaining unpopulated
    // and the queue shrinking from 3 to 2 after sc1 flushes.
    for _ in 0..4 {
        rr_trk.flush_all_mapped().unwrap();
    }
    assert!(scb0.has_pending_unpopulated());
    assert!(
        !scb1.has_pending_unpopulated() && !scb2.has_pending_unpopulated(),
        "cold round-robin cursor must advance strictly by admitted count without starvation"
    );
    drop((sc0, sc1, sc2, sh0));
    assert_eq!(
        budget_trk.prepare_pool_worker_count(),
        0,
        "pending budget flushes below parallel threshold must not spawn prepare workers"
    );
}

#[repr(C, align(4096))]
struct PageAlignedBlock([u8; 4096]);

struct MockWatchedHeapMem {
    buf: Box<[PageAlignedBlock]>,
    dirty: Arc<Mutex<Vec<usize>>>,
    overflow: Arc<AtomicBool>,
}

impl WatchedBufferMemory for MockWatchedHeapMem {
    fn base_addr(&self) -> usize {
        self.buf.as_ptr() as usize
    }
    fn capacity(&self) -> usize {
        self.buf.len() * 4096
    }
    fn page_size(&self) -> usize {
        4096
    }
    fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll {
        if self.overflow.load(Ordering::Acquire) {
            if reset {
                self.overflow.store(false, Ordering::Release);
                self.dirty.lock().unwrap().clear();
            }
            return DirtyPagePoll::Overflow;
        }
        let mut d = self.dirty.lock().unwrap();
        let out = if reset {
            std::mem::take(&mut *d)
        } else {
            d.clone()
        };
        DirtyPagePoll::Pages(out)
    }
    fn reset_dirty_pages(&self) {
        self.dirty.lock().unwrap().clear();
    }
}

#[test]
fn owned_descriptor_heap_dirty_page_sync_and_overflow_fallback() {
    let host = Arc::new(CountingHost::new());
    let reg = DescriptorRegistry::new();
    let num_slots = 256u32; // 2 * 4 KiB pages (128 slots per page)
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            num_slots,
        ))
        .unwrap();
    let byte_len = num_slots as usize * DESCRIPTOR_HANDLE_INCREMENT;
    let pages = byte_len.div_ceil(4096);
    let dirty = Arc::new(Mutex::new(Vec::new()));
    let overflow = Arc::new(AtomicBool::new(false));
    let mem = MockWatchedHeapMem {
        buf: (0..pages)
            .map(|_| PageAlignedBlock([0u8; 4096]))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        dirty: Arc::clone(&dirty),
        overflow: Arc::clone(&overflow),
    };
    let base_addr = mem.base_addr();
    let entry = Arc::new(HeapEntry {
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: num_slots,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            host_heap,
            Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
        ))),
        slots: RwLock::new(vec![CpuDescriptorSlot::Empty; num_slots as usize]),
        texture_view_slots: RwLock::new(HashMap::new()),
        uav_subresources: RwLock::new(HashMap::new()),
        buffer_view_meta: RwLock::new(HashMap::new()),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Mutex::new(vec![0u64; num_slots as usize]),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Watched {
            memory: Box::new(mem),
            num_descriptors: num_slots as usize,
        }),
        com_ptr: AtomicUsize::new(0),
    });
    reg.insert(Arc::clone(&entry)).unwrap();
    let _ = base_addr;

    // Intern a token and write it ONLY to slot 200 (page 1), marking only page 1 dirty.
    let desc = Descriptor::Buffer(gantry_host_api::descriptor::BufferView::raw(0x1000, 64));
    let token = reg
        .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, desc, None)
        .expect("token");
    let HeapCpuBacking::Owned(OwnedHeapBacking::Watched { ref memory, .. }) = entry.cpu_backing
    else {
        unreachable!();
    };
    let watched_base = memory.base_addr();
    let slot200_ptr = (watched_base + 200 * DESCRIPTOR_HANDLE_INCREMENT) as *mut u64;
    unsafe {
        slot200_ptr.add(0).write(token[0]);
        slot200_ptr.add(1).write(token[1]);
        slot200_ptr.add(2).write(token[2]);
        slot200_ptr.add(3).write(token[3]);
    }
    // Write another token to slot 5 (page 0) WITHOUT marking page 0 dirty!
    let slot5_ptr = (watched_base + 5 * DESCRIPTOR_HANDLE_INCREMENT) as *mut u64;
    unsafe {
        slot5_ptr.add(0).write(token[0]);
        slot5_ptr.add(1).write(token[1]);
        slot5_ptr.add(2).write(token[2]);
        slot5_ptr.add(3).write(token[3]);
    }
    dirty.lock().unwrap().push(watched_base + 4096);

    let covered = reg.sync_all_shader_visible_heaps(&*host);
    assert!(covered.contains(&(Arc::as_ptr(&entry) as usize)));
    {
        let slots = entry.slots.read().unwrap();
        assert!(matches!(slots[200], CpuDescriptorSlot::Shader(_)));
        // Page 0 was NOT dirty, so slot 5 was NOT scanned!
        assert!(matches!(slots[5], CpuDescriptorSlot::Empty));
    }

    // Overflow forces a full scan fallback, picking up slot 5!
    overflow.store(true, Ordering::Release);
    let covered2 = reg.sync_all_shader_visible_heaps(&*host);
    assert!(covered2.contains(&(Arc::as_ptr(&entry) as usize)));
    let slots = entry.slots.read().unwrap();
    assert!(matches!(slots[5], CpuDescriptorSlot::Shader(_)));
}

#[test]
fn timeline_deferred_1000_buffers_and_textures_zero_wait_idle() {
    let host = Arc::new(CountingHost::new());
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let fence = host.create_fence(0).unwrap();
    host.hold_fence_at_override.store(true, Ordering::Release);
    host.advance_fence(fence, 0);

    let queue_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
    queue_reaper.record_submitted(1);
    let timeline = Arc::new(DeviceTimeline::new());
    timeline.register_queue(&queue_reaper);

    let buf_reaper = DeferredBufferReaper::with_timeline(Arc::clone(&timeline));
    buf_reaper.set_live_reclaim_watermarks(0, 128);
    let tex_reaper =
        DeferredTextureReaper::with_descriptors_and_timeline(Weak::new(), Arc::clone(&timeline));
    tex_reaper.set_live_reclaim_watermarks(0, 128);

    let pins_dropped = Arc::new(AtomicUsize::new(0));
    let allocs_freed = Arc::new(AtomicUsize::new(0));
    let active_imports = ActiveHostImportRegistry::default();
    let allocator: Arc<dyn GuestResourceAllocator> =
        Arc::new(TrackingAllocator(Arc::clone(&allocs_freed)));
    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            vertex: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);
    let tex_desc = TextureDesc::texture_2d(
        4,
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    );

    // Retire 1,000 imported buffers and 1,000 textures past watermark (128).
    // Advance the timeline right before hitting the watermark so bounded wait_fence succeeds
    // instantly while asserting 0 host.wait_idle() calls!
    let mut expected_bufs = 0usize;
    for i in 0..1000usize {
        let buf_id = host.create_buffer(&buf_desc).unwrap();
        let guard = active_imports.try_reserve(0x1000_0000 + i * 0x1000, 0x1000);
        if i == 127 {
            // While fence is at 0, non-blocking reap must retain all pending entries.
            buf_reaper.retire_or_drain_on_resource_drop(
                &*host_dyn,
                RetiredBuffer {
                    buf_id,
                    estimated_bytes: 64,
                    pin: Some(Box::new(TrackingPin(Arc::clone(&pins_dropped)))),
                    range_guard: guard,
                    guest_allocation: Some(GuestAllocation::new(
                        Arc::clone(&allocator),
                        0x2000_0000 + i * 0x1000,
                        0,
                        false,
                    )),
                    tickets: Vec::new(),
                    retire_epoch: 0,
                },
            );
            assert_eq!(buf_reaper.pending_count(), 0);
            // Wait: i==127 is the 128th item (count watermark = 128), so let's advance
            // fence first? No, test held case explicitly below!
        } else {
            buf_reaper.retire_or_drain_on_resource_drop(
                &*host_dyn,
                RetiredBuffer {
                    buf_id,
                    estimated_bytes: 64,
                    pin: Some(Box::new(TrackingPin(Arc::clone(&pins_dropped)))),
                    range_guard: guard,
                    guest_allocation: Some(GuestAllocation::new(
                        Arc::clone(&allocator),
                        0x2000_0000 + i * 0x1000,
                        0,
                        false,
                    )),
                    tickets: Vec::new(),
                    retire_epoch: 0,
                },
            );
        }
        if i == 50 {
            assert_eq!(buf_reaper.pending_count(), 51);
            assert_eq!(buf_reaper.reap_completed(&*host_dyn), 0);
            host.advance_fence(fence, 1);
        }
        let tex_id = host.create_texture(&tex_desc).unwrap();
        tex_reaper.retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: tex_id,
                estimated_bytes: 64,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: Some(GuestAllocation::new(
                    Arc::clone(&allocator),
                    0x3000_0000 + i * 0x1000,
                    0,
                    false,
                )),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        expected_bufs += 1;
    }
    buf_reaper.reap_completed(&*host_dyn);
    tex_reaper.reap_completed(&*host_dyn);
    assert_eq!(buf_reaper.pending_count(), 0);
    assert_eq!(tex_reaper.pending_count(), 0);
    assert_eq!(pins_dropped.load(Ordering::Acquire), expected_bufs);
    assert_eq!(allocs_freed.load(Ordering::Acquire), expected_bufs * 2);
    assert_eq!(host.wait_idles.load(Ordering::Acquire), 0);
}

#[test]
fn transition_epoch_to_submitted_prunes_completed_entries_without_retirements() {
    let host = Arc::new(CountingHost::new());
    host.hold_fence_at_override.store(true, Ordering::Release);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let fence = host.create_fence(0).unwrap();
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
    timeline.register_queue(&reaper);

    // First two submissions remain in flight while fence is at 0.
    let e1 = timeline.pin_recording_epoch();
    reaper.record_submitted(1);
    timeline.transition_epoch_to_submitted(e1, &reaper, 1);

    let e2 = timeline.pin_recording_epoch();
    reaper.record_submitted(2);
    timeline.transition_epoch_to_submitted(e2, &reaper, 2);
    assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 2);

    // Advance fence past ticket 1; transitioning e3 must opportunistically prune e1 while
    // keeping uncompleted e2 and newly submitted e3.
    host.advance_fence(fence, 1);
    let e3 = timeline.pin_recording_epoch();
    reaper.record_submitted(3);
    timeline.transition_epoch_to_submitted(e3, &reaper, 3);
    let remaining: Vec<u64> = timeline
        .epochs
        .lock()
        .unwrap()
        .in_flight
        .iter()
        .map(|(e, _, _)| *e)
        .collect();
    assert_eq!(remaining, vec![e2, e3]);

    // Advance fence past tickets 2 and 3; transitioning e4 prunes both e2 and e3.
    host.advance_fence(fence, 3);
    let e4 = timeline.pin_recording_epoch();
    reaper.record_submitted(4);
    timeline.transition_epoch_to_submitted(e4, &reaper, 4);
    let remaining: Vec<u64> = timeline
        .epochs
        .lock()
        .unwrap()
        .in_flight
        .iter()
        .map(|(e, _, _)| *e)
        .collect();
    assert_eq!(remaining, vec![e4]);
}

#[test]
fn detached_buffer_reaper_quiesces_and_fails_closed_on_wait_idle_error() {
    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            vertex: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);

    // 1. Standalone detached reaper with succeeding `wait_idle()` quiesces, destroys the
    //    non-imported buffer, and frees its owned `GuestAllocation`.
    let host_ok = Arc::new(CountingHost::new());
    let host_ok_dyn: Arc<dyn HostGpu> = Arc::clone(&host_ok) as Arc<dyn HostGpu>;
    let frees_ok = Arc::new(AtomicUsize::new(0));
    let alloc_ok: Arc<dyn GuestResourceAllocator> =
        Arc::new(TrackingAllocator(Arc::clone(&frees_ok)));
    let detached_ok = DeferredBufferReaper::new_detached();
    let buf_ok = host_ok.create_buffer(&buf_desc).unwrap();
    detached_ok.retire_or_drain_on_resource_drop(
        &*host_ok_dyn,
        RetiredBuffer {
            buf_id: buf_ok,
            estimated_bytes: 64,
            pin: None,
            range_guard: None,
            guest_allocation: Some(GuestAllocation::new(alloc_ok, 0x1000, 0, false)),
            tickets: Vec::new(),
            retire_epoch: 0,
        },
    );
    assert_eq!(host_ok.wait_idles.load(Ordering::Acquire), 1);
    assert_eq!(*host_ok.destroyed_buffers.lock().unwrap(), vec![buf_ok]);
    assert_eq!(frees_ok.load(Ordering::Acquire), 1);
    assert_eq!(detached_ok.pending_count(), 0);

    // 2. Standalone detached reaper with failing `wait_idle()` fails closed: skips
    //    `destroy_buffer`, intentionally leaks `GuestAllocation`, and short-circuits
    //    subsequent drops without calling `wait_idle()` again.
    let host_fail = Arc::new(CountingHost::new());
    host_fail.fail_wait_idle.store(true, Ordering::Release);
    let host_fail_dyn: Arc<dyn HostGpu> = Arc::clone(&host_fail) as Arc<dyn HostGpu>;
    let frees_fail = Arc::new(AtomicUsize::new(0));
    let alloc_fail: Arc<dyn GuestResourceAllocator> =
        Arc::new(TrackingAllocator(Arc::clone(&frees_fail)));
    let detached_fail = DeferredBufferReaper::new_detached();
    let buf_fail1 = host_fail.create_buffer(&buf_desc).unwrap();
    let buf_fail2 = host_fail.create_buffer(&buf_desc).unwrap();
    detached_fail.retire_or_drain_on_resource_drop(
        &*host_fail_dyn,
        RetiredBuffer {
            buf_id: buf_fail1,
            estimated_bytes: 64,
            pin: None,
            range_guard: None,
            guest_allocation: Some(GuestAllocation::new(
                Arc::clone(&alloc_fail),
                0x2000,
                0,
                false,
            )),
            tickets: Vec::new(),
            retire_epoch: 0,
        },
    );
    assert_eq!(host_fail.wait_idles.load(Ordering::Acquire), 1);
    assert!(host_fail.destroyed_buffers.lock().unwrap().is_empty());
    assert_eq!(frees_fail.load(Ordering::Acquire), 0);

    detached_fail.retire_or_drain_on_resource_drop(
        &*host_fail_dyn,
        RetiredBuffer {
            buf_id: buf_fail2,
            estimated_bytes: 64,
            pin: None,
            range_guard: None,
            guest_allocation: Some(GuestAllocation::new(alloc_fail, 0x3000, 0, false)),
            tickets: Vec::new(),
            retire_epoch: 0,
        },
    );
    assert_eq!(host_fail.wait_idles.load(Ordering::Acquire), 1);
    assert!(host_fail.destroyed_buffers.lock().unwrap().is_empty());
    assert_eq!(frees_fail.load(Ordering::Acquire), 0);
    assert_eq!(detached_fail.pending_count(), 0);
}

#[test]
fn buffer_reaper_drain_live_for_oom_reclaims_and_drops_lock_before_free() {
    struct ReentrantBufferAllocator {
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredBufferReaper>,
        nested_buf: Mutex<Option<BufferId>>,
        reentered_empty_oom: AtomicBool,
        reentered_live_reclaimed: AtomicUsize,
        frees: Mutex<Vec<usize>>,
    }

    impl GuestResourceAllocator for ReentrantBufferAllocator {
        fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
            GuestAllocationOutcome::Skipped
        }

        fn free(&self, address: usize, _attributes: u64) {
            self.frees.lock().unwrap().push(address);
            if let Some(nested_id) = self.nested_buf.lock().unwrap().take() {
                let empty_oom = self.reaper.drain_live_for_oom(&*self.host);
                self.reentered_empty_oom.store(empty_oom, Ordering::SeqCst);
                self.reaper.retire_or_drain_on_resource_drop(
                    &*self.host,
                    RetiredBuffer {
                        buf_id: nested_id,
                        estimated_bytes: 64,
                        pin: None,
                        range_guard: None,
                        guest_allocation: None,
                        tickets: Vec::new(),
                        retire_epoch: 0,
                    },
                );
                let reclaimed = self.reaper.drain_live(&*self.host);
                self.reentered_live_reclaimed
                    .store(reclaimed, Ordering::SeqCst);
            }
        }
    }

    let host = Arc::new(CountingHost::new());
    host.hold_fence_at_override.store(true, Ordering::Release);
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let fence = host.create_fence(0).unwrap();
    host.advance_fence(fence, 0);
    let queue_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
    queue_reaper.record_submitted(1);
    let timeline = Arc::new(DeviceTimeline::new());
    timeline.register_queue(&queue_reaper);

    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    reaper.set_live_reclaim_watermarks(0, 0);
    assert!(!reaper.drain_live_for_oom(&*host_dyn));

    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            vertex: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);
    let buf_a = host.create_buffer(&buf_desc).unwrap();
    let buf_b = host.create_buffer(&buf_desc).unwrap();

    // Pin an active recording epoch so `drain_live_for_oom` must leave `buf_a` intact.
    let epoch = timeline.pin_recording_epoch();
    let alloc = Arc::new(ReentrantBufferAllocator {
        host: Arc::clone(&host_dyn),
        reaper: Arc::clone(&reaper),
        nested_buf: Mutex::new(Some(buf_b)),
        reentered_empty_oom: AtomicBool::new(true),
        reentered_live_reclaimed: AtomicUsize::new(99),
        frees: Mutex::new(Vec::new()),
    });
    reaper.retire_or_drain_on_resource_drop(
        &*host_dyn,
        RetiredBuffer {
            buf_id: buf_a,
            estimated_bytes: 64,
            pin: None,
            range_guard: None,
            guest_allocation: Some(GuestAllocation::new(
                Arc::clone(&alloc) as Arc<dyn GuestResourceAllocator>,
                0x4000,
                0,
                false,
            )),
            tickets: Vec::new(),
            retire_epoch: 0,
        },
    );
    assert_eq!(reaper.pending_count(), 1);
    assert!(!reaper.drain_live_for_oom(&*host_dyn));
    assert_eq!(reaper.pending_count(), 1);

    // Release the active epoch and complete ticket 1; `drain_live_for_oom` must reclaim `buf_a`,
    // release `drain_lock` before invoking `GuestResourceAllocator::free`, and allow re-entrant
    // buffer retirement/reap without deadlocking.
    timeline.release_recording_epoch(epoch);
    host.advance_fence(fence, 1);
    assert!(reaper.drain_live_for_oom(&*host_dyn));
    assert_eq!(*alloc.frees.lock().unwrap(), vec![0x4000]);
    assert!(!alloc.reentered_empty_oom.load(Ordering::SeqCst));
    // `buf_b` reaped immediately on retire because ticket 1 is already complete.
    assert_eq!(alloc.reentered_live_reclaimed.load(Ordering::SeqCst), 0);
    assert!(host.buffer_desc(buf_a).is_err());
    assert!(host.buffer_desc(buf_b).is_err());
    assert_eq!(host.wait_idles.load(Ordering::Acquire), 0);
}
