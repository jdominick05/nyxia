//! Where a submission's descriptor sync spends its time, with synthetic counts of the order a
//! busy frame can reach.
//!
//! Run with `cargo test --release -p nyxia-d3d12 --lib descriptor_sync_cost -- --ignored
//! --nocapture`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::DescriptorCopy;
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{BufferDesc, GpuAddress, MappedRange};
use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};

use super::*;

/// The mock host, but it accepts a heap as large as a title's and throws the writes away: the
/// time of the host's own write path is not part of the figures.
pub(super) struct LargeHeapHost {
    pub(super) inner: MockHost,
    /// For a test that holds a write: the first one says that it has begun, and
    /// waits to be let go.
    pub(super) hold: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    /// For a test of a host that fails a write: how many more to refuse.
    pub(super) refuse: AtomicUsize,
}

impl HostGpu for LargeHeapHost {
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
        let mut small = DescriptorHeapDesc::new(desc.kind, desc.count.min(4096));
        small.shader_visible = desc.shader_visible;
        self.inner.create_descriptor_heap(&small)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        _heap: DescriptorHeapId,
        _first_slot: u32,
        _descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let held = self.hold.lock().expect("hold").take();
        if let Some((begun, go)) = held {
            let _ = begun.send(());
            let _ = go.recv_timeout(Duration::from_secs(10));
        }
        let refused = self
            .refuse
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            });
        if refused.is_ok() {
            return Err(GpuError::InvalidHandle);
        }
        Ok(())
    }
    fn descriptors_written(&self, _range: DescriptorRange) {}
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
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
    fn set_root_constants(&self, list: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(list, rc)
    }
    fn set_root_descriptor(&self, list: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, rd)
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
        first: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first, views)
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
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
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

/// Slots of the one large shader-visible heap.
const SLOTS: u32 = 1 << 20;
const SUBMISSIONS: u32 = 32;
/// Slots given a new token between two submissions, and the neighbours written together.
const WRITTEN: u32 = 2_048;
const RUN: u32 = 4;
/// Slots zeroed between two submissions.
const CLEARED: u32 = 256;
const FILLED: u32 = 400_000;
const VIEWS: usize = 20_000;

struct Bench {
    host: Arc<dyn HostGpu>,
    registry: DescriptorRegistry,
    entry: Arc<HeapEntry>,
    tokens: Vec<[u64; 4]>,
    next: u32,
    token: usize,
}

impl Bench {
    fn new() -> Self {
        let host: Arc<dyn HostGpu> = Arc::new(LargeHeapHost {
            inner: MockHost::new(),
            hold: Mutex::default(),
            refuse: AtomicUsize::new(0),
        });
        let registry = DescriptorRegistry::new();
        let mut desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, SLOTS);
        desc.shader_visible = true;
        let heap = host.create_descriptor_heap(&desc).expect("heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(SLOTS).expect("storage");
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: SLOTS,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0; SLOTS as usize].into(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        registry.try_insert(Arc::clone(&entry)).expect("insert");
        let usage = TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        };
        let mut tokens = Vec::with_capacity(2 * VIEWS);
        for i in 0..VIEWS {
            let texture = host
                .create_texture(&TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage))
                .expect("texture");
            let view = host
                .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
                .expect("view");
            let address = 0x1000 + 256 * i as u64;
            // Every fourth texture is a storage view of one slice.
            let subresource = (i % 4 == 0).then_some(UavTextureSubresource {
                base_mip: 0,
                base_layer: 0,
                layer_count: 1,
            });
            let buffer = BufferViewMeta {
                slab_id: None,
                slab_offset: 0,
                size: 256,
                stride: 0,
                format: None,
                is_uav: false,
                is_rtas: false,
                guest_va: address,
                guest_host_bda: address,
                currently_shadow: false,
            };
            for (descriptor, subresource, buffer) in [
                (Descriptor::Texture(view), subresource, None),
                (
                    Descriptor::Buffer(BufferView::raw(address, 256)),
                    None,
                    Some(buffer),
                ),
            ] {
                tokens.push(
                    registry
                        .intern_xbox_token_with_meta(
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            descriptor,
                            subresource,
                            buffer,
                        )
                        .expect("token"),
                );
            }
        }
        let mut bench = Self {
            host,
            registry,
            entry,
            tokens,
            next: 0,
            token: 0,
        };
        for slot in 0..FILLED {
            bench.put(slot, slot as usize % bench.tokens.len());
        }
        bench.sync();
        bench.next = FILLED;
        bench
    }

    fn put(&self, slot: u32, token: usize) {
        self.write(slot, self.tokens[token]);
    }

    fn write(&self, slot: u32, words: [u64; 4]) {
        let HeapCpuBacking::Owned(storage) = &self.entry.cpu_backing else {
            unreachable!("the heap owns its slots");
        };
        storage.get(slot as usize).expect("slot").write_words(words);
    }

    /// What the title does between two submissions: runs of new tokens in one block of 64 each,
    /// and a few slots zeroed.
    fn change(&mut self) {
        for run in 0..WRITTEN / RUN {
            let base = (self.next + run * 64) % (SLOTS - 64);
            for at in 0..RUN {
                self.token = (self.token + 7) % self.tokens.len();
                self.put(base + at, self.token);
            }
        }
        let cleared = (self.next + SLOTS / 2) % (SLOTS - CLEARED);
        for slot in 0..CLEARED {
            self.write(cleared + slot, [0; 4]);
        }
        self.next = (self.next + WRITTEN / RUN * 64) % (SLOTS - 64);
    }

    fn sync(&self) {
        self.registry.sync_all_shader_visible_heaps(&*self.host);
    }
}

#[test]
#[ignore]
fn descriptor_sync_cost_of_a_busy_frame() {
    crate::frame_cost::configure(1, false);
    crate::frame_cost::count_this_test_thread();
    let mut bench = Bench::new();
    for frame in 0..3 {
        let started = Instant::now();
        for _ in 0..SUBMISSIONS {
            bench.sync();
        }
        let unchanged = started.elapsed().as_secs_f64() * 1e3;

        let before = crate::frame_cost::descriptor_totals();
        let mut spent = 0.0;
        for _ in 0..SUBMISSIONS {
            // Only the sync after the change is timed.
            bench.change();
            let started = Instant::now();
            bench.sync();
            spent += started.elapsed().as_secs_f64() * 1e3;
        }
        let after = crate::frame_cost::descriptor_totals();
        println!(
            "frame {frame}: {SUBMISSIONS} syncs, unchanged {unchanged:.1} ms, changed {spent:.1} ms \
             (scan {:.1}, lock {:.1}, resolve {:.1}, commit {:.1} of it host {:.1}); \
             mirrored {} cleared {} left {} host_writes {}",
            after.ms - before.ms,
            after.lock_ms - before.lock_ms,
            after.resolve_ms - before.resolve_ms,
            after.commit_ms - before.commit_ms,
            after.host_ms - before.host_ms,
            after.mirrored_slots - before.mirrored_slots,
            after.cleared_slots - before.cleared_slots,
            after.left_slots - before.left_slots,
            after.host_writes - before.host_writes,
        );
    }
}
