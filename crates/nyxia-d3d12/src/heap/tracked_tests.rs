//! The written-page sync against a tracker that reports what a test tells it to, over a placed
//! sampler heap.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind, SamplerDesc};
use gantry_host_api::mock::MockHost;
use nyxia_os::write_track::{Taken, TrackedWrites, WriteTracker};

use super::*;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
use crate::heap::{CpuDescriptorSlot, CpuDescriptorSlotStorage, try_alloc_descriptor_heap_storage};
use crate::host_handle::OwnedDescriptorHeap;
use crate::placement::PlacementBacking;
use crate::types::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

const SLOTS: u32 = 64;

/// Optional extra fields reported by [`Told`] for `placed_buffer_only` and coverage tests.
#[derive(Default)]
struct ToldExtra {
    placed_buffer_only: Vec<Range<usize>>,
    unwatched_pages: (usize, usize),
    pages: usize,
}

/// The byte ranges the next `take` reports, whether tracking is lost, and the pages each take
/// says were written.
#[derive(Clone, Default)]
struct Told(
    Arc<Mutex<(Vec<Range<usize>>, bool, usize)>>,
    Arc<Mutex<ToldExtra>>,
);

impl Told {
    fn written(&self, slot: u32) {
        let at = slot as usize * DESCRIPTOR_HANDLE_INCREMENT;
        self.0
            .lock()
            .unwrap()
            .0
            .push(at..at + DESCRIPTOR_HANDLE_INCREMENT);
    }

    fn set_ranges(&self, ranges: Vec<Range<usize>>) {
        self.0.lock().unwrap().0 = ranges;
    }

    fn set_placed_buffer_only(&self, ranges: Vec<Range<usize>>) {
        self.1.lock().unwrap().placed_buffer_only = ranges;
    }

    fn set_coverage(&self, unwatched_pages: (usize, usize), pages: usize) {
        let mut extra = self.1.lock().unwrap();
        extra.unwatched_pages = unwatched_pages;
        extra.pages = pages;
    }
}

impl WriteTracker for Told {
    fn track(&self, _addr: usize, _len: usize) -> Option<Box<dyn TrackedWrites>> {
        Some(Box::new(self.clone()))
    }
}

impl TrackedWrites for Told {
    fn take(&self) -> Option<Taken> {
        let mut told = self.0.lock().unwrap();
        let written_pages = told.2;
        let placed_buffer_only = self.1.lock().unwrap().placed_buffer_only.clone();
        (!told.1).then(|| Taken {
            ranges: std::mem::take(&mut told.0),
            written_pages,
            placed_buffer_only,
        })
    }

    fn peek(&self) -> Option<Vec<Range<usize>>> {
        let told = self.0.lock().unwrap();
        (!told.1).then(|| told.0.clone())
    }

    fn unwatched_pages(&self) -> (usize, usize) {
        self.1.lock().unwrap().unwatched_pages
    }

    fn pages(&self) -> usize {
        self.1.lock().unwrap().pages
    }
}

struct Heap {
    memory: Box<[CpuDescriptorSlotStorage]>,
    registry: DescriptorRegistry,
    host: Arc<dyn HostGpu>,
    entry: Arc<HeapEntry>,
    told: Told,
}

impl Heap {
    fn new(mode: WriteTrackingMode) -> Self {
        Self::with_slots(Some(mode), SLOTS)
    }

    /// A placed heap, with write tracking only where `mode` names one.
    fn with(mode: Option<WriteTrackingMode>) -> Self {
        Self::with_slots(mode, SLOTS)
    }

    fn with_slots(mode: Option<WriteTrackingMode>, slot_count: u32) -> Self {
        let (memory, slots) = try_alloc_descriptor_heap_storage(slot_count).expect("storage");
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::Sampler,
                count: slot_count,
                shader_visible: true,
            })
            .expect("host heap");
        let address = memory.as_ptr() as usize;
        let byte_len = slot_count as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: slot_count,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new_detached(
                Arc::clone(&host),
                host_heap,
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0; slot_count as usize].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        let registry = DescriptorRegistry::new();
        registry.set_memory_hooks(
            Some(Arc::new(move |_| {
                Some(crate::exports::GuestVirtualAllocation {
                    allocation_base: address,
                    allocation_size: byte_len,
                    region_base: address,
                    region_size: byte_len,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                })
            })),
            None,
        );
        registry.try_insert(Arc::clone(&entry)).expect("insert");
        let told = Told::default();
        if let Some(mode) = mode {
            registry.set_write_tracking(Arc::new(told.clone()), mode);
            registry.set_write_tracking_warmup(0);
        }
        Self {
            memory,
            registry,
            host,
            entry,
            told,
        }
    }

    /// Store a sampler token into `slot`, telling no one.
    fn store(&self, slot: u32) {
        let words = self
            .registry
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                Descriptor::Sampler(SamplerDesc::default()),
                None,
            )
            .expect("token");
        self.memory[slot as usize].write_words(words);
    }

    fn sync(&self) {
        let covered = self.registry.sync_all_shader_visible_heaps(&*self.host);
        assert!(covered.contains(&(Arc::as_ptr(&self.entry) as usize)));
    }

    fn mirrored(&self, slot: u32) -> bool {
        matches!(
            self.entry.slots.read().unwrap()[slot as usize],
            CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
        )
    }
}

#[test]
fn check_mode_reads_everything_and_counts_what_the_written_pages_missed() {
    let heap = Heap::new(WriteTrackingMode::Check);
    heap.sync();

    heap.store(3);
    heap.told.written(3);
    heap.sync();
    assert!(heap.mirrored(3));
    assert_eq!(heap.registry.write_tracking_misses(), 0);

    // A store that no written page holds is mirrored all the same, and counted.
    heap.store(40);
    heap.sync();
    assert!(heap.mirrored(40));
    assert_eq!(heap.registry.write_tracking_misses(), 1);
}

#[test]
fn on_mode_reads_only_what_was_written() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.store(1);
    // The first sync reads the whole heap.
    heap.sync();
    assert!(heap.mirrored(1));

    heap.store(3);
    heap.store(40);
    heap.told.written(40);
    heap.sync();
    assert!(heap.mirrored(40));
    assert!(!heap.mirrored(3));
}

#[test]
fn a_slot_marked_stale_is_judged_again_without_a_write() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.store(7);
    heap.sync();
    heap.entry.set_last_synced_word(7, 0);
    heap.entry.slots.write().unwrap()[7] = CpuDescriptorSlot::Empty;

    heap.sync();
    assert!(!heap.mirrored(7));
    heap.entry.tracking.note_stale(7..8);
    heap.sync();
    assert!(heap.mirrored(7));
}

#[test]
fn a_heap_that_loses_tracking_is_read_in_full_again() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.sync();
    heap.told.0.lock().unwrap().1 = true;
    heap.store(9);
    heap.sync();
    assert!(heap.mirrored(9));
    heap.store(10);
    heap.sync();
    assert!(heap.mirrored(10));
}

#[test]
fn runs_merge_and_cover() {
    let runs = merged(vec![8..9, 1..3, 2..5, 9..12, 30..40], 32);
    assert_eq!(runs, [1..5, 8..12, 30..32]);
    for (slot, covered) in [
        (0, false),
        (1, true),
        (4, true),
        (5, false),
        (11, true),
        (31, true),
    ] {
        assert_eq!(covers(&runs, slot), covered, "slot {slot}");
    }
}

#[test]
fn without_tracking_a_sync_takes_no_tracking_lock() {
    let heap = Heap::with(None);
    heap.store(3);
    let held = heap.entry.tracking.state.lock().unwrap();
    let (done, synced) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            heap.sync();
            done.send(()).unwrap();
        });
        let waited = synced.recv_timeout(std::time::Duration::from_secs(20));
        drop(held);
        assert!(waited.is_ok(), "the sync waited for the tracking lock");
    });
    assert!(heap.mirrored(3));
}

#[test]
fn the_cover_line_names_each_run_and_counts_what_it_leaves_out() {
    let run = |at: usize| Cover {
        bytes: at * 4096..(at + 1) * 4096,
        mapped_twice: true,
        device: None,
    };
    assert_eq!(
        cover_line(64, 1, 0, &[]),
        "[nyxia-d3d12] descriptor write tracking heap_slots=64 watched_pages=1 unwatched_pages=0"
    );
    let runs: Vec<Cover> = (0..MAX_COVER_RUNS + 2).map(|n| run(2 * n)).collect();
    let line = cover_line(64, 0, 18, &runs);
    assert!(line.contains(": second mapping 4 KiB at +0 KiB, second mapping 4 KiB at +8 KiB"));
    assert!(line.ends_with(", 2 more runs"));
}

#[test]
fn a_heap_is_read_whole_before_it_is_first_tracked() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.registry.set_write_tracking_warmup(2);
    for slot in [1, 2] {
        heap.store(slot);
        heap.sync();
        assert!(heap.mirrored(slot));
    }
    assert_eq!(heap.registry.write_tracking_totals().0, 0);
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().0, 1);
}

#[test]
fn takes_that_cost_more_than_reading_all_are_given_up_for_a_while() {
    let heap = Heap::new(WriteTrackingMode::On);
    heap.registry.set_write_tracking_warmup(1);
    heap.sync();
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals(), (1, 0, 0));
    // As many faults as make three seconds.
    heap.told.0.lock().unwrap().2 = 1_000_000;
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals(), (1, 1, 1_000_000));
    heap.told.0.lock().unwrap().2 = 0;
    // Read whole: a store nobody noted is mirrored.
    heap.store(5);
    for _ in 0..64 {
        heap.sync();
    }
    assert!(heap.mirrored(5));
    assert_eq!(heap.registry.write_tracking_totals().0, 1);
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().0, 2);
}

#[test]
fn heavy_commit_time_does_not_trip_budget_backoff_on_either_side() {
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorRange};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
        GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::time::Duration;

    struct SlowCommitHost {
        inner: MockHost,
        write_delay: Duration,
    }
    impl HostGpu for SlowCommitHost {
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
        fn map_buffer(&self, b: BufferId, off: u64, sz: u64) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(b, off, sz)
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
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            std::thread::sleep(self.write_delay);
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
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
        fn begin_render_pass(&self, l: CommandListId, d: &RenderPassDesc<'_>) -> GpuResult<()> {
            self.inner.begin_render_pass(l, d)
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
        fn bind_graphics_pipeline(&self, l: CommandListId, p: GraphicsPipelineId) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(l, p)
        }
        fn bind_compute_pipeline(&self, l: CommandListId, p: ComputePipelineId) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(l, p)
        }
        fn set_root_constants(&self, l: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(l, rc)
        }
        fn set_root_descriptor(&self, l: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(l, rd)
        }
        fn set_descriptor_table(&self, l: CommandListId, t: DescriptorTable<'_>) -> GpuResult<()> {
            self.inner.set_descriptor_table(l, t)
        }
        fn set_vertex_buffers(
            &self,
            l: CommandListId,
            f: u32,
            v: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(l, f, v)
        }
        fn set_index_buffer(&self, l: CommandListId, v: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(l, v)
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
        fn wait_fence(&self, f: FenceId, v: u64, t: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(f, v, t)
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

    struct Pin;
    impl GuestMemoryPin for Pin {}
    struct FullScanSlowPinner(Duration);
    impl GuestMemoryPinner for FullScanSlowPinner {
        fn pin_readable(&self, _addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            // Only slow down the full-heap scan, simulating a larger heap read.
            if size > DESCRIPTOR_HANDLE_INCREMENT {
                std::thread::sleep(self.0);
            }
            Some(Box::new(Pin))
        }
    }

    let make_slow_heap = |write_delay: Duration, full_scan_delay: Duration| {
        let mut heap = Heap::new(WriteTrackingMode::On);
        let slow_host: Arc<dyn HostGpu> = Arc::new(SlowCommitHost {
            inner: MockHost::new(),
            write_delay,
        });
        let host_heap = slow_host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::Sampler,
                count: SLOTS,
                shader_visible: true,
            })
            .expect("host heap");
        let address = heap.memory.as_ptr() as usize;
        let byte_len = SLOTS as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: SLOTS,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new_detached(
                Arc::clone(&slow_host),
                host_heap,
            ))),
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; SLOTS as usize]),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0; SLOTS as usize].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking { address, byte_len }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        heap.registry = DescriptorRegistry::new();
        heap.registry.set_memory_hooks(
            Some(Arc::new(move |_| {
                Some(crate::exports::GuestVirtualAllocation {
                    allocation_base: address,
                    allocation_size: byte_len,
                    region_base: address,
                    region_size: byte_len,
                    committed: true,
                    protection: 0x04,
                    is_physical: false,
                })
            })),
            Some(Arc::new(FullScanSlowPinner(full_scan_delay))),
        );
        heap.registry
            .try_insert(Arc::clone(&entry))
            .expect("insert");
        heap.registry
            .set_write_tracking(Arc::new(heap.told.clone()), WriteTrackingMode::On);
        heap.registry.set_write_tracking_warmup(1);
        heap.host = slow_host;
        heap.entry = entry;
        heap
    };

    // Case 1: Tracked side excludes slow `write_descriptors` (80ms) so it stays well below the
    // full-scan baseline (30ms) and does NOT trip backoff.
    let heap = make_slow_heap(Duration::from_millis(80), Duration::from_millis(30));
    heap.sync(); // Warmup full read (scan >= 30ms)
    heap.sync(); // Start tracking
    heap.store(5);
    heap.told.written(5);
    heap.sync(); // Tracked take + scan (< 5ms) + slow commit (80ms)
    assert!(heap.mirrored(5));
    assert_eq!(
        heap.registry.write_tracking_totals().1,
        0,
        "slow commit during tracked sync must not trip Budget backoff"
    );

    // Case 2: Full-scan side excludes slow `write_descriptors` (150ms), so a 60ms fault cost
    // (20,000 pages * 3us) still exceeds the fast scan-only baseline (even under CI jitter) and
    // stays well below the commit delay, tripping backoff.
    let heap = make_slow_heap(Duration::from_millis(150), Duration::ZERO);
    heap.store(2);
    heap.sync(); // Warmup full read with slow commit (150ms) but fast scan-only time
    heap.sync(); // Start tracking
    heap.told.0.lock().unwrap().2 = 20_000;
    heap.sync();
    assert_eq!(
        heap.registry.write_tracking_totals().1,
        1,
        "slow commit during full read must not inflate full-scan baseline"
    );
}

#[test]
fn written_runs_are_read_under_one_pin() {
    struct Pin;
    impl GuestMemoryPin for Pin {}
    struct Pinner(Arc<AtomicUsize>);
    impl GuestMemoryPinner for Pinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(Pin))
        }
    }
    let heap = Heap::new(WriteTrackingMode::On);
    heap.sync();
    let pins = Arc::new(AtomicUsize::new(0));
    heap.registry
        .set_memory_hooks(None, Some(Arc::new(Pinner(Arc::clone(&pins)))));
    let slots = [1, 20, 21, 40, 63];
    for slot in slots {
        heap.store(slot);
        heap.told.written(slot);
    }
    heap.store(30);
    heap.sync();
    assert_eq!(pins.load(Ordering::SeqCst), 1);
    for slot in slots {
        assert!(heap.mirrored(slot), "slot {slot}");
    }
    assert!(!heap.mirrored(30), "between two written runs");
}

#[test]
fn changed_pages_are_counted_from_the_heaps_first_page_and_once_a_frame() {
    let heap = Heap::new(WriteTrackingMode::On);
    let entry = &heap.entry;
    // Half way into a page: slot 64 lies in the second one.
    let address = 4096 * 7 + 2048;
    let pages = |slots: &[u32], frame| changed_pages(entry, address, slots.iter().copied(), frame);
    assert_eq!(pages(&[0, 1, 63], 1), (1, 1));
    assert_eq!(pages(&[64, 2], 1), (2, 1));
    assert_eq!(pages(&[64], 1), (1, 0));
    assert_eq!(pages(&[64], 2), (1, 1));
    assert_eq!(pages(&[], 2), (0, 0));
}

/// Every import of guest memory has an [`crate::resource::ActiveHostImportRegistry`] guard.
#[cfg(windows)]
#[test]
fn an_import_guard_keeps_its_pages_unwatched_while_it_lives() {
    use crate::resource::ActiveHostImportRegistry;
    const VIEW: usize = 64 * 1024;
    const SIZE: usize = 8 * VIEW;
    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let section = Arc::new(nyxia_os::PhysicalSection::allocate(SIZE).expect("section"));
    let region = memory
        .reserve_physical_at(None, SIZE, VIEW)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            SIZE,
            &[nyxia_os::PhysicalMapping {
                va_offset: 0,
                len: SIZE,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(region.base(), SIZE)
        .expect("tracked");
    let imports = ActiveHostImportRegistry::default();
    let per_view = VIEW / 4096;
    let reserved = imports.try_reserve(region.base() + VIEW, 16).expect("free");
    let (_, _, clamped) = imports
        .try_reserve_clamped(
            region.base() + 3 * VIEW,
            16,
            region.base() + 3 * VIEW,
            region.base() + 4 * VIEW,
            VIEW,
        )
        .expect("free");
    tracked.take().expect("live");
    assert_eq!(tracked.unwatched_pages(), (0, 2 * per_view));
    drop((reserved, clamped));
    // Reported once more, and watched again.
    assert_eq!(
        tracked.take().expect("live").ranges,
        [VIEW..2 * VIEW, 3 * VIEW..4 * VIEW]
    );
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert_eq!(tracked.take().expect("live").ranges, []);
    drop(tracked);
    memory.free(region).expect("free");
}

#[test]
fn copy_source_fast_path_skips_unchanged_owned_and_clean_tracked_placed_slots() {
    struct CountingPin;
    impl GuestMemoryPin for CountingPin {}
    struct CountingPinner {
        pins: Arc<AtomicUsize>,
        batched_calls: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for CountingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(CountingPin))
        }
        fn query_and_pin_readable_runs(
            &self,
            _start: usize,
            _end: usize,
            _base: usize,
            _align: usize,
            _max_steps: usize,
        ) -> Option<Vec<(usize, usize, Box<dyn GuestMemoryPin>)>> {
            self.batched_calls.fetch_add(1, Ordering::SeqCst);
            None
        }
    }

    // 1. Placed heap with WriteTrackingMode::On: clean tracked slot skips pins entirely.
    let heap = Heap::new(WriteTrackingMode::On);
    heap.store(2);
    heap.sync();
    assert!(heap.mirrored(2));

    let pins = Arc::new(AtomicUsize::new(0));
    let batched = Arc::new(AtomicUsize::new(0));
    heap.registry.set_memory_hooks(
        None,
        Some(Arc::new(CountingPinner {
            pins: Arc::clone(&pins),
            batched_calls: Arc::clone(&batched),
        })),
    );
    assert!(
        heap.registry
            .sync_copy_source_range(&*heap.host, &heap.entry, 2, 1)
    );
    assert_eq!(pins.load(Ordering::SeqCst), 0);
    assert_eq!(batched.load(Ordering::SeqCst), 0);

    // Dirty slot in tracker falls through and mirrors without false negatives.
    heap.store(3);
    heap.told.written(3);
    assert!(
        heap.registry
            .sync_copy_source_range(&*heap.host, &heap.entry, 3, 1)
    );
    assert!(heap.mirrored(3));

    // Stale slot forces sync even when the tracker reports the page clean.
    heap.entry.set_last_synced_word(4, 0);
    heap.entry.slots.write().unwrap()[4] = CpuDescriptorSlot::Empty;
    heap.store(4);
    heap.entry.tracking.note_stale(4..5);
    assert!(
        heap.registry
            .sync_copy_source_range(&*heap.host, &heap.entry, 4, 1)
    );
    assert!(heap.mirrored(4));

    // 2. Untracked Placed heap, count == 1: single-slot inline slot_diff skips batched run query.
    let untracked = Heap::with(None);
    untracked.store(1);
    untracked.sync();
    assert!(untracked.mirrored(1));
    let pins_u = Arc::new(AtomicUsize::new(0));
    let batched_u = Arc::new(AtomicUsize::new(0));
    untracked.registry.set_memory_hooks(
        None,
        Some(Arc::new(CountingPinner {
            pins: Arc::clone(&pins_u),
            batched_calls: Arc::clone(&batched_u),
        })),
    );
    assert!(
        untracked
            .registry
            .sync_copy_source_range(&*untracked.host, &untracked.entry, 1, 1)
    );
    assert_eq!(pins_u.load(Ordering::SeqCst), 1);
    assert_eq!(batched_u.load(Ordering::SeqCst), 0);

    // 3. Owned shader-visible heap with last_synced: unchanged small range skips sync_heap_range
    // while changed slot mirrors properly.
    let (owned_storage, owned_slots) = try_alloc_descriptor_heap_storage(8).expect("storage");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let host_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc {
            kind: DescriptorKind::Sampler,
            count: 8,
            shader_visible: true,
        })
        .expect("host heap");
    let owned_entry = Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(OwnedDescriptorHeap::new_detached(
            Arc::clone(&host),
            host_heap,
        ))),
        slots: RwLock::new(owned_slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: vec![0; 8].into(),
        cpu_backing: HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(owned_storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    let owned_reg = DescriptorRegistry::new();
    let token = owned_reg
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            Descriptor::Sampler(SamplerDesc::default()),
            None,
        )
        .expect("token");
    if let HeapCpuBacking::Owned(ref backing) = owned_entry.cpu_backing {
        backing.get(2).unwrap().write_words(token);
    }
    assert!(owned_reg.sync_copy_source_range(&*host, &owned_entry, 2, 1));
    assert!(matches!(
        owned_entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
    ));
    // Repeat unchanged: fast path succeeds and keeps mirrored slot intact.
    assert!(owned_reg.sync_copy_source_range(&*host, &owned_entry, 0, 8));
    assert!(matches!(
        owned_entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
    ));
}

#[cfg(windows)]
#[test]
fn write_track_is_range_clean_tracks_writes_holds_and_exclusions() {
    const VIEW: usize = 64 * 1024;
    const SIZE: usize = 4 * VIEW;
    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let section = Arc::new(nyxia_os::PhysicalSection::allocate(SIZE).expect("section"));
    let region = memory
        .reserve_physical_at(None, SIZE, VIEW)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            SIZE,
            &[nyxia_os::PhysicalMapping {
                va_offset: 0,
                len: SIZE,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(region.base(), SIZE)
        .expect("tracked");
    assert!(tracked.is_range_clean(0, 32));
    assert!(tracked.is_range_clean(VIEW, 32));
    // Write to chunk 0 triggers fault -> chunk 0 dirty, chunk 1 still clean.
    unsafe {
        std::ptr::write_volatile(region.base() as *mut u8, 0xAB);
    }
    assert!(!tracked.is_range_clean(0, 32));
    assert!(tracked.is_range_clean(VIEW, 32));
    // Active host_write hold marks its page not clean.
    let hold = nyxia_os::write_track::host_write(region.base() + VIEW, 64);
    assert!(!tracked.is_range_clean(VIEW, 32));
    drop(hold);
    // Take clears dirty bits and re-arms.
    let _ = tracked.take().expect("live");
    assert!(tracked.is_range_clean(0, 32));
    assert!(tracked.is_range_clean(VIEW, 32));
    drop(tracked);
    memory.free(region).expect("free");
}

#[test]
fn filtered_heap_sync_scans_only_requested_heaps() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let reg = DescriptorRegistry::new();
    let make_placed = |slots: u32| {
        let (memory, mirror) = try_alloc_descriptor_heap_storage(slots).expect("storage");
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::Sampler,
                count: slots,
                shader_visible: true,
            })
            .expect("host heap");
        let address = memory.as_ptr() as usize;
        let byte_len = slots as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: slots,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new_detached(
                Arc::clone(&host),
                host_heap,
            ))),
            slots: RwLock::new(mirror),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0; slots as usize].into(),
            cpu_backing: HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(memory)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        let _ = (address, byte_len);
        reg.try_insert(Arc::clone(&entry)).expect("insert");
        entry
    };
    let a = make_placed(4);
    let b = make_placed(4);
    let token = reg
        .intern_xbox_token(
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            Descriptor::Sampler(SamplerDesc::default()),
            None,
        )
        .expect("token");
    if let HeapCpuBacking::Owned(ref backing) = a.cpu_backing {
        backing.get(0).unwrap().write_words(token);
    }
    if let HeapCpuBacking::Owned(ref backing) = b.cpu_backing {
        backing.get(0).unwrap().write_words(token);
    }
    let only_a: std::collections::HashSet<_> = a.host_heap_id().into_iter().collect();
    let covered = reg.sync_shader_visible_heaps_filtered(&*host, Some(&only_a));
    assert!(covered.contains(&(Arc::as_ptr(&a) as usize)));
    assert!(!covered.contains(&(Arc::as_ptr(&b) as usize)));
    assert!(matches!(
        a.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
    ));
    assert!(matches!(
        b.slots.read().unwrap()[0],
        CpuDescriptorSlot::Empty
    ));
    // Passing None falls back to scanning all shader-visible heaps.
    let covered_all = reg.sync_shader_visible_heaps_filtered(&*host, None);
    assert!(covered_all.contains(&(Arc::as_ptr(&a) as usize)));
    assert!(covered_all.contains(&(Arc::as_ptr(&b) as usize)));
    assert!(matches!(
        b.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
    ));
}

#[cfg(windows)]
#[test]
fn evicting_overlapping_placed_import_unblocks_write_tracking_without_protecting_live_import() {
    use crate::cmdlist::{BufferAddressRegistry, EvictSlabScope, UmaAutoImporter};
    use crate::resource::{
        ActiveHostImportRegistry, EvictableExternalHostImport, ExternalHostImportBacking,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage};
    use std::sync::atomic::AtomicBool;

    const VIEW: usize = 64 * 1024;
    const SIZE: usize = 4 * VIEW;
    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}

    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let section = Arc::new(nyxia_os::PhysicalSection::allocate(SIZE).expect("section"));
    let region = memory
        .reserve_physical_at(None, SIZE, VIEW)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            SIZE,
            &[nyxia_os::PhysicalMapping {
                va_offset: 0,
                len: SIZE,
                section,
                section_offset: 0,
            }],
        )
        .expect("map");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let imports = Arc::new(ActiveHostImportRegistry::default());
    let buf_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = UmaAutoImporter::new(Arc::clone(&host), Arc::clone(&buf_addrs), None, None, true)
        .with_active_host_imports(Arc::clone(&imports));

    // A placed buffer imports all 4 views (holding device_hold over the full range).
    let buf_id = host
        .create_buffer(&BufferDesc::new(SIZE as u64, BufferUsage::CONSTANT))
        .expect("buf");
    let range_guard = imports.try_reserve(region.base(), SIZE).expect("reserve");
    range_guard.used_as(nyxia_os::write_track::DeviceUse::PlacedBuffer);
    let evictable: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: region.base() as u64,
            size: SIZE as u64,
            buf_id,
            pin: Box::new(DummyPin),
            range_guard,
            evicted: Arc::new(AtomicBool::new(false)),
        })));
    uma.register_evictable_placed_import(Arc::downgrade(&evictable));

    // Write tracking starts on the middle 2 views (simulating a placed descriptor heap overlapping
    // the larger placed buffer): pages MUST remain unwatched while the import is live!
    let heap_base = region.base() + VIEW;
    let heap_len = 2 * VIEW;
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(heap_base, heap_len)
        .expect("tracked");
    let _ = tracked.take().expect("live");
    assert_eq!(tracked.unwatched_pages(), (0, heap_len / 4096));

    // Exclude the descriptor heap range and evict the overlapping import: once evicted and its
    // `range_guard` drops, write tracking frees those pages and watches 100% of the heap.
    let guard = imports.exclude_range(heap_base, heap_len).expect("exclude");
    let (cs, ce) = guard.range();
    assert_eq!((cs, ce), (heap_base, heap_base + heap_len));
    let evicted =
        uma.evict_overlapping_slabs_detailed(&[(cs as u64, ce as u64)], EvictSlabScope::All);
    assert_eq!(evicted, vec![(region.base() as u64, SIZE as u64)]);
    // Final report of newly-freed pages, then fully watched.
    assert_eq!(tracked.take().expect("live").ranges, [0..heap_len]);
    assert_eq!(tracked.unwatched_pages(), (0, 0));
    assert!(tracked.is_range_clean(0, 32));
    // Re-importing the descriptor heap range is blocked while the guard lives.
    assert!(imports.try_reserve(heap_base, heap_len).is_none());

    drop(guard);
    drop(tracked);
    memory.free(region).expect("free");
}

#[cfg(windows)]
#[test]
fn auto_only_eviction_preserves_placed_import_and_excludes_free_subranges() {
    use crate::cmdlist::{BufferAddressRegistry, EvictSlabScope, UmaAutoImporter};
    use crate::resource::{
        ActiveHostImportRegistry, EvictableExternalHostImport, ExternalHostImportBacking,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage};
    use std::sync::atomic::AtomicBool;

    const VIEW: usize = nyxia_os::ALLOCATION_GRANULARITY;
    const SIZE: usize = 3 * VIEW;
    struct DummyPin;
    impl GuestMemoryPin for DummyPin {}

    nyxia_os::write_track::enable();
    let memory = nyxia_os::default_memory();
    let s0 = Arc::new(nyxia_os::PhysicalSection::allocate(VIEW).expect("section 0"));
    let s1 = Arc::new(nyxia_os::PhysicalSection::allocate(VIEW).expect("section 1"));
    let s2 = Arc::new(nyxia_os::PhysicalSection::allocate(VIEW).expect("section 2"));
    let region = memory
        .reserve_physical_at(None, SIZE, VIEW)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            SIZE,
            &[
                nyxia_os::PhysicalMapping {
                    va_offset: 0,
                    len: VIEW,
                    section: s0,
                    section_offset: 0,
                },
                nyxia_os::PhysicalMapping {
                    va_offset: VIEW,
                    len: VIEW,
                    section: s1,
                    section_offset: 0,
                },
                nyxia_os::PhysicalMapping {
                    va_offset: 2 * VIEW,
                    len: VIEW,
                    section: s2,
                    section_offset: 0,
                },
            ],
        )
        .expect("map");
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let imports = Arc::new(ActiveHostImportRegistry::default());
    let buf_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = UmaAutoImporter::new(Arc::clone(&host), Arc::clone(&buf_addrs), None, None, true)
        .with_active_host_imports(Arc::clone(&imports));

    let base = region.base();
    // Chunk 0: auto-imported UMA slab.
    let slab_buf = host
        .create_buffer(&BufferDesc::new(VIEW as u64, BufferUsage::CONSTANT))
        .expect("slab buf");
    let slab_guard = imports.try_reserve(base, VIEW).expect("slab reserve");
    slab_guard.used_as(nyxia_os::write_track::DeviceUse::ClampedSlab);
    let slab_evicted = uma.insert_test_slab(
        base as u64,
        VIEW as u64,
        slab_buf,
        Box::new(DummyPin),
        slab_guard,
        false,
    );

    // Chunk 1: explicit evictable placed-buffer import.
    let placed_buf = host
        .create_buffer(&BufferDesc::new(VIEW as u64, BufferUsage::CONSTANT))
        .expect("placed buf");
    let placed_guard = imports
        .try_reserve(base + VIEW, VIEW)
        .expect("placed reserve");
    placed_guard.used_as(nyxia_os::write_track::DeviceUse::PlacedBuffer);
    let placed_evicted = Arc::new(AtomicBool::new(false));
    let evictable: EvictableExternalHostImport =
        Arc::new(Mutex::new(Some(ExternalHostImportBacking {
            base: (base + VIEW) as u64,
            size: VIEW as u64,
            buf_id: placed_buf,
            pin: Box::new(DummyPin),
            range_guard: placed_guard,
            evicted: Arc::clone(&placed_evicted),
        })));
    uma.register_evictable_placed_import(Arc::downgrade(&evictable));

    // Write tracking across all 3 chunks starts with chunks 0 and 1 unwatched.
    let tracked = nyxia_os::write_track::default_write_tracker()
        .track(base, SIZE)
        .expect("tracked");
    let _ = tracked.take().expect("live");
    assert_eq!(tracked.unwatched_pages(), (0, 2 * VIEW / 4096));

    // Evict AutoOnly first, then exclude only non-overlapping chunks.
    let evicted = uma.evict_overlapping_slabs_detailed(
        &[(base as u64, (base + SIZE) as u64)],
        EvictSlabScope::AutoOnly,
    );
    assert_eq!(evicted, vec![(base as u64, VIEW as u64)]);
    assert!(slab_evicted.load(Ordering::SeqCst));
    assert!(uma.find_existing_slab(base as u64, VIEW as u64).is_none());
    assert!(!placed_evicted.load(Ordering::SeqCst));

    let guards = imports.exclude_non_overlapping_ranges(base, SIZE);
    assert_eq!(
        guards
            .iter()
            .map(crate::resource::NoImportRangeGuard::range)
            .collect::<Vec<_>>(),
        vec![(base, base + VIEW), (base + 2 * VIEW, base + 3 * VIEW)]
    );
    assert!(imports.try_reserve(base, VIEW).is_none());
    assert!(imports.try_reserve(base + 2 * VIEW, VIEW).is_none());
    assert!(!imports.overlaps_excluded(base + VIEW, VIEW));

    // Chunk 0 is newly freed (reported once alongside still-unwatched chunk 1); chunk 2 stays
    // watched and clean. On the next take, only chunk 1 (the live explicit placed buffer) reports.
    assert_eq!(tracked.take().expect("live").ranges, [0..2 * VIEW]);
    assert_eq!(tracked.unwatched_pages(), (0, VIEW / 4096));
    assert!(tracked.is_range_clean(0, 32));
    assert!(!tracked.is_range_clean(VIEW, 32));
    assert!(tracked.is_range_clean(2 * VIEW, 32));
    assert_eq!(tracked.take().expect("live").ranges, [VIEW..2 * VIEW]);

    drop(guards);
    assert!(!imports.overlaps_excluded(base, VIEW));
    assert!(!imports.overlaps_excluded(base + 2 * VIEW, VIEW));
    drop(evictable);
    drop(tracked);
    memory.free(region).expect("free");
}

#[test]
fn on_mode_skips_token_free_placed_buffer_only_pages_and_rescans_when_needed() {
    const PAGE: usize = 4096;
    const PER_PAGE: u32 = SLOTS_PER_PAGE;
    const TOTAL_PAGES: u32 = 4;
    let heap = Heap::with_slots(Some(WriteTrackingMode::On), TOTAL_PAGES * PER_PAGE);

    // Seed a token on page 0 (watched) and page 2 (inside PlacedBuffer-only range).
    // Pages 1 and 3 remain token-free (last_synced == 0).
    let slot_p0 = 1;
    let slot_p1 = PER_PAGE + 3;
    let slot_p2_seed = 2 * PER_PAGE + 5;
    let slot_p2_new = 2 * PER_PAGE + 6;
    let slot_p3 = 3 * PER_PAGE + 7;
    heap.store(slot_p0);
    heap.store(slot_p2_seed);
    heap.sync(); // Initial full scan mirrors seeded tokens and starts tracking.
    assert!(heap.mirrored(slot_p0));
    assert!(heap.mirrored(slot_p2_seed));

    // Mark pages 1..4 as PlacedBuffer-only excluded.
    let pb_bytes = vec![PAGE..TOTAL_PAGES as usize * PAGE];
    heap.told.set_placed_buffer_only(pb_bytes.clone());
    heap.told
        .set_coverage((0, (TOTAL_PAGES - 1) as usize), TOTAL_PAGES as usize);

    // Store fresh tokens in pages 1, 2, and 3 without changing watched page 0.
    heap.store(slot_p1);
    heap.store(slot_p2_new);
    heap.store(slot_p3);
    heap.told.set_ranges(pb_bytes.clone());
    heap.sync();
    assert!(!heap.mirrored(slot_p1), "empty page 1 must be skipped");
    assert!(
        heap.mirrored(slot_p2_new),
        "non-empty page 2 must still be scanned"
    );
    assert!(!heap.mirrored(slot_p3), "empty page 3 must be skipped");

    // Repeated sync with unchanged placed_buffer_only reuses cache and still skips page 1 & 3.
    heap.told.set_ranges(pb_bytes.clone());
    heap.sync();
    assert!(!heap.mirrored(slot_p1));
    assert!(!heap.mirrored(slot_p3));

    // note_stale inside page 1 forces that page to be scanned.
    heap.entry.tracking.note_stale(slot_p1..slot_p1 + 1);
    heap.told.set_ranges(pb_bytes.clone());
    heap.sync();
    assert!(heap.mirrored(slot_p1), "stale slot must force rescan");
    assert!(!heap.mirrored(slot_p3), "untouched page 3 stays skipped");

    // Dropping the PlacedBuffer on page 3 removes it from placed_buffer_only while keeping it in
    // ranges (as write_track's `again` report does), so page 3 is scanned cleanly.
    heap.told.set_placed_buffer_only(vec![PAGE..3 * PAGE]);
    heap.told.set_ranges(pb_bytes);
    heap.sync();
    assert!(
        heap.mirrored(slot_p3),
        "freed PlacedBuffer page must be rescanned"
    );

    // Check mode keeps scanning/covering PlacedBuffer-only pages.
    let check_heap = Heap::with_slots(Some(WriteTrackingMode::Check), TOTAL_PAGES * PER_PAGE);
    check_heap.sync();
    check_heap.told.set_placed_buffer_only(vec![PAGE..3 * PAGE]);
    check_heap.told.set_ranges(vec![PAGE..3 * PAGE]);
    check_heap.store(slot_p1);
    check_heap.sync();
    assert!(check_heap.mirrored(slot_p1));
    assert_eq!(check_heap.registry.write_tracking_misses(), 0);
}

#[test]
fn budget_stays_active_with_large_skipped_placed_buffer_tail() {
    const PAGE: usize = 4096;
    const TOTAL_PAGES: u32 = 10;
    const WATCHED_PAGES: u32 = 2;
    let heap = Heap::with_slots(Some(WriteTrackingMode::On), TOTAL_PAGES * SLOTS_PER_PAGE);
    heap.registry.set_write_tracking_warmup(1);

    // Warmup full read + start tracking.
    heap.sync();
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().0, 1);

    // 2/10 watched = 20% raw coverage (< 80%), but all 8 tail pages are empty PlacedBuffer-only,
    // so effective coverage is 2/2 = 100% (>= 80%), tolerating BURST_TOLERANCE - 1 spikes.
    let tail = vec![WATCHED_PAGES as usize * PAGE..TOTAL_PAGES as usize * PAGE];
    heap.told.set_placed_buffer_only(tail.clone());
    heap.told.set_coverage(
        (0, (TOTAL_PAGES - WATCHED_PAGES) as usize),
        TOTAL_PAGES as usize,
    );
    heap.told.0.lock().unwrap().2 = 20_000;
    for spike in 0..3 {
        heap.told.set_ranges(tail.clone());
        heap.sync();
        assert_eq!(
            heap.registry.write_tracking_totals().1,
            0,
            "spike {spike} must be tolerated when effective coverage is 100%"
        );
    }
    // The 4th consecutive over-budget sync still backs off as expected.
    heap.told.set_ranges(tail);
    heap.sync();
    assert_eq!(heap.registry.write_tracking_totals().1, 1);

    // Compare against raw low coverage (no placed_buffer_only skips): 1st spike backs off at once.
    let low_cov = Heap::with_slots(Some(WriteTrackingMode::On), TOTAL_PAGES * SLOTS_PER_PAGE);
    low_cov.registry.set_write_tracking_warmup(1);
    low_cov.sync();
    low_cov.sync();
    low_cov.told.set_coverage(
        (0, (TOTAL_PAGES - WATCHED_PAGES) as usize),
        TOTAL_PAGES as usize,
    );
    low_cov.told.0.lock().unwrap().2 = 20_000;
    low_cov.sync();
    assert_eq!(low_cov.registry.write_tracking_totals().1, 1);

    // 100% empty PlacedBuffer-only heap (effective_total_pages == 0) must not panic or divide by 0.
    let all_pb = Heap::with_slots(Some(WriteTrackingMode::On), TOTAL_PAGES * SLOTS_PER_PAGE);
    all_pb.registry.set_write_tracking_warmup(1);
    all_pb.sync();
    all_pb.sync();
    let all = vec![0..TOTAL_PAGES as usize * PAGE];
    all_pb.told.set_placed_buffer_only(all.clone());
    all_pb
        .told
        .set_coverage((0, TOTAL_PAGES as usize), TOTAL_PAGES as usize);
    all_pb.told.set_ranges(all);
    all_pb.sync();
    assert_eq!(all_pb.registry.write_tracking_totals().1, 0);
}

#[test]
fn subtract_runs_and_full_slots_of_handle_boundaries() {
    assert_eq!(
        subtract_runs(vec![0..100], &[20..40, 60..80]),
        vec![0..20, 40..60, 80..100]
    );
    assert_eq!(
        subtract_runs(vec![0..50, 50..100], &[20..80]),
        vec![0..20, 80..100]
    );
    assert_eq!(
        subtract_runs(vec![0..100], &[0..100]),
        Vec::<Range<u32>>::new()
    );
    // Unaligned byte ranges round inward so partially overlapped slots are never excluded.
    let unaligned: Vec<Range<u32>> = full_slots_of(&[16..16 + 4096]).collect();
    assert_eq!(unaligned, vec![1..128]);
}
