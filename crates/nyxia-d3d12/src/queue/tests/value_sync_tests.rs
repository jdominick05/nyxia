//! Unit tests for cross-queue `Wait32/64BitValueX` and `Write32/64BitValueBottomOfPipeX`
//! segment splitting and `ValueSyncScheduler` ordering (#1345).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MemoryClass, ResourceState, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use crate::cmdlist::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, PendingBottomOfPipeWrite, PendingValueWait,
    UmaAutoImporter, new_xbox_command_list_with_uma, xbox_cmdlist_ext_slot_71,
    xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73, xbox_cmdlist_ext_slot_74,
};
use crate::com::{ComPtr, S_OK};
use crate::device::DeviceOrigin;
use crate::exports::{
    GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
};
use crate::fence::{ID3D12Fence, new_fence};
use crate::heap::DescriptorRegistry;
use crate::queue::value_sync::{
    ValueSyncScheduler, eval_value_compare, is_value_wait_satisfied, record_scheduled_bop_writes,
};
use crate::queue::{ID3D12CommandQueue, new_command_queue_for_device};
use crate::resource::{DualDepthUavRegistry, UploadTracker};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC,
};

const PAGE_READWRITE: u32 = 0x04;

struct NoopPin;
impl GuestMemoryPin for NoopPin {}

struct SyntheticPinner;
impl GuestMemoryPinner for SyntheticPinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        (addr != 0 && size > 0).then(|| Box::new(NoopPin) as Box<dyn GuestMemoryPin>)
    }

    fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        (addr != 0 && size > 0).then(|| Box::new(NoopPin) as Box<dyn GuestMemoryPin>)
    }
}

/// Host wrapper that records every `fill_buffer` marker, `global_barriers`, and fence signal
/// in exact `submit()` execution order.
struct OrderRecordingHost {
    inner: MockHost,
    list_events: Mutex<HashMap<CommandListId, Vec<String>>>,
    submitted_events: Mutex<Vec<String>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    global_barrier_count: AtomicU64,
}

impl OrderRecordingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            list_events: Mutex::new(HashMap::new()),
            submitted_events: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            global_barrier_count: AtomicU64::new(0),
        }
    }

    fn events(&self) -> Vec<String> {
        self.submitted_events.lock().unwrap().clone()
    }

    fn destroyed_buffers(&self) -> Vec<BufferId> {
        self.destroyed_buffers.lock().unwrap().clone()
    }

    fn record_op(&self, list: CommandListId, label: String) {
        self.list_events
            .lock()
            .unwrap()
            .entry(list)
            .or_default()
            .push(label);
    }
}

impl HostGpu for OrderRecordingHost {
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
        self.inner.destroy_buffer(id)
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn map_buffer(
        &self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, map: gantry_host_api::MappedRange<'_>) {
        self.inner.unmap_buffer(map)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id)
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id)
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id)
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
        self.inner.descriptors_written(range)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id)
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id)
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id)
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.list_events.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list)
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.list_events.lock().unwrap().insert(list, Vec::new());
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.list_events.lock().unwrap().insert(list, Vec::new());
        self.inner.reset_command_list(list)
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
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.record_op(list, format!("fill:0x{:x}", fill.data));
        Ok(())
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
    fn begin_render_pass(&self, list: CommandListId, pass: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, pass)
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
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        for b in barriers {
            self.record_op(
                list,
                if *b == GlobalBarrier::FULL {
                    "global_barrier:FULL".to_string()
                } else {
                    "global_barrier:other".to_string()
                },
            );
        }
        self.inner.global_barriers(list, barriers).or(Ok(()))
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let list_map = self.list_events.lock().unwrap();
        let mut out = self.submitted_events.lock().unwrap();
        for &cmd in desc.command_lists {
            if let Some(ev) = list_map.get(&cmd) {
                for item in ev {
                    if item == "global_barrier:FULL" {
                        self.global_barrier_count.fetch_add(1, Ordering::Relaxed);
                    }
                    out.push(item.clone());
                }
            }
        }
        if let Some(sig) = desc.signal {
            out.push(format!("signal:{}", sig.value));
        }
        drop(out);
        drop(list_map);
        self.inner.submit(desc)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id)
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn signal_fence(&self, id: FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(id, value)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id)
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
    fn resize_swapchain(&self, id: SwapchainId, w: u32, h: u32) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, w, h)
    }
}

fn make_queue(
    host: &Arc<dyn HostGpu>,
    ty: u32,
    scheduler: &Arc<ValueSyncScheduler>,
    va_query: Option<VirtualAllocationQueryCallback>,
    pinner: Option<Arc<dyn GuestMemoryPinner>>,
) -> ComPtr<ID3D12CommandQueue> {
    let q = new_command_queue_for_device(
        Arc::clone(host),
        Arc::new(UploadTracker::default()),
        Arc::new(DescriptorRegistry::new()),
        D3D12_COMMAND_QUEUE_DESC {
            ty,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
        None,
        None,
        va_query.clone(),
    );
    q.state.set_guest_memory_access(va_query, pinner);
    // SAFETY: Freshly created unique `ComPtr`.
    unsafe {
        (*q.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(scheduler));
    }
    q
}

fn make_cmdlist(
    host: &Arc<dyn HostGpu>,
    ty: u32,
    va_query: Option<VirtualAllocationQueryCallback>,
    pinner: Option<Arc<dyn GuestMemoryPinner>>,
) -> ComPtr<ID3D12GraphicsCommandList> {
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = Some(Arc::new(UmaAutoImporter::new(
        Arc::clone(host),
        Arc::clone(&buffer_addrs),
        va_query,
        pinner,
        true,
    )));
    new_xbox_command_list_with_uma(
        Arc::clone(host),
        Arc::new(DescriptorRegistry::new()),
        buffer_addrs,
        Arc::new(DualDepthUavRegistry::default()),
        uma,
        ty,
        std::ptr::null_mut(),
    )
    .expect("create xbox cmdlist")
}

fn make_va_query_for_range(base: usize, len: usize) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr: usize| {
        (addr >= base && addr < base + len).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: len,
            region_base: base,
            region_size: len,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

fn make_buf(host: &Arc<dyn HostGpu>) -> BufferId {
    host.create_buffer(&BufferDesc {
        size: 64,
        memory: MemoryClass::Device,
        usage: BufferUsage {
            copy_dest: true,
            ..BufferUsage::default()
        },
        initial_state: ResourceState::CopyDest,
    })
    .unwrap()
}

fn close_cl(cl: &ComPtr<ID3D12GraphicsCommandList>) {
    let vt = unsafe { &*cl.vtbl };
    assert_eq!(unsafe { (vt.close)(cl.as_void_ptr()) }, S_OK);
}

fn exec_cl(q: &ComPtr<ID3D12CommandQueue>, cl: &ComPtr<ID3D12GraphicsCommandList>) {
    let ptr = cl.as_void_ptr();
    unsafe { super::super::submit::queue_execute_command_lists(q.as_void_ptr(), 1, &ptr) };
}

fn sig_q(q: &ComPtr<ID3D12CommandQueue>, fence: &ComPtr<ID3D12Fence>, val: u64) {
    assert_eq!(
        unsafe { super::super::submit::queue_signal(q.as_void_ptr(), fence.as_void_ptr(), val) },
        S_OK
    );
}

#[test]
fn eval_value_compare_covers_d3d12_comparison_funcs_and_fail_open() {
    assert!(!eval_value_compare(5, 1, 5)); // NEVER
    assert!(eval_value_compare(4, 2, 5)); // LESS
    assert!(!eval_value_compare(5, 2, 5));
    assert!(eval_value_compare(5, 3, 5)); // EQUAL
    assert!(!eval_value_compare(4, 3, 5));
    assert!(eval_value_compare(5, 4, 5)); // LESS_EQUAL
    assert!(!eval_value_compare(6, 4, 5));
    assert!(eval_value_compare(6, 5, 5)); // GREATER
    assert!(!eval_value_compare(5, 5, 5));
    assert!(eval_value_compare(4, 6, 5)); // NOT_EQUAL
    assert!(!eval_value_compare(5, 6, 5));
    assert!(eval_value_compare(5, 7, 5)); // GREATER_EQUAL
    assert!(!eval_value_compare(4, 7, 5));
    assert!(eval_value_compare(0, 8, u64::MAX)); // ALWAYS
    assert!(eval_value_compare(0, 0, 99)); // unknown -> fail open
    assert!(eval_value_compare(0, 99, 99)); // unknown -> fail open
}

#[test]
fn scheduled_words_handles_32bit_and_64bit_updates() {
    let mut words = HashMap::new();
    let mut next_gen = 1u64;
    record_scheduled_bop_writes(
        &mut words,
        &mut next_gen,
        &[PendingBottomOfPipeWrite::U64 {
            address: 0x1000,
            value: 0x0000_0002_0000_0001,
        }],
    );
    assert_eq!(words.get(&0x1000).map(|&(v, _)| v), Some(1));
    assert_eq!(words.get(&0x1004).map(|&(v, _)| v), Some(2));
    // Overwriting only the low 32-bit word leaves the high word intact.
    record_scheduled_bop_writes(
        &mut words,
        &mut next_gen,
        &[PendingBottomOfPipeWrite::U32 {
            address: 0x1000,
            value: 7,
        }],
    );
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            address: 0x1000,
            compare_op: 3, // EQUAL
            value: 0x0000_0002_0000_0007,
            is_64: true,
        },
        None,
        None,
    ));
    // Wait32 truncates upper 32 bits of expected value.
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            address: 0x1000,
            compare_op: 3, // EQUAL
            value: 0xFFFF_FFFF_0000_0007,
            is_64: false,
        },
        None,
        None,
    ));
}

#[test]
fn cross_queue_out_of_order_submission_orders_producer_compute_signal_consumer() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cells: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let base = cells.as_ptr() as usize;
    let addr1 = base;
    let addr2 = base + 8;
    let va_query = make_va_query_for_range(base, 16);

    let direct_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let compute_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let fence_id = host.create_fence(0).unwrap();
    let compute_fence = new_fence(Arc::clone(&host), fence_id, 0, None);
    compute_fence
        .state
        .set_value_sync_scheduler(Arc::downgrade(&scheduler));
    let buf = make_buf(&host);

    // 1. Compute queue submits Wait64(addr1 >= 10) -> marker 0xC0 -> WriteBOP64(addr2, 20)
    //    followed by Signal(compute_fence, 7).
    let cl_c = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_c.as_void_ptr(), addr1, 7, 10),
            S_OK
        );
    }
    cl_c.state.record_fill_marker_for_test(buf, 0xC0);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_c.as_void_ptr(), addr2, 20, 0),
            S_OK
        );
    }
    close_cl(&cl_c);
    exec_cl(&compute_q, &cl_c);
    sig_q(&compute_q, &compute_fence, 7);

    // Compute and its Signal must still be deferred!
    assert_eq!(scheduler.queued_len_for_test(), 2);
    assert_eq!(host.fence_value(fence_id).unwrap(), 0);
    assert!(raw_host.events().is_empty());

    // 2. Direct queue submits marker 0xD1 -> WriteBOP64(addr1, 10) -> Wait64(addr2 >= 20) -> marker 0xD2.
    let cl_d = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl_d.state.record_fill_marker_for_test(buf, 0xD1);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_d.as_void_ptr(), addr1, 10, 0),
            S_OK
        );
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_d.as_void_ptr(), addr2, 7, 20),
            S_OK
        );
    }
    cl_d.state.record_fill_marker_for_test(buf, 0xD2);
    close_cl(&cl_d);
    exec_cl(&direct_q, &cl_d);

    // Fixpoint drain must have completed all queued work in exact causal order.
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(host.fence_value(fence_id).unwrap() >= 7);

    let events = raw_host.events();
    let idx_d1 = events.iter().position(|e| e == "fill:0xd1").expect("D1");
    let idx_c0 = events.iter().position(|e| e == "fill:0xc0").expect("C0");
    let idx_sig = events
        .iter()
        .position(|e| e == "signal:7")
        .expect("signal 7");
    let idx_d2 = events.iter().position(|e| e == "fill:0xd2").expect("D2");
    assert!(
        idx_d1 < idx_c0,
        "producer must run before compute: {events:?}"
    );
    assert!(
        idx_c0 < idx_sig,
        "compute must run before its Signal: {events:?}"
    );
    assert!(
        idx_c0 < idx_d2,
        "compute must run before consumer: {events:?}"
    );
    assert!(
        raw_host.global_barrier_count.load(Ordering::Relaxed) >= 2,
        "waited segments must prepend GlobalBarrier::FULL: {events:?}"
    );
    // Drop queues to join completion workers and verify guest-RAM BOP writes materialized and
    // retired their `scheduled_words` entries.
    drop(compute_q);
    drop(direct_q);
    assert_eq!(cells[0].load(Ordering::Acquire), 10);
    assert_eq!(cells[1].load(Ordering::Acquire), 20);
    assert_eq!(scheduler.scheduled_word_for_test(addr1 as u64), None);
    assert_eq!(scheduler.scheduled_word_for_test(addr2 as u64), None);
}

#[test]
fn multiphase_single_command_list_interleaves_without_deadlock() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cells: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    let base = cells.as_ptr() as usize;
    let (a, b, c, d) = (base, base + 8, base + 16, base + 24);
    let va_query = make_va_query_for_range(base, 32);

    let q1 = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let q2 = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // Queue 1 list: Wait(A>=1) -> 0x11 -> BOP(B=2) -> Wait(C>=3) -> 0x12 -> BOP(D=4)
    let cl1 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_74(cl1.as_void_ptr(), a, 7, 1), S_OK);
    }
    cl1.state.record_fill_marker_for_test(buf, 0x11);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_72(cl1.as_void_ptr(), b, 2, 0), S_OK);
        assert_eq!(xbox_cmdlist_ext_slot_74(cl1.as_void_ptr(), c, 7, 3), S_OK);
    }
    cl1.state.record_fill_marker_for_test(buf, 0x12);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_72(cl1.as_void_ptr(), d, 4, 0), S_OK);
    }
    close_cl(&cl1);

    // Queue 2 list: 0x21 -> BOP(A=1) -> Wait(B>=2) -> 0x22 -> BOP(C=3) -> Wait(D>=4) -> 0x23
    let cl2 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl2.state.record_fill_marker_for_test(buf, 0x21);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_72(cl2.as_void_ptr(), a, 1, 0), S_OK);
        assert_eq!(xbox_cmdlist_ext_slot_74(cl2.as_void_ptr(), b, 7, 2), S_OK);
    }
    cl2.state.record_fill_marker_for_test(buf, 0x22);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_72(cl2.as_void_ptr(), c, 3, 0), S_OK);
        assert_eq!(xbox_cmdlist_ext_slot_74(cl2.as_void_ptr(), d, 7, 4), S_OK);
    }
    cl2.state.record_fill_marker_for_test(buf, 0x23);
    close_cl(&cl2);

    // Submit q1 first so both phases start blocked.
    exec_cl(&q1, &cl1);
    assert_eq!(scheduler.queued_len_for_test(), 2);

    // Submitting q2 triggers full interleaved fixpoint drain.
    exec_cl(&q2, &cl2);
    assert_eq!(scheduler.queued_len_for_test(), 0);

    let events: Vec<String> = raw_host
        .events()
        .into_iter()
        .filter(|e| e.starts_with("fill:"))
        .collect();
    assert_eq!(
        events,
        vec![
            "fill:0x21",
            "fill:0x11",
            "fill:0x22",
            "fill:0x12",
            "fill:0x23"
        ]
    );
}

#[test]
fn cpu_written_guest_ram_satisfies_wait_and_safety_valve_releases_stuck_head() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::with_safety_valve_timeout(
        Duration::from_millis(50),
    ));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cells: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
    let base = cells.as_ptr() as usize;
    let cpu_addr = base;
    let stuck_addr = base + 4;
    let va_query = make_va_query_for_range(base, 8);

    let copy_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COPY,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // 1. CPU-written 32-bit wait.
    let cl_cpu = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COPY,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_73(cl_cpu.as_void_ptr(), cpu_addr, 7, 42),
            S_OK
        );
    }
    cl_cpu.state.record_fill_marker_for_test(buf, 0xAA);
    close_cl(&cl_cpu);
    exec_cl(&copy_q, &cl_cpu);
    assert_eq!(scheduler.queued_len_for_test(), 1);

    // CPU writes value -> drain wakes it immediately.
    cells[0].store(42, Ordering::Release);
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xaa"));

    // 2. Stuck wait is released by safety valve once idle past timeout.
    let cl_stuck = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COPY,
        Some(va_query),
        Some(pinner),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_73(cl_stuck.as_void_ptr(), stuck_addr, 3, 999),
            S_OK
        );
    }
    cl_stuck.state.record_fill_marker_for_test(buf, 0xBB);
    close_cl(&cl_stuck);
    exec_cl(&copy_q, &cl_stuck);
    assert_eq!(scheduler.queued_len_for_test(), 1);

    scheduler.backdate_progress_for_test(Duration::from_millis(200));
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xbb"));
}

#[test]
fn consecutive_waits_and_bops_coalesce_and_unknown_compare_op_fails_open() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let cells: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let base = cells.as_ptr() as usize;

    let cl = make_cmdlist(&host, D3D12_COMMAND_LIST_TYPE_DIRECT, None, None);
    unsafe {
        // Two consecutive waits coalesce onto segment 0.
        assert_eq!(xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), base, 7, 1), S_OK);
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), base + 8, 3, 2),
            S_OK
        );
        // Unknown compare_op fails open without adding a wait or splitting.
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), base, 99, 123),
            S_OK
        );
        // Two consecutive BOP writes coalesce onto segment 0.
        assert_eq!(xbox_cmdlist_ext_slot_71(cl.as_void_ptr(), base, 5, 0), S_OK);
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl.as_void_ptr(), base + 8, 6, 0),
            S_OK
        );
    }
    let (seg_count, counts, sealed) = cl.state.sync_segments_summary_for_test();
    assert_eq!(seg_count, 1);
    assert_eq!(counts, vec![(2, 2)]);
    assert!(sealed);
}

#[test]
fn zero_wait_fast_path_submits_directly_without_scheduler_queueing() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        None,
        None,
    );
    let buf = make_buf(&host);
    let cl = make_cmdlist(&host, D3D12_COMMAND_LIST_TYPE_DIRECT, None, None);
    cl.state.record_fill_marker_for_test(buf, 0x55);
    close_cl(&cl);
    exec_cl(&q, &cl);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert_eq!(raw_host.global_barrier_count.load(Ordering::Relaxed), 0);
    assert_eq!(raw_host.events(), vec!["fill:0x55"]);
}

#[test]
fn fast_path_bop_progress_on_watched_address_delays_safety_valve_until_satisfied() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::with_safety_valve_timeout(
        Duration::from_millis(80),
    ));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);
    let cell = AtomicU64::new(0);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);

    let consumer_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let producer_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    let cl_consumer = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_consumer.as_void_ptr(), addr, 7, 5),
            S_OK
        );
    }
    cl_consumer.state.record_fill_marker_for_test(buf, 0xC5);
    close_cl(&cl_consumer);
    exec_cl(&consumer_q, &cl_consumer);
    assert_eq!(scheduler.queued_len_for_test(), 1);

    // Fast-path producer writes 1, 2, 3, 4 on the watched address every 35 ms (total > 80 ms timeout).
    // Each BOP refreshes the consumer head's `blocked_since`, so it must NOT be force-released early.
    for val in 1u64..=4 {
        std::thread::sleep(Duration::from_millis(35));
        let cl_prod = make_cmdlist(
            &host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            Some(va_query.clone()),
            Some(Arc::clone(&pinner)),
        );
        unsafe {
            assert_eq!(
                xbox_cmdlist_ext_slot_72(cl_prod.as_void_ptr(), addr, val as usize, 0),
                S_OK
            );
        }
        close_cl(&cl_prod);
        exec_cl(&producer_q, &cl_prod);
        assert_eq!(
            scheduler.queued_len_for_test(),
            1,
            "consumer must remain blocked while watched addr advances (val={val})"
        );
        assert!(!raw_host.events().iter().any(|e| e == "fill:0xc5"));
    }

    // Final write addr=5 releases the consumer immediately.
    let cl_done = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_done.as_void_ptr(), addr, 5, 0),
            S_OK
        );
    }
    close_cl(&cl_done);
    exec_cl(&producer_q, &cl_done);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xc5"));
}

#[test]
fn unrelated_queue_progress_does_not_starve_stuck_head_safety_valve() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::with_safety_valve_timeout(
        Duration::from_millis(60),
    ));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);
    let cells: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let base = cells.as_ptr() as usize;
    let addr_a = base;
    let addr_b = base + 8;
    let va_query = make_va_query_for_range(base, 16);

    let q_stuck = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let q_busy = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // Queue B is stuck on `addr_b == 999`.
    let cl_stuck = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_stuck.as_void_ptr(), addr_b, 3, 999),
            S_OK
        );
    }
    cl_stuck.state.record_fill_marker_for_test(buf, 0xB9);
    close_cl(&cl_stuck);
    exec_cl(&q_stuck, &cl_stuck);
    assert_eq!(scheduler.queued_len_for_test(), 1);
    let stuck_qid = q_stuck.state.queue_id;
    let initial_blocked_since = scheduler
        .queue_head_blocked_since_for_test(stuck_qid)
        .expect("stuck head must have blocked_since");

    // Unrelated progress on `addr_a` must NOT refresh `q_stuck`'s `blocked_since`.
    for val in 1u64..=3 {
        let cl_a = make_cmdlist(
            &host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            Some(va_query.clone()),
            Some(Arc::clone(&pinner)),
        );
        unsafe {
            assert_eq!(
                xbox_cmdlist_ext_slot_72(cl_a.as_void_ptr(), addr_a, val as usize, 0),
                S_OK
            );
        }
        close_cl(&cl_a);
        exec_cl(&q_busy, &cl_a);
    }
    assert_eq!(
        scheduler.queue_head_blocked_since_for_test(stuck_qid),
        Some(initial_blocked_since),
        "unrelated BOP writes must not reset stuck head's deadline"
    );

    // Once `q_stuck`'s own timeout elapses, the safety valve releases it.
    scheduler.backdate_queue_head_for_test(stuck_qid, Duration::from_millis(120));
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xb9"));
}

#[test]
fn materialized_bop_retires_scheduled_word_so_cpu_reset_is_observed() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cell = AtomicU64::new(0);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);

    let prod_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let cons_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // Fast-path BOP writes 10 to `addr`.
    let cl_prod = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_prod.as_void_ptr(), addr, 10, 0),
            S_OK
        );
    }
    close_cl(&cl_prod);
    exec_cl(&prod_q, &cl_prod);

    // Join completion worker so guest-RAM store definitely landed and retired `scheduled_words`.
    drop(prod_q);
    assert_eq!(cell.load(Ordering::Acquire), 10);
    assert_eq!(scheduler.scheduled_word_for_test(addr as u64), None);

    // CPU resets the counter back to 0.
    cell.store(0, Ordering::Release);

    // Consumer waiting for `addr >= 10` must now block (seeing guest RAM 0, not stale scheduled 10).
    let cl_cons = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query),
        Some(pinner),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_cons.as_void_ptr(), addr, 7, 10),
            S_OK
        );
    }
    cl_cons.state.record_fill_marker_for_test(buf, 0xE1);
    close_cl(&cl_cons);
    exec_cl(&cons_q, &cl_cons);
    assert_eq!(scheduler.queued_len_for_test(), 1);
    assert!(!raw_host.events().iter().any(|e| e == "fill:0xe1"));

    // Writing 10 on CPU now wakes it cleanly.
    cell.store(10, Ordering::Release);
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xe1"));
}

#[test]
fn reset_while_deferred_preserves_scratch_and_recording_epoch() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);
    let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        None,
        Arc::clone(&device_timeline),
        Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        )),
    ));

    let cell = AtomicU64::new(0);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);

    let prod_q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let cons_q = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::clone(&upload_tracker),
        Arc::new(DescriptorRegistry::new()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
        None,
        None,
        Some(va_query.clone()),
    );
    cons_q
        .state
        .set_guest_memory_access(Some(va_query.clone()), Some(Arc::clone(&pinner)));
    // SAFETY: Freshly created unique `ComPtr`.
    unsafe {
        (*cons_q.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(&scheduler));
    }

    let scratch_buf = make_buf(&host);
    let marker_buf = make_buf(&host);
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = UmaAutoImporter::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Some(va_query),
        Some(Arc::clone(&pinner)),
        true,
    );
    let cl_cons = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        buffer_addrs,
        Arc::new(DualDepthUavRegistry::default()),
        Some(Arc::new(uma)),
        None,
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
        Some(Arc::clone(&device_timeline)),
        None,
        Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        )),
        None,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("cl_cons");

    let rec_epoch = cl_cons.state.pin_recording_epoch_for_test();
    assert!(device_timeline.is_epoch_active_pinned(rec_epoch));
    cl_cons.state.push_scratch_buffer_for_test(scratch_buf);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_cons.as_void_ptr(), addr, 7, 42),
            S_OK
        );
    }
    cl_cons.state.record_fill_marker_for_test(marker_buf, 0xC3);
    close_cl(&cl_cons);
    exec_cl(&cons_q, &cl_cons);

    // Deferred segment is queued waiting on `addr >= 42`.
    assert_eq!(scheduler.queued_len_for_test(), 1);
    assert!(!raw_host.events().iter().any(|e| e == "fill:0xc3"));

    // Reset immediately while the deferred submission is still queued.
    let reset_hr = unsafe {
        let vtbl = (*cl_cons.as_void_ptr().cast::<*const usize>()).cast::<usize>();
        let reset_fn: unsafe extern "win64" fn(
            *mut std::ffi::c_void,
            *mut std::ffi::c_void,
            *mut std::ffi::c_void,
        ) -> i32 = std::mem::transmute(*vtbl.add(10));
        reset_fn(
            cl_cons.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(reset_hr, S_OK);

    // While deferred, scratch_buf must NOT be destroyed and rec_epoch must STILL be active pinned!
    assert!(
        !raw_host.destroyed_buffers().contains(&scratch_buf),
        "scratch buffer destroyed while deferred submission was still queued"
    );
    assert!(
        device_timeline.is_epoch_active_pinned(rec_epoch),
        "recording epoch released while deferred submission was still queued"
    );

    // Now unblock via producer BOP write.
    let cl_prod = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(make_va_query_for_range(addr, 8)),
        Some(pinner),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_prod.as_void_ptr(), addr, 42, 0),
            S_OK
        );
    }
    close_cl(&cl_prod);
    exec_cl(&prod_q, &cl_prod);

    // Deferred segment drains onto `cons_q`; recording_epoch transitions from active to submitted.
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(raw_host.events().iter().any(|e| e == "fill:0xc3"));
    assert!(
        !device_timeline.is_epoch_active_pinned(rec_epoch),
        "recording epoch should have transitioned to submitted after drain"
    );

    // Dropping `cons_q` waits for its timeline fence and reaps the retired scratch buffer.
    drop(cons_q);
    assert!(
        raw_host.destroyed_buffers().contains(&scratch_buf),
        "scratch buffer should be destroyed after queue reaper completes"
    );
}
