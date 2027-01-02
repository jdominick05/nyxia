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
    submit_calls: Mutex<Vec<Vec<CommandListId>>>,
    created_cmdlists: Mutex<Vec<CommandListId>>,
    destroyed_cmdlists: Mutex<Vec<CommandListId>>,
    reset_cmdlists: Mutex<Vec<CommandListId>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    fail_next_submit: Mutex<Option<gantry_host_api::GpuError>>,
    global_barrier_count: AtomicU64,
    fence_value_calls: AtomicU64,
}

impl OrderRecordingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            list_events: Mutex::new(HashMap::new()),
            submitted_events: Mutex::new(Vec::new()),
            submit_calls: Mutex::new(Vec::new()),
            created_cmdlists: Mutex::new(Vec::new()),
            destroyed_cmdlists: Mutex::new(Vec::new()),
            reset_cmdlists: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            fail_next_submit: Mutex::new(None),
            global_barrier_count: AtomicU64::new(0),
            fence_value_calls: AtomicU64::new(0),
        }
    }

    fn events(&self) -> Vec<String> {
        self.submitted_events.lock().unwrap().clone()
    }

    fn submit_calls(&self) -> Vec<Vec<CommandListId>> {
        self.submit_calls.lock().unwrap().clone()
    }

    fn clear_tracking(&self) {
        self.submitted_events.lock().unwrap().clear();
        self.submit_calls.lock().unwrap().clear();
        self.created_cmdlists.lock().unwrap().clear();
        self.destroyed_cmdlists.lock().unwrap().clear();
        self.reset_cmdlists.lock().unwrap().clear();
    }

    fn created_cmdlists(&self) -> Vec<CommandListId> {
        self.created_cmdlists.lock().unwrap().clone()
    }

    fn destroyed_cmdlists(&self) -> Vec<CommandListId> {
        self.destroyed_cmdlists.lock().unwrap().clone()
    }

    fn reset_cmdlists(&self) -> Vec<CommandListId> {
        self.reset_cmdlists.lock().unwrap().clone()
    }

    fn set_fail_next_submit(&self, err: Option<gantry_host_api::GpuError>) {
        *self.fail_next_submit.lock().unwrap() = err;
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
        let id = self.inner.create_command_list(kind)?;
        self.created_cmdlists.lock().unwrap().push(id);
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.destroyed_cmdlists.lock().unwrap().push(list);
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
        self.reset_cmdlists.lock().unwrap().push(list);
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
        self.submit_calls
            .lock()
            .unwrap()
            .push(desc.command_lists.to_vec());
        if let Some(err) = self.fail_next_submit.lock().unwrap().take() {
            return Err(err);
        }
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
        self.fence_value_calls.fetch_add(1, Ordering::Relaxed);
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

#[test]
fn direct_first_submit_on_value_sync_skips_replay_and_resubmit_replays() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cell = AtomicU64::new(1);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    let cl = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl.state.record_fill_marker_for_test(buf, 0xA1);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), addr, 7, 1), S_OK);
    }
    cl.state.record_fill_marker_for_test(buf, 0xA2);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_72(cl.as_void_ptr(), addr, 2, 0), S_OK);
    }
    close_cl(&cl);

    let orig_ids: Vec<CommandListId> = cl
        .state
        .segment_ids_for_test()
        .into_iter()
        .map(|id| id.expect("recorded segment id"))
        .collect();
    assert_eq!(orig_ids.len(), 2);
    raw_host.clear_tracking();

    // First submit: direct-take skips replay and submits the exact recorded segment IDs in one
    // batched `HostGpu::submit` call, creating only 1 pooled barrier command list for the waited
    // segment.
    exec_cl(&q, &cl);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert_eq!(raw_host.created_cmdlists().len(), 1);
    let submits = raw_host.submit_calls();
    assert_eq!(submits.len(), 1);
    assert_eq!(submits[0].len(), 3);
    assert_eq!(submits[0][0], orig_ids[0]);
    assert_ne!(submits[0][1], orig_ids[0]);
    assert_ne!(submits[0][1], orig_ids[1]);
    assert_eq!(submits[0][2], orig_ids[1]);
    assert_eq!(
        raw_host.events(),
        vec!["fill:0xa1", "global_barrier:FULL", "fill:0xa2", "signal:1"]
    );
    // Recorded segment IDs were moved out, while wait/BOP metadata stays intact.
    assert_eq!(cl.state.segment_ids_for_test(), vec![None, None]);
    assert!(cl.state.has_value_waits());
    assert_eq!(
        cl.state.sync_segments_summary_for_test().1,
        vec![(0, 0), (1, 1)]
    );
    // Taken recorded segments are retired into the ticket-aware command-list pool (not destroyed
    // immediately) until their submission ticket completes or the pool drops.
    let mut pooled_after_submit = false;
    for kind in [
        gantry_host_api::command::CommandListKind::Graphics,
        gantry_host_api::command::CommandListKind::Compute,
        gantry_host_api::command::CommandListKind::Direct,
        gantry_host_api::command::CommandListKind::Copy,
    ] {
        let (ready, pending) = q.state.cmdlist_pool_counts_for_test(kind);
        if ready + pending > 0 {
            pooled_after_submit = true;
        }
    }
    assert!(
        pooled_after_submit,
        "expected taken segments to be retired into cmdlist_pool instead of destroyed"
    );

    // Second submit WITHOUT Reset: must detect `resubmitted == true` (including missing IDs) and
    // replay cleanly with brand-new host command lists.
    let (resub_segs, resubmitted) = cl
        .state
        .collect_closed_segments_for_submit()
        .expect("still closed");
    assert!(resubmitted);
    assert!(resub_segs.is_empty());

    raw_host.clear_tracking();
    exec_cl(&q, &cl);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    let resub_calls = raw_host.submit_calls();
    assert_eq!(resub_calls.len(), 1);
    assert_eq!(resub_calls[0].len(), 3);
    for &id in &resub_calls[0] {
        assert!(
            !orig_ids.contains(&id),
            "resubmit must replay onto fresh command lists"
        );
    }
    assert_eq!(
        raw_host.events(),
        vec!["fill:0xa1", "global_barrier:FULL", "fill:0xa2", "signal:2"]
    );
    // Replay created 2 segment command lists and reused the pooled barrier command list (0 extra
    // barrier create).
    assert_eq!(raw_host.created_cmdlists().len(), 2);
}

#[test]
fn reset_while_deferred_after_direct_take_allocates_fresh_cmdlist() {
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
    cl_cons.state.push_scratch_buffer_for_test(scratch_buf);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_cons.as_void_ptr(), addr, 7, 42),
            S_OK
        );
    }
    cl_cons.state.record_fill_marker_for_test(marker_buf, 0xC4);
    close_cl(&cl_cons);

    let orig_id = cl_cons.state.segment_ids_for_test()[0].expect("orig seg id");
    raw_host.clear_tracking();
    exec_cl(&cons_q, &cl_cons);

    // Blocked in scheduler with `orig_id` transferred (not recreated, not destroyed).
    assert_eq!(scheduler.queued_len_for_test(), 1);
    assert_eq!(cl_cons.state.segment_ids_for_test(), vec![None]);
    assert!(raw_host.created_cmdlists().is_empty());
    assert!(!raw_host.destroyed_cmdlists().contains(&orig_id));

    // Reset while deferred MUST allocate a fresh command list and NEVER touch `orig_id`.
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
    let new_id = cl_cons.state.segment_ids_for_test()[0].expect("fresh seg id after Reset");
    assert_ne!(new_id, orig_id);
    assert!(!raw_host.reset_cmdlists().contains(&orig_id));
    assert!(!raw_host.destroyed_cmdlists().contains(&orig_id));
    assert!(!raw_host.destroyed_buffers().contains(&scratch_buf));
    assert!(device_timeline.is_epoch_active_pinned(rec_epoch));

    // Unblock via producer BOP write: `orig_id` executes and is retired into the ticket-aware
    // pool rather than destroyed immediately.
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

    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert!(
        raw_host
            .submit_calls()
            .iter()
            .any(|ids| ids.contains(&orig_id))
    );
    let (_, pending_compute) = cons_q
        .state
        .cmdlist_pool_counts_for_test(gantry_host_api::command::CommandListKind::Compute);
    let (ready_compute, _) = cons_q
        .state
        .cmdlist_pool_counts_for_test(gantry_host_api::command::CommandListKind::Compute);
    assert!(
        ready_compute + pending_compute > 0,
        "expected orig_id to be retired into cmdlist_pool after unblock submit"
    );
    assert!(!raw_host.destroyed_cmdlists().contains(&orig_id));
    assert!(!raw_host.destroyed_cmdlists().contains(&new_id));
    assert!(!device_timeline.is_epoch_active_pinned(rec_epoch));

    drop(cons_q);
    drop(prod_q);
    assert!(raw_host.destroyed_buffers().contains(&scratch_buf));
    assert!(
        raw_host.destroyed_cmdlists().contains(&orig_id),
        "pooled orig_id must be destroyed cleanly when the last pool owner drops"
    );
}

#[test]
fn direct_take_commits_va_table_uploads_and_handles_rt_timestamps() {
    use crate::cmdlist::va_table::GpuVaTableOwner;
    use crate::rt_control::tests::TimestampTestHost;
    use crate::rt_control::{RtControlConfig, RtControlState, RtTimestampCollector};

    // Part A: VA-table upload is committed after direct-take submit (not discarded).
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);
    let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let deferred_buf_reaper = Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
        Arc::clone(&device_timeline),
    ));
    let va_owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        deferred_buf_reaper,
    ));

    let cell = AtomicU64::new(1);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let cl_va = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let seg_cmd = cl_va.state.segment_ids_for_test()[0].expect("seg cmd");
    let upload = va_owner
        .sync_snapshot_with_copy(seg_cmd, CommandListKind::Graphics)
        .expect("va upload");
    assert!(upload.uploaded_new_version);
    let uploaded_version = upload.binding.header.version;
    cl_va.state.push_pending_va_table_upload_for_test(upload);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_va.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    close_cl(&cl_va);
    assert!(va_owner.published_versions_for_test().is_empty());
    exec_cl(&q, &cl_va);
    assert_eq!(
        va_owner.published_versions_for_test(),
        vec![uploaded_version]
    );

    // Part B: RT timestamp slots commit on direct-take submit and release on abort/drop.
    let ts_raw = Arc::new(TimestampTestHost::new(true, 1_000_000_000));
    let ts_host: Arc<dyn HostGpu> = ts_raw;
    let ts_scheduler = Arc::new(ValueSyncScheduler::new());
    let collector = RtTimestampCollector::with_capacity(Arc::clone(&ts_host), 1, false);
    let ts_q = make_queue(
        &ts_host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &ts_scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));

    let make_ts_cl = || {
        crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&ts_host),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            Arc::new(DualDepthUavRegistry::default()),
            Some(Arc::new(UmaAutoImporter::new(
                Arc::clone(&ts_host),
                Arc::new(BufferAddressRegistry::default()),
                Some(va_query.clone()),
                Some(Arc::clone(&pinner)),
                true,
            ))),
            None,
            Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
            None,
            None,
            Arc::clone(&rt_control),
            Some(Arc::clone(&collector)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("ts cl")
    };

    // Abort case: blocked direct-taken list drops -> slot is released back into the ring!
    let s_abort = collector.try_acquire_slot().expect("slot for abort");
    assert!(collector.try_acquire_slot().is_none());
    let cl_abort = make_ts_cl();
    cl_abort
        .state
        .push_rt_timestamp_slot_for_test(s_abort.slot_index);
    cell.store(0, Ordering::Release);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_abort.as_void_ptr(), addr, 7, 5),
            S_OK
        );
    }
    close_cl(&cl_abort);
    exec_cl(&ts_q, &cl_abort);
    assert_eq!(ts_scheduler.queued_len_for_test(), 1);
    assert_eq!(cl_abort.state.recorded_rt_timestamps_len_for_test(), 0);
    assert!(collector.try_acquire_slot().is_none());
    ts_scheduler.abort_queue(ts_q.state.queue_id);
    let s_commit = collector
        .try_acquire_slot()
        .expect("slot released after abort");
    assert_eq!(s_commit.slot_index, s_abort.slot_index);

    // Commit case: ready direct-taken list submits -> slot transitions to in-flight (not
    // immediately free while unharvested).
    let cl_ok = make_ts_cl();
    cl_ok
        .state
        .push_rt_timestamp_slot_for_test(s_commit.slot_index);
    cell.store(5, Ordering::Release);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_ok.as_void_ptr(), addr, 7, 5),
            S_OK
        );
    }
    close_cl(&cl_ok);
    exec_cl(&ts_q, &cl_ok);
    assert_eq!(ts_scheduler.queued_len_for_test(), 0);
    // Mock/TimestampHost completes immediately on submit, so `harvest_completed()` either already
    // reaped it or holds it until the fence reaches `ticket`. Confirm it never went through
    // `release_unsubmitted_slots` by checking the command list transferred it cleanly.
    assert_eq!(cl_ok.state.recorded_rt_timestamps_len_for_test(), 0);
}

#[test]
fn same_queue_batches_consecutive_ready_segments_with_distinct_barriers() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cell = AtomicU64::new(10);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // Multi-segment list: [A (unwaited), B (waited), C (unwaited), D (waited)] — all ready.
    let cl = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl.state.record_fill_marker_for_test(buf, 0xA1);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), addr, 7, 1), S_OK);
    }
    cl.state.record_fill_marker_for_test(buf, 0xB1);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl.as_void_ptr(), addr, 10, 0),
            S_OK
        );
    }
    cl.state.record_fill_marker_for_test(buf, 0xC1);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), addr, 7, 1), S_OK);
    }
    cl.state.record_fill_marker_for_test(buf, 0xD1);
    close_cl(&cl);

    let seg_ids: Vec<CommandListId> = cl
        .state
        .segment_ids_for_test()
        .into_iter()
        .map(|id| id.expect("seg id"))
        .collect();
    assert_eq!(seg_ids.len(), 4);
    raw_host.clear_tracking();

    exec_cl(&q, &cl);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    // Note: B has bop_write on `addr`, and C does NOT wait on `addr`, so [A, b1, B, C] batch
    // together; D waits on `addr` which B's BOP touched, so D runs in a second submit right after
    // B's scheduled_word update!
    let calls = raw_host.submit_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].len(), 4);
    assert_eq!(calls[0][0], seg_ids[0]);
    let b1 = calls[0][1];
    assert_eq!(calls[0][2], seg_ids[1]);
    assert_eq!(calls[0][3], seg_ids[2]);
    assert_eq!(calls[1].len(), 2);
    let b2 = calls[1][0];
    assert_eq!(calls[1][1], seg_ids[3]);
    assert!(!seg_ids.contains(&b1));
    assert!(!seg_ids.contains(&b2));

    // Also test a pure ready waited+unwaited batch with NO intervening BOP write on the same word:
    // all 4 segments + 2 distinct barrier command lists MUST submit in ONE `HostGpu::submit`!
    raw_host.clear_tracking();
    let cl2 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(make_va_query_for_range(addr, 8)),
        Some(Arc::new(SyntheticPinner)),
    );
    cl2.state.record_fill_marker_for_test(buf, 0x11);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl2.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    cl2.state.record_fill_marker_for_test(buf, 0x22);
    let cl3 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(make_va_query_for_range(addr, 8)),
        Some(Arc::new(SyntheticPinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl3.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    cl3.state.record_fill_marker_for_test(buf, 0x33);
    close_cl(&cl2);
    close_cl(&cl3);
    let ptrs = [cl2.as_void_ptr(), cl3.as_void_ptr()];
    unsafe {
        crate::queue::submit::queue_execute_command_lists(
            q.as_void_ptr(),
            ptrs.len() as u32,
            ptrs.as_ptr(),
        );
    }
    let calls2 = raw_host.submit_calls();
    assert_eq!(calls2.len(), 1);
    // [seg2_0, barrier_a, seg2_1, barrier_b, seg3_0]
    assert_eq!(calls2[0].len(), 5);
    assert_ne!(
        calls2[0][1], calls2[0][3],
        "waited segments need distinct barrier cmdlists"
    );
    assert_eq!(
        raw_host.events(),
        vec![
            "fill:0x11",
            "global_barrier:FULL",
            "fill:0x22",
            "global_barrier:FULL",
            "fill:0x33",
            "signal:3",
        ]
    );
}

#[test]
fn same_queue_batching_stops_at_bop_dep_signal_wait_and_cross_queue_wakeup() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cell = AtomicU64::new(1);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let buf = make_buf(&host);

    // (a) Same-queue BOP clearing a flag stops batching so the following wait observes the new
    //     scheduled value `0` instead of the stale guest RAM value `1`.
    let q_a = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let cl_clear_then_wait = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    cl_clear_then_wait
        .state
        .record_fill_marker_for_test(buf, 0x01);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_clear_then_wait.as_void_ptr(), addr, 0, 0),
            S_OK
        );
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_clear_then_wait.as_void_ptr(), addr, 3, 1),
            S_OK
        );
    }
    cl_clear_then_wait
        .state
        .record_fill_marker_for_test(buf, 0x02);
    close_cl(&cl_clear_then_wait);
    raw_host.clear_tracking();
    exec_cl(&q_a, &cl_clear_then_wait);
    // First segment submitted and set scheduled_word=0; second segment MUST now block!
    assert_eq!(raw_host.submit_calls().len(), 1);
    assert_eq!(raw_host.events(), vec!["fill:0x1", "signal:1"]);
    assert_eq!(scheduler.queued_len_for_test(), 1);
    // Because MockHost completes immediately, the completion worker may already have materialized
    // `0` into guest RAM and retired the matching `scheduled_words` entry.
    assert!(
        scheduler.scheduled_word_for_test(addr as u64) == Some(0)
            || cell.load(Ordering::Acquire) == 0
    );
    scheduler.abort_queue(q_a.state.queue_id);
    // Join `q_a`'s completion worker so the deferred BOP write of `0` cannot race with subtest (b).
    drop(q_a);
    assert_eq!(cell.load(Ordering::Acquire), 0);
    assert_eq!(scheduler.scheduled_word_for_test(addr as u64), None);

    // (b) Cross-queue wakeup: Queue B (lower queue_id) is blocked waiting on `addr == 7`; Queue A
    //     has [A0 (no BOP), A1 (writes addr=7), A2 (no BOP)]. Queue A batches [A0, A1] and stops
    //     right after A1 so B0 wakes and submits strictly before A2!
    let q_b = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let q_a2 = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let cl_b = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_b.as_void_ptr(), addr, 3, 7),
            S_OK
        );
    }
    cl_b.state.record_fill_marker_for_test(buf, 0xB0);
    close_cl(&cl_b);
    exec_cl(&q_b, &cl_b);
    assert_eq!(scheduler.queued_len_for_test(), 1);

    let cl_a0_w = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    cell.store(1, Ordering::Release);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_a0_w.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    cl_a0_w.state.record_fill_marker_for_test(buf, 0xA0);
    close_cl(&cl_a0_w);
    let cl_a1 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    cl_a1.state.record_fill_marker_for_test(buf, 0xA1);
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_72(cl_a1.as_void_ptr(), addr, 7, 0),
            S_OK
        );
    }
    close_cl(&cl_a1);
    let cl_a2 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    cl_a2.state.record_fill_marker_for_test(buf, 0xA2);
    close_cl(&cl_a2);

    raw_host.clear_tracking();
    let ptrs_w = [
        cl_a0_w.as_void_ptr(),
        cl_a1.as_void_ptr(),
        cl_a2.as_void_ptr(),
    ];
    unsafe {
        crate::queue::submit::queue_execute_command_lists(
            q_a2.as_void_ptr(),
            ptrs_w.len() as u32,
            ptrs_w.as_ptr(),
        );
    }
    let calls = raw_host.submit_calls();
    assert_eq!(
        calls.len(),
        3,
        "expected [barrier,A0,A1], [barrier,B0], [A2]"
    );
    assert_eq!(calls[0].len(), 3, "first submit: [barrier, A0, A1]");
    assert_eq!(calls[1].len(), 2, "second submit: [barrier, B0]");
    assert_eq!(calls[2].len(), 1, "third submit: [A2]");
    assert_eq!(
        raw_host.events(),
        vec![
            "global_barrier:FULL",
            "fill:0xa0",
            "fill:0xa1",
            "signal:1",
            "global_barrier:FULL",
            "fill:0xb0",
            "signal:1",
            "fill:0xa2",
            "signal:2",
        ]
    );
    assert_eq!(scheduler.queued_len_for_test(), 0);
    // Join subtest (b) workers so the deferred BOP write of `7` cannot race with subtest (c).
    drop(q_a2);
    drop(q_b);

    // (c) Batching stops cleanly at a `Signal` in the same queue FIFO.
    let q_c = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let fence_id = host.create_fence(0).expect("fence id");
    let fence = new_fence(Arc::clone(&host), fence_id, 0, None);
    let cl_sig_0 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl_sig_0.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    cl_sig_0.state.record_fill_marker_for_test(buf, 0x51);
    close_cl(&cl_sig_0);
    let cl_sig_1 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl_sig_1.state.record_fill_marker_for_test(buf, 0x52);
    close_cl(&cl_sig_1);

    // Hold `q_c` with a blocked head, enqueue Signal and `cl_sig_1`, then unblock via CPU write.
    raw_host.clear_tracking();
    cell.store(0, Ordering::Release);
    exec_cl(&q_c, &cl_sig_0);
    unsafe {
        crate::queue::submit::queue_signal(q_c.as_void_ptr(), fence.as_void_ptr(), 9);
    }
    exec_cl(&q_c, &cl_sig_1);
    assert_eq!(scheduler.queued_len_for_test(), 3);
    cell.store(1, Ordering::Release);
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert_eq!(
        raw_host.events(),
        vec![
            "global_barrier:FULL",
            "fill:0x51",
            "signal:1",
            "signal:9",
            "fill:0x52",
            "signal:2",
        ]
    );
}

#[test]
fn batch_submit_failure_cleans_up_cmdlists_epoch_and_meta() {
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

    let cell = AtomicU64::new(1);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let q = new_command_queue_for_device(
        Arc::clone(&host),
        upload_tracker,
        Arc::new(DescriptorRegistry::new()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
        None,
        None,
        Some(va_query.clone()),
    );
    q.state
        .set_guest_memory_access(Some(va_query.clone()), Some(Arc::clone(&pinner)));
    unsafe {
        (*q.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(&scheduler));
    }
    let buf = make_buf(&host);
    let cl = crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(DualDepthUavRegistry::default()),
        Some(Arc::new(UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::new(BufferAddressRegistry::default()),
            Some(va_query),
            Some(pinner),
            true,
        ))),
        None,
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
        Some(Arc::clone(&device_timeline)),
        None,
        Arc::new(crate::rt_control::RtControlState::with_config(
            crate::rt_control::RtControlConfig::default(),
        )),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cl");

    let rec_epoch = cl.state.pin_recording_epoch_for_test();
    assert!(device_timeline.is_epoch_active_pinned(rec_epoch));
    cl.state.record_fill_marker_for_test(buf, 0xF1);
    unsafe {
        assert_eq!(xbox_cmdlist_ext_slot_74(cl.as_void_ptr(), addr, 7, 1), S_OK);
    }
    cl.state.record_fill_marker_for_test(buf, 0xF2);
    close_cl(&cl);
    let seg_ids: Vec<CommandListId> = cl
        .state
        .segment_ids_for_test()
        .into_iter()
        .map(|id| id.expect("seg id"))
        .collect();
    raw_host.clear_tracking();
    raw_host.set_fail_next_submit(Some(gantry_host_api::GpuError::DeviceLost));

    exec_cl(&q, &cl);
    assert_eq!(scheduler.queued_len_for_test(), 0);
    // Both transferred segment command lists must be destroyed.
    for id in &seg_ids {
        assert!(raw_host.destroyed_cmdlists().contains(id));
    }
    // The pooled barrier command list must be destroyed (not returned reusable) on submit error.
    let created = raw_host.created_cmdlists();
    assert_eq!(created.len(), 1);
    assert!(raw_host.destroyed_cmdlists().contains(&created[0]));
    // Epoch pin released, deferred_in_flight back to 0, reaper marked failed.
    assert!(!device_timeline.is_epoch_active_pinned(rec_epoch));
    assert_eq!(cl.state.deferred_in_flight_for_test(), 0);
    assert!(
        q.state
            .timeline
            .lock()
            .unwrap()
            .as_ref()
            .expect("timeline")
            .reaper
            .is_failed()
    );
}

#[test]
fn drain_ready_hoists_reaping_once_per_queue_across_multiple_batches() {
    use crate::queue::value_sync::{DeferredSegment, SharedListSubmissionMeta};

    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw_host) as Arc<dyn HostGpu>;
    let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        None,
        Arc::clone(&device_timeline),
        Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        )),
    ));
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let q = new_command_queue_for_device(
        Arc::clone(&host),
        Arc::clone(&upload_tracker),
        Arc::new(DescriptorRegistry::new()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
        None,
        None,
        None,
    );
    unsafe {
        (*q.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(&scheduler));
    }
    let ctx = q.state.queue_submit_ctx();

    // Create a scratch buffer gated on a future ticket so `reaper.reap_completed()` polls
    // `host.fence_value()` whenever it is invoked.
    let init_fence = host.create_fence(0).unwrap();
    let reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        init_fence,
    ));
    let scratch_buf = make_buf(&host);
    reaper.retire(999, vec![scratch_buf]);
    *ctx.timeline.lock().unwrap() = Some(crate::queue::QueueTimeline {
        reaper: Arc::clone(&reaper),
        next_ticket: 1,
        last_worker_ticket: 0,
        worker: None,
    });
    ctx.has_timeline.store(true, Ordering::Release);

    let make_seg = |bop_addr: u64, bop_val: u32, wait_addr: Option<(u64, u32)>| {
        let cmd_id = ctx
            .cmdlist_pool
            .acquire_recorded(CommandListKind::Graphics)
            .unwrap();
        host.begin_command_list(cmd_id).unwrap();
        host.end_command_list(cmd_id).unwrap();
        let shared = Arc::new(SharedListSubmissionMeta {
            va_uploads: Mutex::new(Vec::new()),
            replay_epoch: Mutex::new(None),
            recording_epoch: Mutex::new(None),
            submit_sync_epoch: Mutex::new(None),
            _retained_handles: Default::default(),
            shadow_arena: None,
            is_shadow_mode: false,
            referenced_shadow_heaps: Arc::new(Vec::new()),
            xbox_texture_transitions: Vec::new(),
            texture_state_transitions: Vec::new(),
            pending_rbs: Mutex::new(Vec::new()),
            pending_uma_copies: Mutex::new(Vec::new()),
            pending_query_resolves: Mutex::new(Vec::new()),
            host: Arc::clone(&host),
            cl_for_epoch_and_scratch: None,
            has_scratch: false,
            submitted_reset_gen: 0,
            last_submitted_ticket: Mutex::new(None),
            deferred_released: std::sync::atomic::AtomicBool::new(false),
            frame_inspect: Mutex::new(None),
            remaining_segments: std::sync::atomic::AtomicUsize::new(1),
        });
        DeferredSegment {
            queue_ctx: ctx.clone(),
            cmd_id: Some(cmd_id),
            value_waits: wait_addr
                .into_iter()
                .map(|(address, value)| PendingValueWait {
                    address,
                    compare_op: 3, // EQUAL
                    value: u64::from(value),
                    is_64: false,
                })
                .collect(),
            bop_writes: vec![PendingBottomOfPipeWrite::U32 {
                address: bop_addr,
                value: bop_val,
            }],
            dispatch_count: 0,
            split_compute: false,
            pinner: None,
            va_query: None,
            scheduler_weak: Some(Arc::downgrade(&scheduler)),
            shared,
        }
    };

    // Enqueue 4 segments on one queue where each segment waits on the BOP write of the previous
    // segment, forcing 4 distinct `execute_queued_segment_batch` calls in one `drain_ready()`.
    let addr = 0x1000_0000u64;
    scheduler.enqueue_segments(
        ctx.queue_id,
        vec![
            make_seg(addr, 1, None),
            make_seg(addr, 2, Some((addr, 1))),
            make_seg(addr, 3, Some((addr, 2))),
            make_seg(addr, 4, Some((addr, 3))),
        ],
    );

    raw_host.clear_tracking();
    raw_host.fence_value_calls.store(0, Ordering::Release);
    scheduler.drain_ready();

    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert_eq!(raw_host.submit_calls().len(), 4);
    assert_eq!(
        raw_host.fence_value_calls.load(Ordering::Acquire),
        1,
        "expected hoisted reaper.reap_completed() to poll fence_value once per queue per drain"
    );

    reaper.drain_clean_for_test(999);
}

#[test]
fn consolidated_submit_snapshots_preserve_pre_scan_and_post_submit_semantics() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&raw_host) as Arc<dyn HostGpu>;
    let device_timeline = Arc::new(crate::resource::DeviceTimeline::new());
    let upload_tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        None,
        Arc::clone(&device_timeline),
        Arc::new(crate::resource::DeferredBufferReaper::with_timeline(
            Arc::clone(&device_timeline),
        )),
    ));
    let q = new_command_queue_for_device(
        Arc::clone(&host),
        upload_tracker,
        Arc::new(DescriptorRegistry::new()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        DeviceOrigin::Xbox,
        None,
        None,
        None,
    );

    let make_cl = || {
        crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            Arc::new(DualDepthUavRegistry::default()),
            None,
            None,
            Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
            Some(Arc::clone(&device_timeline)),
            None,
            Arc::new(crate::rt_control::RtControlState::with_config(
                crate::rt_control::RtControlConfig::default(),
            )),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cl")
    };

    // Direct-indexed list with no known bound heaps must yield `full_scan_heap_ids == None`
    // (fallback to scanning all shader-visible heaps).
    let cl_direct_unknown = make_cl();
    cl_direct_unknown
        .state
        .set_uses_directly_indexed_heap_for_test(true);
    let entry = cl_direct_unknown.state.pre_scan_for_submit(true);
    assert!(entry.uses_directly_indexed_heap);
    assert!(!entry.has_bound_table_ranges);
    assert!(!entry.has_value_waits);
    assert!(entry.bound_shader_visible_heap_ids.is_none());

    // Direct submit snapshot captures scratch + diag flags under one lock.
    let buf = make_buf(&host);
    cl_direct_unknown.state.push_scratch_buffer_for_test(buf);
    cl_direct_unknown
        .state
        .set_diag_psb_uma_admitted_for_test(true);
    let direct_meta = cl_direct_unknown.state.snapshot_direct_submit_meta();
    assert!(direct_meta.has_scratch);
    assert!(direct_meta.has_diag_psb_uma_admitted);
    assert!(!direct_meta.has_split_compute_segments);
    assert!(!direct_meta.has_pending_va_table_uploads);
    assert!(!direct_meta.has_recorded_rt_timestamps);

    // Deferred submit snapshot increments `deferred_in_flight` and preserves flags.
    assert_eq!(cl_direct_unknown.state.deferred_in_flight_for_test(), 0);
    let deferred_meta = cl_direct_unknown.state.snapshot_deferred_submit_meta(false);
    assert_eq!(cl_direct_unknown.state.deferred_in_flight_for_test(), 1);
    assert!(deferred_meta.has_scratch);
    assert!(!deferred_meta.split_compute);
    assert!(deferred_meta.frame_inspect.is_none());

    // `finish_direct_list_after_submit` transitions recording epoch and records scratch ticket.
    let fence = host.create_fence(0).unwrap();
    let reaper = Arc::new(crate::queue::ScratchBufferReaper::new(
        Arc::clone(&host),
        fence,
    ));
    let rec_epoch = cl_direct_unknown.state.pin_recording_epoch_for_test();
    assert!(device_timeline.is_epoch_active_pinned(rec_epoch));
    let post = cl_direct_unknown
        .state
        .finish_direct_list_after_submit(&reaper, 7, false, true, false, false);
    assert!(post.frame_inspect.is_none());
    assert!(post.last_drawn_rtv0.is_none());
    assert!(!device_timeline.is_epoch_active_pinned(rec_epoch));

    // Clean up deferred_in_flight so drop doesn't wait.
    cl_direct_unknown.state.finish_deferred_submission_aborted();
    reaper.drain_clean_for_test(7);
    let _ = q;
}

#[test]
fn is_value_wait_satisfied_short_circuits_scheduled_words_without_guest_ram_probe() {
    struct CountingPinner {
        pins: AtomicU64,
    }
    impl GuestMemoryPinner for CountingPinner {
        fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pins.fetch_add(1, Ordering::Relaxed);
            (addr != 0 && size > 0).then(|| Box::new(NoopPin) as Box<dyn GuestMemoryPin>)
        }
        fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            (addr != 0 && size > 0).then(|| Box::new(NoopPin) as Box<dyn GuestMemoryPin>)
        }
    }

    let cell = AtomicU64::new(0x0000_0002_0000_0010);
    let addr = (&cell as *const AtomicU64) as usize;
    let query_calls = Arc::new(AtomicU64::new(0));
    let query_calls_cb = Arc::clone(&query_calls);
    let inner_query = make_va_query_for_range(addr, 8);
    let counting_query: VirtualAllocationQueryCallback = Arc::new(move |probe| {
        query_calls_cb.fetch_add(1, Ordering::Relaxed);
        inner_query(probe)
    });
    let counting_pinner = Arc::new(CountingPinner {
        pins: AtomicU64::new(0),
    });
    let pinner: Arc<dyn GuestMemoryPinner> = counting_pinner.clone();

    let mut words = HashMap::new();
    let mut next_gen = 1u64;
    record_scheduled_bop_writes(
        &mut words,
        &mut next_gen,
        &[PendingBottomOfPipeWrite::U64 {
            address: addr as u64,
            value: 0x0000_0002_0000_0005,
        }],
    );

    // 32-bit exact wait resolved from scheduled_words: zero guest probes.
    let wait_eq_32 = PendingValueWait {
        address: addr as u64,
        value: 5,
        compare_op: 3, // EQUAL
        is_64: false,
    };
    assert!(is_value_wait_satisfied(
        &words,
        wait_eq_32,
        Some(&counting_query),
        Some(&pinner),
    ));
    assert!(!is_value_wait_satisfied(
        &words,
        PendingValueWait {
            value: 0x10,
            ..wait_eq_32
        },
        Some(&counting_query),
        Some(&pinner),
    ));
    // 32-bit monotonic wait already satisfied by scheduled_words: zero guest probes.
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            value: 5,
            compare_op: 7, // GREATER_EQUAL
            ..wait_eq_32
        },
        Some(&counting_query),
        Some(&pinner),
    ));
    // 64-bit exact & monotonic waits resolved from both scheduled halves: zero guest probes.
    let wait_64 = PendingValueWait {
        address: addr as u64,
        value: 0x0000_0002_0000_0005,
        compare_op: 3,
        is_64: true,
    };
    assert!(is_value_wait_satisfied(
        &words,
        wait_64,
        Some(&counting_query),
        Some(&pinner),
    ));
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            compare_op: 7,
            ..wait_64
        },
        Some(&counting_query),
        Some(&pinner),
    ));
    assert_eq!(query_calls.load(Ordering::Relaxed), 0);
    assert_eq!(counting_pinner.pins.load(Ordering::Relaxed), 0);

    // Monotonic wait NOT yet satisfied by scheduled_words MUST fall back to guest RAM.
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            value: 0x10,
            compare_op: 7,
            ..wait_eq_32
        },
        Some(&counting_query),
        Some(&pinner),
    ));
    assert!(query_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(counting_pinner.pins.load(Ordering::Relaxed), 1);

    // Partial 64-bit scheduled words (low half only) MUST fall back to guest RAM for high half.
    words.remove(&(addr as u64 + 4));
    query_calls.store(0, Ordering::Relaxed);
    counting_pinner.pins.store(0, Ordering::Relaxed);
    assert!(is_value_wait_satisfied(
        &words,
        PendingValueWait {
            value: 0x0000_0002_0000_0005,
            compare_op: 3,
            is_64: true,
            address: addr as u64,
        },
        Some(&counting_query),
        Some(&pinner),
    ));
    assert!(query_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(counting_pinner.pins.load(Ordering::Relaxed), 1);
}

#[test]
fn queued_signal_and_wait_submit_without_dummy_command_lists() {
    let raw_host = Arc::new(OrderRecordingHost::new());
    let host: Arc<dyn HostGpu> = raw_host.clone();
    let scheduler = Arc::new(ValueSyncScheduler::new());
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(SyntheticPinner);

    let cell = AtomicU64::new(0);
    let addr = (&cell as *const AtomicU64) as usize;
    let va_query = make_va_query_for_range(addr, 8);
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);
    let fence_id = host.create_fence(0).expect("fence");
    let fence = new_fence(Arc::clone(&host), fence_id, 0, None);

    let cl0 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(cl0.as_void_ptr(), addr, 7, 1),
            S_OK
        );
    }
    cl0.state.record_fill_marker_for_test(buf, 0x10);
    close_cl(&cl0);

    let cl1 = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query),
        Some(pinner),
    );
    cl1.state.record_fill_marker_for_test(buf, 0x20);
    close_cl(&cl1);

    raw_host.clear_tracking();
    exec_cl(&q, &cl0);
    sig_q(&q, &fence, 7);
    unsafe {
        assert_eq!(
            crate::queue::submit::queue_wait(q.as_void_ptr(), fence.as_void_ptr(), 7),
            S_OK
        );
    }
    exec_cl(&q, &cl1);
    assert_eq!(scheduler.queued_len_for_test(), 4);
    assert_eq!(host.fence_value(fence_id).unwrap(), 0);

    // Unblock and drain: Signal and Wait must submit empty command_lists and preserve ordering.
    cell.store(1, Ordering::Release);
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);
    assert_eq!(host.fence_value(fence_id).unwrap(), 7);

    let calls = raw_host.submit_calls();
    assert_eq!(calls.len(), 4, "expected [seg0], [signal], [wait], [seg1]");
    assert_eq!(calls[0].len(), 2, "first submit: [barrier, cl0]");
    assert!(calls[1].is_empty(), "queued Signal must pass empty lists");
    assert!(calls[2].is_empty(), "queued Wait must pass empty lists");
    assert_eq!(calls[3].len(), 1, "fourth submit: [cl1]");
    // Only the single GlobalBarrier::FULL list for `cl0` was created during drain.
    assert_eq!(raw_host.created_cmdlists().len(), 1);
    assert_eq!(
        raw_host.events(),
        vec![
            "global_barrier:FULL",
            "fill:0x10",
            "signal:1",
            "signal:7",
            "fill:0x20",
            "signal:2",
        ]
    );
}

#[test]
fn value_sync_batches_coalesce_respecting_chunk_and_bop_limits() {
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
    let va_query = make_va_query_for_range(base, 32);
    let q = make_queue(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &scheduler,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    let buf = make_buf(&host);

    // Hold the queue head blocked so all 66 segments enqueue together before draining.
    let head_cl = make_cmdlist(
        &host,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        Some(va_query.clone()),
        Some(Arc::clone(&pinner)),
    );
    unsafe {
        assert_eq!(
            xbox_cmdlist_ext_slot_74(head_cl.as_void_ptr(), base, 7, 1),
            S_OK
        );
    }
    head_cl.state.record_fill_marker_for_test(buf, 0x00);
    close_cl(&head_cl);
    exec_cl(&q, &head_cl);

    let mut extra_cls = Vec::with_capacity(65);
    for i in 1..=65u32 {
        let cl = make_cmdlist(
            &host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            Some(va_query.clone()),
            Some(Arc::clone(&pinner)),
        );
        cl.state.record_fill_marker_for_test(buf, i);
        // Attach independent BOP writes to distinct addresses (none watched by later segments)
        // to exercise batched `note_bop_writes_scheduled` inside one `HostGpu::submit`.
        if i <= 3 {
            let target = base + (i as usize) * 8;
            unsafe {
                assert_eq!(
                    xbox_cmdlist_ext_slot_72(cl.as_void_ptr(), target, (100 + i) as usize, 0),
                    S_OK
                );
            }
        }
        close_cl(&cl);
        exec_cl(&q, &cl);
        extra_cls.push(cl);
    }
    assert_eq!(scheduler.queued_len_for_test(), 66);

    raw_host.clear_tracking();
    cells[0].store(1, Ordering::Release);
    scheduler.drain_ready();
    assert_eq!(scheduler.queued_len_for_test(), 0);

    // 66 ready segments coalesce into [64 segments (+1 barrier = 65 ids), 2 segments].
    let calls = raw_host.submit_calls();
    assert_eq!(
        calls.len(),
        2,
        "expected 66 segments to coalesce into 2 submits"
    );
    assert_eq!(calls[0].len(), 65, "first batch: 1 barrier + 64 segments");
    assert_eq!(calls[1].len(), 2, "second batch: remaining 2 segments");

    // Join completion worker and verify every batched BOP write materialized into guest RAM and
    // retired its `scheduled_words` entry cleanly.
    drop(q);
    for i in 1..=3usize {
        assert_eq!(cells[i].load(Ordering::Acquire), 100 + i as u64);
        assert_eq!(
            scheduler.scheduled_word_for_test((base + i * 8) as u64),
            None
        );
    }
}

#[test]
fn idle_evict_frame_gate_allows_boot_and_throttles_within_presented_frame() {
    let scheduler = ValueSyncScheduler::new();
    // Before first present (`frame == 0`), always allow idle eviction checks.
    assert!(scheduler.should_run_idle_evict_for_frame(0));
    assert!(scheduler.should_run_idle_evict_for_frame(0));
    // Once presenting (`frame > 0`), run at most once per distinct frame ordinal.
    assert!(scheduler.should_run_idle_evict_for_frame(1));
    assert!(!scheduler.should_run_idle_evict_for_frame(1));
    assert!(!scheduler.should_run_idle_evict_for_frame(1));
    assert!(scheduler.should_run_idle_evict_for_frame(2));
    assert!(!scheduler.should_run_idle_evict_for_frame(2));
    assert!(scheduler.should_run_idle_evict_for_frame(0));
}
