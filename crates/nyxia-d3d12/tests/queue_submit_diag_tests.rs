//! Clean-room synthetic tests for M8L: bounded `ID3D12CommandQueue` submit diagnostics.
//!
//! Uses a test-only [`SubmitDiagHost`] forwarding wrapper around Gantry's public
//! `MockHost` to inject synthetic [`GpuError`] values on selected host calls, and
//! isolated child processes to assert process-wide stderr caps and trace gating.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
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
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use nyxia_d3d12::SessionHostGpu;
use nyxia_d3d12::allocator::ID3D12CommandAllocator;
use nyxia_d3d12::cmdlist::{BufferAddressRegistry, ID3D12GraphicsCommandList, new_command_list};
use nyxia_d3d12::com::{
    ComPtr, E_FAIL, HRESULT, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12GRAPHICS_COMMAND_LIST, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::dxgi::FrameSink;
use nyxia_d3d12::exports::D3D12RuntimeContext;
use nyxia_d3d12::fence::{ID3D12Fence, new_fence};
use nyxia_d3d12::heap::DescriptorRegistry;
use nyxia_d3d12::queue::{ID3D12CommandQueue, new_command_queue};
use nyxia_d3d12::resource::UploadTracker;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
};

const TEST_DESC: D3D12_COMMAND_QUEUE_DESC = D3D12_COMMAND_QUEUE_DESC {
    ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
    priority: 7,
    flags: 0x40,
    node_mask: 0x5,
};

const CHILD_MARKER_ENV: &str = "NYXIA_QUEUE_SUBMIT_DIAG_CHILD";

/// Queued synthetic faults popped in FIFO order by the forwarding wrapper.
#[derive(Default)]
struct FaultQueues {
    create_command_list: VecDeque<GpuError>,
    begin_command_list: VecDeque<GpuError>,
    end_command_list: VecDeque<GpuError>,
    submit: VecDeque<GpuError>,
}

/// Recorded shape of the most recent `HostGpu::submit` call.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SubmitShape {
    command_lists: Vec<CommandListId>,
    wait: Option<(FenceId, u64)>,
    signal: Option<(FenceId, u64)>,
}

/// Test-only forwarding `HostGpu` wrapper that injects queued faults.
struct SubmitDiagHost {
    inner: MockHost,
    faults: Mutex<FaultQueues>,
    submit_attempts: AtomicUsize,
    create_list_attempts: AtomicUsize,
    begin_attempts: AtomicUsize,
    end_attempts: AtomicUsize,
    destroy_attempts: AtomicUsize,
    last_submit: Mutex<Option<SubmitShape>>,
    /// `Some` while signals are held back: submissions run but their fences do not advance.
    held_signals: Mutex<Option<Vec<(FenceId, u64)>>>,
}

impl SubmitDiagHost {
    fn new(faults: FaultQueues) -> Self {
        Self {
            inner: MockHost::new(),
            faults: Mutex::new(faults),
            submit_attempts: AtomicUsize::new(0),
            create_list_attempts: AtomicUsize::new(0),
            begin_attempts: AtomicUsize::new(0),
            end_attempts: AtomicUsize::new(0),
            destroy_attempts: AtomicUsize::new(0),
            last_submit: Mutex::new(None),
            held_signals: Mutex::new(None),
        }
    }

    fn reset_attempts(&self) {
        self.submit_attempts.store(0, Ordering::SeqCst);
        self.create_list_attempts.store(0, Ordering::SeqCst);
        self.begin_attempts.store(0, Ordering::SeqCst);
        self.end_attempts.store(0, Ordering::SeqCst);
        self.destroy_attempts.store(0, Ordering::SeqCst);
    }

    fn hold_signals(&self) {
        *self.held_signals.lock().expect("held signals lock") = Some(Vec::new());
    }

    /// Complete the held signals, as the GPU finishing the work would.
    fn release_signals(&self) {
        let held = self.held_signals.lock().expect("held signals lock").take();
        for (fence, value) in held.into_iter().flatten() {
            self.inner
                .signal_fence(fence, value)
                .expect("signal a held fence");
        }
    }

    fn last_submit_shape(&self) -> Option<SubmitShape> {
        self.last_submit.lock().expect("last submit lock").clone()
    }
}

impl HostGpu for SubmitDiagHost {
    fn global_barriers(
        &self,
        _list: CommandListId,
        _barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        Ok(())
    }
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
        self.create_list_attempts.fetch_add(1, Ordering::SeqCst);
        let fault = self
            .faults
            .lock()
            .expect("fault queues lock")
            .create_command_list
            .pop_front();
        if let Some(error) = fault {
            return Err(error);
        }
        self.inner.create_command_list(kind)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.destroy_attempts.fetch_add(1, Ordering::SeqCst);
        self.inner.destroy_command_list(list);
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.begin_attempts.fetch_add(1, Ordering::SeqCst);
        let fault = self
            .faults
            .lock()
            .expect("fault queues lock")
            .begin_command_list
            .pop_front();
        if let Some(error) = fault {
            return Err(error);
        }
        self.inner.begin_command_list(list)
    }

    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.end_attempts.fetch_add(1, Ordering::SeqCst);
        let fault = self
            .faults
            .lock()
            .expect("fault queues lock")
            .end_command_list
            .pop_front();
        if let Some(error) = fault {
            return Err(error);
        }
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
        self.submit_attempts.fetch_add(1, Ordering::SeqCst);
        *self.last_submit.lock().expect("last submit lock") = Some(SubmitShape {
            command_lists: desc.command_lists.to_vec(),
            wait: desc.wait.map(|wait| (wait.fence, wait.value)),
            signal: desc.signal.map(|signal| (signal.fence, signal.value)),
        });
        let fault = self
            .faults
            .lock()
            .expect("fault queues lock")
            .submit
            .pop_front();
        if let Some(error) = fault {
            return Err(error);
        }
        if let Some(signal) = desc.signal
            && let Some(held) = self
                .held_signals
                .lock()
                .expect("held signals lock")
                .as_mut()
        {
            held.push((signal.fence, signal.value));
            let mut unsignalled = SubmitDesc::new(desc.command_lists);
            unsignalled.wait = desc.wait;
            return self.inner.submit(&unsignalled);
        }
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

fn host_pair(faults: FaultQueues) -> (Arc<SubmitDiagHost>, Arc<dyn HostGpu>) {
    let host = Arc::new(SubmitDiagHost::new(faults));
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    (host, dyn_host)
}

fn new_test_queue(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue(host, Arc::new(UploadTracker::default()), TEST_DESC)
}

fn test_fence(
    host: &Arc<SubmitDiagHost>,
    dyn_host: &Arc<dyn HostGpu>,
    initial_value: u64,
) -> (FenceId, ComPtr<ID3D12Fence>) {
    let fence_id = host.create_fence(initial_value).expect("create fence");
    let fence = new_fence(Arc::clone(dyn_host), fence_id, initial_value, None);
    (fence_id, fence)
}

fn call_execute(queue: &ComPtr<ID3D12CommandQueue>, lists: &[*mut c_void]) {
    let vt = unsafe { &*queue.vtbl };
    unsafe {
        (vt.execute_command_lists)(queue.as_void_ptr(), lists.len() as u32, lists.as_ptr());
    }
}

fn call_signal(
    queue: &ComPtr<ID3D12CommandQueue>,
    fence: &ComPtr<ID3D12Fence>,
    value: u64,
) -> HRESULT {
    let vt = unsafe { &*queue.vtbl };
    unsafe { (vt.signal)(queue.as_void_ptr(), fence.as_void_ptr(), value) }
}

fn call_wait(
    queue: &ComPtr<ID3D12CommandQueue>,
    fence: &ComPtr<ID3D12Fence>,
    value: u64,
) -> HRESULT {
    let vt = unsafe { &*queue.vtbl };
    unsafe { (vt.wait)(queue.as_void_ptr(), fence.as_void_ptr(), value) }
}

fn fence_completed_value(fence: &ComPtr<ID3D12Fence>) -> u64 {
    let vt = unsafe { &*fence.vtbl };
    unsafe { (vt.get_completed_value)(fence.as_void_ptr()) }
}

fn cpu_fence_value(fence: &ComPtr<ID3D12Fence>) -> u64 {
    fence.state.cpu_value.load(Ordering::Acquire)
}

/// Closed command list built through the device COM path, matching real callers.
/// Record one command (a UAV barrier on nothing), so that the list takes its host list.
fn open_host_list(list: *mut c_void) {
    let barrier = nyxia_d3d12::types::D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
    // SAFETY: A live command list and one valid barrier.
    unsafe {
        let vtbl = (*list.cast::<ID3D12GraphicsCommandList>()).vtbl;
        ((*vtbl).resource_barrier)(list, 1, &barrier);
    }
}

struct DeviceClosedList {
    _dev: ComPtr<ID3D12Device>,
    cl: ComPtr<ID3D12GraphicsCommandList>,
    _alloc: ComPtr<ID3D12CommandAllocator>,
}

impl DeviceClosedList {
    fn new(host: Arc<dyn HostGpu>) -> Self {
        let dev = create_device(host);
        let dp = dev.as_void_ptr();
        let dvt = unsafe { &*dev.vtbl };

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_allocator)(
                    dp,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        assert!(!alloc_ptr.is_null());
        let alloc = unsafe {
            ComPtr::<ID3D12CommandAllocator>::from_raw_owned(
                alloc_ptr as *mut ID3D12CommandAllocator,
            )
        };

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_list)(
                    dp,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc.as_void_ptr(),
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                )
            },
            S_OK
        );
        assert!(!cl_ptr.is_null());
        let cl = unsafe {
            ComPtr::<ID3D12GraphicsCommandList>::from_raw_owned(
                cl_ptr as *mut ID3D12GraphicsCommandList,
            )
        };
        let cl_vt = unsafe { &*cl.vtbl };
        open_host_list(cl.as_void_ptr());
        assert_eq!(unsafe { (cl_vt.close)(cl.as_void_ptr()) }, S_OK);

        Self {
            _dev: dev,
            cl,
            _alloc: alloc,
        }
    }

    fn ptr(&self) -> *mut c_void {
        self.cl.as_void_ptr()
    }
}

/// Closed command list created directly through the command-list COM constructor.
fn create_closed_list_direct(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12GraphicsCommandList> {
    let cl = new_command_list(
        host,
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create command list");
    let vt = unsafe { &*cl.vtbl };
    open_host_list(cl.as_void_ptr());
    assert_eq!(unsafe { (vt.close)(cl.as_void_ptr()) }, S_OK);
    cl
}

#[test]
fn execute_submit_error_is_observed_void_and_not_retried() {
    let faults = FaultQueues {
        submit: VecDeque::from([
            GpuError::Unsupported("synthetic execute submit"),
            GpuError::Unsupported("synthetic execute submit"),
        ]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let list = DeviceClosedList::new(Arc::clone(&dyn_host));
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let qp = queue.as_void_ptr();
    let header_before = unsafe { *(qp as *const usize) };
    assert_eq!(queue.ref_count(), 1);
    host.reset_attempts();

    let lists = [list.ptr()];
    call_execute(&queue, &lists);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.inner.submissions(), 0);
    let shape = host.last_submit_shape().expect("execute submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.wait, None);
    assert_eq!(shape.signal, None);
    assert_eq!(queue.ref_count(), 1);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);

    call_execute(&queue, &lists);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 2);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(queue.ref_count(), 1);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
}

#[test]
fn duplicate_list_in_batch_replays_and_submits_safely() {
    let (diag, host) = host_pair(FaultQueues::default());
    let list = DeviceClosedList::new(Arc::clone(&host));
    let queue = new_test_queue(host);
    let qp = queue.as_void_ptr();
    let header_before = unsafe { *(qp as *const usize) };

    let lists = [list.ptr(), list.ptr()];
    call_execute(&queue, &lists);

    assert_eq!(diag.inner.submissions(), 1);
    assert_eq!(queue.ref_count(), 1);
    assert_eq!(unsafe { *(qp as *const usize) }, header_before);
}

#[test]
fn signal_submit_error_preserves_e_fail_and_cpu_fallback() {
    let faults = FaultQueues {
        submit: VecDeque::from([GpuError::OutOfMemory]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);

    assert_eq!(call_signal(&queue, &fence, 7), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        0
    );
    let shape = host.last_submit_shape().expect("signal submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.signal, Some((fence_id, 7)));
    assert_eq!(shape.wait, None);
    assert_eq!(fence_completed_value(&fence), 7);
    assert_eq!(cpu_fence_value(&fence), 7);
}

#[test]
fn wait_submit_error_returns_e_fail_without_fence_mutation() {
    let faults = FaultQueues {
        submit: VecDeque::from([GpuError::DeviceLost]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 3);

    assert_eq!(call_wait(&queue, &fence, 9), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        3
    );
    let shape = host.last_submit_shape().expect("wait submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.wait, Some((fence_id, 9)));
    assert_eq!(shape.signal, None);
    assert_eq!(fence_completed_value(&fence), 3);
    assert_eq!(cpu_fence_value(&fence), 3);
}

#[test]
fn signal_pre_submit_failures_preserve_semantics_and_destroy_ownership() {
    // Create-list failure: E_FAIL with no CPU fallback and no destroy (nothing created).
    let faults = FaultQueues {
        create_command_list: VecDeque::from([GpuError::Unsupported("synthetic create list")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);
    assert_eq!(call_signal(&queue, &fence, 5), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        0
    );
    assert_eq!(fence_completed_value(&fence), 0);
    assert_eq!(cpu_fence_value(&fence), 0);

    // Begin-list failure: destroy once, CPU fallback reaches the requested value.
    let faults = FaultQueues {
        begin_command_list: VecDeque::from([GpuError::InvalidArgument("synthetic begin")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);
    assert_eq!(call_signal(&queue, &fence, 6), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        0
    );
    assert_eq!(fence_completed_value(&fence), 6);
    assert_eq!(cpu_fence_value(&fence), 6);

    // End-list failure: destroy once, CPU fallback reaches the requested value.
    let faults = FaultQueues {
        end_command_list: VecDeque::from([GpuError::Unsupported("synthetic end")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);
    assert_eq!(call_signal(&queue, &fence, 8), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        0
    );
    assert_eq!(fence_completed_value(&fence), 8);
    assert_eq!(cpu_fence_value(&fence), 8);
}

#[test]
fn wait_pre_submit_failures_preserve_semantics_and_destroy_ownership() {
    // Create-list failure: E_FAIL, no destroy, no fence mutation.
    let faults = FaultQueues {
        create_command_list: VecDeque::from([GpuError::Unsupported("synthetic create list")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 3);
    assert_eq!(call_wait(&queue, &fence, 9), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        3
    );
    assert_eq!(fence_completed_value(&fence), 3);
    assert_eq!(cpu_fence_value(&fence), 3);

    // Begin-list failure: destroy once, no fence mutation.
    let faults = FaultQueues {
        begin_command_list: VecDeque::from([GpuError::InvalidArgument("synthetic begin")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 3);
    assert_eq!(call_wait(&queue, &fence, 9), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        3
    );
    assert_eq!(fence_completed_value(&fence), 3);
    assert_eq!(cpu_fence_value(&fence), 3);

    // End-list failure: destroy once, no fence mutation.
    let faults = FaultQueues {
        end_command_list: VecDeque::from([GpuError::Unsupported("synthetic end")]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 3);
    assert_eq!(call_wait(&queue, &fence, 9), E_FAIL);
    assert_eq!(host.create_list_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.destroy_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.last_submit_shape(), None);
    assert_eq!(host.inner.submissions(), 0);
    assert_eq!(
        host.inner.fence_value(fence_id).expect("inner fence value"),
        3
    );
    assert_eq!(fence_completed_value(&fence), 3);
    assert_eq!(cpu_fence_value(&fence), 3);
}

#[test]
fn success_path_submits_and_returns_unchanged() {
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let list = DeviceClosedList::new(Arc::clone(&dyn_host));
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);
    host.reset_attempts();

    let lists = [list.ptr()];
    call_execute(&queue, &lists);
    assert_eq!(host.inner.submissions(), 1);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 1);
    let shape = host.last_submit_shape().expect("execute submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.wait, None);
    assert_eq!(shape.signal, None);

    assert_eq!(call_signal(&queue, &fence, 2), S_OK);
    assert_eq!(host.inner.submissions(), 2);
    let shape = host.last_submit_shape().expect("signal submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.signal, Some((fence_id, 2)));
    assert_eq!(shape.wait, None);
    assert_eq!(fence_completed_value(&fence), 2);
    assert_eq!(cpu_fence_value(&fence), 0);

    assert_eq!(call_wait(&queue, &fence, 2), S_OK);
    assert_eq!(host.inner.submissions(), 3);
    let shape = host.last_submit_shape().expect("wait submit shape");
    assert_eq!(shape.command_lists.len(), 1);
    assert_eq!(shape.wait, Some((fence_id, 2)));
    assert_eq!(shape.signal, None);
    assert_eq!(fence_completed_value(&fence), 2);
    assert_eq!(cpu_fence_value(&fence), 0);
}

fn run_child(child_test: &str, marker: &str, trace_env: Option<&str>) -> String {
    let exe = std::env::current_exe().expect("current test executable");
    let mut command = Command::new(&exe);
    command
        .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
        .env(CHILD_MARKER_ENV, "1");
    match trace_env {
        Some(value) => {
            command.env("NYXIA_TRACE_D3D12", value);
        }
        None => {
            command.env_remove("NYXIA_TRACE_D3D12");
        }
    }
    let output = command.output().expect("spawn child test");
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "child test {child_test} failed:\n{text}"
    );
    assert!(
        text.contains(marker),
        "child test {child_test} did not emit marker {marker}:\n{text}"
    );
    text
}

fn single_line<'a>(text: &'a str, needle: &str) -> &'a str {
    let matches: Vec<&str> = text.lines().filter(|line| line.contains(needle)).collect();
    assert_eq!(
        matches.len(),
        1,
        "expected exactly one line containing {needle:?}:\n{text}"
    );
    matches[0]
}

#[test]
fn queue_submit_diag_child_execute_cap_disabled_trace() {
    if std::env::var_os(CHILD_MARKER_ENV).is_none() {
        return;
    }
    let faults = FaultQueues {
        submit: (0..10)
            .map(|_| GpuError::Unsupported("synthetic submit"))
            .collect(),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let list = DeviceClosedList::new(Arc::clone(&dyn_host));
    let queue = new_test_queue(dyn_host);
    let lists = [list.ptr()];
    for _ in 0..10 {
        call_execute(&queue, &lists);
    }
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 10);
    assert_eq!(host.inner.submissions(), 0);
    println!("SUBMIT_DIAG_CHILD_EXECUTE_CAP_RAN");
}

#[test]
fn execute_failure_warnings_cap_at_eight_plus_one_suppression_notice() {
    let text = run_child(
        "queue_submit_diag_child_execute_cap_disabled_trace",
        "SUBMIT_DIAG_CHILD_EXECUTE_CAP_RAN",
        None,
    );
    let failure_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("ID3D12CommandQueue::ExecuteCommandLists submit failed:"))
        .collect();
    assert_eq!(failure_lines.len(), 8);
    for line in &failure_lines {
        assert!(line.contains("[nyxia-d3d12]"), "missing prefix: {line}");
        assert!(
            line.contains("queue={type=2, priority=7, flags=0x40, node_mask=0x5}"),
            "missing queue desc: {line}"
        );
        assert!(
            line.contains("command_lists=1, segments=1"),
            "missing counts: {line}"
        );
        assert!(
            line.contains(
                "error=Unsupported(\"synthetic submit\") (unsupported: synthetic submit)"
            ),
            "missing error text: {line}"
        );
        assert!(!line.contains("fence_value"), "unexpected fence: {line}");
        assert!(!line.contains("this="), "unexpected pointer label: {line}");
    }
    let suppression_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("further submit failure warnings suppressed"))
        .collect();
    assert_eq!(suppression_lines.len(), 1);
    assert_eq!(
        suppression_lines[0],
        "[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings suppressed (cap=8 per process)"
    );
    let diag_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("[nyxia-d3d12]"))
        .collect();
    assert_eq!(diag_lines.len(), 9);
    assert!(!text.contains("submit ok"));
    assert!(!text.contains("ext_slot["));
    assert!(!text.contains("this="));
}

#[test]
fn queue_submit_diag_child_signal_wait_failure_context() {
    if std::env::var_os(CHILD_MARKER_ENV).is_none() {
        return;
    }
    let faults = FaultQueues {
        create_command_list: VecDeque::from([GpuError::Unsupported("synthetic create list")]),
        submit: VecDeque::from([GpuError::OutOfMemory, GpuError::DeviceLost]),
        ..Default::default()
    };
    let (host, dyn_host) = host_pair(faults);
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (_, signal_fence) = test_fence(&host, &dyn_host, 0);
    let (_, wait_fence) = test_fence(&host, &dyn_host, 3);

    // First Signal: create-list failure, E_FAIL, no CPU fallback.
    assert_eq!(call_signal(&queue, &signal_fence, 7), E_FAIL);
    assert_eq!(fence_completed_value(&signal_fence), 0);
    assert_eq!(cpu_fence_value(&signal_fence), 0);
    // Second Signal: submit failure, E_FAIL, CPU fallback reaches 7.
    assert_eq!(call_signal(&queue, &signal_fence, 7), E_FAIL);
    assert_eq!(fence_completed_value(&signal_fence), 7);
    assert_eq!(cpu_fence_value(&signal_fence), 7);
    // Wait: submit failure, E_FAIL, fence unchanged at 3.
    assert_eq!(call_wait(&queue, &wait_fence, 9), E_FAIL);
    assert_eq!(fence_completed_value(&wait_fence), 3);
    assert_eq!(cpu_fence_value(&wait_fence), 3);
    assert_eq!(host.inner.submissions(), 0);
    println!("SUBMIT_DIAG_CHILD_SIGNAL_WAIT_RAN");
}

#[test]
fn signal_wait_failures_emit_contextual_warning_lines() {
    let text = run_child(
        "queue_submit_diag_child_signal_wait_failure_context",
        "SUBMIT_DIAG_CHILD_SIGNAL_WAIT_RAN",
        None,
    );
    let diag_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("[nyxia-d3d12]"))
        .collect();
    assert_eq!(diag_lines.len(), 3);

    let create_line = single_line(
        &text,
        "ID3D12CommandQueue::Signal create_command_list failed:",
    );
    assert_eq!(
        create_line,
        "[nyxia-d3d12] ID3D12CommandQueue::Signal create_command_list failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=0, segments=0, error=Unsupported(\"synthetic create list\") (unsupported: synthetic create list)"
    );

    let signal_line = single_line(&text, "ID3D12CommandQueue::Signal submit failed:");
    assert_eq!(
        signal_line,
        "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)"
    );

    let wait_line = single_line(&text, "ID3D12CommandQueue::Wait submit failed:");
    assert_eq!(
        wait_line,
        "[nyxia-d3d12] ID3D12CommandQueue::Wait submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=9, command_lists=1, segments=1, error=DeviceLost (device lost)"
    );

    assert!(!text.contains("submit ok"));
    assert!(!text.contains("this="));
}

#[test]
fn queue_submit_diag_child_success_trace() {
    if std::env::var_os(CHILD_MARKER_ENV).is_none() {
        return;
    }
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let list = create_closed_list_direct(Arc::clone(&dyn_host));
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (_, fence) = test_fence(&host, &dyn_host, 0);
    let lists = [list.as_void_ptr()];

    call_execute(&queue, &lists);
    assert_eq!(host.inner.submissions(), 1);
    assert_eq!(call_signal(&queue, &fence, 1), S_OK);
    assert_eq!(host.inner.submissions(), 2);
    assert_eq!(call_wait(&queue, &fence, 1), S_OK);
    assert_eq!(host.inner.submissions(), 3);
    assert_eq!(fence_completed_value(&fence), 1);
    println!("SUBMIT_DIAG_CHILD_SUCCESS_RAN");
}

#[test]
fn success_trace_disabled_emits_no_queue_diagnostics() {
    let text = run_child(
        "queue_submit_diag_child_success_trace",
        "SUBMIT_DIAG_CHILD_SUCCESS_RAN",
        None,
    );
    assert!(!text.contains("[nyxia-d3d12]"));
    assert!(!text.contains("submit ok"));
    assert!(!text.contains("submit failed"));
}

#[test]
fn success_trace_enabled_emits_three_bounded_lines() {
    let text = run_child(
        "queue_submit_diag_child_success_trace",
        "SUBMIT_DIAG_CHILD_SUCCESS_RAN",
        Some("1"),
    );
    let diag_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("[nyxia-d3d12]"))
        .collect();
    assert_eq!(diag_lines.len(), 3, "unexpected diagnostics:\n{text}");
    assert_eq!(
        diag_lines[0],
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=1, segments=1"
    );
    assert_eq!(
        diag_lines[1],
        "[nyxia-d3d12] ID3D12CommandQueue::Signal submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=1, command_lists=1, segments=1"
    );
    assert_eq!(
        diag_lines[2],
        "[nyxia-d3d12] ID3D12CommandQueue::Wait submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=1, command_lists=1, segments=1"
    );
    assert_eq!(text.matches("submit ok").count(), 3);
    assert!(!text.contains("submit failed"));
}

// Exit requested by the host (`*_EXIT_AFTER_CAPTURE`): the guest must see no failures, no fence
// may pass work that is still running, and a lost device is still reported.

/// The lost-device latch behind `FrameSink::is_quiet_exit` is process-wide.
static QUIET_EXIT_LOCK: Mutex<()> = Mutex::new(());

fn quiet_exit_guard() -> std::sync::MutexGuard<'static, ()> {
    let guard = QUIET_EXIT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    nyxia_d3d12::frame_cost::begin_session();
    guard
}

fn completed_value(fence: &ComPtr<ID3D12Fence>) -> u64 {
    // SAFETY: `fence` is a live fence object.
    unsafe { ((*fence.vtbl).get_completed_value)(fence.as_void_ptr()) }
}

fn queue_with_sink(host: Arc<dyn HostGpu>) -> (ComPtr<ID3D12CommandQueue>, Arc<FrameSink>) {
    let sink = Arc::new(FrameSink::new());
    let queue = new_test_queue(host);
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    (queue, sink)
}

#[test]
fn signal_after_exit_request_waits_for_the_work_before_it() {
    let _guard = quiet_exit_guard();
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let list = DeviceClosedList::new(Arc::clone(&dyn_host));
    let (queue, sink) = queue_with_sink(Arc::clone(&dyn_host));
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);

    host.hold_signals();
    host.reset_attempts();
    call_execute(&queue, &[list.ptr()]);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 1);

    sink.request_exit();
    host.reset_attempts();
    call_execute(&queue, &[list.ptr()]);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);

    // The signal is queued on the GPU behind the earlier work, not completed from the CPU.
    assert_eq!(call_signal(&queue, &fence, 5), S_OK);
    assert_eq!(
        host.last_submit_shape().expect("signal submit").signal,
        Some((fence_id, 5))
    );
    assert_eq!(completed_value(&fence), 0);

    host.release_signals();
    assert_eq!(completed_value(&fence), 5);

    // A wait is a real submission too, so later signals stay ordered behind the other queue.
    assert_eq!(call_wait(&queue, &fence, 5), S_OK);
    assert_eq!(
        host.last_submit_shape().expect("wait submit").wait,
        Some((fence_id, 5))
    );
}

#[test]
fn closed_session_after_exit_request_succeeds_without_completing_fences() {
    let _guard = quiet_exit_guard();
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let session = Arc::new(SessionHostGpu::new(Arc::clone(&dyn_host)));
    let session_host: Arc<dyn HostGpu> = session.clone();
    let list = DeviceClosedList::new(Arc::clone(&session_host));
    let (queue, sink) = queue_with_sink(Arc::clone(&session_host));
    let (_, fence) = test_fence(&host, &session_host, 0);

    sink.request_exit();
    session.shutdown_quiesce(false);
    host.reset_attempts();

    call_execute(&queue, &[list.ptr()]);
    assert_eq!(call_signal(&queue, &fence, 5), S_OK);
    assert_eq!(call_wait(&queue, &fence, 5), S_OK);
    assert_eq!(completed_value(&fence), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);
}

#[test]
fn closed_session_after_a_plain_stop_still_fails_queue_calls() {
    let _guard = quiet_exit_guard();
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let session = Arc::new(SessionHostGpu::new(Arc::clone(&dyn_host)));
    let session_host: Arc<dyn HostGpu> = session.clone();
    let (queue, sink) = queue_with_sink(Arc::clone(&session_host));
    let (_, fence) = test_fence(&host, &session_host, 0);

    // Window close and `--timeout-ms` both stop the sink without asking for an exit.
    sink.request_stop();
    session.shutdown_quiesce(false);

    assert_eq!(call_signal(&queue, &fence, 5), E_FAIL);
    assert_eq!(call_wait(&queue, &fence, 5), E_FAIL);
}

#[test]
fn device_loss_is_reported_whether_it_comes_before_or_after_the_exit_request() {
    let _guard = quiet_exit_guard();
    let faults = FaultQueues {
        submit: VecDeque::from([GpuError::DeviceLost, GpuError::DeviceLost]),
        ..Default::default()
    };
    for exit_first in [false, true] {
        nyxia_d3d12::frame_cost::begin_session();
        let (host, dyn_host) = host_pair(FaultQueues {
            submit: faults.submit.clone(),
            ..Default::default()
        });
        let session: Arc<dyn HostGpu> = Arc::new(SessionHostGpu::new(Arc::clone(&dyn_host)));
        let (queue, sink) = queue_with_sink(Arc::clone(&session));
        let (_, fence) = test_fence(&host, &session, 0);

        if exit_first {
            sink.request_exit();
        }
        assert_eq!(call_signal(&queue, &fence, 5), E_FAIL);
        sink.request_exit();
        assert!(!sink.is_quiet_exit());
        assert_eq!(call_signal(&queue, &fence, 6), E_FAIL);
    }
}

/// Runs in a child process: it binds the process-wide runtime context that command lists read.
#[test]
fn queue_submit_diag_child_quiet_exit_command_list() {
    if std::env::var_os(CHILD_MARKER_ENV).is_none() {
        return;
    }
    let (host, dyn_host) = host_pair(FaultQueues::default());
    let closing = Arc::new(SessionHostGpu::new(Arc::clone(&dyn_host)));
    let session: Arc<dyn HostGpu> = closing.clone();
    let sink = Arc::new(FrameSink::new());
    let _context = D3D12RuntimeContext::new(Arc::clone(&session), Arc::clone(&sink), None).enter();
    let list = create_closed_list_direct(Arc::clone(&session));
    // SAFETY: `list` is a live command list for both calls; it ignores the allocator.
    let reset = || unsafe {
        ((*list.vtbl).reset)(
            list.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    // SAFETY: As above.
    let close = || unsafe { ((*list.vtbl).close)(list.as_void_ptr()) };
    let record = || open_host_list(list.as_void_ptr());

    // Before the revoke the host is live and still gets every call.
    sink.request_exit();
    host.reset_attempts();
    assert_eq!(reset(), S_OK);
    record();
    assert_eq!(close(), S_OK);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 1);

    let fail_begin = |error| {
        host.faults
            .lock()
            .expect("fault queues lock")
            .begin_command_list
            .push_back(error);
    };
    // A failure of the live host is not the closed session's refusal, so it stays a failure.
    fail_begin(GpuError::Unsupported("synthetic begin"));
    assert_eq!(reset(), S_OK);
    record();
    assert_eq!(close(), E_FAIL);
    assert!(sink.is_quiet_exit());
    assert_eq!(reset(), S_OK);
    record();
    host.faults
        .lock()
        .expect("fault queues lock")
        .end_command_list
        .push_back(GpuError::Unsupported("synthetic end"));
    assert_eq!(close(), E_FAIL);

    // The same for a `DeviceLost` that nothing latched: only asking the host tells them apart.
    let bare = create_closed_list_direct(Arc::clone(&dyn_host));
    fail_begin(GpuError::DeviceLost);
    // SAFETY: `bare` is a live command list; it ignores the allocator.
    let hr = unsafe {
        ((*bare.vtbl).reset)(
            bare.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_OK);
    open_host_list(bare.as_void_ptr());
    // SAFETY: As above.
    assert_eq!(unsafe { ((*bare.vtbl).close)(bare.as_void_ptr()) }, E_FAIL);
    assert!(sink.is_quiet_exit());
    let queue = new_test_queue(Arc::clone(&dyn_host));
    let (_, signalled) = test_fence(&host, &dyn_host, 0);
    host.faults
        .lock()
        .expect("fault queues lock")
        .submit
        .push_back(GpuError::DeviceLost);
    assert_eq!(call_signal(&queue, &signalled, 5), E_FAIL);

    // A fence error that is not the session's refusal does not return the last seen value.
    let (fence_id, fence) = test_fence(&host, &dyn_host, 0);
    host.inner.signal_fence(fence_id, 3).expect("signal");
    assert_eq!(completed_value(&fence), 3);
    host.destroy_fence(fence_id);
    assert_eq!(completed_value(&fence), 0);

    // Closed session: the list is reset to a clean state and nothing recorded reaches the host.
    assert_eq!(reset(), S_OK);
    closing.shutdown_quiesce(false);
    host.reset_attempts();
    assert_eq!(reset(), S_OK);
    record();
    // SAFETY: As above.
    unsafe { ((*list.vtbl).dispatch)(list.as_void_ptr(), 1, 1, 1) };
    assert_eq!(close(), S_OK);
    assert_eq!(host.begin_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.end_attempts.load(Ordering::SeqCst), 0);
    assert_eq!(host.submit_attempts.load(Ordering::SeqCst), 0);

    let latched: Arc<dyn HostGpu> = Arc::new(SessionHostGpu::new(Arc::clone(&dyn_host)));
    let lost = create_closed_list_direct(latched);
    fail_begin(GpuError::DeviceLost);
    // SAFETY: `lost` and `live` are live command lists; they ignore the allocator.
    let hr = unsafe {
        ((*lost.vtbl).reset)(
            lost.as_void_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_OK);
    open_host_list(lost.as_void_ptr());
    // SAFETY: As above.
    assert_eq!(unsafe { ((*lost.vtbl).close)(lost.as_void_ptr()) }, E_FAIL);
    assert!(!sink.is_quiet_exit());
    // With the loss latched, even the closed session's refusal is reported.
    assert_eq!(reset(), S_OK);
    record();
    assert_eq!(close(), E_FAIL);
    println!("SUBMIT_DIAG_CHILD_QUIET_LIST_RAN");
}

#[test]
fn command_list_calls_after_exit_request_reach_a_live_host_and_report_a_real_loss() {
    run_child(
        "queue_submit_diag_child_quiet_exit_command_list",
        "SUBMIT_DIAG_CHILD_QUIET_LIST_RAN",
        None,
    );
}
