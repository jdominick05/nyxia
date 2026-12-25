//! Clean-room synthetic tests for `ID3D12Fence` / `ID3D12Fence1` vtable layout,
//! slot 11 (`GetCreationFlags`), slot 12 (`GetCompletedValuePointer`), live-mirror
//! GPU watcher synchronization, and trailing discovery stubs (slots `13..=15`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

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

use nyxia_d3d12::com::{E_FAIL, E_NOTIMPL, GUID, HRESULT, IID_ID3D12FENCE, S_OK};
use nyxia_d3d12::device::create_device;
use nyxia_d3d12::fence::{
    FENCE_SIGNAL_HIGH_VALUE_THRESHOLD, FenceEventSignaler, ID3D12Fence, ID3D12FenceVtbl, new_fence,
    new_fence_with_flags,
};
use nyxia_d3d12::queue::new_command_queue;
use nyxia_d3d12::resource::UploadTracker;
use nyxia_d3d12::session_host::SessionHostGpu;
use nyxia_d3d12::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

const D3D12_FENCE_FLAG_SHARED: u32 = 0x1;

const IID_ID3D12FENCE1: GUID = GUID::new(
    0x4336_85fe,
    0xe22b,
    0x4ca0,
    [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
);

const _: () = {
    assert!(size_of::<ID3D12FenceVtbl>() == 128);
    assert!(align_of::<ID3D12FenceVtbl>() == 8);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value) == 0x40);
    assert!(offset_of!(ID3D12FenceVtbl, set_event_on_completion) == 0x48);
    assert!(offset_of!(ID3D12FenceVtbl, signal) == 0x50);
    assert!(offset_of!(ID3D12FenceVtbl, get_creation_flags) == 0x58);
    assert!(offset_of!(ID3D12FenceVtbl, get_completed_value_pointer) == 0x60);
    assert!(offset_of!(ID3D12FenceVtbl, xbox_discovery) == 0x68);
};

fn read_mirror_acquire(ptr: *const u64) -> u64 {
    assert!(!ptr.is_null());
    // SAFETY: Slot 12 returns a live, 64-byte-aligned pointer to an `AtomicU64`.
    unsafe { (&*ptr.cast::<AtomicU64>()).load(Ordering::Acquire) }
}

/// Forwarding `HostGpu` that delays fence completion on `submit` so the
/// per-fence watcher thread is genuinely exercised.
struct AsyncFenceHost {
    inner: MockHost,
    delay: Duration,
    stall_submit: AtomicBool,
    fail_submit: AtomicBool,
    values: Arc<(Mutex<HashMap<FenceId, u64>>, Condvar)>,
    wait_calls: AtomicUsize,
    destroyed_after_wait: AtomicBool,
    destroyed: Mutex<Vec<FenceId>>,
}

impl AsyncFenceHost {
    fn new(delay: Duration) -> Self {
        Self {
            inner: MockHost::new(),
            delay,
            stall_submit: AtomicBool::new(false),
            fail_submit: AtomicBool::new(false),
            values: Arc::new((Mutex::new(HashMap::new()), Condvar::new())),
            wait_calls: AtomicUsize::new(0),
            destroyed_after_wait: AtomicBool::new(false),
            destroyed: Mutex::new(Vec::new()),
        }
    }
}

impl HostGpu for AsyncFenceHost {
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
        let id = self.inner.create_fence(initial_value)?;
        self.values.0.lock().unwrap().insert(id, initial_value);
        Ok(id)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.destroyed.lock().unwrap().push(fence);
        self.values.0.lock().unwrap().remove(&fence);
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        if self.destroyed.lock().unwrap().contains(&fence) {
            self.destroyed_after_wait.store(true, Ordering::SeqCst);
            return Err(GpuError::InvalidHandle);
        }
        self.values
            .0
            .lock()
            .unwrap()
            .get(&fence)
            .copied()
            .ok_or(GpuError::InvalidHandle)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        if self.fail_submit.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        if let Some(sig) = desc.signal {
            if !desc.command_lists.is_empty() {
                self.inner.submit(&SubmitDesc::new(desc.command_lists))?;
            }
            if self.stall_submit.load(Ordering::Acquire) {
                return Ok(());
            }
            let values = Arc::clone(&self.values);
            let delay = self.delay;
            let fence = sig.fence;
            let target = sig.value;
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                let (lock, cv) = &*values;
                let mut map = lock.lock().unwrap();
                if let Some(entry) = map.get_mut(&fence) {
                    if target > *entry {
                        *entry = target;
                    }
                    cv.notify_all();
                }
            });
            return Ok(());
        }
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_calls.fetch_add(1, Ordering::SeqCst);
        if self.destroyed.lock().unwrap().contains(&fence) {
            self.destroyed_after_wait.store(true, Ordering::SeqCst);
            return Err(GpuError::InvalidHandle);
        }
        let (lock, cv) = &*self.values;
        let deadline = timeout_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
        let mut map = lock.lock().unwrap();
        loop {
            let cur = map.get(&fence).copied().ok_or(GpuError::InvalidHandle)?;
            if cur >= value {
                return Ok(());
            }
            let Some(deadline) = deadline else {
                map = cv.wait(map).unwrap();
                continue;
            };
            let now = Instant::now();
            if now >= deadline {
                return Err(GpuError::Timeout);
            }
            let (next, _) = cv.wait_timeout(map, deadline - now).unwrap();
            map = next;
        }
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

fn direct_queue_desc() -> D3D12_COMMAND_QUEUE_DESC {
    D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    }
}

#[test]
fn fence_vtable_offsets_size_and_qi_fence1() {
    assert_eq!(size_of::<ID3D12FenceVtbl>(), 128);
    assert_eq!(offset_of!(ID3D12FenceVtbl, get_completed_value), 0x40);
    assert_eq!(offset_of!(ID3D12FenceVtbl, set_event_on_completion), 0x48);
    assert_eq!(offset_of!(ID3D12FenceVtbl, signal), 0x50);
    assert_eq!(offset_of!(ID3D12FenceVtbl, get_creation_flags), 0x58);
    assert_eq!(
        offset_of!(ID3D12FenceVtbl, get_completed_value_pointer),
        0x60
    );
    assert_eq!(offset_of!(ID3D12FenceVtbl, xbox_discovery), 0x68);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(host, id, 0, None);
    let raw = unsafe { *(fence.as_void_ptr() as *const *const usize) };
    for slot in 0..16 {
        assert_ne!(unsafe { *raw.add(slot) }, 0, "slot {slot} must be non-null");
    }

    let vt = unsafe { &*fence.vtbl };
    let mut out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (vt.unknown.query_interface)(fence.as_void_ptr(), &IID_ID3D12FENCE1, &mut out) },
        S_OK
    );
    assert_eq!(out, fence.as_void_ptr());
    assert_eq!(unsafe { (vt.unknown.release)(out) }, 1);
}

#[test]
fn get_creation_flags_and_null_safety() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let id_default = host.create_fence(1).expect("create default fence");
    let fence_default = new_fence(Arc::clone(&host), id_default, 1, None);
    let vt = unsafe { &*fence_default.vtbl };
    assert_eq!(
        unsafe { (vt.get_creation_flags)(fence_default.as_void_ptr()) },
        0
    );
    assert_eq!(unsafe { (vt.get_creation_flags)(std::ptr::null_mut()) }, 0);
    assert!(unsafe { (vt.get_completed_value_pointer)(std::ptr::null_mut()) }.is_null());

    let id_flags = host.create_fence(2).expect("create flagged fence");
    let flags = D3D12_FENCE_FLAG_SHARED | 0x4;
    let fence_flags = new_fence_with_flags(Arc::clone(&host), id_flags, 2, flags, None);
    assert_eq!(
        unsafe { ((*fence_flags.vtbl).get_creation_flags)(fence_flags.as_void_ptr()) },
        flags
    );

    let dev = create_device(Arc::clone(&host));
    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_fence)(
            dev.as_void_ptr(),
            9,
            D3D12_FENCE_FLAG_SHARED,
            &IID_ID3D12FENCE,
            &mut fence_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!fence_ptr.is_null());
    let created = unsafe { ID3D12Fence::from_raw(fence_ptr) }.expect("valid fence");
    let cvt = unsafe { &*created.vtbl };
    assert_eq!(
        unsafe { (cvt.get_creation_flags)(fence_ptr) },
        D3D12_FENCE_FLAG_SHARED
    );
    let ptr = unsafe { (cvt.get_completed_value_pointer)(fence_ptr) };
    assert!(!ptr.is_null());
    assert_eq!(ptr as usize % 64, 0);
    assert_eq!(read_mirror_acquire(ptr), 9);
    assert_eq!(unsafe { (cvt.unknown.release)(fence_ptr) }, 0);
}

#[test]
fn completed_value_pointer_tracks_cpu_and_sync_gpu_signals() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let id = host.create_fence(5).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 5, None);
    let queue = new_command_queue(
        Arc::clone(&host),
        Arc::new(UploadTracker::default()),
        direct_queue_desc(),
    );
    let fvt = unsafe { &*fence.vtbl };
    let qvt = unsafe { &*queue.vtbl };

    let ptr1 = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };
    let ptr2 = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };
    assert!(!ptr1.is_null());
    assert_eq!(ptr1, ptr2, "mirror pointer must remain stable");
    assert_eq!(
        ptr1 as usize % 64,
        0,
        "mirror pointer must be 64-byte aligned"
    );
    assert_eq!(read_mirror_acquire(ptr1), 5);

    // CPU Signal advances mirror immediately.
    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 12) }, S_OK);
    assert_eq!(read_mirror_acquire(ptr1), 12);
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        12
    );

    // Synchronous GPU Signal (MockHost completes immediately) advances mirror.
    assert_eq!(
        unsafe { (qvt.signal)(queue.as_void_ptr(), fence.as_void_ptr(), 20) },
        S_OK
    );
    assert_eq!(read_mirror_acquire(ptr1), 20);

    // Pointer obtained AFTER queue_signal also reflects the signaled value.
    let id2 = host.create_fence(0).expect("create fence 2");
    let fence2 = new_fence(Arc::clone(&host), id2, 0, None);
    let fvt2 = unsafe { &*fence2.vtbl };
    assert_eq!(
        unsafe { (qvt.signal)(queue.as_void_ptr(), fence2.as_void_ptr(), 33) },
        S_OK
    );
    let ptr_after = unsafe { (fvt2.get_completed_value_pointer)(fence2.as_void_ptr()) };
    assert_eq!(ptr_after as usize % 64, 0);
    assert_eq!(read_mirror_acquire(ptr_after), 33);
}

#[test]
fn completed_value_pointer_tracks_delayed_async_gpu_signal_and_drops_cleanly() {
    let async_host = Arc::new(AsyncFenceHost::new(Duration::from_millis(10)));
    let host: Arc<dyn HostGpu> = async_host.clone();
    let id = host.create_fence(1).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 1, None);
    let queue = new_command_queue(
        Arc::clone(&host),
        Arc::new(UploadTracker::default()),
        direct_queue_desc(),
    );
    let fvt = unsafe { &*fence.vtbl };
    let qvt = unsafe { &*queue.vtbl };

    let ptr = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };
    assert_eq!(ptr as usize % 64, 0);
    assert_eq!(read_mirror_acquire(ptr), 1);

    assert_eq!(
        unsafe { (qvt.signal)(queue.as_void_ptr(), fence.as_void_ptr(), 7) },
        S_OK
    );
    // Immediately after submit, the delayed mock has not completed yet.
    assert_eq!(read_mirror_acquire(ptr), 1);

    let deadline = Instant::now() + Duration::from_secs(2);
    while read_mirror_acquire(ptr) < 7 {
        assert!(
            Instant::now() < deadline,
            "watcher thread did not advance mirror pointer to 7 in time"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(read_mirror_acquire(ptr), 7);
    assert!(
        async_host.wait_calls.load(Ordering::SeqCst) >= 1,
        "watcher thread must call wait_fence"
    );

    // Trigger a stalled pending target and a failed submit fallback, then ensure Drop finishes
    // promptly without hanging or touching the destroyed FenceId.
    async_host.stall_submit.store(true, Ordering::Release);
    assert_eq!(
        unsafe { (qvt.signal)(queue.as_void_ptr(), fence.as_void_ptr(), 99) },
        S_OK
    );
    async_host.stall_submit.store(false, Ordering::Release);
    async_host.fail_submit.store(true, Ordering::Release);
    assert_eq!(
        unsafe { (qvt.signal)(queue.as_void_ptr(), fence.as_void_ptr(), 105) },
        E_FAIL
    );
    assert_eq!(read_mirror_acquire(ptr), 105);

    let drop_start = Instant::now();
    drop(fence);
    assert!(
        drop_start.elapsed() < Duration::from_secs(1),
        "FenceState::drop hung waiting for watcher shutdown"
    );
    assert!(
        !async_host.destroyed_after_wait.load(Ordering::SeqCst),
        "watcher accessed FenceId after destroy_fence"
    );
}

#[test]
fn xbox_discovery_tail_slots_13_to_15_return_e_notimpl() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(host, id, 0, None);
    let vt = unsafe { &*fence.vtbl };

    let mut addrs = [0usize; 3];
    for (idx, &slot_fn) in vt.xbox_discovery.iter().enumerate() {
        addrs[idx] = slot_fn as usize;
        let hr1: HRESULT = unsafe { slot_fn(fence.as_void_ptr(), 0xdead_beef, usize::MAX, 42) };
        assert_eq!(hr1, E_NOTIMPL, "slot {} must return E_NOTIMPL", 13 + idx);
        let hr2: HRESULT = unsafe { slot_fn(std::ptr::null_mut(), 1, 2, 3) };
        assert_eq!(
            hr2,
            E_NOTIMPL,
            "slot {} with null this must return E_NOTIMPL",
            13 + idx
        );
    }
    assert!(addrs.iter().all(|&a| a != 0));
}

#[test]
fn fence_signal_unsupported_host_returns_s_ok_and_wakes_event_waiter_via_shadow() {
    // `AsyncFenceHost` does not override `signal_fence`, so it exercises the default
    // `HostGpu::signal_fence` implementation returning `GpuError::Unsupported("signal_fence")`.
    let async_host = Arc::new(AsyncFenceHost::new(Duration::from_millis(10)));
    let host: Arc<dyn HostGpu> = async_host;
    let id = host.create_fence(0).expect("create fence");
    assert_eq!(
        host.signal_fence(id, 0),
        Err(GpuError::Unsupported("signal_fence"))
    );

    let (ev_tx, ev_rx) = std::sync::mpsc::channel::<usize>();
    let signaler: FenceEventSignaler = Arc::new(move |h| {
        let _ = ev_tx.send(h as usize);
    });
    let fence = new_fence(Arc::clone(&host), id, 0, Some(signaler));
    let fvt = unsafe { &*fence.vtbl };
    let mirror = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };

    let fake_event = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe { (fvt.set_event_on_completion)(fence.as_void_ptr(), 5, fake_event) },
        S_OK
    );
    assert!(
        ev_rx.try_recv().is_err(),
        "event must not fire before Signal"
    );

    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 5) }, S_OK);
    assert_eq!(unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) }, 5);
    assert_eq!(read_mirror_acquire(mirror), 5);
    assert_eq!(
        host.fence_value(id),
        Ok(0),
        "Unsupported host degrades to shadow-only without advancing host timeline"
    );
    assert_eq!(
        ev_rx.recv_timeout(Duration::from_secs(2)),
        Ok(0x1234usize),
        "SetEventOnCompletion waiter must wake via CPU shadow"
    );
}

#[test]
fn fence_signal_host_error_records_shadow_and_returns_e_fail() {
    let session = Arc::new(SessionHostGpu::new(Arc::new(MockHost::new())));
    let host: Arc<dyn HostGpu> = Arc::clone(&session) as Arc<dyn HostGpu>;
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 0, None);
    let fvt = unsafe { &*fence.vtbl };
    let mirror = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };
    assert_eq!(read_mirror_acquire(mirror), 0);

    // Revoking the session causes `signal_fence` to return `GpuError::DeviceLost`.
    assert!(session.shutdown());
    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 9) }, E_FAIL);
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        9,
        "CPU shadow must still record value on non-Unsupported host error"
    );
    assert_eq!(read_mirror_acquire(mirror), 9);
}

#[test]
fn fence_signal_wakes_host_wait_fence_without_submit() {
    // Route through `SessionHostGpu` + `MockHost` (which implements `signal_fence`) so the
    // full `ID3D12Fence::Signal -> SessionHostGpu::signal_fence -> MockHost::signal_fence`
    // chain wakes a consumer blocked in `host.wait_fence` with zero intervening GPU submits.
    let session = Arc::new(SessionHostGpu::new(Arc::new(MockHost::new())));
    let host: Arc<dyn HostGpu> = session;
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 0, None);
    let fvt = unsafe { &*fence.vtbl };

    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let waiter_host = Arc::clone(&host);
    let waiter = std::thread::spawn(move || {
        let _ = entered_tx.send(());
        waiter_host.wait_fence(id, 42, Some(5_000_000_000))
    });

    entered_rx.recv().expect("waiter started");
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(host.fence_value(id), Ok(0));

    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 42) }, S_OK);
    assert_eq!(
        waiter.join().expect("waiter thread panicked"),
        Ok(()),
        "consumer blocked in host.wait_fence must wake from ID3D12Fence::Signal alone"
    );
    assert_eq!(host.fence_value(id), Ok(42));
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        42
    );

    // Non-advancing CPU signal remains a clean no-op with S_OK.
    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 10) }, S_OK);
    assert_eq!(host.fence_value(id), Ok(42));
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        42
    );
}

#[test]
fn fence_signal_sentinel_values_skip_host_signal_and_return_s_ok() {
    // Active MockHost: normal values advance the host timeline, while high-bit / u64::MAX
    // sentinel values stay shadow-only S_OK without invoking `host.signal_fence`.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let id = host.create_fence(0).expect("create fence");
    let fence = new_fence(Arc::clone(&host), id, 0, None);
    let fvt = unsafe { &*fence.vtbl };
    let mirror = unsafe { (fvt.get_completed_value_pointer)(fence.as_void_ptr()) };

    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), 7) }, S_OK);
    assert_eq!(host.fence_value(id), Ok(7));
    assert_eq!(read_mirror_acquire(mirror), 7);

    assert_eq!(
        unsafe { (fvt.signal)(fence.as_void_ptr(), FENCE_SIGNAL_HIGH_VALUE_THRESHOLD) },
        S_OK
    );
    assert_eq!(
        host.fence_value(id),
        Ok(7),
        "high-bit sentinel must not invoke host.signal_fence"
    );
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        FENCE_SIGNAL_HIGH_VALUE_THRESHOLD
    );
    assert_eq!(
        read_mirror_acquire(mirror),
        FENCE_SIGNAL_HIGH_VALUE_THRESHOLD
    );

    assert_eq!(unsafe { (fvt.signal)(fence.as_void_ptr(), u64::MAX) }, S_OK);
    assert_eq!(
        host.fence_value(id),
        Ok(7),
        "u64::MAX sentinel must not invoke host.signal_fence"
    );
    assert_eq!(
        unsafe { (fvt.get_completed_value)(fence.as_void_ptr()) },
        u64::MAX
    );
    assert_eq!(read_mirror_acquire(mirror), u64::MAX);

    // Revoked session (`signal_fence` returns `DeviceLost`): normal values map to E_FAIL,
    // while sentinel values still bypass `host.signal_fence` and return S_OK.
    let session = Arc::new(SessionHostGpu::new(Arc::new(MockHost::new())));
    let session_dyn: Arc<dyn HostGpu> = Arc::clone(&session) as Arc<dyn HostGpu>;
    let id2 = session_dyn.create_fence(0).expect("create fence 2");
    let fence2 = new_fence(Arc::clone(&session_dyn), id2, 0, None);
    let fvt2 = unsafe { &*fence2.vtbl };
    assert!(session.shutdown());

    assert_eq!(unsafe { (fvt2.signal)(fence2.as_void_ptr(), 3) }, E_FAIL);
    assert_eq!(
        unsafe { (fvt2.get_completed_value)(fence2.as_void_ptr()) },
        3
    );
    assert_eq!(
        unsafe { (fvt2.signal)(fence2.as_void_ptr(), FENCE_SIGNAL_HIGH_VALUE_THRESHOLD) },
        S_OK
    );
    assert_eq!(
        unsafe { (fvt2.get_completed_value)(fence2.as_void_ptr()) },
        FENCE_SIGNAL_HIGH_VALUE_THRESHOLD
    );
    assert_eq!(
        unsafe { (fvt2.signal)(fence2.as_void_ptr(), u64::MAX) },
        S_OK
    );
    assert_eq!(
        unsafe { (fvt2.get_completed_value)(fence2.as_void_ptr()) },
        u64::MAX
    );
}
