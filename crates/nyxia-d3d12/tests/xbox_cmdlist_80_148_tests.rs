//! Clean-room synthetic integration tests for Xbox command-list slot `80` (`DispatchX`) and
//! slot `148` (inline command-buffer upload allocation) (#697).

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::offset_of;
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
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc, ShaderCode,
    ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::cmdlist::{
    ID3D12GraphicsCommandList, ID3D12XboxGraphicsCommandListVtbl, XboxCmdlistTailVtbl,
    format_xbox_cmdlist_ext_slot_summary, snapshot_xbox_cmdlist_ext_slot_stats,
};
use nyxia_d3d12::com::{
    GUID, HRESULT, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE11, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, S_OK,
};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::dxbc::DXBC_MAGIC;
use nyxia_d3d12::pipeline::new_compute_pipeline;
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta, new_root_signature};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
};
use nyxia_d3d12::trace::{guid_to_bytes, snapshot_gpu_execution_milestones};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_SHADER_BYTECODE, d3d12_guest_committed_resource_attributes,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestAllocationOutcome, GuestResourceAllocator,
    nyxia_guest_fn_ptr, win64_d3d12_xbox_create_device,
};

type CreateCmdListXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);
type ResetXFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);

static MILESTONE_TEST_LOCK: Mutex<()> = Mutex::new(());

struct Slot80_148TestHost {
    inner: MockHost,
    import_align: Option<u64>,
    root_descriptors: Mutex<Vec<RootDescriptor>>,
    dispatches: Mutex<Vec<DispatchArgs>>,
    buffer_copies: Mutex<Vec<BufferCopy>>,
    created_buffers: AtomicUsize,
    destroyed_buffers: AtomicUsize,
    imported_buffers: AtomicUsize,
    live_buffers: Mutex<Vec<(BufferId, u64)>>,
    lifecycle_log: Mutex<Vec<&'static str>>,
}

impl Slot80_148TestHost {
    fn new(import_align: Option<u64>) -> Self {
        Self {
            inner: MockHost::new(),
            import_align,
            root_descriptors: Mutex::new(Vec::new()),
            dispatches: Mutex::new(Vec::new()),
            buffer_copies: Mutex::new(Vec::new()),
            created_buffers: AtomicUsize::new(0),
            destroyed_buffers: AtomicUsize::new(0),
            imported_buffers: AtomicUsize::new(0),
            live_buffers: Mutex::new(Vec::new()),
            lifecycle_log: Mutex::new(Vec::new()),
        }
    }

    fn live_buffer_count(&self) -> usize {
        self.live_buffers.lock().unwrap().len()
    }
}

impl HostGpu for Slot80_148TestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.inner.create_buffer(desc)?;
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        self.live_buffers.lock().unwrap().push((id, desc.size));
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.fetch_add(1, Ordering::Relaxed);
        self.live_buffers
            .lock()
            .unwrap()
            .retain(|&(id, _)| id != buffer);
        self.lifecycle_log.lock().unwrap().push("destroy_buffer");
        self.inner.destroy_buffer(buffer);
    }
    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.import_align
    }
    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        let Some(align) = self.import_align else {
            return Err(GpuError::Unsupported("host import disabled"));
        };
        if host_ptr == 0
            || !(host_ptr as u64).is_multiple_of(align)
            || !desc.size.is_multiple_of(align)
        {
            return Err(GpuError::InvalidArgument("unaligned host import"));
        }
        let id = self.inner.create_buffer(desc)?;
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        self.imported_buffers.fetch_add(1, Ordering::Relaxed);
        self.live_buffers.lock().unwrap().push((id, desc.size));
        Ok(id)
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
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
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
        self.inner.copy_buffer(list, copy)?;
        self.buffer_copies.lock().unwrap().push(*copy);
        Ok(())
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
        self.inner.set_root_descriptor(list, descriptor)?;
        self.root_descriptors.lock().unwrap().push(descriptor);
        Ok(())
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
        self.inner.dispatch(list, args)?;
        self.dispatches.lock().unwrap().push(args);
        Ok(())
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

struct TrackingGuestAllocator {
    live: Mutex<HashMap<usize, (Vec<u8>, usize, u64)>>,
    alloc_requests: Mutex<Vec<(usize, u64)>>,
    free_count: AtomicUsize,
    shared_log: Option<Arc<Slot80_148TestHost>>,
}

impl TrackingGuestAllocator {
    fn new(shared_log: Option<Arc<Slot80_148TestHost>>) -> Self {
        Self {
            live: Mutex::new(HashMap::new()),
            alloc_requests: Mutex::new(Vec::new()),
            free_count: AtomicUsize::new(0),
            shared_log,
        }
    }
}

impl GuestResourceAllocator for TrackingGuestAllocator {
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
        self.alloc_requests.lock().unwrap().push((size, attributes));
        let mut buf = vec![0xCCu8; size];
        let addr = buf.as_mut_ptr() as usize;
        self.live
            .lock()
            .unwrap()
            .insert(addr, (buf, size, attributes));
        GuestAllocationOutcome::Allocated(addr)
    }

    fn free(&self, address: usize, attributes: u64) {
        self.free_count.fetch_add(1, Ordering::Relaxed);
        if let Some(host) = self.shared_log.as_ref() {
            host.lifecycle_log.lock().unwrap().push("guest_free");
        }
        let (_, _, expected_attrs) = self
            .live
            .lock()
            .unwrap()
            .remove(&address)
            .expect("free must match an active allocation");
        assert_eq!(attributes, expected_attrs);
    }
}

#[test]
fn xbox_slot_148_root_cbv_and_slot_80_dispatch_x_end_to_end_with_mock_readback() {
    let host_impl = Arc::new(Slot80_148TestHost::new(None));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_queue)(
                dev_ptr,
                &queue_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue_vtbl = unsafe { &*(*queue_ptr.cast::<ID3D12CommandQueue>()).vtbl };

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = unsafe { &*cl_ptr.cast::<ID3D12GraphicsCommandList>() };
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    // Create compute root signature (1 root CBV at param 0) + compute PSO.
    let rs_params = [RootParameter::Cbv {
        shader_register: 0,
        register_space: 0,
    }];
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&rs_params))
        .expect("root sig");
    let rs_com = new_root_signature(
        Arc::clone(&host),
        rs_id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );
    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pso");
    let pso_com = new_compute_pipeline(Arc::clone(&host), cs_id);

    // Allocate two inline upload slices via slot 148, write constant data, bind CBV, and call DispatchX (slot 80).
    let cbv0 = unsafe { (xvt.xbox_discovery.inline_upload_alloc)(cl_ptr, 64, 0) };
    let cbv1 = unsafe { (xvt.xbox_discovery.inline_upload_alloc)(cl_ptr, 256, 256) };
    assert!(!cbv0.is_null());
    assert!(!cbv1.is_null());
    assert_eq!((cbv0 as usize) % 16, 0);
    assert_eq!((cbv1 as usize) % 256, 0);

    let payload0: [u8; 16] = [
        0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xED, 0xFA,
        0xCE,
    ];
    let payload1: [u8; 16] = [
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0,
        0x0F,
    ];
    unsafe {
        std::slice::from_raw_parts_mut(cbv0, 64)[..16].copy_from_slice(&payload0);
        std::slice::from_raw_parts_mut(cbv1, 256)[..16].copy_from_slice(&payload1);

        (xvt.set_compute_root_signature)(cl_ptr, rs_com.as_void_ptr());
        (xvt.set_pipeline_state)(cl_ptr, pso_com.as_void_ptr());
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, cbv1 as u64);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 4, 2, 1, 0x55);
    }
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    assert!(cl.state.last_recorded_error_op().is_none());

    // Submit via CommandQueue::ExecuteCommandLists -> flushes GuestVaSync and executes dispatch.
    let lists = [cl_ptr];
    unsafe { (queue_vtbl.execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };

    let root_descs = host_impl.root_descriptors.lock().unwrap().clone();
    assert_eq!(root_descs.len(), 1);
    assert_eq!(root_descs[0].parameter, 0);
    assert_eq!(root_descs[0].address % 256, 0);

    let dispatches = host_impl.dispatches.lock().unwrap().clone();
    assert_eq!(dispatches, vec![DispatchArgs::new(4, 2, 1)]);

    // Read back the host Upload buffer via MockHost and confirm CPU writes reached the host buffer.
    let (buf_id, off0, _) = dev
        .state
        .buffer_addrs
        .resolve(cbv0 as u64)
        .expect("cbv0 registered");
    let (buf_id1, off1, _) = dev
        .state
        .buffer_addrs
        .resolve(cbv1 as u64)
        .expect("cbv1 registered");
    assert_eq!(buf_id, buf_id1, "small allocs should share one chunk");
    {
        let mut mapped = host.map_buffer(buf_id, off0, 16).expect("map off0");
        let mut got = [0u8; 16];
        mapped.read(0, &mut got).unwrap();
        host.unmap_buffer(mapped);
        assert_eq!(got, payload0);
    }
    {
        let mut mapped = host.map_buffer(buf_id, off1, 16).expect("map off1");
        let mut got = [0u8; 16];
        mapped.read(0, &mut got).unwrap();
        host.unmap_buffer(mapped);
        assert_eq!(got, payload1);
    }

    // Mutate inline upload memory AFTER Close() and resubmit -> GuestVaSync flushes delta on ExecuteCommandLists.
    let updated_payload1 = [0x77u8; 16];
    unsafe {
        std::slice::from_raw_parts_mut(cbv1, 16).copy_from_slice(&updated_payload1);
        (queue_vtbl.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
    }
    {
        let mut mapped = host.map_buffer(buf_id, off1, 16).expect("map updated off1");
        let mut got = [0u8; 16];
        mapped.read(0, &mut got).unwrap();
        host.unmap_buffer(mapped);
        assert_eq!(
            got, updated_payload1,
            "UploadTracker GuestVaSync must flush post-Close CPU writes on ExecuteCommandLists"
        );
    }

    // ResetX (slot 139) retires the completed submission's inline upload block cleanly.
    let cl_vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let reset_x: ResetXFn = unsafe { std::mem::transmute(*cl_vtbl_words.add(139)) };
    assert_eq!(unsafe { reset_x(cl_ptr, 0x1000, 0, 0) }, S_OK);
    assert!(dev.state.buffer_addrs.resolve(cbv0 as u64).is_none());
    assert!(dev.state.buffer_addrs.resolve(cbv1 as u64).is_none());
    assert_eq!(
        host_impl.live_buffer_count(),
        0,
        "all slot-148 host buffers must be destroyed on Reset"
    );

    unsafe {
        (xvt.unknown.release)(cl_ptr);
        (queue_vtbl.unknown.release)(queue_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }
}

#[test]
fn xbox_slot_148_create_command_list_and_create_command_list_x_use_guest_allocator_and_import() {
    let host_impl = Arc::new(Slot80_148TestHost::new(Some(4096)));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let allocator = Arc::new(TrackingGuestAllocator::new(Some(Arc::clone(&host_impl))));
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None)
        .with_guest_resource_allocator(allocator.clone());
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    // 1. Command list created via slot 12 `CreateCommandList`.
    let mut cl12_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl12_ptr,
            )
        },
        S_OK
    );

    // 2. Command list created via Xbox slot 73 `CreateCommandListX`.
    let dev_vtbl_words = unsafe { *(dev_ptr as *const *const usize) };
    let create_cl_x: CreateCmdListXFn = unsafe { std::mem::transmute(*dev_vtbl_words.add(73)) };
    let cl_x_desc = [D3D12_COMMAND_LIST_TYPE_DIRECT, 0u32, 0u32, 0u32];
    let mut cl73_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_cl_x(
                dev_ptr,
                cl_x_desc.as_ptr().cast(),
                0x1000usize as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl73_ptr,
            )
        },
        S_OK
    );

    let xvt12 = unsafe { &**(cl12_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    let xvt73 = unsafe { &**(cl73_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    let p12 = unsafe { (xvt12.xbox_discovery.inline_upload_alloc)(cl12_ptr, 128, 256) };
    let p73 = unsafe { (xvt73.xbox_discovery.inline_upload_alloc)(cl73_ptr, 128, 256) };
    assert!(!p12.is_null());
    assert!(!p73.is_null());
    assert_eq!((p12 as usize) % 4096, 0);
    assert_eq!((p73 as usize) % 4096, 0);

    // Both paths allocated >= 64 KiB via GuestResourceAllocator with D3D12 committed attributes
    // and imported zero-copy via `import_host_buffer`.
    let reqs = allocator.alloc_requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    for (sz, attrs) in reqs {
        assert!(sz >= 64 * 1024);
        assert_eq!(attrs, d3d12_guest_committed_resource_attributes(sz as u64));
    }
    assert_eq!(host_impl.imported_buffers.load(Ordering::Relaxed), 2);

    // CopyMemoryToMemoryX (slot 62) from slot-148 pointer into a registered destination buffer
    // resolves directly to a host `BufferCopy` (zero deferred UMA copy).
    let dst_buf = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("dst buf");
    let dst_va = 0x0000_0020_0000_0000u64;
    dev.state.buffer_addrs.insert(dst_va, 4096, dst_buf);
    assert_eq!(
        unsafe {
            (xvt73.xbox_discovery.copy_memory_to_memory_x)(cl73_ptr, dst_va, p73 as u64, 128, 0)
        },
        S_OK
    );
    let copies = host_impl.buffer_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].src.size, 128);
    assert_eq!(copies[0].dst().buffer, dst_buf);
    dev.state.buffer_addrs.remove_by_id(dst_buf);
    host.destroy_buffer(dst_buf);

    // Clear lifecycle log before teardown, then Reset cl12 and Release both lists; verify cl12's
    // block is deferred while cl73 holds an active recording epoch, and once cl73 releases,
    // `DeferredBufferReaper` destroys both host buffers before freeing either guest allocation.
    host_impl.lifecycle_log.lock().unwrap().clear();
    assert_eq!(unsafe { (xvt12.close)(cl12_ptr) }, S_OK);
    assert_eq!(
        unsafe { (xvt12.reset)(cl12_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(allocator.free_count.load(Ordering::Relaxed), 0);
    assert!(host_impl.lifecycle_log.lock().unwrap().is_empty());
    assert_eq!(host_impl.live_buffer_count(), 2);
    unsafe {
        (xvt12.unknown.release)(cl12_ptr);
        (xvt73.unknown.release)(cl73_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }

    assert_eq!(allocator.free_count.load(Ordering::Relaxed), 2);
    assert!(allocator.live.lock().unwrap().is_empty());
    assert_eq!(host_impl.live_buffer_count(), 0);
    assert_eq!(
        *host_impl.lifecycle_log.lock().unwrap(),
        vec![
            "destroy_buffer",
            "destroy_buffer",
            "guest_free",
            "guest_free"
        ]
    );
}

#[test]
fn xbox_slots_80_and_148_vtable_offsets_and_ext_slot_summary_exclusion() {
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, dispatch_x),
        0x280
    );
    assert_eq!(
        offset_of!(ID3D12XboxGraphicsCommandListVtbl, xbox_discovery)
            + offset_of!(XboxCmdlistTailVtbl, inline_upload_alloc),
        0x4a0
    );

    let before_stats = snapshot_xbox_cmdlist_ext_slot_stats();
    let before_80 = before_stats
        .iter()
        .find(|s| s.slot == 80)
        .map_or(0, |s| s.calls);
    let before_148 = before_stats
        .iter()
        .find(|s| s.slot == 148)
        .map_or(0, |s| s.calls);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev_vtbl = unsafe { &*(*dev_ptr.cast::<ID3D12Device>()).vtbl };
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    let ptr = unsafe { (xvt.xbox_discovery.inline_upload_alloc)(cl_ptr, 64, 16) };
    assert!(!ptr.is_null());
    unsafe { (xvt.xbox_discovery.dispatch_x)(cl_ptr, 1, 1, 1, 0) };
    unsafe {
        (xvt.unknown.release)(cl_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }

    let after_stats = snapshot_xbox_cmdlist_ext_slot_stats();
    let after_80 = after_stats
        .iter()
        .find(|s| s.slot == 80)
        .map_or(0, |s| s.calls);
    let after_148 = after_stats
        .iter()
        .find(|s| s.slot == 148)
        .map_or(0, |s| s.calls);
    assert_eq!(after_80, before_80);
    assert_eq!(after_148, before_148);
    let summary = format_xbox_cmdlist_ext_slot_summary(&after_stats);
    assert!(
        !summary.contains("slot[80]=") && !summary.contains("slot[148]="),
        "implemented slots 80 and 148 must not appear in ext_slot_summary: {summary}"
    );
}

fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn encode_spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let wc = (operands.len() + 1) as u32;
    let mut out = Vec::with_capacity(operands.len() + 1);
    out.push((wc << 16) | (opcode & 0xFFFF));
    out.extend_from_slice(operands);
    out
}

#[test]
fn xbox_create_compute_pso_parses_spirv_local_size_and_psb_for_dispatch_x_and_guard() {
    let _milestone_guard = MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(Slot80_148TestHost::new(None));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_queue)(
                dev_ptr,
                &queue_desc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr,
            )
        },
        S_OK
    );
    let queue_vtbl = unsafe { &*(*queue_ptr.cast::<ID3D12CommandQueue>()).vtbl };

    // Create a compute root signature (1 root CBV at b0) via CreateRootSignature.
    let rs_blob = NyrsRootSignature {
        parameters: vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_root_signature)(
                dev_ptr,
                0,
                rs_blob.as_ptr().cast(),
                rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    // 1. BDA compute SPIR-V: GLCompute "main", LocalSize (64, 4, 1), unrooted OpConvertUToPtr
    //    to PhysicalStorageBuffer inside `main`.
    let mut bda_words = vec![0x0723_0203, 0x0001_0600, 0, 32, 0];
    bda_words.extend(encode_spv_inst(
        15,
        &[5, 1, u32::from_le_bytes(*b"main"), 0],
    ));
    bda_words.extend(encode_spv_inst(16, &[1, 17, 64, 4, 1]));
    bda_words.extend(encode_spv_inst(19, &[4])); // OpTypeVoid
    bda_words.extend(encode_spv_inst(33, &[5, 4])); // OpTypeFunction void()
    bda_words.extend(encode_spv_inst(21, &[2, 32, 0])); // u32
    bda_words.extend(encode_spv_inst(21, &[6, 64, 0])); // u64
    bda_words.extend(encode_spv_inst(32, &[3, 5349, 2])); // PSB u32*
    bda_words.extend(encode_spv_inst(43, &[6, 7, 0x1000, 0])); // unrooted raw u64
    bda_words.extend(encode_spv_inst(54, &[4, 1, 0, 5])); // OpFunction main
    bda_words.extend(encode_spv_inst(248, &[8])); // OpLabel
    bda_words.extend(encode_spv_inst(120, &[3, 9, 7])); // OpConvertUToPtr -> unrooted PSB!
    bda_words.extend(encode_spv_inst(61, &[2, 10, 9, 2, 4])); // OpLoad
    bda_words.extend(encode_spv_inst(253, &[])); // OpReturn
    bda_words.extend(encode_spv_inst(56, &[])); // OpFunctionEnd
    let bda_bytes = spirv_words_to_bytes(&bda_words);

    let bda_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs_ptr,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: bda_bytes.as_ptr().cast(),
            byte_length: bda_bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut bda_pso_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_compute_pipeline_state)(
                dev_ptr,
                &bda_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut bda_pso_ptr,
            )
        },
        S_OK
    );

    // 2. Non-BDA compute SPIR-V: GLCompute "main", LocalSizeId (32, 2, 1), StorageBuffer ptr only.
    let mut non_bda_words = vec![0x0723_0203, 0x0001_0600, 0, 32, 0];
    non_bda_words.extend(encode_spv_inst(
        15,
        &[5, 1, u32::from_le_bytes(*b"main"), 0],
    ));
    non_bda_words.extend(encode_spv_inst(331, &[1, 38, 10, 11, 12]));
    non_bda_words.extend(encode_spv_inst(21, &[2, 32, 0]));
    non_bda_words.extend(encode_spv_inst(43, &[2, 10, 32]));
    non_bda_words.extend(encode_spv_inst(43, &[2, 11, 2]));
    non_bda_words.extend(encode_spv_inst(43, &[2, 12, 1]));
    non_bda_words.extend(encode_spv_inst(32, &[3, 12, 2]));
    let non_bda_bytes = spirv_words_to_bytes(&non_bda_words);

    let non_bda_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs_ptr,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: non_bda_bytes.as_ptr().cast(),
            byte_length: non_bda_bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut non_bda_pso_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_compute_pipeline_state)(
                dev_ptr,
                &non_bda_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut non_bda_pso_ptr,
            )
        },
        S_OK
    );

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = unsafe { &*cl_ptr.cast::<ID3D12GraphicsCommandList>() };
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    // Register a regular CBV buffer for the pre-slot-148 BDA dispatch.
    let regular_buf = host
        .create_buffer(
            &BufferDesc::new(
                1024,
                BufferUsage {
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("regular cbv");
    let regular_va = 0x0000_0030_0000_0000u64;
    dev.state.buffer_addrs.insert(regular_va, 1024, regular_buf);

    let before = snapshot_gpu_execution_milestones();

    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        // Unrooted-BDA compute PSO on Xbox is guarded even before slot 148 (empty inline blocks).
        (xvt.set_pipeline_state)(cl_ptr, bda_pso_ptr);
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, regular_va);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 96, 5, 1, 0x8020);

        // Slot-148 allocation + unrooted-BDA dispatch -> also cleanly guarded and counted.
        let inline_cbv = (xvt.xbox_discovery.inline_upload_alloc)(cl_ptr, 128, 256);
        assert!(!inline_cbv.is_null());
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, inline_cbv as u64);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 128, 4, 1, 0x20);

        // Non-BDA compute PSO with LocalSizeId [32, 2, 1] executes both with regular CBV and
        // after slot 148: (64, 4, 1) / [32, 2, 1] -> (2, 2, 1), (65, 3, 1) -> (3, 2, 1).
        (xvt.set_pipeline_state)(cl_ptr, non_bda_pso_ptr);
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, regular_va);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 64, 4, 1, 0x8020);
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 0, inline_cbv as u64);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 65, 3, 1, 0x20);

        // Zero-axis THREAD_DIMENSIONS call is a clean no-op without poisoning Close.
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 0, 64, 1, 0x20);
    }
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    assert!(cl.state.last_recorded_error_op().is_none());

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.inline_va_dispatches_skipped, 2);

    let expected = vec![DispatchArgs::new(2, 2, 1), DispatchArgs::new(3, 2, 1)];
    assert_eq!(*host_impl.dispatches.lock().unwrap(), expected);

    // Submit twice: resubmission replays converted group counts without double division or skipped work.
    let lists = [cl_ptr];
    unsafe {
        (queue_vtbl.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        (queue_vtbl.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
    }
    let all_dispatches = host_impl.dispatches.lock().unwrap().clone();
    assert_eq!(
        all_dispatches,
        vec![
            DispatchArgs::new(2, 2, 1),
            DispatchArgs::new(3, 2, 1),
            DispatchArgs::new(2, 2, 1),
            DispatchArgs::new(3, 2, 1),
        ]
    );

    dev.state.buffer_addrs.remove_by_id(regular_buf);
    host.destroy_buffer(regular_buf);
    unsafe {
        let pso_vtbl = &*(*bda_pso_ptr.cast::<nyxia_d3d12::pipeline::ID3D12PipelineState>()).vtbl;
        (pso_vtbl.unknown.release)(bda_pso_ptr);
        (pso_vtbl.unknown.release)(non_bda_pso_ptr);
        let rs_vtbl = &*(*rs_ptr.cast::<nyxia_d3d12::root_sig::ID3D12RootSignature>()).vtbl;
        (rs_vtbl.unknown.release)(rs_ptr);
        (xvt.unknown.release)(cl_ptr);
        (queue_vtbl.unknown.release)(queue_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }
}

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");

fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let null_soffset = 0x7Du32;
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

fn build_sm5_non_bda_compute_dxbc() -> Vec<u8> {
    // Minimal clean-room SM5 compute shader (`cs_5_0`): dcl_thread_group 8, 8, 1; ret
    let mut body = Vec::new();
    body.push(0x9Bu32 | (4u32 << 24)); // dcl_thread_group
    body.extend_from_slice(&[8, 8, 1]);
    body.push(0x3Eu32 | (1u32 << 24)); // ret
    let ver = (5u32 << 16) | (5u32 << 4);
    let total_dwords = (2 + body.len()) as u32;
    let mut shex = Vec::with_capacity(total_dwords as usize * 4);
    shex.extend_from_slice(&ver.to_le_bytes());
    shex.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let header_size = 36u32;
    let total_size = header_size + 8 + shex.len() as u32;
    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&header_size.to_le_bytes());
    out.extend_from_slice(b"SHEX");
    out.extend_from_slice(&(shex.len() as u32).to_le_bytes());
    out.extend_from_slice(&shex);
    out
}

fn build_nyxs_non_bda_root_desc_compute() -> Vec<u8> {
    // Clean-room GFX10 compute shader reading a root CBV/SRV (s[4:7]) and writing a root UAV
    // (s[8:11]) with zero raw-VA / second-order BDA dereferences.
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

fn build_nyxs_raw_va_root_const_bda_compute() -> Vec<u8> {
    // Clean-room GFX10 compute shader dereferencing a raw 64-bit guest VA passed in root
    // constants s[0:1] via `global_load_dword`.
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend_from_slice(&[0xDC30_8000, 0x0100_0002]); // global_load_dword v1, v2, s[0:1]
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

fn build_nyxs_second_order_inline_cbv_bda_compute() -> Vec<u8> {
    // Clean-room GFX10 compute shader modeling the BVH-builder pattern: loads a raw 64-bit guest
    // VA (v1=lo, v2=hi) out of the root CBV s[4:7], then executes `global_load_dword v3, v[1:2], off`.
    let mut words = Vec::new();
    words.push(0x3408_0082); // v_lshlrev_b32 v4, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 4, 4, 0, true)); // buffer_load_dword v1, v4, s[4:7] offen offset:0
    words.extend(encode_mubuf(0x0C, 2, 4, 4, 4, true)); // buffer_load_dword v2, v4, s[4:7] offen offset:4
    words.extend_from_slice(&[0xDC30_8000, 0x037D_0001]); // global_load_dword v3, v[1:2], off
    words.extend(encode_mubuf(0x1C, 3, 4, 8, 0, true)); // buffer_store_dword v3, v4, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

#[test]
fn xbox_real_translators_distinguish_non_bda_vs_raw_va_bda_after_slot_148() {
    let _milestone_guard = MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(Slot80_148TestHost::new(None));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    // Root signature shared across all real-translator PSOs:
    // param 0 = 2 root constants (b0), param 1 = root CBV (b1), param 2 = root UAV (u0).
    let rs_blob = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_root_signature)(
                dev_ptr,
                0,
                rs_blob.as_ptr().cast(),
                rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let create_pso = |bytecode: &[u8]| -> *mut c_void {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: bytecode.as_ptr().cast(),
                byte_length: bytecode.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_ptr,
                )
            },
            S_OK
        );
        pso_ptr
    };

    // Compile all five real-translator compute shaders through `CreateComputePipelineState`:
    // 1. Real DXIL rooted UAV compute shader (`fill_cs_6_0.dxil`, LocalSize [8, 8, 1]):
    //    `uses_unrooted_bda == false` (host-rooted root UAV), `uses_unguarded_psb_bitcast == false`,
    //    and `uses_guarded_mutating_psb_bitcast == true` (`#715`-bounds-checked `OpStore`). Under
    //    #923, Xbox admits it when all bound root descriptors are logically bounded (committed,
    //    placed, or slot-148 inline upload) and skips it only when an unclamped UMA slab root is
    //    bound.
    let dxil_non_bda_pso = create_pso(FILL_CS_DXIL);
    // 2. Real SM5-DXBC non-BDA compute shader (LocalSize [8, 8, 1])
    let sm5_bytes = build_sm5_non_bda_compute_dxbc();
    let sm5_non_bda_pso = create_pso(&sm5_bytes);
    // 3. Real `gfx10-spv` (`NYXS`) non-BDA root-descriptor compute shader (LocalSize [64, 1, 1])
    let nyxs_non_bda_bytes = build_nyxs_non_bda_root_desc_compute();
    let nyxs_non_bda_pso = create_pso(&nyxs_non_bda_bytes);
    // 4. Real `gfx10-spv` (`NYXS`) raw-VA BDA via root constants (`global_load_dword`)
    let nyxs_rc_bda_bytes = build_nyxs_raw_va_root_const_bda_compute();
    let nyxs_rc_bda_pso = create_pso(&nyxs_rc_bda_bytes);
    // 5. Real `gfx10-spv` (`NYXS`) second-order raw-VA BDA loaded out of inline CBV
    let nyxs_cbv_bda_bytes = build_nyxs_second_order_inline_cbv_bda_compute();
    let nyxs_cbv_bda_pso = create_pso(&nyxs_cbv_bda_bytes);

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl = unsafe { &*cl_ptr.cast::<ID3D12GraphicsCommandList>() };
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    let uav_buf = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    unordered_access: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("uav buf");
    let uav_va = 0x0000_0040_0000_0000u64;
    dev.state.buffer_addrs.insert(uav_va, 4096, uav_buf);
    let uma_slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                65536,
                BufferUsage {
                    unordered_access: true,
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("uma slab buf");
    let uma_slab_va = 0x0000_0050_0000_0000u64;
    dev.state
        .buffer_addrs
        .insert_uma_slab(uma_slab_va, 65536, uma_slab_buf);

    let before = snapshot_gpu_execution_milestones();

    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 1, uav_va);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);

        // Pre-slot-148: genuine second-order unrooted-BDA shader is guarded on Xbox even before
        // slot 148 now that 2-tier provenance removes descriptor-table false positives.
        (xvt.set_pipeline_state)(cl_ptr, nyxs_cbv_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 64, 1, 1, 0x8020);

        // Allocate a slot-148 inline upload block and bind it as root CBV with bounded UAV.
        let inline_cbv = (xvt.xbox_discovery.inline_upload_alloc)(cl_ptr, 128, 256);
        assert!(!inline_cbv.is_null());
        (xvt.set_compute_root_constant_buffer_view)(cl_ptr, 1, inline_cbv as u64);

        // 1a. Real DXIL (`fill_cs_6_0.dxil`, LocalSize [8, 8, 1]) is `#715`-guarded mutating:
        //     with logically bounded roots (`inline_cbv` + committed `uav_va`), Xbox ADMITS it
        //     (#923): (24, 9, 1) -> (3, 2, 1).
        (xvt.set_pipeline_state)(cl_ptr, dxil_non_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 24, 9, 1, 0x8020);

        // 1b. Rebinding root UAV to an unclamped UMA slab skips the same `#715`-guarded mutating
        //     DXIL shader under `unbounded_psb_bitcast_dispatches_skipped` (#923).
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, uma_slab_va);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 24, 9, 1, 0x8020);
        // Restore bounded root UAV.
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);

        // 2. SM5-DXBC (`LocalSize [8, 8, 1]`): (16, 16, 1) -> (2, 2, 1) executes on Xbox.
        (xvt.set_pipeline_state)(cl_ptr, sm5_non_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 16, 16, 1, 0x20);

        // 3. `gfx10-spv` (`NYXS`) root-descriptor compute (`LocalSize [64, 1, 1]`): (130, 1, 1) -> (3, 1, 1)
        //    uses bounds-checked `OpConvertUToPtr` (`mubuf_bounds_helper`) and executes on Xbox.
        (xvt.set_pipeline_state)(cl_ptr, nyxs_non_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 130, 1, 1, 0x20);

        // 4 & 5. Real `gfx10-spv` BDA shaders (both root-constant raw VA and second-order inline
        // CBV raw VA) MUST be cleanly guarded!
        (xvt.set_pipeline_state)(cl_ptr, nyxs_rc_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 64, 1, 1, 0x8020);

        (xvt.set_pipeline_state)(cl_ptr, nyxs_cbv_bda_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 128, 1, 1, 0x8020);
    }

    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    assert!(cl.state.last_recorded_error_op().is_none());

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(
        delta.inline_va_dispatches_skipped, 3,
        "all three genuine unrooted-BDA dispatches must be skipped under inline_va_dispatches_skipped"
    );
    assert_eq!(
        delta.unbounded_psb_bitcast_dispatches_skipped, 1,
        "rooted #715-bounds-checked DXIL shader with OpStore must skip on Xbox when an unclamped UMA slab root is bound (#923)"
    );
    assert_eq!(
        *host_impl.dispatches.lock().unwrap(),
        vec![
            DispatchArgs::new(3, 2, 1), // post-slot-148 DXIL guarded-mutating with bounded roots (#923)
            DispatchArgs::new(2, 2, 1), // post-slot-148 SM5-DXBC non-BDA
            DispatchArgs::new(3, 1, 1), // post-slot-148 gfx10-spv non-BDA
        ]
    );

    // Desktop command lists remain completely unaffected by the Xbox unbounded-PSB-bitcast guard.
    let desktop_cl = nyxia_d3d12::cmdlist::new_command_list(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let desktop_vtbl = unsafe { &*desktop_cl.vtbl };
    let uav_host_addr = host.buffer_address(uav_buf).expect("uav host addr");
    unsafe {
        (desktop_vtbl.set_compute_root_signature)(desktop_cl.as_void_ptr(), rs_ptr);
        (desktop_vtbl.set_compute_root_constant_buffer_view)(
            desktop_cl.as_void_ptr(),
            1,
            uav_host_addr,
        );
        (desktop_vtbl.set_compute_root_unordered_access_view)(
            desktop_cl.as_void_ptr(),
            2,
            uav_host_addr,
        );
        (desktop_vtbl.set_pipeline_state)(desktop_cl.as_void_ptr(), dxil_non_bda_pso);
        (desktop_vtbl.dispatch)(desktop_cl.as_void_ptr(), 3, 2, 1);
    }
    assert_eq!(
        unsafe { (desktop_vtbl.close)(desktop_cl.as_void_ptr()) },
        S_OK
    );
    let delta_after_desktop = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_after_desktop.inline_va_dispatches_skipped, 3);
    assert_eq!(
        delta_after_desktop.unbounded_psb_bitcast_dispatches_skipped,
        1
    );
    assert_eq!(
        *host_impl.dispatches.lock().unwrap(),
        vec![
            DispatchArgs::new(3, 2, 1), // DXIL guarded-mutating with bounded roots (Xbox, #923)
            DispatchArgs::new(2, 2, 1), // post-slot-148 SM5-DXBC non-BDA (Xbox)
            DispatchArgs::new(3, 1, 1), // post-slot-148 gfx10-spv non-BDA (Xbox)
            DispatchArgs::new(3, 2, 1), // DXIL compute pass-through (Desktop)
        ]
    );
    drop(desktop_cl);

    dev.state.buffer_addrs.remove_by_id(uma_slab_buf);
    host.destroy_buffer(uma_slab_buf);
    dev.state.buffer_addrs.remove_by_id(uav_buf);
    host.destroy_buffer(uav_buf);
    unsafe {
        let pso_vtbl =
            &*(*dxil_non_bda_pso.cast::<nyxia_d3d12::pipeline::ID3D12PipelineState>()).vtbl;
        for p in [
            dxil_non_bda_pso,
            sm5_non_bda_pso,
            nyxs_non_bda_pso,
            nyxs_rc_bda_pso,
            nyxs_cbv_bda_pso,
        ] {
            (pso_vtbl.unknown.release)(p);
        }
        let rs_vtbl = &*(*rs_ptr.cast::<nyxia_d3d12::root_sig::ID3D12RootSignature>()).vtbl;
        (rs_vtbl.unknown.release)(rs_ptr);
        (xvt.unknown.release)(cl_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }
}

fn encode_s_load_dwordx4(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000u32 | (0x02 << 18) | ((sdata & 0x7F) << 6) | ((sbase >> 1) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn build_nyxs_descriptor_table_1hop_compute() -> Vec<u8> {
    // Clean-room GFX10 compute shader: loads a 4-dword V# from uvec2 descriptor table s[2:3]
    // (1-hop -> BufferRooted), reads a dword from that buffer, and writes to root UAV s[8:11].
    let mut words = Vec::new();
    words.extend(encode_s_load_dwordx4(12, 2, 0)); // s_load_dwordx4 s[12:15], s[2:3], 0x0
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 12, 0, true)); // buffer_load_dword v1, v2, s[12:15] offen
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![NyxsRootShape::Table(1), NyxsRootShape::Descriptor],
        sgpr_bindings: vec![
            (2, NyxsSgprBinding::TableLo { field: 0, range: 0 }),
            (3, NyxsSgprBinding::TableHi { field: 0, range: 0 }),
            (8, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

fn build_nyxs_descriptor_table_2hop_pointer_chase_compute() -> Vec<u8> {
    // Clean-room GFX10 compute shader: loads a 4-dword V# from uvec2 descriptor table s[2:3]
    // (1-hop -> BufferRooted), loads a raw 64-bit guest VA out of that buffer (2-hop -> Unrooted),
    // and dereferences it via `global_load_dword`.
    let mut words = Vec::new();
    words.extend(encode_s_load_dwordx4(12, 2, 0)); // s_load_dwordx4 s[12:15], s[2:3], 0x0
    words.push(0x3408_0082); // v_lshlrev_b32 v4, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 4, 12, 0, true)); // buffer_load_dword v1, v4, s[12:15] offen offset:0
    words.extend(encode_mubuf(0x0C, 2, 4, 12, 4, true)); // buffer_load_dword v2, v4, s[12:15] offen offset:4
    words.extend_from_slice(&[0xDC30_8000, 0x037D_0001]); // global_load_dword v3, v[1:2], off
    words.extend(encode_mubuf(0x1C, 3, 4, 8, 0, true)); // buffer_store_dword v3, v4, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![NyxsRootShape::Table(1), NyxsRootShape::Descriptor],
        sgpr_bindings: vec![
            (2, NyxsSgprBinding::TableLo { field: 0, range: 0 }),
            (3, NyxsSgprBinding::TableHi { field: 0, range: 0 }),
            (8, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

#[test]
fn xbox_real_gfx10_spv_distinguishes_descriptor_table_1hop_vs_2hop_chase() {
    let _milestone_guard = MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    let host_impl = Arc::new(Slot80_148TestHost::new(None));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    let rs_blob = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_root_signature)(
                dev_ptr,
                0,
                rs_blob.as_ptr().cast(),
                rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let create_pso = |bytecode: &[u8]| -> *mut c_void {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: bytecode.as_ptr().cast(),
                byte_length: bytecode.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_ptr,
                )
            },
            S_OK
        );
        pso_ptr
    };

    let table_1hop_bytes = build_nyxs_descriptor_table_1hop_compute();
    let table_1hop_pso = create_pso(&table_1hop_bytes);
    let table_2hop_bytes = build_nyxs_descriptor_table_2hop_pointer_chase_compute();
    let table_2hop_pso = create_pso(&table_2hop_bytes);

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    let uav_buf = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("uav buf");
    let uav_va = 0x0000_0050_0000_0000u64;
    dev.state.buffer_addrs.insert(uav_va, 4096, uav_buf);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);

        // 1-hop descriptor-table V# compute shader MUST execute on Xbox (not false-positived).
        (xvt.set_pipeline_state)(cl_ptr, table_1hop_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 128, 1, 1, 0x20);

        // 2-hop pointer-chasing shader through the same descriptor table MUST be skipped on Xbox.
        (xvt.set_pipeline_state)(cl_ptr, table_2hop_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 64, 1, 1, 0x20);
    }
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.inline_va_dispatches_skipped, 1);
    assert_eq!(
        *host_impl.dispatches.lock().unwrap(),
        vec![DispatchArgs::new(2, 1, 1)]
    );

    dev.state.buffer_addrs.remove_by_id(uav_buf);
    host.destroy_buffer(uav_buf);
    unsafe {
        let pso_vtbl =
            &*(*table_1hop_pso.cast::<nyxia_d3d12::pipeline::ID3D12PipelineState>()).vtbl;
        (pso_vtbl.unknown.release)(table_1hop_pso);
        (pso_vtbl.unknown.release)(table_2hop_pso);
        let rs_vtbl = &*(*rs_ptr.cast::<nyxia_d3d12::root_sig::ID3D12RootSignature>()).vtbl;
        (rs_vtbl.unknown.release)(rs_ptr);
        (xvt.unknown.release)(cl_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }
}

fn build_guarded_psb_bitcast_compute_spirv(mode: u32) -> Vec<u8> {
    // mode 0: #715-guarded read-only (OpLoad + OpAtomicLoad) -> admitted on Xbox.
    // mode 1: #715-guarded OpStore -> skipped on Xbox, runs on desktop.
    // mode 2: #715-guarded OpAtomicIAdd -> skipped on Xbox, runs on desktop.
    let mut w = vec![0x0723_0203u32, 0x0001_0600, 0, 200, 0];
    w.extend(encode_spv_inst(
        15,
        &[5, 1, u32::from_le_bytes(*b"main"), 0, 20],
    ));
    w.extend(encode_spv_inst(16, &[1, 17, 64, 1, 1]));
    w.extend(encode_spv_inst(20, &[9])); // bool
    w.extend(encode_spv_inst(21, &[2, 32, 0])); // u32
    w.extend(encode_spv_inst(23, &[3, 2, 2])); // uvec2
    w.extend(encode_spv_inst(23, &[4, 2, 4])); // uvec4
    w.extend(encode_spv_inst(30, &[5, 4])); // struct { uvec4 }
    w.extend(encode_spv_inst(30, &[10, 2, 2])); // carry { u32, u32 }
    w.extend(encode_spv_inst(32, &[6, 9, 5])); // ptr PC struct
    w.extend(encode_spv_inst(32, &[7, 9, 4])); // ptr PC uvec4
    w.extend(encode_spv_inst(32, &[8, 5349, 2])); // ptr PSB u32
    w.extend(encode_spv_inst(43, &[2, 15, 0])); // 0u32
    w.extend(encode_spv_inst(43, &[2, 16, 1])); // 1u32 (Device scope)
    w.extend(encode_spv_inst(43, &[2, 17, 4])); // 4u32
    w.extend(encode_spv_inst(43, &[2, 18, 0xFFFF]));
    w.extend(encode_spv_inst(59, &[6, 20, 9]));
    w.extend(encode_spv_inst(54, &[98, 1, 0, 97]));
    w.extend(encode_spv_inst(248, &[100]));
    // V# root base + byte_size
    w.extend(encode_spv_inst(65, &[7, 101, 20, 15]));
    w.extend(encode_spv_inst(61, &[4, 102, 101]));
    w.extend(encode_spv_inst(81, &[2, 103, 102, 0]));
    w.extend(encode_spv_inst(81, &[2, 104, 102, 1]));
    w.extend(encode_spv_inst(199, &[2, 105, 104, 18]));
    w.extend(encode_spv_inst(80, &[3, 106, 103, 105]));
    w.extend(encode_spv_inst(81, &[2, 107, 102, 2]));
    // Exact #715 bounds check on byte_off = %107, access = 4 (%17)
    w.extend(encode_spv_inst(178, &[9, 108, 17, 107]));
    w.extend(encode_spv_inst(130, &[2, 109, 107, 17]));
    w.extend(encode_spv_inst(178, &[9, 110, 107, 109]));
    w.extend(encode_spv_inst(167, &[9, 111, 108, 110]));
    w.extend(encode_spv_inst(247, &[113, 0]));
    w.extend(encode_spv_inst(250, &[111, 112, 113]));
    w.extend(encode_spv_inst(248, &[112]));
    // add_u64_offset_raw(base=%106, off=%107)
    w.extend(encode_spv_inst(81, &[2, 120, 106, 0]));
    w.extend(encode_spv_inst(81, &[2, 121, 106, 1]));
    w.extend(encode_spv_inst(149, &[10, 122, 120, 107]));
    w.extend(encode_spv_inst(81, &[2, 123, 122, 0]));
    w.extend(encode_spv_inst(81, &[2, 124, 122, 1]));
    w.extend(encode_spv_inst(128, &[2, 125, 121, 124]));
    w.extend(encode_spv_inst(80, &[3, 126, 123, 125]));
    w.extend(encode_spv_inst(124, &[8, 127, 126]));
    match mode {
        0 => {
            w.extend(encode_spv_inst(61, &[2, 128, 127, 2, 4])); // OpLoad
            w.extend(encode_spv_inst(227, &[2, 129, 127, 16, 15])); // OpAtomicLoad
        }
        1 => {
            w.extend(encode_spv_inst(62, &[127, 15, 2, 4])); // OpStore
        }
        _ => {
            w.extend(encode_spv_inst(234, &[2, 128, 127, 16, 15, 16])); // OpAtomicIAdd
        }
    }
    w.extend(encode_spv_inst(249, &[113]));
    w.extend(encode_spv_inst(248, &[113]));
    w.extend(encode_spv_inst(253, &[]));
    w.extend(encode_spv_inst(56, &[]));
    spirv_words_to_bytes(&w)
}

#[test]
fn xbox_guarded_psb_read_only_executes_while_writes_skip_and_desktop_runs() {
    let _milestone_guard = MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(Slot80_148TestHost::new(None));
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let dev = unsafe { &*dev_ptr.cast::<ID3D12Device>() };
    let dev_vtbl = unsafe { &*dev.vtbl };

    let rs_blob = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_root_signature)(
                dev_ptr,
                0,
                rs_blob.as_ptr().cast(),
                rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let create_pso = |bytecode: &[u8]| -> *mut c_void {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: bytecode.as_ptr().cast(),
                byte_length: bytecode.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dev_vtbl.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_ptr,
                )
            },
            S_OK
        );
        pso_ptr
    };

    let ro_bytes = build_guarded_psb_bitcast_compute_spirv(0);
    let store_bytes = build_guarded_psb_bitcast_compute_spirv(1);
    let atomic_bytes = build_guarded_psb_bitcast_compute_spirv(2);
    let ro_pso = create_pso(&ro_bytes);
    let store_pso = create_pso(&store_bytes);
    let atomic_pso = create_pso(&atomic_bytes);

    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vtbl.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let xvt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    let uav_buf = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("uav buf");
    let uav_va = 0x0000_0060_0000_0000u64;
    dev.state.buffer_addrs.insert(uav_va, 4096, uav_buf);
    let uma_buf = host
        .create_buffer(
            &BufferDesc::new(
                65536,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("uma buf");
    let uma_va = 0x0000_0070_0000_0000u64;
    dev.state
        .buffer_addrs
        .insert_uma_slab(uma_va, 65536, uma_buf);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        // Unclamped UMA slab root descriptor: guarded read-only executes, guarded writes skip (#923).
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, uma_va);

        // Guarded read-only (OpLoad + OpAtomicLoad) -> executes on Xbox even with unclamped UMA.
        (xvt.set_pipeline_state)(cl_ptr, ro_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 64, 1, 1, 0x20);

        // Guarded OpStore with unclamped UMA root -> skipped on Xbox.
        (xvt.set_pipeline_state)(cl_ptr, store_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 128, 1, 1, 0x20);

        // Guarded OpAtomicIAdd with unclamped UMA root -> skipped on Xbox.
        (xvt.set_pipeline_state)(cl_ptr, atomic_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 192, 1, 1, 0x20);

        // Rebind to committed (logically bounded) root UAV -> guarded OpStore & OpAtomicIAdd execute (#923).
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (xvt.set_pipeline_state)(cl_ptr, store_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 256, 1, 1, 0x20);
        (xvt.set_pipeline_state)(cl_ptr, atomic_pso);
        (xvt.xbox_discovery.dispatch_x)(cl_ptr, 320, 1, 1, 0x20);
    }
    assert_eq!(unsafe { (xvt.close)(cl_ptr) }, S_OK);
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.inline_va_dispatches_skipped, 0);
    assert_eq!(delta.unbounded_psb_bitcast_dispatches_skipped, 2);
    assert_eq!(
        *host_impl.dispatches.lock().unwrap(),
        vec![
            DispatchArgs::new(1, 1, 1), // Xbox guarded read-only (unclamped UMA)
            DispatchArgs::new(4, 1, 1), // Xbox guarded OpStore (committed root)
            DispatchArgs::new(5, 1, 1), // Xbox guarded OpAtomicIAdd (committed root)
        ]
    );

    // Non-Xbox desktop command list still executes guarded PSB OpStore and OpAtomicIAdd even with UMA slab.
    let desktop_cl = nyxia_d3d12::cmdlist::new_command_list(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cmdlist");
    let desktop_vtbl = unsafe { &*desktop_cl.vtbl };
    let uav_host_addr = host.buffer_address(uav_buf).expect("uav host addr");
    unsafe {
        (desktop_vtbl.set_compute_root_signature)(desktop_cl.as_void_ptr(), rs_ptr);
        (desktop_vtbl.set_compute_root_unordered_access_view)(
            desktop_cl.as_void_ptr(),
            0,
            uav_host_addr,
        );
        (desktop_vtbl.set_pipeline_state)(desktop_cl.as_void_ptr(), store_pso);
        (desktop_vtbl.dispatch)(desktop_cl.as_void_ptr(), 2, 1, 1);
        (desktop_vtbl.set_pipeline_state)(desktop_cl.as_void_ptr(), atomic_pso);
        (desktop_vtbl.dispatch)(desktop_cl.as_void_ptr(), 3, 1, 1);
    }
    assert_eq!(
        unsafe { (desktop_vtbl.close)(desktop_cl.as_void_ptr()) },
        S_OK
    );
    let delta_after_desktop = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(
        delta_after_desktop.unbounded_psb_bitcast_dispatches_skipped,
        2
    );
    assert_eq!(
        *host_impl.dispatches.lock().unwrap(),
        vec![
            DispatchArgs::new(1, 1, 1), // Xbox guarded read-only
            DispatchArgs::new(4, 1, 1), // Xbox guarded OpStore (committed root)
            DispatchArgs::new(5, 1, 1), // Xbox guarded OpAtomicIAdd (committed root)
            DispatchArgs::new(2, 1, 1), // Desktop guarded OpStore
            DispatchArgs::new(3, 1, 1), // Desktop guarded OpAtomicIAdd
        ]
    );
    drop(desktop_cl);

    dev.state.buffer_addrs.remove_by_id(uma_buf);
    host.destroy_buffer(uma_buf);
    dev.state.buffer_addrs.remove_by_id(uav_buf);
    host.destroy_buffer(uav_buf);
    unsafe {
        let pso_vtbl = &*(*ro_pso.cast::<nyxia_d3d12::pipeline::ID3D12PipelineState>()).vtbl;
        (pso_vtbl.unknown.release)(ro_pso);
        (pso_vtbl.unknown.release)(store_pso);
        (pso_vtbl.unknown.release)(atomic_pso);
        let rs_vtbl = &*(*rs_ptr.cast::<nyxia_d3d12::root_sig::ID3D12RootSignature>()).vtbl;
        (rs_vtbl.unknown.release)(rs_ptr);
        (xvt.unknown.release)(cl_ptr);
        (dev_vtbl.unknown.release)(dev_ptr);
    }
}
