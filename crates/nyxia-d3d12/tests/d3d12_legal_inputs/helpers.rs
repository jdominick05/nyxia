//! Shared host wrapper, COM vtable helpers, and clean-room synthetic shaders for
//! the D3D12 legal-input integration tests.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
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
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, RootSignatureDescEx, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, MemoryRequirements, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::com::{GUID, HRESULT, IID_ID3D12DEVICE, IID_ID3D12DEVICE11, IUnknownVtbl, S_OK};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
};
use nyxia_d3d12::types::{
    D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{D3D12RuntimeContext, D3D12RuntimeGuard, FrameSink, win64_d3d12_create_device};

/// Minimal recording wrapper around [`MockHost`] that captures created host textures,
/// placed textures, texture views, and compute dispatches so tests can assert exact
/// translated parameters alongside guest COM return values.
pub(crate) struct InspectHost {
    inner: MockHost,
    features: Features,
    next_heap: AtomicU32,
    next_placed_buf: AtomicU32,
    next_placed_tex: AtomicU32,
    placed_buf_addrs: Mutex<HashMap<BufferId, GpuAddress>>,
    pub(crate) created_textures: Mutex<Vec<TextureDesc>>,
    pub(crate) created_placed_textures: Mutex<Vec<(HeapId, u64, TextureDesc)>>,
    pub(crate) created_texture_views: Mutex<Vec<TextureViewDesc>>,
    pub(crate) dispatches: Mutex<Vec<DispatchArgs>>,
    pub(crate) bound_descriptor_heaps: Mutex<Vec<Vec<DescriptorHeapId>>>,
    pub(crate) bound_root_constants: Mutex<Vec<(u32, Vec<u32>)>>,
    pub(crate) bound_root_descriptors: Mutex<Vec<RootDescriptor>>,
    pub(crate) bound_tables: Mutex<Vec<(u32, Vec<DescriptorRange>)>>,
}

impl InspectHost {
    pub(crate) fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.placed_resources = true;
        features.sparse_resources = true;
        features.descriptor_heap_roots = true;
        Self {
            inner,
            features,
            next_heap: AtomicU32::new(100),
            next_placed_buf: AtomicU32::new(50_000),
            next_placed_tex: AtomicU32::new(60_000),
            placed_buf_addrs: Mutex::new(HashMap::new()),
            created_textures: Mutex::new(Vec::new()),
            created_placed_textures: Mutex::new(Vec::new()),
            created_texture_views: Mutex::new(Vec::new()),
            dispatches: Mutex::new(Vec::new()),
            bound_descriptor_heaps: Mutex::new(Vec::new()),
            bound_root_constants: Mutex::new(Vec::new()),
            bound_root_descriptors: Mutex::new(Vec::new()),
            bound_tables: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn with_depth_bounds(mut self, enabled: bool) -> Self {
        self.features.depth_bounds = enabled;
        self
    }
}

impl HostGpu for InspectHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        if self
            .placed_buf_addrs
            .lock()
            .unwrap()
            .remove(&buffer)
            .is_none()
        {
            self.inner.destroy_buffer(buffer);
        }
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        if let Some(&addr) = self.placed_buf_addrs.lock().unwrap().get(&buffer) {
            return Ok(addr);
        }
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.created_texture_views.lock().unwrap().push(*desc);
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
    fn create_root_signature_ex(
        &self,
        desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature_ex(desc)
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
        self.bound_root_constants
            .lock()
            .unwrap()
            .push((constants.parameter, constants.data.to_vec()));
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.bound_root_descriptors.lock().unwrap().push(descriptor);
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.bound_tables
            .lock()
            .unwrap()
            .push((table.parameter, table.ranges.to_vec()));
        self.inner.set_descriptor_table(list, table)
    }
    fn set_descriptor_heaps(
        &self,
        _list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.bound_descriptor_heaps
            .lock()
            .unwrap()
            .push(heaps.to_vec());
        Ok(())
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.inner.global_barriers(list, barriers)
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
        self.dispatches.lock().unwrap().push(args);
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
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.inner.signal_fence(fence, value)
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
    fn create_heap(&self, _desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        Ok(HeapId::new(
            self.next_heap.fetch_add(1, Ordering::Relaxed),
            1,
        ))
    }
    fn destroy_heap(&self, _heap: HeapId) {}
    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        Ok(MemoryRequirements {
            size: desc.size.max(256),
            alignment: 65_536,
        })
    }
    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        let bpp = u64::from(desc.format.bytes_per_pixel().unwrap_or(4));
        Ok(MemoryRequirements {
            size: (u64::from(desc.width) * u64::from(desc.height) * bpp).max(65_536),
            alignment: 65_536,
        })
    }
    fn create_placed_buffer(
        &self,
        _heap: HeapId,
        _offset: u64,
        _desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        let idx = self.next_placed_buf.fetch_add(1, Ordering::Relaxed);
        let id = BufferId::new(idx, 1);
        let addr = 0x7000_0000u64 + u64::from(idx) * 0x10000;
        self.placed_buf_addrs.lock().unwrap().insert(id, addr);
        Ok(id)
    }
    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.created_placed_textures
            .lock()
            .unwrap()
            .push((heap, offset, *desc));
        let idx = self.next_placed_tex.fetch_add(1, Ordering::Relaxed);
        Ok(TextureId::new(idx, 1))
    }
}

/// Active runtime context + exported Win64 `ID3D12Device` pointer.
pub(crate) struct GuestDeviceEnv {
    pub(crate) host: Arc<InspectHost>,
    pub(crate) _ctx: Arc<D3D12RuntimeContext>,
    pub(crate) _guard: D3D12RuntimeGuard,
    pub(crate) dev_ptr: *mut c_void,
}

impl GuestDeviceEnv {
    pub(crate) fn new() -> Self {
        Self::with_host(Arc::new(InspectHost::new()))
    }

    pub(crate) fn with_host(host: Arc<InspectHost>) -> Self {
        let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let ctx = D3D12RuntimeContext::new(dyn_host, Arc::new(FrameSink::new()), None);
        let guard = ctx.enter();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xC000,
                &IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!dev_ptr.is_null());
        Self {
            host,
            _ctx: ctx,
            _guard: guard,
            dev_ptr,
        }
    }

    pub(crate) unsafe fn vtbl(&self) -> &'static nyxia_d3d12::device::ID3D12DeviceVtbl {
        // SAFETY: `self.dev_ptr` is a live `ID3D12Device` created by `win64_d3d12_create_device`.
        unsafe { &*(*(self.dev_ptr as *const ID3D12Device)).vtbl }
    }

    pub(crate) fn release_device(mut self) -> u32 {
        let ptr = std::mem::replace(&mut self.dev_ptr, std::ptr::null_mut());
        if ptr.is_null() {
            return 0;
        }
        unsafe { com_release(ptr) }
    }
}

impl Drop for GuestDeviceEnv {
    fn drop(&mut self) {
        if !self.dev_ptr.is_null() {
            let ptr = std::mem::replace(&mut self.dev_ptr, std::ptr::null_mut());
            unsafe {
                let _ = com_release(ptr);
            }
        }
    }
}

pub(crate) unsafe fn com_add_ref(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a valid COM object pointer whose first word is `*const IUnknownVtbl`.
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).add_ref)(ptr)
    }
}

pub(crate) unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a valid COM object pointer whose first word is `*const IUnknownVtbl`.
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).release)(ptr)
    }
}

pub(crate) unsafe fn com_query_interface(
    ptr: *mut c_void,
    iid: &GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes a valid COM object pointer and writable output pointer.
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).query_interface)(ptr, iid, out)
    }
}

/// Read the current COM reference count by issuing an `AddRef` immediately followed by `Release`.
pub(crate) unsafe fn com_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer with refcount >= 1.
    unsafe {
        let incremented = com_add_ref(ptr);
        let restored = com_release(ptr);
        assert_eq!(incremented, restored + 1);
        restored
    }
}

/// Build a `D3D12_RESOURCE_DESC1` buffer descriptor.
pub(crate) fn buffer_desc1(width: u64, flags: u32) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags,
        sampler_feedback_mip_region: D3D12_MIP_REGION::default(),
    }
}

/// Build a `D3D12_RESOURCE_DESC1` 2D texture descriptor.
pub(crate) fn tex2d_desc1(
    format: DXGI_FORMAT,
    width: u64,
    height: u32,
    mips: u16,
    flags: u32,
) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: mips,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
        sampler_feedback_mip_region: D3D12_MIP_REGION::default(),
    }
}

fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let null_soffset = gfx10_spv::gfx10::NULL as u32;
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

/// Clean-room synthetic GFX10.3 compute shader (`NYXS`) matching 2 root constants (`b0`),
/// 1 root SRV (`t0`), and 1 root UAV (`u0`).
pub(crate) fn build_synthetic_compute_nyxs() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.push(0x4A02_0300); // v_add_nc_u32 v1, v0, v1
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

fn encode_s_load_dwordx4(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000u32 | (0x02 << 18) | ((sdata & 0x7F) << 6) | ((sbase >> 1) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

/// Clean-room synthetic GFX10.3 compute shader (`NYXS`) matching 2 descriptor tables:
/// parameter 0 = UAV table (`u0`, `s[0:1]`), parameter 1 = SRV table (`t0`, `s[2:3]`).
pub(crate) fn build_synthetic_uav_srv_table_compute_nyxs() -> Vec<u8> {
    let mut words = Vec::new();
    words.extend(encode_s_load_dwordx4(8, 0, 0)); // s_load_dwordx4 s[8:11], s[0:1], 0x0 (u0)
    words.extend(encode_s_load_dwordx4(12, 2, 0)); // s_load_dwordx4 s[12:15], s[2:3], 0x0 (t0)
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
        root_shapes: vec![NyxsRootShape::Table(1), NyxsRootShape::Table(1)],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::TableLo { field: 0, range: 0 }),
            (1, NyxsSgprBinding::TableHi { field: 0, range: 0 }),
            (2, NyxsSgprBinding::TableLo { field: 1, range: 0 }),
            (3, NyxsSgprBinding::TableHi { field: 1, range: 0 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

/// Convenience wrapper for `IID_ID3D12DEVICE` verification.
pub(crate) fn iid_device() -> GUID {
    IID_ID3D12DEVICE
}

/// Read `D3D12_RESOURCE_DESC` from a live `ID3D12Resource` COM pointer via slot 10 (`GetDesc`).
pub(crate) unsafe fn resource_get_desc(res_ptr: *mut c_void) -> D3D12_RESOURCE_DESC {
    let mut out = D3D12_RESOURCE_DESC::default();
    // SAFETY: Caller passes a live `ID3D12Resource` COM pointer.
    unsafe {
        let res = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
        let ret = ((*res.vtbl).get_desc)(res_ptr, std::ptr::from_mut(&mut out).cast());
        assert_eq!(ret, &raw mut out);
    }
    out
}
