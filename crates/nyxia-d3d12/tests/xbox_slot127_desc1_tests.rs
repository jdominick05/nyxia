//! Focused synthetic integration tests for issue #176: refusing nonzero
//! `D3D12_RESOURCE_DESC1::SamplerFeedbackMipRegion` tails and unreadable descriptor/tail
//! ranges in Xbox-origin device discovery slot 127 (`CreateCommittedResource3`).
//!
//! All pointers, descriptors, allocations, and host handles are synthetic.

use std::ffi::c_void;
use std::mem::transmute;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::GpuResult;
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, MemoryRequirements, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE11, IID_ID3D12RESOURCE, IUnknownVtbl,
    S_FALSE, S_OK,
};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_FLAG_NONE,
    DXGI_FORMAT_R8G8B8A8_UNORM,
};
use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

struct CountingHost {
    inner: MockHost,
    created_buffers: AtomicU32,
    created_textures: AtomicU32,
    buffer_addresses: Mutex<Vec<u64>>,
}

impl CountingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            created_buffers: AtomicU32::new(0),
            created_textures: AtomicU32::new(0),
            buffer_addresses: Mutex::new(Vec::new()),
        }
    }

    fn total_created(&self) -> u32 {
        self.created_buffers.load(Ordering::Relaxed) + self.created_textures.load(Ordering::Relaxed)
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
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        let id = self.inner.create_buffer(desc)?;
        if let Ok(addr) = self.inner.buffer_address(id) {
            self.buffer_addresses.lock().unwrap().push(addr);
        }
        Ok(id)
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
        self.created_textures.fetch_add(1, Ordering::Relaxed);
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

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.inner.buffer_memory_requirements(desc)
    }

    fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        self.inner.create_heap(desc)
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.inner.destroy_heap(heap);
    }

    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        self.inner.create_placed_buffer(heap, offset, desc)
    }
}

fn with_xbox_device<R>(f: impl FnOnce(*mut c_void, &ID3D12Device, &CountingHost) -> R) -> R {
    let host = Arc::new(CountingHost::new());
    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    );
    let _guard = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let res = f(dev_ptr, dev, &host);
    let vtbl = unsafe { *(dev_ptr as *const *const IUnknownVtbl) };
    assert_eq!(unsafe { ((*vtbl).release)(dev_ptr) }, 0);
    res
}

fn slot127(dev_ptr: *mut c_void) -> XboxDeviceExtensionFn {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw = unsafe { *vtbl.add(127) };
    unsafe { transmute::<usize, XboxDeviceExtensionFn>(raw) }
}

fn invoke_slot127(
    dev_ptr: *mut c_void,
    hp: &D3D12_HEAP_PROPERTIES,
    desc_addr: usize,
    layout: D3D12_BARRIER_LAYOUT,
    riid: Option<&GUID>,
    out: *mut *mut c_void,
) -> HRESULT {
    let f = slot127(dev_ptr);
    unsafe {
        f(
            dev_ptr,
            hp as *const D3D12_HEAP_PROPERTIES as usize,
            D3D12_HEAP_FLAG_NONE as usize,
            desc_addr,
            layout as usize,
            0,
            0,
            0,
            0,
            riid.map_or(0, |g| g as *const GUID as usize),
            out as usize,
        ) as HRESULT
    }
}

fn resource_desc(ptr: *mut c_void) -> D3D12_RESOURCE_DESC {
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    let mut desc = D3D12_RESOURCE_DESC::buffer(0, 0);
    let ret = unsafe { ((*res.vtbl).get_desc)(ptr, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

#[test]
fn zero_tail_desc1_succeeds_for_texture_and_buffer_and_probe() {
    with_xbox_device(|dev_ptr, _dev, host| {
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let tex = D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            128,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let probe_hr = invoke_slot127(
            dev_ptr,
            &hp,
            (&tex as *const D3D12_RESOURCE_DESC1) as usize,
            D3D12_BARRIER_LAYOUT_COMMON,
            None,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_hr, S_FALSE);
        assert_eq!(host.total_created(), 0);

        let mut tex_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = invoke_slot127(
            dev_ptr,
            &hp,
            (&tex as *const D3D12_RESOURCE_DESC1) as usize,
            D3D12_BARRIER_LAYOUT_COMMON,
            Some(&IID_ID3D12RESOURCE),
            &mut tex_out,
        );
        assert_eq!(hr, S_OK);
        assert!(!tex_out.is_null());
        assert_eq!(resource_desc(tex_out), tex.prefix());
        assert_eq!(host.created_textures.load(Ordering::Relaxed), 1);
        assert_eq!(unsafe { com_release(tex_out) }, 0);

        let buf = D3D12_RESOURCE_DESC1::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let mut buf_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = invoke_slot127(
            dev_ptr,
            &hp,
            (&buf as *const D3D12_RESOURCE_DESC1) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            Some(&IID_ID3D12RESOURCE),
            &mut buf_out,
        );
        assert_eq!(hr, S_OK);
        assert!(!buf_out.is_null());
        assert_eq!(resource_desc(buf_out), buf.prefix());
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 1);
        assert_eq!(unsafe { com_release(buf_out) }, 0);
    });
}

#[test]
fn nonzero_sampler_feedback_fields_each_return_e_notimpl_without_host_or_registry_mutation() {
    with_xbox_device(|dev_ptr, dev, host| {
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let cases = [
            (
                "width",
                D3D12_MIP_REGION {
                    width: 4,
                    height: 0,
                    depth: 0,
                },
            ),
            (
                "height",
                D3D12_MIP_REGION {
                    width: 0,
                    height: 4,
                    depth: 0,
                },
            ),
            (
                "depth",
                D3D12_MIP_REGION {
                    width: 0,
                    height: 0,
                    depth: 1,
                },
            ),
        ];

        for (label, tail) in cases {
            // Texture create + capability probe.
            let mut tex = D3D12_RESOURCE_DESC1::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                64,
                64,
                D3D12_RESOURCE_FLAG_NONE,
            );
            tex.sampler_feedback_mip_region = tail;

            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = invoke_slot127(
                dev_ptr,
                &hp,
                (&tex as *const D3D12_RESOURCE_DESC1) as usize,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
                &mut out,
            );
            assert_eq!(hr, E_NOTIMPL, "texture {label} must return E_NOTIMPL");
            assert!(out.is_null(), "texture {label} must zero out pointer");

            let probe_hr = invoke_slot127(
                dev_ptr,
                &hp,
                (&tex as *const D3D12_RESOURCE_DESC1) as usize,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                std::ptr::null_mut(),
            );
            assert_eq!(
                probe_hr, E_NOTIMPL,
                "texture probe {label} must return E_NOTIMPL, not S_FALSE"
            );

            // Buffer create + capability probe.
            let mut buf = D3D12_RESOURCE_DESC1::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
            buf.sampler_feedback_mip_region = tail;

            let mut buf_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = invoke_slot127(
                dev_ptr,
                &hp,
                (&buf as *const D3D12_RESOURCE_DESC1) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                Some(&IID_ID3D12RESOURCE),
                &mut buf_out,
            );
            assert_eq!(hr, E_NOTIMPL, "buffer {label} must return E_NOTIMPL");
            assert!(buf_out.is_null(), "buffer {label} must zero out pointer");

            let buf_probe_hr = invoke_slot127(
                dev_ptr,
                &hp,
                (&buf as *const D3D12_RESOURCE_DESC1) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                std::ptr::null_mut(),
            );
            assert_eq!(
                buf_probe_hr, E_NOTIMPL,
                "buffer probe {label} must return E_NOTIMPL, not S_FALSE"
            );
        }

        assert_eq!(host.total_created(), 0);
        assert!(host.buffer_addresses.lock().unwrap().is_empty());
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());
    });
}

#[test]
fn unreadable_pdesc_range_returns_e_invalidarg_without_crash_or_mutation() {
    with_xbox_device(|dev_ptr, _dev, host| {
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        for bogus_addr in [0x1000usize, usize::MAX - 16] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = invoke_slot127(
                dev_ptr,
                &hp,
                bogus_addr,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
                &mut out,
            );
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());

            let probe_hr = invoke_slot127(
                dev_ptr,
                &hp,
                bogus_addr,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                std::ptr::null_mut(),
            );
            assert_eq!(probe_hr, E_INVALIDARG);
        }

        assert_eq!(host.total_created(), 0);
    });
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn unreadable_tail_guard_and_noaccess_pages_return_e_invalidarg_on_windows() {
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_GUARD: u32 = 0x100;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            allocation_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            address: *mut c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(address: *mut c_void, size: usize, free_type: u32) -> i32;
    }

    struct TwoPages(*mut c_void);
    impl Drop for TwoPages {
        fn drop(&mut self) {
            let mut old = 0u32;
            unsafe {
                VirtualProtect(self.0, 2 * 4096, PAGE_READWRITE, &mut old);
                VirtualFree(self.0, 0, MEM_RELEASE);
            }
        }
    }

    with_xbox_device(|dev_ptr, _dev, host| {
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );

        for protect in [PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    2 * 4096,
                    MEM_COMMIT_RESERVE,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null(), "VirtualAlloc failed");
            let region = TwoPages(ptr);
            let base = region.0 as usize;

            // Place the 56-byte prefix at the very end of page 0 so bytes 56..64 of DESC1
            // land on page 1 (which is protected with NOACCESS or GUARD).
            let desc_addr = base + 4096 - 56;
            unsafe {
                std::ptr::write_unaligned(desc_addr as *mut D3D12_RESOURCE_DESC, desc);
            }
            let mut old = 0u32;
            let ok =
                unsafe { VirtualProtect((base + 4096) as *mut c_void, 4096, protect, &mut old) };
            assert_ne!(ok, 0);

            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = invoke_slot127(
                dev_ptr,
                &hp,
                desc_addr,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
                &mut out,
            );
            assert_eq!(hr, E_INVALIDARG, "protect={protect:#x}");
            assert!(out.is_null(), "protect={protect:#x}");

            // Capability probe on unreadable tail must also return E_INVALIDARG.
            let probe_hr = invoke_slot127(
                dev_ptr,
                &hp,
                desc_addr,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                std::ptr::null_mut(),
            );
            assert_eq!(probe_hr, E_INVALIDARG, "probe protect={protect:#x}");

            // Also verify a full 64-byte zero-tail DESC1 straddling two readable pages succeeds.
            let ok = unsafe {
                VirtualProtect((base + 4096) as *mut c_void, 4096, PAGE_READWRITE, &mut old)
            };
            assert_ne!(ok, 0);
            let zero_desc1 = D3D12_RESOURCE_DESC1::from_prefix(desc);
            unsafe {
                std::ptr::write_unaligned(desc_addr as *mut D3D12_RESOURCE_DESC1, zero_desc1);
            }
            let mut ok_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let ok_hr = invoke_slot127(
                dev_ptr,
                &hp,
                desc_addr,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
                &mut ok_out,
            );
            assert_eq!(ok_hr, S_OK);
            assert!(!ok_out.is_null());
            assert_eq!(unsafe { com_release(ok_out) }, 0);
        }

        assert_eq!(host.created_textures.load(Ordering::Relaxed), 2);
        assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);
    });
}

#[cfg(unix)]
#[test]
fn unreadable_tail_prot_none_page_returns_e_invalidarg_on_unix() {
    use std::ffi::c_int;

    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    with_xbox_device(|dev_ptr, _dev, host| {
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let page_size = unsafe { sysconf(SC_PAGESIZE) } as usize;
        assert!(page_size >= 4096);
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                2 * page_size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, usize::MAX as *mut c_void);
        let base = ptr as usize;
        let desc_addr = base + page_size - 56;
        unsafe {
            std::ptr::write_unaligned(desc_addr as *mut D3D12_RESOURCE_DESC, desc);
        }
        assert_eq!(
            unsafe { mprotect((base + page_size) as *mut c_void, page_size, PROT_NONE) },
            0
        );

        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = invoke_slot127(
            dev_ptr,
            &hp,
            desc_addr,
            D3D12_BARRIER_LAYOUT_COMMON,
            Some(&IID_ID3D12RESOURCE),
            &mut out,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());

        let probe_hr = invoke_slot127(
            dev_ptr,
            &hp,
            desc_addr,
            D3D12_BARRIER_LAYOUT_COMMON,
            None,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_hr, E_INVALIDARG);
        assert_eq!(host.total_created(), 0);

        assert_eq!(unsafe { munmap(ptr, 2 * page_size) }, 0);
    });
}
