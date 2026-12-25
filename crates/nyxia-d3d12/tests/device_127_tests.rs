//! Synthetic tests for M8U issue #174: Xbox-origin device discovery slot 127
//! (`CreateCommittedResource3`-style enhanced-barrier committed resource creation).
//!
//! All pointers, descriptors, GUIDs, heap properties, and host values are synthetic; no live
//! title data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::process::Command;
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
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc,
    MemoryRequirements, ResourceState, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE11, IID_ID3D12HEAP, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IID_IUNKNOWN, IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device, ID3D12DeviceVtbl};
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::{format_xbox_create_committed_resource3_trace, guid_to_bytes};
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_FEATURE_D3D12_OPTIONS7,
    D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
    D3D12_FEATURE_DATA_D3D12_OPTIONS12, D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_DISPLAY, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS, D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH,
    D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_HARDWARE_PROTECTED, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING, D3D12_HEAP_FLAGS_ACCEPTED_MASK,
    D3D12_HEAP_FLAGS_DOCUMENTED_MASK, D3D12_HEAP_FLAGS_REFUSED_MASK, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_MIP_REGION, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_ALLOCATION_INFO1, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
    D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC, XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
    d3d12_barrier_layout_to_gantry, dxgi_to_format,
};
use nyxia_d3d12::xbox_device::{
    ID3D12DeviceXboxDiscoveryVtbl, XBOX_DEVICE_EXT_BASE_SLOT, XBOX_DEVICE_EXT_SLOT_COUNT,
    XboxDeviceExtensionFn, XboxDeviceSretAllocInfo1Fn, discovery_vtbl, discovery_vtbl_xbox,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

// ---------------------------------------------------------------------------
// Basic COM/device helpers
// ---------------------------------------------------------------------------

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn make_ctx(host: Arc<dyn HostGpu>) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
}

fn create_xbox_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    assert!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        "runtime context must be entered before creating its device"
    );
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `riid` is a stack 16-byte IID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn create_windows_device_ptr(ctx: &Arc<D3D12RuntimeContext>) -> *mut c_void {
    assert!(
        D3D12RuntimeContext::current()
            .map(|current| Arc::ptr_eq(&current, ctx))
            .unwrap_or(false),
        "runtime context must be entered before creating its device"
    );
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_ID3D12DEVICE11` is a static GUID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_create_device(
            std::ptr::null_mut(),
            0xB000,
            &IID_ID3D12DEVICE11,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

fn with_xbox_device<R>(
    host: Arc<dyn HostGpu>,
    f: impl FnOnce(*mut c_void, XboxDeviceExtensionFn, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let ctx = make_ctx(host);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
    let f127 = slot127_fn(dev_ptr);
    let result = f(dev_ptr, f127, &ctx);
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    result
}

fn with_windows_device<R>(
    host: Arc<dyn HostGpu>,
    f: impl FnOnce(*mut c_void, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let ctx = make_ctx(host);
    let _guard = ctx.enter();
    let dev_ptr = create_windows_device_ptr(&ctx);
    let result = f(dev_ptr, &ctx);
    // SAFETY: `dev_ptr` is a live device pointer released once.
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    result
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn com_qi(ptr: *mut c_void, iid: &GUID, out: &mut *mut c_void) -> HRESULT {
    // SAFETY: `ptr` is a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).query_interface)(ptr, iid, out) }
}

fn resource_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    res.ref_count()
}

fn resource_desc(ptr: *mut c_void) -> D3D12_RESOURCE_DESC {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    let mut desc = D3D12_RESOURCE_DESC::buffer(0, 0);
    let ret = unsafe { ((*res.vtbl).get_desc)(ptr, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

fn resource_gpu_va(ptr: *mut c_void) -> u64 {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe { ((*res.vtbl).get_gpu_virtual_address)(ptr) }
}

fn resource_heap_properties(
    ptr: *mut c_void,
    heap_props: &mut D3D12_HEAP_PROPERTIES,
    heap_flags: &mut u32,
) -> HRESULT {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe {
        ((*res.vtbl).get_heap_properties)(
            ptr,
            heap_props as *mut D3D12_HEAP_PROPERTIES,
            heap_flags as *mut u32,
        )
    }
}

fn slot127_fn(dev_ptr: *mut c_void) -> XboxDeviceExtensionFn {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw = unsafe { *vtbl.add(127) };
    assert_ne!(raw, 0, "slot 127 pointer must be non-null");
    // SAFETY: Slot 127 is an `extern "win64"` function pointer with the widened 11-word ABI.
    unsafe { transmute::<usize, XboxDeviceExtensionFn>(raw) }
}

fn xbox_slot127_handler() -> XboxDeviceExtensionFn {
    let raw = discovery_vtbl_xbox().slot_addr((127 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize);
    // SAFETY: The Xbox discovery table binds slot 127 to the widened handler.
    unsafe { transmute::<usize, XboxDeviceExtensionFn>(raw) }
}

#[allow(clippy::too_many_arguments)]
fn call_slot127_raw(
    dev_ptr: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: u32,
    desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    clear: *const c_void,
    protected: *mut c_void,
    num_castable: u32,
    castable: *const DXGI_FORMAT,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let f127 = slot127_fn(dev_ptr);
    // SAFETY: Caller passes pointers following the synthetic test contract for slot 127.
    unsafe {
        f127(
            dev_ptr,
            heap_properties as usize,
            heap_flags as usize,
            desc as usize,
            initial_layout as usize,
            clear as usize,
            protected as usize,
            num_castable as usize,
            castable as usize,
            riid as usize,
            out as usize,
        ) as HRESULT
    }
}

#[allow(clippy::too_many_arguments)]
fn call_slot127(
    dev_ptr: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: u32,
    desc: &D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    clear: *const c_void,
    protected: *mut c_void,
    num_castable: u32,
    castable: *const DXGI_FORMAT,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let desc1 = D3D12_RESOURCE_DESC1::from_prefix(*desc);
    call_slot127_raw(
        dev_ptr,
        heap_properties,
        heap_flags,
        &desc1 as *const D3D12_RESOURCE_DESC1,
        initial_layout,
        clear,
        protected,
        num_castable,
        castable,
        riid,
        out,
    )
}

fn call_default(
    dev_ptr: *mut c_void,
    heap_properties: &D3D12_HEAP_PROPERTIES,
    heap_flags: u32,
    desc: &D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    riid: Option<&GUID>,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let hr = call_slot127(
        dev_ptr,
        heap_properties as *const D3D12_HEAP_PROPERTIES,
        heap_flags,
        desc,
        initial_layout,
        std::ptr::null(),
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        riid.map_or(std::ptr::null(), |guid| guid as *const GUID),
        &mut out,
    );
    (hr, out)
}

fn default_heap_props() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT)
}

fn valid_display_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1920,
        1080,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    )
}

fn plain_texture_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64, D3D12_RESOURCE_FLAG_NONE)
}

fn valid_buffer_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::buffer(0x4000, D3D12_RESOURCE_FLAG_NONE)
}

fn expected_backbuffer_texture(initial_state: ResourceState) -> TextureDesc {
    let mut desc = TextureDesc::texture_2d(
        1920,
        1080,
        dxgi_to_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap(),
        TextureUsage {
            sampled: true,
            render_target: true,
            depth_stencil: false,
            unordered_access: false,
            copy_source: true,
            copy_dest: true,
        },
    )
    .with_layers(1)
    .with_mips(1)
    .in_memory(MemoryClass::Device)
    .starting_in(initial_state);
    desc.sample_count = 1;
    desc
}

fn expected_plain_texture(initial_state: ResourceState) -> TextureDesc {
    let mut desc = TextureDesc::texture_2d(
        64,
        64,
        dxgi_to_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap(),
        TextureUsage {
            sampled: true,
            render_target: false,
            depth_stencil: false,
            unordered_access: false,
            copy_source: true,
            copy_dest: true,
        },
    )
    .with_layers(1)
    .with_mips(1)
    .in_memory(MemoryClass::Device)
    .starting_in(initial_state);
    desc.sample_count = 1;
    desc
}

fn expected_device_buffer(
    size: u64,
    unordered_access: bool,
    initial_state: ResourceState,
) -> BufferDesc {
    BufferDesc::new(
        size,
        BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access,
            indirect: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(initial_state)
}

fn expected_upload_buffer(size: u64, initial_state: ResourceState) -> BufferDesc {
    BufferDesc::new(
        size,
        BufferUsage {
            copy_source: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Upload)
    .starting_in(initial_state)
}

fn texture_usage(sampled: bool, render_target: bool, unordered_access: bool) -> TextureUsage {
    TextureUsage {
        sampled,
        render_target,
        depth_stencil: false,
        unordered_access,
        copy_source: true,
        copy_dest: true,
    }
}

fn expected_texture(
    width: u32,
    height: u32,
    usage: TextureUsage,
    initial_state: ResourceState,
) -> TextureDesc {
    let mut desc = TextureDesc::texture_2d(
        width,
        height,
        dxgi_to_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap(),
        usage,
    )
    .with_layers(1)
    .with_mips(1)
    .in_memory(MemoryClass::Device)
    .starting_in(initial_state);
    desc.sample_count = 1;
    desc
}

fn observed_console_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        3840,
        2160,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            | XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
    )
}

fn expected_console_texture(initial_state: ResourceState) -> TextureDesc {
    expected_texture(3840, 2160, texture_usage(true, true, true), initial_state)
}

// ---------------------------------------------------------------------------
// Recording host wrapper
// ---------------------------------------------------------------------------

macro_rules! forward_hostgpu_rest {
    () => {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }

        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }

        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }

        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }

        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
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

        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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
    };
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    created_buffers: Mutex<Vec<BufferDesc>>,
    created_textures: Mutex<Vec<TextureDesc>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    destroyed_textures: Mutex<Vec<TextureId>>,
    address_calls: AtomicU32,
    fail_create_buffer: Mutex<Option<GpuError>>,
    fail_create_texture: Mutex<Option<GpuError>>,
    fail_buffer_address: Mutex<Option<GpuError>>,
    next_buffer: AtomicU32,
    next_texture: AtomicU32,
}

impl RecordingHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let features = *inner.features();
        Self {
            inner,
            features,
            created_buffers: Mutex::new(Vec::new()),
            created_textures: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            destroyed_textures: Mutex::new(Vec::new()),
            address_calls: AtomicU32::new(0),
            fail_create_buffer: Mutex::new(None),
            fail_create_texture: Mutex::new(None),
            fail_buffer_address: Mutex::new(None),
            next_buffer: AtomicU32::new(0),
            next_texture: AtomicU32::new(0),
        }
    }

    fn set_fail_create_buffer(&self, error: Option<GpuError>) {
        *self.fail_create_buffer.lock().unwrap() = error;
    }

    fn set_fail_create_texture(&self, error: Option<GpuError>) {
        *self.fail_create_texture.lock().unwrap() = error;
    }

    fn set_fail_buffer_address(&self, error: Option<GpuError>) {
        *self.fail_buffer_address.lock().unwrap() = error;
    }

    fn mint_buffer(&self) -> BufferId {
        let index = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        BufferId::new(index, 1)
    }

    fn mint_texture(&self) -> TextureId {
        let index = self.next_texture.fetch_add(1, Ordering::Relaxed);
        TextureId::new(index, 1)
    }

    fn buffer_address_for_index(index: u32) -> u64 {
        0x1000_0000 + u64::from(index) * 0x1_0000
    }
}

fn recording_host() -> (Arc<RecordingHost>, Arc<dyn HostGpu>) {
    let host = Arc::new(RecordingHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    (host, dyn_host)
}

impl HostGpu for RecordingHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.created_buffers.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_buffer.lock().unwrap() {
            return Err(error);
        }
        Ok(self.mint_buffer())
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(buffer);
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.address_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(error) = *self.fail_buffer_address.lock().unwrap() {
            return Err(error);
        }
        Ok(Self::buffer_address_for_index(buffer.index()))
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_texture.lock().unwrap() {
            return Err(error);
        }
        Ok(self.mint_texture())
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.destroyed_textures.lock().unwrap().push(texture);
    }

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_reserved_buffer(desc)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_reserved_texture(desc)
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
}

struct Slot108ReqHost {
    inner: MockHost,
    queried_buffers: Mutex<Vec<BufferDesc>>,
    queried_textures: Mutex<Vec<TextureDesc>>,
    return_size: u64,
    return_align: u64,
}

impl Slot108ReqHost {
    fn new(return_size: u64, return_align: u64) -> Self {
        Self {
            inner: MockHost::new(),
            queried_buffers: Mutex::new(Vec::new()),
            queried_textures: Mutex::new(Vec::new()),
            return_size,
            return_align,
        }
    }
}

impl HostGpu for Slot108ReqHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        self.inner.features()
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }

    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_reserved_buffer(desc)
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_reserved_texture(desc)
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

    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        self.queried_buffers.lock().unwrap().push(*desc);
        Ok(MemoryRequirements {
            size: self.return_size,
            alignment: self.return_align,
        })
    }

    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        self.queried_textures.lock().unwrap().push(*desc);
        Ok(MemoryRequirements {
            size: self.return_size,
            alignment: self.return_align,
        })
    }
}

#[test]
fn slot108_uses_architectural_full_mip_chain_without_host_query() {
    // Deliberately return base-mip-only size (64 KiB) with inflated 128 KiB alignment to verify
    // Xbox-origin slot 108 skips host queries and computes architectural full-mip sizing.
    let host = Arc::new(Slot108ReqHost::new(0x10000, 0x20000));
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let f108 = unsafe { transmute::<usize, XboxDeviceSretAllocInfo1Fn>(*vtbl.add(108)) };
        let mut desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            128,
            128,
            D3D12_RESOURCE_FLAG_NONE,
        );
        desc.mip_levels = 0;
        desc.alignment = 0x1000;

        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default()];
        let ret = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                1,
                std::ptr::from_ref(&desc),
                info1.as_mut_ptr(),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));

        assert!(host.queried_textures.lock().unwrap().is_empty());
        assert!(host.queried_buffers.lock().unwrap().is_empty());

        // Full chain RGBA8 size is 87,380 bytes (> 64 KiB), so alignment promotes to 64 KiB
        // and size rounds up to 0x20000 without inheriting host 128 KiB alignment.
        assert_eq!(out.alignment, 0x10000);
        assert_eq!(out.size_in_bytes, 0x20000);
        assert_eq!(
            info1[0],
            D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: 0,
                alignment: 0x10000,
                size_in_bytes: 0x20000,
            }
        );
    });
}

#[test]
fn slot25_standard_expands_full_mip_chain_for_host_and_takes_max_size() {
    type Slot25Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    );

    // Deliberately return base-mip-only size (64 KiB) with 4 KiB alignment to verify
    // Standard-origin slot 25 still passes expanded mip_levels to the host AND takes
    // max(req.size, est_size).
    let host = Arc::new(Slot108ReqHost::new(0x10000, 0x1000));
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    with_windows_device(dyn_host, |dev_ptr, _| {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let f25 = unsafe { transmute::<usize, Slot25Fn>(*vtbl.add(25)) };
        let mut desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            128,
            128,
            D3D12_RESOURCE_FLAG_NONE,
        );
        desc.mip_levels = 0;
        desc.alignment = 0x1000;

        let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            f25(
                dev_ptr,
                std::ptr::from_mut(&mut out).cast(),
                0,
                1,
                std::ptr::from_ref(&desc),
            )
        };
        assert_eq!(ret, std::ptr::from_mut(&mut out));

        let queried = host.queried_textures.lock().unwrap();
        assert_eq!(queried.len(), 1);
        // 128x128 full mip chain: 128, 64, 32, 16, 8, 4, 2, 1 => 8 mip levels.
        assert_eq!(queried[0].mip_levels, 8);

        // Full chain RGBA8 size is 87,380 bytes (> 64 KiB), so alignment promotes to 64 KiB
        // and size rounds up to 0x20000 rather than trusting the under-reported 0x10000.
        assert_eq!(out.alignment, 0x10000);
        assert_eq!(out.size_in_bytes, 0x20000);
    });
}

#[test]
fn alloc_info_xbox_uses_architectural_placement_while_standard_honors_inflated_host() {
    type Slot25Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    );

    const HOST_SIZE: u64 = 0x10_0000; // 1 MiB inflated host requirement
    const HOST_ALIGN: u64 = 0x2_0000; // 128 KiB desktop Vulkan alignment

    let non_msaa_tex = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        128,
        128,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut small_tex = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        64,
        D3D12_RESOURCE_FLAG_NONE,
    );
    small_tex.alignment = 0x1000;
    let mut msaa_tex = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        64,
        D3D12_RESOURCE_FLAG_NONE,
    );
    msaa_tex.sample_desc.count = 4;
    msaa_tex.alignment = 0x40_0000;
    let buf = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);
    let mut aligned_buf = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);
    aligned_buf.alignment = 0x4_0000;

    // Standard origin keeps querying host memory requirements and honors 128 KiB / 1 MiB.
    let std_host = Arc::new(Slot108ReqHost::new(HOST_SIZE, HOST_ALIGN));
    let std_dyn_host: Arc<dyn HostGpu> = std_host.clone();
    with_windows_device(std_dyn_host, |dev_ptr, _| {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let f25 = unsafe { transmute::<usize, Slot25Fn>(*vtbl.add(25)) };

        for desc in [small_tex, buf] {
            let mut out = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let ret = unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut out).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&desc),
                )
            };
            assert_eq!(ret, std::ptr::from_mut(&mut out));
            assert_eq!(out.alignment, HOST_ALIGN);
            assert_eq!(out.size_in_bytes, HOST_SIZE);
        }

        assert_eq!(std_host.queried_textures.lock().unwrap().len(), 1);
        assert_eq!(std_host.queried_buffers.lock().unwrap().len(), 1);
    });

    // Xbox origin skips host queries and returns architectural D3D12 sizing on both slot 25 & 108.
    let xbox_host = Arc::new(Slot108ReqHost::new(HOST_SIZE, HOST_ALIGN));
    let xbox_dyn_host: Arc<dyn HostGpu> = xbox_host.clone();
    with_xbox_device(xbox_dyn_host, |dev_ptr, _, _| {
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let f25 = unsafe { transmute::<usize, Slot25Fn>(*vtbl.add(25)) };
        let f108 = unsafe { transmute::<usize, XboxDeviceSretAllocInfo1Fn>(*vtbl.add(108)) };

        let cases = [
            (non_msaa_tex, 0x1_0000u64, 0x1_0000u64),
            (small_tex, 0x4000u64, 0x1000u64),
            (msaa_tex, 0x40_0000u64, 0x40_0000u64),
            (buf, 0x1_0000u64, 0x1_0000u64),
            (aligned_buf, 0x4_0000u64, 0x4_0000u64),
        ];
        for (desc, expected_size, expected_align) in cases {
            let mut out25 = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let ret25 = unsafe {
                f25(
                    dev_ptr,
                    std::ptr::from_mut(&mut out25).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&desc),
                )
            };
            assert_eq!(ret25, std::ptr::from_mut(&mut out25));
            assert_eq!(
                out25,
                D3D12_RESOURCE_ALLOCATION_INFO {
                    size_in_bytes: expected_size,
                    alignment: expected_align,
                }
            );

            let mut out108 = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let mut info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default()];
            let ret108 = unsafe {
                f108(
                    dev_ptr,
                    std::ptr::from_mut(&mut out108).cast(),
                    0,
                    1,
                    std::ptr::from_ref(&desc),
                    info1.as_mut_ptr(),
                )
            };
            assert_eq!(ret108, std::ptr::from_mut(&mut out108));
            assert_eq!(out108, out25);
            assert_eq!(
                info1[0],
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    offset: 0,
                    alignment: expected_align,
                    size_in_bytes: expected_size,
                }
            );
        }

        // Batch check on slot 108 ensures mixed small/default/MSAA/buffer offsets stay tight.
        let batch = [small_tex, non_msaa_tex, buf, msaa_tex];
        let mut batch_out = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut batch_info1 = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 4];
        let batch_ret = unsafe {
            f108(
                dev_ptr,
                std::ptr::from_mut(&mut batch_out).cast(),
                0,
                batch.len() as u32,
                batch.as_ptr(),
                batch_info1.as_mut_ptr(),
            )
        };
        assert_eq!(batch_ret, std::ptr::from_mut(&mut batch_out));
        assert_eq!(
            batch_info1,
            [
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    offset: 0,
                    alignment: 0x1000,
                    size_in_bytes: 0x4000,
                },
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    offset: 0x1_0000,
                    alignment: 0x1_0000,
                    size_in_bytes: 0x1_0000,
                },
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    offset: 0x2_0000,
                    alignment: 0x1_0000,
                    size_in_bytes: 0x1_0000,
                },
                D3D12_RESOURCE_ALLOCATION_INFO1 {
                    offset: 0x40_0000,
                    alignment: 0x40_0000,
                    size_in_bytes: 0x40_0000,
                },
            ]
        );
        assert_eq!(
            batch_out,
            D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 0x80_0000,
                alignment: 0x40_0000,
            }
        );

        assert!(xbox_host.queried_textures.lock().unwrap().is_empty());
        assert!(xbox_host.queried_buffers.lock().unwrap().is_empty());
    });
}

// ---------------------------------------------------------------------------
// ABI/layout, constants, binding, origin, feature reporting
// ---------------------------------------------------------------------------

#[test]
fn slot127_layout_and_heap_flag_constants_pin_public_abi() {
    assert_eq!(size_of::<D3D12_HEAP_PROPERTIES>(), 20);
    assert_eq!(align_of::<D3D12_HEAP_PROPERTIES>(), 4);
    assert_eq!(offset_of!(D3D12_HEAP_PROPERTIES, ty), 0);
    assert_eq!(offset_of!(D3D12_HEAP_PROPERTIES, cpu_page_property), 4);
    assert_eq!(offset_of!(D3D12_HEAP_PROPERTIES, memory_pool_preference), 8);
    assert_eq!(offset_of!(D3D12_HEAP_PROPERTIES, creation_node_mask), 12);
    assert_eq!(offset_of!(D3D12_HEAP_PROPERTIES, visible_node_mask), 16);

    assert_eq!(size_of::<D3D12_RESOURCE_DESC>(), 56);
    assert_eq!(align_of::<D3D12_RESOURCE_DESC>(), 8);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, dimension), 0);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, alignment), 8);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, width), 16);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, height), 24);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, depth_or_array_size), 28);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, mip_levels), 30);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, format), 32);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, sample_desc), 36);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, layout), 44);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC, flags), 48);

    assert_eq!(size_of::<D3D12_MIP_REGION>(), 12);
    assert_eq!(align_of::<D3D12_MIP_REGION>(), 4);
    assert_eq!(offset_of!(D3D12_MIP_REGION, width), 0);
    assert_eq!(offset_of!(D3D12_MIP_REGION, height), 4);
    assert_eq!(offset_of!(D3D12_MIP_REGION, depth), 8);

    assert_eq!(size_of::<D3D12_RESOURCE_DESC1>(), 64);
    assert_eq!(align_of::<D3D12_RESOURCE_DESC1>(), 8);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, dimension), 0);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, alignment), 8);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, width), 16);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, height), 24);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, depth_or_array_size), 28);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, mip_levels), 30);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, format), 32);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, sample_desc), 36);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, layout), 44);
    assert_eq!(offset_of!(D3D12_RESOURCE_DESC1, flags), 48);
    assert_eq!(
        offset_of!(D3D12_RESOURCE_DESC1, sampler_feedback_mip_region),
        52
    );

    assert_eq!(size_of::<ID3D12DeviceXboxDiscoveryVtbl>(), 512);
    assert_eq!(size_of::<ID3D12DeviceVtbl>(), 1152);
    assert_eq!(offset_of!(ID3D12DeviceVtbl, xbox_discovery), 640);
    let slot_127_offset = 640 + (127 - XBOX_DEVICE_EXT_BASE_SLOT as usize) * 8;
    assert_eq!(slot_127_offset, 0x3f8);

    assert_eq!(D3D12_HEAP_FLAG_NONE, 0);
    assert_eq!(D3D12_HEAP_FLAG_SHARED, 0x1);
    assert_eq!(D3D12_HEAP_FLAG_DENY_BUFFERS, 0x4);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_DISPLAY, 0x8);
    assert_eq!(D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, 0x20);
    assert_eq!(D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, 0x40);
    assert_eq!(D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES, 0x80);
    assert_eq!(D3D12_HEAP_FLAG_HARDWARE_PROTECTED, 0x100);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH, 0x200);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS, 0x400);
    assert_eq!(D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, 0x800);
    assert_eq!(D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, 0x1000);
    assert_eq!(D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING, 0x2000);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES, 0);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, 0xc0);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, 0x44);
    assert_eq!(D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, 0x84);
    assert_eq!(
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES
    );
    assert_eq!(
        D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES
    );
    assert_eq!(
        D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES
    );
    assert_eq!(D3D12_HEAP_FLAGS_DOCUMENTED_MASK, 0x3fed);
    assert_eq!(D3D12_HEAP_FLAGS_ACCEPTED_MASK, 0x10cc);
    assert_eq!(D3D12_HEAP_FLAGS_REFUSED_MASK, 0x2f21);
    assert_eq!(
        D3D12_HEAP_FLAGS_ACCEPTED_MASK | D3D12_HEAP_FLAGS_REFUSED_MASK,
        D3D12_HEAP_FLAGS_DOCUMENTED_MASK
    );
    assert_eq!(
        D3D12_HEAP_FLAGS_ACCEPTED_MASK & D3D12_HEAP_FLAGS_REFUSED_MASK,
        0
    );

    let desc1 = D3D12_RESOURCE_DESC1 {
        sampler_feedback_mip_region: D3D12_MIP_REGION {
            width: 8,
            height: 4,
            depth: 2,
        },
        ..D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1920,
            1080,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        )
    };
    assert_eq!(desc1.prefix(), valid_display_desc());
}

#[test]
fn slot127_binding_origin_preserves_slot133_slot76_and_feature_reporting() {
    let generic = discovery_vtbl();
    let xbox = discovery_vtbl_xbox();
    let mut generic_ptrs = std::collections::HashSet::new();
    for i in 0..XBOX_DEVICE_EXT_SLOT_COUNT {
        assert!(
            generic_ptrs.insert(generic.slot_addr(i)),
            "generic discovery slots must be pairwise distinct"
        );
    }
    assert_eq!(generic_ptrs.len(), 64);
    for i in 0..XBOX_DEVICE_EXT_SLOT_COUNT {
        if i == 0 || i == 6 || i == 28 || i == 47 || i == 53 {
            assert_ne!(xbox.slot_addr(i), generic.slot_addr(i));
        } else {
            assert_eq!(
                xbox.slot_addr(i),
                generic.slot_addr(i),
                "only slots 80, 86, 108, 127, and 133 may be bound in the Xbox discovery tail"
            );
        }
    }
    assert_ne!(xbox.slot_addr(0), xbox.slot_addr(6));
    assert_ne!(xbox.slot_addr(0), xbox.slot_addr(28));
    assert_ne!(xbox.slot_addr(0), xbox.slot_addr(47));
    assert_ne!(xbox.slot_addr(0), xbox.slot_addr(53));
    assert_ne!(xbox.slot_addr(47), xbox.slot_addr(53));
    assert_ne!(xbox.slot_addr(6), xbox.slot_addr(47));
    assert_ne!(xbox.slot_addr(6), xbox.slot_addr(53));
    assert_ne!(xbox.slot_addr(28), xbox.slot_addr(6));
    assert_ne!(xbox.slot_addr(28), xbox.slot_addr(47));
    assert_ne!(xbox.slot_addr(28), xbox.slot_addr(53));

    with_xbox_device(
        Arc::new(RecordingHost::new()) as Arc<dyn HostGpu>,
        |dev_ptr, f127, _| {
            let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
            assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
            let vtbl = unsafe { *(dev_ptr as *const *const usize) };
            assert_eq!(unsafe { *vtbl.add(80) }, xbox.slot_addr(0));
            assert_eq!(unsafe { *vtbl.add(86) }, xbox.slot_addr(6));
            assert_eq!(unsafe { *vtbl.add(108) }, xbox.slot_addr(28));
            assert_eq!(unsafe { *vtbl.add(127) }, xbox.slot_addr(47));
            assert_eq!(unsafe { *vtbl.add(133) }, xbox.slot_addr(53));
            assert_eq!(unsafe { *vtbl.add(127) }, f127 as usize);
            for i in 0..XBOX_DEVICE_EXT_SLOT_COUNT {
                let slot = XBOX_DEVICE_EXT_BASE_SLOT as usize + i;
                if slot != 80 && slot != 86 && slot != 108 && slot != 127 && slot != 133 {
                    assert_eq!(
                        unsafe { *vtbl.add(slot) },
                        generic.slot_addr(i),
                        "Xbox discovery slot {slot} must remain the generic stub"
                    );
                }
            }
            // Public slot 76 is implemented and rejects unregistered `this` with E_INVALIDARG
            // without dereferencing any sentinel arguments.
            let slot76 = unsafe { (*dev.vtbl).create_committed_resource3 };
            assert_eq!(unsafe { *vtbl.add(76) }, slot76 as usize);
            assert_eq!(
                unsafe {
                    slot76(
                        0xDEAD_BEEFusize as *mut c_void,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    )
                },
                E_INVALIDARG
            );

            let mut opts7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let hr = unsafe {
                ((*dev.vtbl).check_feature_support)(
                    dev_ptr,
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&mut opts7 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS7).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
                )
            };
            assert_eq!(hr, S_OK);
            assert_eq!(opts7.sampler_feedback_tier, 0);
            let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let hr = unsafe {
                ((*dev.vtbl).check_feature_support)(
                    dev_ptr,
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&mut opts12 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
            };
            assert_eq!(hr, S_OK);
            assert_eq!(opts12.enhanced_barriers_supported, 0);
            assert_eq!(opts12.relaxed_format_casting_supported, 0);
        },
    );

    with_windows_device(
        Arc::new(RecordingHost::new()) as Arc<dyn HostGpu>,
        |window_dev_ptr, _| {
            let dev = unsafe { &*(window_dev_ptr as *const ID3D12Device) };
            assert_eq!(dev.state.device_origin, DeviceOrigin::Windows);
            let vtbl = unsafe { *(window_dev_ptr as *const *const usize) };
            assert_eq!(unsafe { *vtbl.add(127) }, generic.slot_addr(47));
            assert_ne!(unsafe { *vtbl.add(127) }, xbox.slot_addr(47));
            // Windows-origin slot 127 stays the generic E_NOTIMPL stub without dereferencing.
            let wf127 = slot127_fn(window_dev_ptr);
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                wf127(
                    window_dev_ptr,
                    0x1,
                    0x8,
                    0x1,
                    0,
                    0x1,
                    0x1,
                    1,
                    0x1,
                    0x1,
                    (&mut out as *mut *mut c_void) as usize,
                )
            };
            assert_eq!(hr, E_NOTIMPL);
            assert_eq!(out as usize, 0xDEAD_BEEF);

            let slot76 = unsafe { (*dev.vtbl).create_committed_resource3 };
            assert_eq!(unsafe { *vtbl.add(76) }, slot76 as usize);
            assert_eq!(
                unsafe {
                    slot76(
                        0xDEAD_BEEFusize as *mut c_void,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    )
                },
                E_INVALIDARG
            );

            let mut opts7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let hr = unsafe {
                ((*dev.vtbl).check_feature_support)(
                    window_dev_ptr,
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&mut opts7 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS7).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
                )
            };
            assert_eq!(hr, S_OK);
            assert_eq!(opts7.sampler_feedback_tier, 0);
            let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let hr = unsafe {
                ((*dev.vtbl).check_feature_support)(
                    window_dev_ptr,
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&mut opts12 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
            };
            assert_eq!(hr, S_OK);
            assert_eq!(opts12.enhanced_barriers_supported, 0);
            assert_eq!(opts12.relaxed_format_casting_supported, 0);

            // Direct Xbox handler call on a Windows-origin device is refused (defense in depth).
            let handler = xbox_slot127_handler();
            let mut direct_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                handler(
                    window_dev_ptr,
                    0x1,
                    0xFFFF_FFFF,
                    0x1,
                    0xFFFF_FFFF,
                    0x1,
                    0x1,
                    0xFFFF_FFFF,
                    0x1,
                    0x1,
                    (&mut direct_out as *mut *mut c_void) as usize,
                )
            };
            assert_eq!(hr, E_INVALIDARG);
            assert!(direct_out.is_null());
        },
    );

    let handler = xbox_slot127_handler();
    for this in [std::ptr::null_mut(), 0xDEAD_BEEFusize as *mut c_void] {
        let mut out: *mut c_void = 0x1111usize as *mut c_void;
        let hr = unsafe {
            handler(
                this,
                0x1,
                0x8,
                0x1,
                0,
                0x1,
                0x1,
                1,
                0x1,
                0x1,
                (&mut out as *mut *mut c_void) as usize,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
    }
}

// ---------------------------------------------------------------------------
// Valid creation, lifecycle, accepted flags, layout mapping
// ---------------------------------------------------------------------------

#[test]
fn slot127_observed_allow_display_texture_creates_lifecycles_and_qi() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let desc = valid_display_desc();

        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert_eq!(
            host.created_textures.lock().unwrap()[0],
            expected_backbuffer_texture(ResourceState::Common)
        );
        assert_eq!(resource_desc(out), desc);
        assert_eq!(resource_gpu_va(out), 0);
        let mut got_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0xFFFF_FFFF;
        assert_eq!(
            resource_heap_properties(out, &mut got_hp, &mut got_flags),
            S_OK
        );
        assert_eq!(got_hp, hp);
        assert_eq!(got_flags, D3D12_HEAP_FLAG_ALLOW_DISPLAY);
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        for iid in [
            IID_ID3D12RESOURCE,
            IID_ID3D12PAGEABLE,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12OBJECT,
            IID_IUNKNOWN,
        ] {
            let mut obj: *mut c_void = std::ptr::null_mut();
            assert_eq!(com_qi(out, &iid, &mut obj), S_OK);
            assert!(!obj.is_null());
            assert_eq!(resource_ref_count(out), 2);
            assert_eq!(unsafe { com_release(obj) }, 1);
            assert_eq!(resource_ref_count(out), 1);
        }
        for iid in [bogus_guid(), IID_ID3D12HEAP] {
            let mut obj: *mut c_void = 0xBAD0usize as *mut c_void;
            assert_eq!(com_qi(out, &iid, &mut obj), E_NOINTERFACE);
            assert!(obj.is_null());
            assert_eq!(resource_ref_count(out), 1);
        }
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());

        // DEFAULT heap with zero/one node masks and HEAP_FLAG_NONE, RENDER_TARGET layout.
        let hp_zero_one = D3D12_HEAP_PROPERTIES {
            creation_node_mask: 0,
            visible_node_mask: 1,
            ..hp
        };
        let mut out2: *mut c_void = std::ptr::null_mut();
        let hr = call_slot127(
            dev_ptr,
            &hp_zero_one,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out2,
        );
        assert_eq!(hr, S_OK);
        assert!(!out2.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 2);
        assert_eq!(
            host.created_textures.lock().unwrap()[1],
            expected_backbuffer_texture(ResourceState::RenderTarget)
        );
        assert_eq!(resource_desc(out2), desc);
        let mut got_hp2 = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags2 = 0xFFFF_FFFF;
        assert_eq!(
            resource_heap_properties(out2, &mut got_hp2, &mut got_flags2),
            S_OK
        );
        assert_eq!(got_hp2, hp_zero_one);
        assert_eq!(got_flags2, D3D12_HEAP_FLAG_NONE);
        assert_eq!(unsafe { com_release(out2) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 2);

        // Valid one/zero node mask variant is also accepted.
        let hp_one_zero = D3D12_HEAP_PROPERTIES {
            creation_node_mask: 1,
            visible_node_mask: 0,
            ..hp
        };
        let (hr, out3) = call_default(
            dev_ptr,
            &hp_one_zero,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert!(!out3.is_null());
        assert_eq!(unsafe { com_release(out3) }, 0);
        assert_eq!(host.created_textures.lock().unwrap().len(), 3);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 3);
        assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 3);
}

#[test]
fn slot127_accepted_heap_flags_texture_and_buffer_backing() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let display_desc = valid_display_desc();
        let plain_desc = plain_texture_desc();

        let texture_cases: [(u32, D3D12_RESOURCE_DESC, D3D12_BARRIER_LAYOUT, TextureDesc); 5] = [
            (
                D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES,
                display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                expected_backbuffer_texture(ResourceState::Common),
            ),
            (
                D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                display_desc,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                expected_backbuffer_texture(ResourceState::RenderTarget),
            ),
            (
                D3D12_HEAP_FLAG_ALLOW_DISPLAY | D3D12_HEAP_FLAG_DENY_BUFFERS,
                display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                expected_backbuffer_texture(ResourceState::Common),
            ),
            (
                D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                plain_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                expected_plain_texture(ResourceState::Common),
            ),
            (
                D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
                display_desc,
                D3D12_BARRIER_LAYOUT_GENERIC_READ,
                expected_backbuffer_texture(ResourceState::ShaderResource),
            ),
        ];
        for (index, (flags, desc, layout, expected)) in texture_cases.iter().enumerate() {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                *flags,
                desc,
                *layout,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, S_OK, "texture flag case {index}");
            assert!(!out.is_null());
            assert_eq!(resource_desc(out), *desc);
            assert_eq!(resource_gpu_va(out), 0);
            let mut got_hp = D3D12_HEAP_PROPERTIES::default();
            let mut got_flags = 0;
            assert_eq!(
                resource_heap_properties(out, &mut got_hp, &mut got_flags),
                S_OK
            );
            assert_eq!(got_hp, hp);
            assert_eq!(
                got_flags, *flags,
                "GetHeapProperties must report verbatim flags"
            );
            assert_eq!(host.created_textures.lock().unwrap().len(), index + 1);
            assert_eq!(host.created_textures.lock().unwrap()[index], *expected);
            assert_eq!(unsafe { com_release(out) }, 0);
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
        }
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.created_buffers.lock().unwrap().len(), 0);

        // Default buffer with HEAP_FLAG_NONE: backing, address registration, interior resolve.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let buf_desc = valid_buffer_desc();
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buf_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(host.created_buffers.lock().unwrap().len(), 1);
        assert_eq!(
            host.created_buffers.lock().unwrap()[0],
            expected_device_buffer(0x4000, false, ResourceState::Common)
        );
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 1);
        assert_eq!(resource_desc(out), buf_desc);
        let addr = resource_gpu_va(out);
        assert_eq!(addr, RecordingHost::buffer_address_for_index(0));
        let resolved = dev
            .state
            .buffer_addrs
            .resolve(addr)
            .expect("live buffer VA must resolve");
        assert_eq!(resolved.1, 0);
        assert_eq!(resolved.2, 0x4000);
        let interior = dev
            .state
            .buffer_addrs
            .resolve(addr + 128)
            .expect("interior buffer VA must resolve");
        assert_eq!(interior.1, 128);
        assert_eq!(interior.2, 0x4000 - 128);
        let mut got_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0xFFFF_FFFF;
        assert_eq!(
            resource_heap_properties(out, &mut got_hp, &mut got_flags),
            S_OK
        );
        assert_eq!(got_hp, hp);
        assert_eq!(got_flags, D3D12_HEAP_FLAG_NONE);
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);

        // Accepted buffer flags: CREATE_NOT_ZEROED, DENY_RT_DS_TEXTURES, ALLOW_ONLY_BUFFERS.
        let buffer_flag_cases = [
            D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ];
        for (offset, flags) in buffer_flag_cases.iter().enumerate() {
            let mut out_b: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                *flags,
                &buf_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out_b,
            );
            assert_eq!(hr, S_OK);
            assert!(!out_b.is_null());
            let expected_index = offset + 1;
            assert_eq!(
                host.created_buffers.lock().unwrap().len(),
                expected_index + 1
            );
            assert_eq!(
                host.created_buffers.lock().unwrap()[expected_index],
                expected_device_buffer(0x4000, false, ResourceState::Common)
            );
            let mut got_flags = 0;
            let mut got_hp = D3D12_HEAP_PROPERTIES::default();
            assert_eq!(
                resource_heap_properties(out_b, &mut got_hp, &mut got_flags),
                S_OK
            );
            assert_eq!(got_flags, *flags);
            let addr = resource_gpu_va(out_b);
            assert_eq!(
                addr,
                RecordingHost::buffer_address_for_index((offset + 1) as u32)
            );
            assert!(dev.state.buffer_addrs.resolve(addr).is_some());
            assert_eq!(unsafe { com_release(out_b) }, 0);
        }
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 4);
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 4);

        // Valid upload buffer (D3D12_HEAP_TYPE_UPLOAD) with layout UNDEFINED -> Common.
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let upload_buf = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
        let mut out_u: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &upload_hp,
            D3D12_HEAP_FLAG_NONE,
            &upload_buf,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out_u,
        );
        assert_eq!(hr, S_OK);
        assert!(!out_u.is_null());
        assert_eq!(host.created_buffers.lock().unwrap().len(), 5);
        assert_eq!(
            host.created_buffers.lock().unwrap()[4],
            expected_upload_buffer(4096, ResourceState::Common)
        );
        assert_eq!(resource_desc(out_u), upload_buf);
        let addr_u = resource_gpu_va(out_u);
        assert_eq!(addr_u, RecordingHost::buffer_address_for_index(4));
        assert!(dev.state.buffer_addrs.resolve(addr_u).is_some());
        let mut got_hp_u = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags_u = 0xFFFF_FFFF;
        assert_eq!(
            resource_heap_properties(out_u, &mut got_hp_u, &mut got_flags_u),
            S_OK
        );
        assert_eq!(got_hp_u, upload_hp);
        assert_eq!(got_flags_u, D3D12_HEAP_FLAG_NONE);
        assert_eq!(unsafe { com_release(out_u) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 5);
    });
    assert_eq!(
        host.destroyed_textures.lock().unwrap().len(),
        host.created_textures.lock().unwrap().len()
    );
}

#[test]
fn slot127_texture_initial_layout_mapping_and_no_state_bleed() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let desc = plain_texture_desc();
        let cases: [(D3D12_BARRIER_LAYOUT, ResourceState); 11] = [
            (D3D12_BARRIER_LAYOUT_UNDEFINED, ResourceState::Undefined),
            (D3D12_BARRIER_LAYOUT_COMMON, ResourceState::Common),
            (D3D12_BARRIER_LAYOUT_PRESENT, ResourceState::Common),
            (
                D3D12_BARRIER_LAYOUT_GENERIC_READ,
                ResourceState::ShaderResource,
            ),
            (
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                ResourceState::RenderTarget,
            ),
            (
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                ResourceState::UnorderedAccess,
            ),
            (
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                ResourceState::DepthStencilWrite,
            ),
            (
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                ResourceState::DepthStencilRead,
            ),
            (
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                ResourceState::ShaderResource,
            ),
            (D3D12_BARRIER_LAYOUT_COPY_SOURCE, ResourceState::CopySource),
            (D3D12_BARRIER_LAYOUT_COPY_DEST, ResourceState::CopyDest),
        ];
        for (index, (layout, expected_state)) in cases.iter().enumerate() {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                *layout,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, S_OK, "layout case {index}");
            assert!(!out.is_null());
            assert_eq!(resource_desc(out), desc);
            assert_eq!(resource_gpu_va(out), 0);
            assert_eq!(host.created_textures.lock().unwrap().len(), index + 1);
            assert_eq!(
                host.created_textures.lock().unwrap()[index],
                expected_plain_texture(*expected_state),
                "unexpected host initial state for layout {layout}"
            );
            assert_eq!(unsafe { com_release(out) }, 0);
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
        }
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
    assert_eq!(
        host.destroyed_textures.lock().unwrap().len(),
        host.created_textures.lock().unwrap().len()
    );
}

// ---------------------------------------------------------------------------
// Observed Xbox console-only resource flags for slot 127 (M8V issue #177)
// ---------------------------------------------------------------------------

#[test]
fn slot127_console_resource_flag_constants_and_disjoint_masks() {
    assert_eq!(D3D12_RESOURCE_FLAG_NONE, 0);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0x1);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, 0x2);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 0x4);
    assert_eq!(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, 0x8);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, 0x10);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, 0x20);
    assert_eq!(D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY, 0x40);
    assert_eq!(D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, 0x80);
    assert_eq!(D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE, 0x100);
    assert_eq!(XBOX_CONSOLE_RESOURCE_FLAGS_MASK, 0x0030_0000);
    assert_eq!(XBOX_CONSOLE_RESOURCE_FLAGS_MASK, 0x0010_0000 | 0x0020_0000);

    let public_mask = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE
        | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
        | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;
    assert_eq!(public_mask, 0x1ff);
    let unsupported_mask = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
        | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;
    assert_eq!(unsupported_mask, 0x1f0);
    assert_eq!(XBOX_CONSOLE_RESOURCE_FLAGS_MASK & public_mask, 0);
    assert_eq!(XBOX_CONSOLE_RESOURCE_FLAGS_MASK & unsupported_mask, 0);
    assert_eq!(
        XBOX_CONSOLE_RESOURCE_FLAGS_MASK & !public_mask,
        XBOX_CONSOLE_RESOURCE_FLAGS_MASK
    );
    assert_eq!(
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            | XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
        0x300005
    );

    assert_eq!(D3D12_BARRIER_LAYOUT_RENDER_TARGET, 2);
    assert_eq!(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, 3);
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
        Some(ResourceState::RenderTarget)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
        Some(ResourceState::UnorderedAccess)
    );
}

#[test]
fn slot127_observed_console_flags_acceptance_preserves_desc_and_host_usage() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let observed = observed_console_desc();
        assert_eq!(observed.dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
        assert_eq!(observed.width, 3840);
        assert_eq!(observed.height, 2160);
        assert_eq!(observed.depth_or_array_size, 1);
        assert_eq!(observed.mip_levels, 1);
        assert_eq!(observed.format, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(observed.layout, D3D12_TEXTURE_LAYOUT_UNKNOWN);
        assert_eq!(observed.flags, 0x300005);
        assert_eq!(observed.alignment, 0);

        let clear = 0x3usize as *const c_void;
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &observed,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            clear,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        let created = host.created_textures.lock().unwrap().clone();
        assert_eq!(created.len(), 1);
        assert_eq!(
            created[0],
            expected_console_texture(ResourceState::UnorderedAccess)
        );
        assert_eq!(created[0].usage, texture_usage(true, true, true));
        assert_eq!(created[0].sample_count, 1);
        assert_eq!(created[0].memory, MemoryClass::Device);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        let got_desc = resource_desc(out);
        assert_eq!(got_desc, observed);
        assert_eq!(got_desc.flags, 0x300005);
        assert_eq!(resource_gpu_va(out), 0);
        let mut got_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0xFFFF_FFFFu32;
        assert_eq!(
            resource_heap_properties(out, &mut got_hp, &mut got_flags),
            S_OK
        );
        assert_eq!(got_hp, hp);
        assert_eq!(got_flags, D3D12_HEAP_FLAG_ALLOW_DISPLAY);
        assert_eq!(got_flags, 0x8);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        for iid in [
            IID_ID3D12RESOURCE,
            IID_ID3D12PAGEABLE,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12OBJECT,
            IID_IUNKNOWN,
        ] {
            let mut obj: *mut c_void = std::ptr::null_mut();
            assert_eq!(com_qi(out, &iid, &mut obj), S_OK);
            assert!(!obj.is_null());
            assert_eq!(resource_ref_count(out), 2);
            assert_eq!(unsafe { com_release(obj) }, 1);
            assert_eq!(resource_ref_count(out), 1);
        }
        for iid in [bogus_guid(), IID_ID3D12HEAP] {
            let mut obj: *mut c_void = 0xBAD0usize as *mut c_void;
            assert_eq!(com_qi(out, &iid, &mut obj), E_NOINTERFACE);
            assert!(obj.is_null());
            assert_eq!(resource_ref_count(out), 1);
        }
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());

        // Capability probe: null out returns S_FALSE without reading riid/castable sentinels.
        let before_probe = (
            host.created_textures.lock().unwrap().len(),
            host.destroyed_textures.lock().unwrap().len(),
            host.address_calls.load(Ordering::Relaxed),
        );
        let probe_hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &observed,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            clear,
            std::ptr::null_mut(),
            0,
            0x2usize as *const DXGI_FORMAT,
            0x1usize as *const GUID,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_hr, S_FALSE);
        assert_eq!(host.created_textures.lock().unwrap().len(), before_probe.0);
        assert_eq!(
            host.destroyed_textures.lock().unwrap().len(),
            before_probe.1
        );
        assert_eq!(host.address_calls.load(Ordering::Relaxed), before_probe.2);

        // Alternate supported public layout 2 (RENDER_TARGET) for the same observed desc.
        let mut out_rt: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &observed,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            clear,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out_rt,
        );
        assert_eq!(hr, S_OK);
        assert!(!out_rt.is_null());
        let created = host.created_textures.lock().unwrap().clone();
        assert_eq!(created.len(), 2);
        assert_eq!(
            created[1],
            expected_console_texture(ResourceState::RenderTarget)
        );
        assert_eq!(resource_desc(out_rt), observed);
        assert_eq!(unsafe { com_release(out_rt) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Public-only flags 0x5 yield an identical host TextureDesc and verbatim GetDesc flags.
        let mut public_only = observed;
        public_only.flags =
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(public_only.flags, 0x5);
        let mut out_pub: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &public_only,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            clear,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out_pub,
        );
        assert_eq!(hr, S_OK);
        assert!(!out_pub.is_null());
        let created = host.created_textures.lock().unwrap().clone();
        assert_eq!(created.len(), 3);
        assert_eq!(
            created[2], created[0],
            "console bits must not alter the host TextureDesc"
        );
        assert_eq!(resource_desc(out_pub).flags, 0x5);
        assert_eq!(unsafe { com_release(out_pub) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 3);
}

#[test]
fn slot127_console_flag_subsets_map_only_public_bits_into_host_usage() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let plain = plain_texture_desc();

        let texture_cases = [
            (
                XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
                texture_usage(true, false, false),
                "console-only 0x300000",
            ),
            (
                0x0010_0000,
                texture_usage(true, false, false),
                "lower console bit alone",
            ),
            (
                0x0020_0000,
                texture_usage(true, false, false),
                "upper console bit alone",
            ),
            (
                0x0030_0001,
                texture_usage(true, true, false),
                "console bits plus render target",
            ),
            (
                0x0030_0004,
                texture_usage(true, false, true),
                "console bits plus unordered access",
            ),
            (
                0x0030_0005,
                texture_usage(true, true, true),
                "console bits plus render target and unordered access",
            ),
        ];
        for (index, (flags, usage, label)) in texture_cases.iter().enumerate() {
            let mut desc = plain;
            desc.flags = *flags;
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, S_OK, "case {label}");
            assert!(!out.is_null(), "case {label}");
            let created = host.created_textures.lock().unwrap().clone();
            assert_eq!(created.len(), index + 1, "case {label}");
            assert_eq!(
                created[index],
                expected_texture(64, 64, *usage, ResourceState::Common),
                "case {label}"
            );
            let got_desc = resource_desc(out);
            assert_eq!(got_desc, desc, "case {label}");
            assert_eq!(got_desc.flags, *flags, "case {label}");
            assert_eq!(resource_gpu_va(out), 0, "case {label}");
            let mut got_hp = D3D12_HEAP_PROPERTIES::default();
            let mut got_flags = 0xFFFF_FFFFu32;
            assert_eq!(
                resource_heap_properties(out, &mut got_hp, &mut got_flags),
                S_OK,
                "case {label}"
            );
            assert_eq!(got_hp, hp, "case {label}");
            assert_eq!(got_flags, D3D12_HEAP_FLAG_NONE, "case {label}");
            assert_eq!(unsafe { com_release(out) }, 0, "case {label}");
            assert!(
                host.destroyed_textures.lock().unwrap().is_empty(),
                "case {label}"
            );
            assert_eq!(
                dev.state.deferred_texture_reaper.pending_count(),
                index + 1,
                "case {label}"
            );
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
            assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());
        }

        // Console bits plus public UAV on a buffer map only the public bit into BufferDesc.
        let mut buf_desc = valid_buffer_desc();
        buf_desc.flags = 0x0030_0004;
        let mut out_buf: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buf_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out_buf,
        );
        assert_eq!(hr, S_OK);
        assert!(!out_buf.is_null());
        let created_buffers = host.created_buffers.lock().unwrap().clone();
        assert_eq!(created_buffers.len(), 1);
        assert_eq!(
            created_buffers[0],
            expected_device_buffer(0x4000, true, ResourceState::Common)
        );
        assert_eq!(resource_desc(out_buf), buf_desc);
        assert_eq!(resource_desc(out_buf).flags, 0x0030_0004);
        let addr = resource_gpu_va(out_buf);
        assert_eq!(addr, RecordingHost::buffer_address_for_index(0));
        assert!(dev.state.buffer_addrs.resolve(addr).is_some());
        let mut got_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0xFFFF_FFFFu32;
        assert_eq!(
            resource_heap_properties(out_buf, &mut got_hp, &mut got_flags),
            S_OK
        );
        assert_eq!(got_hp, hp);
        assert_eq!(got_flags, D3D12_HEAP_FLAG_NONE);
        assert_eq!(unsafe { com_release(out_buf) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 1);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 6);
}

#[test]
fn slot127_console_flags_validation_rejections_preserve_state() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let observed = observed_console_desc();
        let plain = plain_texture_desc();
        let buffer = valid_buffer_desc();

        let expect = |test_hp: &D3D12_HEAP_PROPERTIES,
                      heap_flags: u32,
                      desc: &D3D12_RESOURCE_DESC,
                      layout: D3D12_BARRIER_LAYOUT,
                      expected: HRESULT,
                      label: &str| {
            let (hr, out) = call_default(
                dev_ptr,
                test_hp,
                heap_flags,
                desc,
                layout,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, expected, "case {label}");
            assert!(out.is_null(), "case {label} must leave out null");
        };

        // Unknown bits outside the public-plus-console mask -> E_INVALIDARG.
        for flags in [
            0x300005 | 0x400000,
            0x400000,
            0x0010_0000 | 0x400000,
            0x80000,
            0x2000,
            0x4000,
        ] {
            let mut display_desc = observed;
            display_desc.flags = flags;
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown bit on observed display texture",
            );
            let mut tex = plain;
            tex.flags = flags;
            expect(
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown bit on plain texture",
            );
            let mut buf = buffer;
            buf.flags = flags;
            expect(
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                E_INVALIDARG,
                "unknown bit on buffer",
            );
        }

        // Each unsupported public flag combined with console bits remains E_NOTIMPL.
        for bit in [
            D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        ] {
            for base in [XBOX_CONSOLE_RESOURCE_FLAGS_MASK, 0x300005] {
                let flags = base | bit;
                let mut tex = plain;
                tex.flags = flags;
                expect(
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &tex,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    E_NOTIMPL,
                    "unsupported public bit with console texture",
                );
                let mut buf = buffer;
                buf.flags = flags;
                expect(
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &buf,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    E_NOTIMPL,
                    "unsupported public bit with console buffer",
                );
            }
        }

        // ALLOW_DISPLAY incompatibility keeps precedence over unsupported public flags.
        for conflict in [
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        ] {
            let mut desc = observed;
            desc.flags |= conflict;
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &desc,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                E_INVALIDARG,
                "display incompatibility precedence",
            );
        }

        // Console bits do not relax ALLOW_DISPLAY shape/field restrictions.
        for heap_ty in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK] {
            let bad_hp = D3D12_HEAP_PROPERTIES::new(heap_ty);
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &observed,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                E_INVALIDARG,
                "display console bits on non-default heap",
            );
        }
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
                d.height = 1;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console texture1d",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console texture3d",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = buffer;
                d.flags = 0x300005;
                d
            },
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "display console buffer",
        );
        for dimension in [0u32, 5] {
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &{
                    let mut d = observed;
                    d.dimension = dimension;
                    d
                },
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                E_INVALIDARG,
                "display console unknown dimension",
            );
        }
        for alignment in [D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, 4096] {
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &{
                    let mut d = observed;
                    d.alignment = alignment;
                    d
                },
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                E_INVALIDARG,
                "display console alignment",
            );
        }
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.depth_or_array_size = 3;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console array size 3",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.mip_levels = 2;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console mips 2",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.sample_desc = DXGI_SAMPLE_DESC {
                    count: 2,
                    quality: 0,
                };
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console sample count 2",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.sample_desc = DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 1,
                };
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console sample quality 1",
        );
        for layout in [
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
            4u32,
        ] {
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &{
                    let mut d = observed;
                    d.layout = layout;
                    d
                },
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                E_INVALIDARG,
                "display console non-unknown descriptor layout",
            );
        }
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.format = DXGI_FORMAT_R32_UINT;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console format without DISPLAY support",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.width = 0;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console width 0",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.height = 0;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console height 0",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.depth_or_array_size = 0;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console array size 0",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &{
                let mut d = observed;
                d.format = 0x1234;
                d
            },
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display console unknown numeric format",
        );

        // DENY_* heap-flag incompatibilities with console bits remain E_INVALIDARG.
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            &observed,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "deny rt/ds with observed console texture",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            &observed,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            E_INVALIDARG,
            "display deny rt/ds with observed console texture",
        );
        let mut plain_console = plain;
        plain_console.flags = XBOX_CONSOLE_RESOURCE_FLAGS_MASK;
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
            &plain_console,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "deny non-rt/ds with console-only texture",
        );
        let mut buffer_console = buffer;
        buffer_console.flags = 0x300005;
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_BUFFERS,
            &buffer_console,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "deny buffers with console-flagged buffer",
        );

        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());
    });
}

#[test]
fn slot127_console_flags_origin_and_public_slot_boundaries_unchanged() {
    let (win_host, win_dyn) = recording_host();
    with_windows_device(win_dyn, |window_dev_ptr, _| {
        let dev = unsafe { &*(window_dev_ptr as *const ID3D12Device) };
        assert_eq!(dev.state.device_origin, DeviceOrigin::Windows);
        let hp = default_heap_props();
        let observed = observed_console_desc();
        let f127 = slot127_fn(window_dev_ptr);
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f127(
                window_dev_ptr,
                (&hp as *const D3D12_HEAP_PROPERTIES) as usize,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY as usize,
                (&observed as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                0x3usize,
                0,
                0,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut out as *mut *mut c_void) as usize,
            )
        };
        assert_eq!(hr, E_NOTIMPL);
        assert_eq!(out as usize, 0xDEAD_BEEF);
        assert!(win_host.created_textures.lock().unwrap().is_empty());
        assert!(win_host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(win_host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        let handler = xbox_slot127_handler();
        let mut direct_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            handler(
                window_dev_ptr,
                (&hp as *const D3D12_HEAP_PROPERTIES) as usize,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY as usize,
                (&observed as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                0x3usize,
                0,
                0,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut direct_out as *mut *mut c_void) as usize,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(direct_out.is_null());
        assert!(win_host.created_textures.lock().unwrap().is_empty());
        assert!(win_host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(win_host.address_calls.load(Ordering::Relaxed), 0);

        let slot76 = unsafe { (*dev.vtbl).create_committed_resource3 };
        assert_eq!(
            unsafe {
                slot76(
                    0xDEAD_BEEFusize as *mut c_void,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
    });

    let (xbox_host, xbox_dyn) = recording_host();
    with_xbox_device(xbox_dyn, |xbox_dev_ptr, _, _| {
        let dev = unsafe { &*(xbox_dev_ptr as *const ID3D12Device) };
        assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
        let slot76 = unsafe { (*dev.vtbl).create_committed_resource3 };
        assert_eq!(
            unsafe {
                slot76(
                    0xDEAD_BEEFusize as *mut c_void,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            E_INVALIDARG
        );
        assert!(xbox_host.created_textures.lock().unwrap().is_empty());
        assert!(xbox_host.created_buffers.lock().unwrap().is_empty());
    });
}

#[test]
fn slot127_console_flags_host_error_mapping_and_qi_cleanup() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let observed = observed_console_desc();
        let clear = 0x3usize as *const c_void;
        let cases = [
            (GpuError::OutOfMemory, E_OUTOFMEMORY, "out of memory"),
            (
                GpuError::Unsupported("synthetic console flags"),
                E_NOTIMPL,
                "unsupported",
            ),
            (
                GpuError::InvalidArgument("synthetic console flags"),
                E_INVALIDARG,
                "invalid argument",
            ),
            (GpuError::OutOfRange, E_INVALIDARG, "out of range"),
            (GpuError::DeviceLost, E_FAIL, "device lost"),
            (GpuError::InvalidHandle, E_FAIL, "invalid handle"),
        ];
        let mut attempts = 0usize;
        for (error, expected, label) in cases {
            host.set_fail_create_texture(Some(error));
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &observed,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                clear,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, expected, "host failure {label}");
            assert!(out.is_null(), "host failure {label}");
            attempts += 1;
            assert_eq!(host.created_textures.lock().unwrap().len(), attempts);
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
            assert!(host.destroyed_buffers.lock().unwrap().is_empty());
            assert_eq!(host.created_buffers.lock().unwrap().len(), 0);
            assert_eq!(host.next_texture.load(Ordering::Relaxed), 0);
            assert_eq!(host.next_buffer.load(Ordering::Relaxed), 0);
            assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
            assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());
            host.set_fail_create_texture(None);
        }

        // Successful observed create followed by QI failure destroys exactly once.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &observed,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            clear,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12HEAP,
            &mut out,
        );
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        let created = host.created_textures.lock().unwrap().clone();
        assert_eq!(created.len(), attempts + 1);
        assert_eq!(
            created[attempts],
            expected_console_texture(ResourceState::UnorderedAccess)
        );
        assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
        assert_eq!(host.next_texture.load(Ordering::Relaxed), 1);
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());
    });
}

// ---------------------------------------------------------------------------
// Descriptor1 prefix/tail handling
// ---------------------------------------------------------------------------

#[test]
fn slot127_descriptor1_prefix_and_tail_behavior() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let desc = plain_texture_desc();

        // 64-byte back-buffer-style display DESC1 with zero tail is accepted.
        let display_desc1 = D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1920,
            1080,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let mut display_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut display_out,
        );
        assert_eq!(hr, S_OK);
        assert!(!display_out.is_null());
        assert_eq!(resource_desc(display_out), display_desc1.prefix());
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert_eq!(
            host.created_textures.lock().unwrap()[0],
            expected_backbuffer_texture(ResourceState::Common)
        );
        let mut got_display_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_display_flags = 0;
        assert_eq!(
            resource_heap_properties(display_out, &mut got_display_hp, &mut got_display_flags),
            S_OK
        );
        assert_eq!(got_display_flags, D3D12_HEAP_FLAG_ALLOW_DISPLAY);
        assert_eq!(unsafe { com_release(display_out) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Capability probe with zero tail returns S_FALSE and creates nothing.
        let probe_zero_hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0x1usize as *const GUID,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_zero_hr, S_FALSE);
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert!(host.created_buffers.lock().unwrap().is_empty());

        // 64-byte DESC1 with any nonzero SamplerFeedbackMipRegion field is refused with
        // E_NOTIMPL on both real creation and capability probe, with zero host calls or
        // registry mutations, across textures and buffers.
        let nonzero_regions = [
            (
                "width_only",
                D3D12_MIP_REGION {
                    width: 4,
                    height: 0,
                    depth: 0,
                },
            ),
            (
                "height_only",
                D3D12_MIP_REGION {
                    width: 0,
                    height: 4,
                    depth: 0,
                },
            ),
            (
                "depth_only",
                D3D12_MIP_REGION {
                    width: 0,
                    height: 0,
                    depth: 1,
                },
            ),
            (
                "all_nonzero",
                D3D12_MIP_REGION {
                    width: 0x1234_5678,
                    height: 0x9abc_def0,
                    depth: 0x1357_2468,
                },
            ),
        ];
        let base_tex_desc1 = D3D12_RESOURCE_DESC1::from_prefix(desc);
        let base_buf_desc1 = D3D12_RESOURCE_DESC1::from_prefix(valid_buffer_desc());
        for (label, region) in nonzero_regions {
            let tex_desc1 = D3D12_RESOURCE_DESC1 {
                sampler_feedback_mip_region: region,
                ..base_tex_desc1
            };
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127_raw(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, E_NOTIMPL, "texture {label} must return E_NOTIMPL");
            assert!(out.is_null(), "texture {label} must zero out pointer");

            // Capability probe with nonzero tail must return E_NOTIMPL, never S_FALSE.
            let probe_hr = call_slot127_raw(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0x1usize as *const GUID,
                std::ptr::null_mut(),
            );
            assert_eq!(
                probe_hr, E_NOTIMPL,
                "texture probe {label} must return E_NOTIMPL"
            );

            // Buffer DESC1 with nonzero tail also returns E_NOTIMPL with zero host/VA mutations.
            let buf_desc1 = D3D12_RESOURCE_DESC1 {
                sampler_feedback_mip_region: region,
                ..base_buf_desc1
            };
            let mut buf_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let buf_hr = call_slot127_raw(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut buf_out,
            );
            assert_eq!(buf_hr, E_NOTIMPL, "buffer {label} must return E_NOTIMPL");
            assert!(buf_out.is_null(), "buffer {label} must zero out pointer");
        }
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        // Real DXGI sampler-feedback opaque formats (189 / 190) with a nonzero tail return
        // E_NOTIMPL (consistent with sampler_feedback_tier == 0 and public slot 76).
        for feedback_format in [189u32, 190u32] {
            let feedback_desc1 = D3D12_RESOURCE_DESC1 {
                sampler_feedback_mip_region: D3D12_MIP_REGION {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                ..D3D12_RESOURCE_DESC1::texture_2d(
                    feedback_format,
                    64,
                    64,
                    D3D12_RESOURCE_FLAG_NONE,
                )
            };
            let mut fb_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127_raw(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &feedback_desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut fb_out,
            );
            assert_eq!(hr, E_NOTIMPL);
            assert!(fb_out.is_null());
        }
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);

        // Trace line never exposes tail bytes or field names on refusal.
        let nonzero_desc1 = D3D12_RESOURCE_DESC1 {
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0x1234_5678,
                height: 0x9abc_def0,
                depth: 0x1357_2468,
            },
            ..base_tex_desc1
        };
        let trace_line = format_xbox_create_committed_resource3_trace(
            dev_ptr,
            Some(hp),
            D3D12_HEAP_FLAG_NONE,
            Some(nonzero_desc1.prefix()),
            D3D12_BARRIER_LAYOUT_COMMON,
            false,
            false,
            0,
            None,
            false,
            "none",
            E_NOTIMPL,
        );
        assert!(!trace_line.contains("mipRegion"));
        assert!(!trace_line.contains("tail"));
        assert!(!trace_line.contains("305419896"));
        assert!(!trace_line.contains("9abc"));
        assert!(trace_line.ends_with("-> hr=0x80004001 (E_NOTIMPL)"));

        // Misaligned 64-byte DESC1 with zero tail succeeds via unaligned loads.
        let mut misaligned_zero = [0u8; 80];
        // SAFETY: Copy the 64-byte zero-tail DESC1 into an unaligned offset within storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&base_tex_desc1 as *const D3D12_RESOURCE_DESC1).cast::<u8>(),
                misaligned_zero.as_mut_ptr().add(1),
                size_of::<D3D12_RESOURCE_DESC1>(),
            );
        }
        let misaligned_zero_ptr =
            unsafe { misaligned_zero.as_ptr().add(1) }.cast::<D3D12_RESOURCE_DESC1>();
        let mut out2: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            misaligned_zero_ptr,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out2,
        );
        assert_eq!(hr, S_OK);
        assert!(!out2.is_null());
        assert_eq!(resource_desc(out2), desc);
        assert_eq!(unsafe { com_release(out2) }, 0);
        assert_eq!(host.created_textures.lock().unwrap().len(), 2);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Misaligned 64-byte DESC1 with nonzero tail is refused with E_NOTIMPL and zero host calls.
        let mut misaligned_nonzero = [0u8; 80];
        // SAFETY: Copy the 64-byte nonzero-tail DESC1 into an unaligned offset within storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&nonzero_desc1 as *const D3D12_RESOURCE_DESC1).cast::<u8>(),
                misaligned_nonzero.as_mut_ptr().add(1),
                size_of::<D3D12_RESOURCE_DESC1>(),
            );
        }
        let misaligned_nonzero_ptr =
            unsafe { misaligned_nonzero.as_ptr().add(1) }.cast::<D3D12_RESOURCE_DESC1>();
        let mut out3: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            misaligned_nonzero_ptr,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out3,
        );
        assert_eq!(hr, E_NOTIMPL);
        assert!(out3.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 2);

        // Prefix regression: unknown / invalid formats and zero width with zero tail still
        // return E_INVALIDARG with zero host calls.
        for format in [DXGI_FORMAT_UNKNOWN, 0xFFFFu32] {
            let mut bad = plain_texture_desc();
            bad.format = format;
            let (hr, bad_out) = call_default(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &bad,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, E_INVALIDARG);
            assert!(bad_out.is_null());
        }
        let mut bad_zero_tail = base_tex_desc1;
        bad_zero_tail.width = 0;
        let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &bad_zero_tail,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut bad_out,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(bad_out.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 2);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 2);
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[test]
fn slot127_descriptor1_unreadable_tail_returns_invalidarg_without_fault() {
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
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

    struct TwoPageRegion {
        ptr: *mut c_void,
    }

    impl TwoPageRegion {
        fn new() -> Self {
            // SAFETY: Allocates two private committed RW pages for bounded probe testing.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    2 * 4096,
                    MEM_COMMIT_RESERVE,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null(), "VirtualAlloc failed");
            Self { ptr }
        }

        fn base(&self) -> usize {
            self.ptr as usize
        }

        fn protect_second_page(&self, protect: u32) {
            let mut old = 0u32;
            // SAFETY: Second page belongs to this live two-page allocation.
            let ok = unsafe {
                VirtualProtect((self.base() + 4096) as *mut c_void, 4096, protect, &mut old)
            };
            assert_ne!(ok, 0, "VirtualProtect failed");
        }
    }

    impl Drop for TwoPageRegion {
        fn drop(&mut self) {
            // SAFETY: Releases the full allocation returned by `VirtualAlloc`.
            unsafe {
                let _ = VirtualFree(self.ptr, 0, MEM_RELEASE);
            }
        }
    }

    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let desc = plain_texture_desc();
        let desc1 = D3D12_RESOURCE_DESC1::from_prefix(desc);

        // Both 52-byte and 56-byte prefix placements before PAGE_NOACCESS / PAGE_GUARD
        // return E_INVALIDARG without faulting, for both real creation and capability probe.
        for protect in [PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
            for prefix_len in [52usize, 56usize] {
                let region = TwoPageRegion::new();
                let desc_addr = region.base() + 4096 - prefix_len;
                // SAFETY: First page is RW; write only the prefix inside page 1.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (&desc1 as *const D3D12_RESOURCE_DESC1).cast::<u8>(),
                        desc_addr as *mut u8,
                        prefix_len,
                    );
                }
                region.protect_second_page(protect);

                let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
                let hr = call_slot127_raw(
                    dev_ptr,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    desc_addr as *const D3D12_RESOURCE_DESC1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                );
                assert_eq!(
                    hr, E_INVALIDARG,
                    "protect={protect:#x} prefix_len={prefix_len} create"
                );
                assert!(out.is_null());

                let probe_hr = call_slot127_raw(
                    dev_ptr,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    desc_addr as *const D3D12_RESOURCE_DESC1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    0x1usize as *const GUID,
                    std::ptr::null_mut(),
                );
                assert_eq!(
                    probe_hr, E_INVALIDARG,
                    "protect={protect:#x} prefix_len={prefix_len} probe"
                );
            }
        }
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.created_buffers.lock().unwrap().is_empty());

        // Straddling two committed readable pages (RW -> RO): zero tail succeeds; nonzero tail
        // on the second page returns E_NOTIMPL for both create and probe.
        let region = TwoPageRegion::new();
        let desc_addr = region.base() + 4096 - 60;
        // SAFETY: Both pages are RW; bytes 0..60 sit in page 1 and bytes 60..64 (`depth`) in page 2.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&desc1 as *const D3D12_RESOURCE_DESC1).cast::<u8>(),
                desc_addr as *mut u8,
                size_of::<D3D12_RESOURCE_DESC1>(),
            );
        }
        region.protect_second_page(PAGE_READONLY);

        let mut ok_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc_addr as *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut ok_out,
        );
        assert_eq!(hr, S_OK);
        assert!(!ok_out.is_null());
        assert_eq!(resource_desc(ok_out), desc);
        assert_eq!(unsafe { com_release(ok_out) }, 0);
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);

        let probe_ok = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc_addr as *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0x1usize as *const GUID,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_ok, S_FALSE);

        // Write nonzero `depth = 4` into page 2 and verify E_NOTIMPL on create and probe.
        region.protect_second_page(PAGE_READWRITE);
        // SAFETY: Second page is RW; bytes `0..4` hold `sampler_feedback_mip_region.depth`.
        unsafe {
            std::ptr::write_unaligned((region.base() + 4096) as *mut u32, 4);
        }
        let mut refused_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc_addr as *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut refused_out,
        );
        assert_eq!(hr, E_NOTIMPL);
        assert!(refused_out.is_null());

        let probe_refused = call_slot127_raw(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc_addr as *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            0x1usize as *const GUID,
            std::ptr::null_mut(),
        );
        assert_eq!(probe_refused, E_NOTIMPL);
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// Validation ordering, output rules, heap properties/flags, descriptor shapes
// ---------------------------------------------------------------------------

#[repr(C, align(8))]
struct GuardedOut {
    value: *mut c_void,
    trailing: [u8; 16],
}

#[test]
fn slot127_validation_output_alignment_and_device_defense() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let desc = valid_display_desc();

        // Misaligned non-null out pointer is rejected before validation without any write.
        let mut raw = [0xCCu8; 24];
        let misaligned = unsafe { raw.as_mut_ptr().add(1) }.cast::<*mut c_void>();
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            misaligned,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(raw.iter().all(|&b| b == 0xCC));

        // Aligned sentinel out is zeroed before any other validation error.
        let mut guarded = GuardedOut {
            value: 0xDEAD_BEEFusize as *mut c_void,
            trailing: [0xCCu8; 16],
        };
        let hr = call_slot127(
            dev_ptr,
            std::ptr::null(),
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut guarded.value,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(guarded.value.is_null());
        assert_eq!(guarded.trailing, [0xCCu8; 16]);

        // Null pointer gate: both must be non-null before either is read. The other
        // non-null sentinel pointer must never be dereferenced.
        for (heap_ptr, desc_ptr) in [
            (std::ptr::null(), 0x1usize as *const D3D12_RESOURCE_DESC1),
            (0x1usize as *const D3D12_HEAP_PROPERTIES, std::ptr::null()),
            (std::ptr::null(), std::ptr::null()),
        ] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127_raw(
                dev_ptr,
                heap_ptr,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                desc_ptr,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
        }

        // Null/forged this: aligned out is zeroed and sentinel pointers are not dereferenced.
        let handler = xbox_slot127_handler();
        for this in [std::ptr::null_mut(), 0xDEAD_BEEFusize as *mut c_void] {
            let mut out: *mut c_void = 0x1111_2222usize as *mut c_void;
            let hr = unsafe {
                handler(
                    this,
                    0x1,
                    D3D12_HEAP_FLAG_ALLOW_DISPLAY as usize,
                    0x1,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0x1,
                    0x1,
                    1,
                    0x1,
                    0x1,
                    (&mut out as *mut *mut c_void) as usize,
                )
            };
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
        }

        // Misaligned out with invalid this still performs no write.
        let mut raw_bad_this = [0xCCu8; 24];
        let misaligned_bad_this = unsafe { raw_bad_this.as_mut_ptr().add(1) }.cast::<*mut c_void>();
        let hr = unsafe {
            handler(
                0xDEAD_BEEFusize as *mut c_void,
                0x1,
                0x8,
                0x1,
                0,
                0x1,
                0x1,
                1,
                0x1,
                0x1,
                misaligned_bad_this as usize,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(raw_bad_this.iter().all(|&b| b == 0xCC));

        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn slot127_validation_heap_properties_and_heap_flags() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let display_desc = valid_display_desc();
        let plain_desc = plain_texture_desc();
        let buffer_desc = valid_buffer_desc();

        let expect = |test_hp: &D3D12_HEAP_PROPERTIES,
                      flags: u32,
                      desc: &D3D12_RESOURCE_DESC,
                      layout: D3D12_BARRIER_LAYOUT,
                      expected: HRESULT,
                      label: &str| {
            let (hr, out) = call_default(
                dev_ptr,
                test_hp,
                flags,
                desc,
                layout,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, expected, "case {label}");
            assert!(out.is_null(), "case {label} must leave out null");
        };

        // Heap properties validation.
        let custom_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            ..hp
        };
        expect(
            &custom_hp,
            D3D12_HEAP_FLAG_NONE,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "custom heap",
        );
        for ty in [0u32, 99] {
            let bad_hp = D3D12_HEAP_PROPERTIES { ty, ..hp };
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_NONE,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown heap type",
            );
        }
        for cpu_page in [1u32, 2, 3] {
            let bad_hp = D3D12_HEAP_PROPERTIES {
                cpu_page_property: cpu_page,
                ..hp
            };
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_NONE,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "nonzero cpu page property",
            );
        }
        let bad_cpu_page = D3D12_HEAP_PROPERTIES {
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            ..hp
        };
        expect(
            &bad_cpu_page,
            D3D12_HEAP_FLAG_NONE,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "write-back cpu page property",
        );
        for pool in [1u32, 2] {
            let bad_hp = D3D12_HEAP_PROPERTIES {
                memory_pool_preference: pool,
                ..hp
            };
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_NONE,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "nonzero memory pool",
            );
        }
        for (creation, visible) in [
            (2u32, 1u32),
            (1, 2),
            (3, 1),
            (0xFFFF_FFFF, 1),
            (0, 0xFFFF_FFFF),
        ] {
            let bad_hp = D3D12_HEAP_PROPERTIES {
                creation_node_mask: creation,
                visible_node_mask: visible,
                ..hp
            };
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_NONE,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "invalid node mask",
            );
        }

        // ALLOW_DISPLAY incompatible heap/descriptor combinations -> E_INVALIDARG.
        for ty in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK] {
            let bad_hp = D3D12_HEAP_PROPERTIES::new(ty);
            expect(
                &bad_hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "display on non-default heap",
            );
        }
        let mut texture1d = plain_desc;
        texture1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        texture1d.height = 1;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &texture1d,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display texture1d",
        );
        let mut texture3d = plain_desc;
        texture3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &texture3d,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display texture3d",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "display buffer",
        );
        let mut aligned_display = display_desc;
        aligned_display.alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &aligned_display,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display alignment 64k",
        );
        let mut array3 = display_desc;
        array3.depth_or_array_size = 3;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &array3,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display array 3",
        );
        let mut mips2 = display_desc;
        mips2.mip_levels = 2;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &mips2,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display mips 2",
        );
        let mut sample2 = display_desc;
        sample2.sample_desc = DXGI_SAMPLE_DESC {
            count: 2,
            quality: 0,
        };
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &sample2,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display sample count 2",
        );
        let mut quality1 = display_desc;
        quality1.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 1,
        };
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &quality1,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display sample quality 1",
        );
        for layout in [
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
        ] {
            let mut bad_layout = display_desc;
            bad_layout.layout = layout;
            expect(
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &bad_layout,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "display non-unknown descriptor layout",
            );
        }
        let mut r32 = display_desc;
        r32.format = DXGI_FORMAT_R32_UINT;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &r32,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display format without DISPLAY support",
        );
        let mut display_ds = display_desc;
        display_ds.flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_ds,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display texture with depth stencil flag",
        );
        let mut display_ca = display_desc;
        display_ca.flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_ca,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display texture with cross adapter flag",
        );
        let mut buffer_ds = buffer_desc;
        buffer_ds.flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &buffer_ds,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "display buffer with depth stencil flag",
        );
        let mut buffer_ca = buffer_desc;
        buffer_ca.flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &buffer_ca,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "display buffer with cross adapter flag",
        );

        // DENY_* and ALLOW_ONLY_* heap-flag descriptor incompatibilities -> E_INVALIDARG.
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_BUFFERS,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "deny buffers with buffer",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "deny rt/ds with rt texture",
        );
        let mut ds_texture = plain_desc;
        ds_texture.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            &ds_texture,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "deny rt/ds with ds texture",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
            &plain_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "deny non-rt/ds with plain texture",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            &plain_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "only buffers with texture",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
            &plain_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "only rt/ds with plain texture",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "only non-rt/ds with buffer",
        );
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "only non-rt/ds with rt texture",
        );

        // Refused documented flags -> E_NOTIMPL (alone and combined with accepted bits).
        for flag in [
            D3D12_HEAP_FLAG_SHARED,
            D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
            D3D12_HEAP_FLAG_HARDWARE_PROTECTED,
            D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH,
            D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS,
            D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
            D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING,
        ] {
            expect(
                &hp,
                flag,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_NOTIMPL,
                "refused documented heap flag",
            );
            expect(
                &hp,
                flag | D3D12_HEAP_FLAG_ALLOW_DISPLAY | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_NOTIMPL,
                "refused documented heap flag combined with accepted bits",
            );
        }
        // Only-buffer alias combined with shared flag still refuses the shared semantics.
        expect(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_SHARED,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_NOTIMPL,
            "only-buffers alias plus shared",
        );

        // Unknown bits outside documented mask 0x3fed -> E_INVALIDARG.
        for flag in [0x2u32, 0x10, 0x4000, 0x8000_0000] {
            expect(
                &hp,
                flag,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown heap flag bit",
            );
        }
        expect(
            &hp,
            D3D12_HEAP_FLAG_SHARED | 0x2,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "unknown bit takes precedence over refused bit",
        );

        // Refused heap flags are classified before descriptor shape validation.
        let zero_width = D3D12_RESOURCE_DESC::buffer(0, D3D12_RESOURCE_FLAG_NONE);
        expect(
            &hp,
            D3D12_HEAP_FLAG_SHARED,
            &zero_width,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_NOTIMPL,
            "refused heap flag precedes invalid buffer shape",
        );

        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn slot127_validation_descriptor_shape_and_layout() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let display_desc = valid_display_desc();
        let plain_desc = plain_texture_desc();
        let buffer_desc = valid_buffer_desc();

        let expect = |flags: u32,
                      desc: &D3D12_RESOURCE_DESC,
                      layout: D3D12_BARRIER_LAYOUT,
                      expected: HRESULT,
                      label: &str| {
            let (hr, out) =
                call_default(dev_ptr, &hp, flags, desc, layout, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, expected, "case {label}");
            assert!(out.is_null(), "case {label} must leave out null");
        };

        // Buffer shape errors.
        expect(
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC::buffer(0, D3D12_RESOURCE_FLAG_NONE),
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer width 0",
        );
        let mut bad = buffer_desc;
        bad.height = 2;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer height 2",
        );
        let mut bad = buffer_desc;
        bad.depth_or_array_size = 2;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer array 2",
        );
        let mut bad = buffer_desc;
        bad.mip_levels = 2;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer mips 2",
        );
        let mut bad = buffer_desc;
        bad.format = DXGI_FORMAT_R8G8B8A8_UNORM;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer non-unknown format",
        );
        let mut bad = buffer_desc;
        bad.sample_desc = DXGI_SAMPLE_DESC {
            count: 2,
            quality: 0,
        };
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer sample count 2",
        );
        let mut bad = buffer_desc;
        bad.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 1,
        };
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer sample quality 1",
        );
        let mut bad = buffer_desc;
        bad.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer layout UNKNOWN",
        );
        let mut bad = buffer_desc;
        bad.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer layout 64KB",
        );
        let mut bad = buffer_desc;
        bad.alignment = 4096;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            E_INVALIDARG,
            "buffer alignment 4KiB",
        );
        for dim in [0u32, 5] {
            let mut bad = buffer_desc;
            bad.dimension = dim;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                E_INVALIDARG,
                "unknown dimension",
            );
        }

        // Texture shape errors.
        let mut bad = plain_desc;
        bad.width = 0;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture width 0",
        );
        let mut bad = plain_desc;
        bad.width = u32::MAX as u64 + 1;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture width overflow",
        );
        let mut bad = plain_desc;
        bad.height = 0;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture height 0",
        );
        let mut bad = plain_desc;
        bad.depth_or_array_size = 0;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture array 0",
        );
        let mut bad = plain_desc;
        bad.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        bad.height = 2;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture1d height 2",
        );
        let mut bad = plain_desc;
        bad.format = DXGI_FORMAT_UNKNOWN;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture unknown format",
        );
        let mut bad = plain_desc;
        bad.format = 0x1234;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture unknown numeric format",
        );
        let mut bad = plain_desc;
        bad.alignment = 4096;
        expect(
            D3D12_HEAP_FLAG_NONE,
            &bad,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "texture alignment 4KiB",
        );
        for dim in [0u32, 5] {
            let mut bad = plain_desc;
            bad.dimension = dim;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "texture unknown dimension",
            );
        }

        // Documented unsupported resource flags -> E_NOTIMPL; unknown flag bits -> E_INVALIDARG.
        for flag in [
            D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        ] {
            let mut bad_buf = buffer_desc;
            bad_buf.flags = flag;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad_buf,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                E_NOTIMPL,
                "unsupported buffer resource flag",
            );
            let mut bad_tex = plain_desc;
            bad_tex.flags = flag;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad_tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_NOTIMPL,
                "unsupported texture resource flag",
            );
        }
        for flag in [0x2000u32, 0x4000] {
            let mut bad_buf = buffer_desc;
            bad_buf.flags = flag;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad_buf,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                E_INVALIDARG,
                "unknown buffer resource flag",
            );
            let mut bad_tex = plain_desc;
            bad_tex.flags = flag;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad_tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown texture resource flag",
            );
        }

        // Texture documented non-UNKNOWN descriptor layouts -> E_NOTIMPL; unknown numeric -> E_INVALIDARG.
        for layout in [
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
        ] {
            let mut bad = plain_desc;
            bad.layout = layout;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_NOTIMPL,
                "documented non-unknown texture layout",
            );
        }
        for layout in [4u32, 0x1234] {
            let mut bad = plain_desc;
            bad.layout = layout;
            expect(
                D3D12_HEAP_FLAG_NONE,
                &bad,
                D3D12_BARRIER_LAYOUT_COMMON,
                E_INVALIDARG,
                "unknown texture descriptor layout",
            );
        }

        // Buffer initial layout must be UNDEFINED; any other value -> E_INVALIDARG.
        for layout in [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
            31,
            0x1234,
        ] {
            expect(
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc,
                layout,
                E_INVALIDARG,
                "buffer non-undefined initial layout",
            );
        }

        // Documented unsupported texture layouts 11..=30 -> E_NOTIMPL; unknown values -> E_INVALIDARG.
        for layout in 11u32..=30 {
            expect(
                D3D12_HEAP_FLAG_NONE,
                &plain_desc,
                layout,
                E_NOTIMPL,
                "unsupported documented barrier layout",
            );
        }
        for layout in [31u32, 32, 0x1234, 0xFFFF_FFFE] {
            expect(
                D3D12_HEAP_FLAG_NONE,
                &plain_desc,
                layout,
                E_INVALIDARG,
                "unknown barrier layout",
            );
        }

        // ALLOW_DISPLAY plus incompatible resource flags fails with E_INVALIDARG even when
        // the resource flag is otherwise E_NOTIMPL, for both buffer and texture shapes.
        let mut rt_ds = display_desc;
        rt_ds.flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        expect(
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &rt_ds,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display rt texture with ds flag",
        );
        let mut rt_ca = display_desc;
        rt_ca.flags |= D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        expect(
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &rt_ca,
            D3D12_BARRIER_LAYOUT_COMMON,
            E_INVALIDARG,
            "display rt texture with cross adapter flag",
        );

        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn slot127_clear_protected_castable_validation_and_acceptance() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let hp = default_heap_props();
        let display_desc = valid_display_desc();
        let buffer_desc = valid_buffer_desc();
        let clear_sentinel = 0x1usize as *const c_void;
        let protected_sentinel = 0x1usize as *mut c_void;
        let castable_sentinel = 0x1usize as *const DXGI_FORMAT;

        let expect = |flags: u32,
                      desc: &D3D12_RESOURCE_DESC,
                      layout: D3D12_BARRIER_LAYOUT,
                      clear: *const c_void,
                      protected: *mut c_void,
                      num_castable: u32,
                      castable: *const DXGI_FORMAT,
                      probe: bool,
                      expected: HRESULT,
                      label: &str| {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let out_ptr = if probe {
                std::ptr::null_mut()
            } else {
                &mut out as *mut *mut c_void
            };
            let hr = call_slot127(
                dev_ptr,
                &hp,
                flags,
                desc,
                layout,
                clear,
                protected,
                num_castable,
                castable,
                &IID_ID3D12RESOURCE as *const GUID,
                out_ptr,
            );
            assert_eq!(hr, expected, "case {label}");
            if !probe {
                assert!(out.is_null(), "case {label} must leave out null");
            }
        };

        // Buffer with non-null optimized clear value -> E_INVALIDARG (never dereferenced).
        for probe in [false, true] {
            expect(
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                clear_sentinel,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                probe,
                E_INVALIDARG,
                "buffer clear non-null",
            );
        }
        // Non-null protected session -> E_NOTIMPL (never dereferenced), even for probe.
        for probe in [false, true] {
            expect(
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                protected_sentinel,
                0,
                std::ptr::null(),
                probe,
                E_NOTIMPL,
                "protected session non-null",
            );
        }
        // Castable formats: nonzero count with null array -> E_INVALIDARG; nonzero count with
        // non-null sentinel array -> E_NOTIMPL without dereferencing the array.
        for probe in [false, true] {
            expect(
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                std::ptr::null(),
                probe,
                E_INVALIDARG,
                "castable count with null array",
            );
            expect(
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                castable_sentinel,
                probe,
                E_NOTIMPL,
                "castable count with non-null array",
            );
            expect(
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                u32::MAX,
                castable_sentinel,
                probe,
                E_NOTIMPL,
                "castable max count with non-null array",
            );
        }

        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);

        // Texture with a non-null clear-value sentinel is accepted without dereference.
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            clear_sentinel,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Count 0 ignores a non-null pCastableFormats sentinel and accepts.
        for castable in [std::ptr::null(), castable_sentinel] {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                castable,
                &IID_ID3D12RESOURCE,
                &mut out,
            );
            assert_eq!(hr, S_OK);
            assert!(!out.is_null());
            assert_eq!(unsafe { com_release(out) }, 0);
        }
        assert_eq!(host.created_textures.lock().unwrap().len(), 3);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Castable count 0 with sentinel array on a probe returns S_FALSE without host work.
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            castable_sentinel,
            &IID_ID3D12RESOURCE as *const GUID,
            std::ptr::null_mut(),
        );
        assert_eq!(hr, S_FALSE);
        assert_eq!(host.created_textures.lock().unwrap().len(), 3);
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 3);
}

// ---------------------------------------------------------------------------
// Capability probe, QI/output semantics, host failures and cleanup
// ---------------------------------------------------------------------------

#[test]
fn slot127_capability_probe_and_output_qi_semantics() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let display_desc = valid_display_desc();
        let buffer_desc = valid_buffer_desc();
        let invalid_riid = 0x1usize as *const GUID;
        let invalid_castable = 0x2usize as *const DXGI_FORMAT;

        // Valid probes: observed ALLOW_DISPLAY texture and NONE-flag buffer.
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            0x3usize as *const c_void,
            std::ptr::null_mut(),
            0,
            invalid_castable,
            invalid_riid,
            std::ptr::null_mut(),
        );
        assert_eq!(hr, S_FALSE);
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            invalid_castable,
            invalid_riid,
            std::ptr::null_mut(),
        );
        assert_eq!(hr, S_FALSE);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        // Probe with invalid inputs returns the validation error, not S_FALSE.
        let probe = |test_hp: &D3D12_HEAP_PROPERTIES,
                     flags: u32,
                     desc: &D3D12_RESOURCE_DESC,
                     layout: D3D12_BARRIER_LAYOUT,
                     clear: *const c_void,
                     protected: *mut c_void,
                     num_castable: u32,
                     castable: *const DXGI_FORMAT,
                     expected: HRESULT,
                     label: &str| {
            let hr = call_slot127(
                dev_ptr,
                test_hp,
                flags,
                desc,
                layout,
                clear,
                protected,
                num_castable,
                castable,
                invalid_riid,
                std::ptr::null_mut(),
            );
            assert_eq!(hr, expected, "probe case {label}");
        };
        let zero_width = D3D12_RESOURCE_DESC::buffer(0, D3D12_RESOURCE_FLAG_NONE);
        probe(
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &zero_width,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_INVALIDARG,
            "invalid descriptor",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &display_desc,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_NOTIMPL,
            "unsupported layout",
        );
        probe(
            &hp,
            0x10,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_INVALIDARG,
            "unknown heap flag",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_SHARED,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_NOTIMPL,
            "refused heap flag",
        );
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        probe(
            &upload_hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_INVALIDARG,
            "display incompatible heap",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
            &plain_texture_desc(),
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_INVALIDARG,
            "deny incompatibility",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            0x1usize as *const c_void,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            E_INVALIDARG,
            "buffer clear present",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            0x1usize as *mut c_void,
            0,
            std::ptr::null(),
            E_NOTIMPL,
            "protected present",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            1,
            std::ptr::null(),
            E_INVALIDARG,
            "castable null array",
        );
        probe(
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            1,
            0x1usize as *const DXGI_FORMAT,
            E_NOTIMPL,
            "castable non-null array",
        );
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);

        // Successful buffer creation with QI: supported interfaces, unsupported IIDs, release.
        let mut guarded = GuardedOut {
            value: 0xDEAD_BEEFusize as *mut c_void,
            trailing: [0xCCu8; 16],
        };
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut guarded.value,
        );
        assert_eq!(hr, S_OK);
        assert!(!guarded.value.is_null());
        assert_eq!(guarded.trailing, [0xCCu8; 16]);
        let out = guarded.value;
        assert_eq!(resource_ref_count(out), 1);
        let addr = resource_gpu_va(out);
        assert_eq!(addr, RecordingHost::buffer_address_for_index(0));
        assert!(dev.state.buffer_addrs.resolve(addr).is_some());
        for iid in [
            IID_ID3D12RESOURCE,
            IID_ID3D12PAGEABLE,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12OBJECT,
            IID_IUNKNOWN,
        ] {
            let mut obj: *mut c_void = std::ptr::null_mut();
            assert_eq!(com_qi(out, &iid, &mut obj), S_OK);
            assert!(!obj.is_null());
            assert_eq!(resource_ref_count(out), 2);
            assert_eq!(unsafe { com_release(obj) }, 1);
            assert_eq!(resource_ref_count(out), 1);
        }
        for iid in [bogus_guid(), IID_ID3D12HEAP] {
            let mut obj: *mut c_void = 0xBAD0usize as *mut c_void;
            assert_eq!(com_qi(out, &iid, &mut obj), E_NOINTERFACE);
            assert!(obj.is_null());
            assert_eq!(resource_ref_count(out), 1);
        }
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.created_buffers.lock().unwrap().len(), 1);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        // Buffer address registry removes the entry via `on_drop` on resource release.
        assert!(dev.state.buffer_addrs.resolve(addr).is_none());

        // Null riid returns the raw resource pointer with S_OK; release destroys once.
        let mut raw_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            &mut raw_out,
        );
        assert_eq!(hr, S_OK);
        assert!(!raw_out.is_null());
        assert_eq!(resource_desc(raw_out), buffer_desc);
        assert_eq!(unsafe { com_release(raw_out) }, 0);
        assert_eq!(host.created_buffers.lock().unwrap().len(), 2);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);

        // Bogus IID on buffer: E_NOINTERFACE, output null, created then destroyed once, no
        // buffer-address entry inserted for the failed resource.
        let before_mint = host.next_buffer.load(Ordering::Relaxed);
        let before_addr_calls = host.address_calls.load(Ordering::Relaxed);
        let mut bad_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &bogus_guid(),
            &mut bad_out,
        );
        assert_eq!(hr, E_NOINTERFACE);
        assert!(bad_out.is_null());
        assert_eq!(host.next_buffer.load(Ordering::Relaxed), before_mint + 1);
        assert_eq!(host.created_buffers.lock().unwrap().len(), 3);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 3);
        assert_eq!(
            host.address_calls.load(Ordering::Relaxed),
            before_addr_calls + 1
        );
        let failed_addr = RecordingHost::buffer_address_for_index(before_mint);
        assert!(
            dev.state.buffer_addrs.resolve(failed_addr).is_none(),
            "QI-failed buffer must not be inserted into the address registry"
        );
        // Unsupported IID on texture: created then destroyed once, no registry involvement.
        let before_tex_addr_calls = host.address_calls.load(Ordering::Relaxed);
        let mut bad_tex_out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = call_slot127(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            &display_desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12HEAP,
            &mut bad_tex_out,
        );
        assert_eq!(hr, E_NOINTERFACE);
        assert!(bad_tex_out.is_null());
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
        assert_eq!(
            host.address_calls.load(Ordering::Relaxed),
            before_tex_addr_calls
        );
    });
}

#[test]
fn slot127_host_error_mapping_and_cleanup() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, _, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hp = default_heap_props();
        let buffer_desc = valid_buffer_desc();
        let display_desc = valid_display_desc();

        let cases = [
            (GpuError::OutOfMemory, E_OUTOFMEMORY, "out of memory"),
            (GpuError::Unsupported("synthetic"), E_NOTIMPL, "unsupported"),
            (
                GpuError::InvalidArgument("synthetic"),
                E_INVALIDARG,
                "invalid argument",
            ),
            (GpuError::OutOfRange, E_INVALIDARG, "out of range"),
            (GpuError::DeviceLost, E_FAIL, "device lost"),
            (GpuError::InvalidHandle, E_FAIL, "invalid handle"),
        ];
        let mut buffer_attempts = 0usize;
        let mut texture_attempts = 0usize;
        for (error, expected, label) in cases {
            host.set_fail_create_buffer(Some(error));
            let (hr, out) = call_default(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, expected, "buffer host failure {label}");
            assert!(out.is_null());
            buffer_attempts += 1;
            assert_eq!(host.created_buffers.lock().unwrap().len(), buffer_attempts);
            assert!(host.destroyed_buffers.lock().unwrap().is_empty());
            host.set_fail_create_buffer(None);

            host.set_fail_create_texture(Some(error));
            let (hr, out) = call_default(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY,
                &display_desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, expected, "texture host failure {label}");
            assert!(out.is_null());
            texture_attempts += 1;
            assert_eq!(
                host.created_textures.lock().unwrap().len(),
                texture_attempts
            );
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
            host.set_fail_create_texture(None);
        }
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 0);
        assert!(dev.state.buffer_addrs.resolve(0x1000_0000).is_none());

        // buffer_address failure -> gpu_address 0 fallback, no registry entry, clean destroy.
        host.set_fail_buffer_address(Some(GpuError::DeviceLost));
        let (hr, out) = call_default(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(resource_gpu_va(out), 0);
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 1);
        assert!(
            dev.state
                .buffer_addrs
                .resolve(RecordingHost::buffer_address_for_index(0))
                .is_none()
        );
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        host.set_fail_buffer_address(None);

        // Successful create after failures works and registers its address; release destroys.
        let (hr, out) = call_default(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        let addr = resource_gpu_va(out);
        assert_eq!(addr, RecordingHost::buffer_address_for_index(1));
        assert!(dev.state.buffer_addrs.resolve(addr).is_some());
        assert_eq!(unsafe { com_release(out) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
        assert_eq!(
            host.created_buffers.lock().unwrap().len(),
            buffer_attempts + 2
        );
        assert_eq!(host.address_calls.load(Ordering::Relaxed), 2);
    });
}

#[test]
fn slot127_scalar_words_truncate_to_low_32_bits() {
    let (host, dyn_host) = recording_host();
    with_xbox_device(dyn_host, |dev_ptr, f127, _| {
        let hp = default_heap_props();
        let desc1 = D3D12_RESOURCE_DESC1::from_prefix(valid_display_desc());
        let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
        let hr = unsafe {
            f127(
                dev_ptr,
                (&hp as *const D3D12_HEAP_PROPERTIES) as usize,
                0xFFFF_FFFF_0000_0008usize,
                (&desc1 as *const D3D12_RESOURCE_DESC1) as usize,
                0x1234_5678_0000_0000usize,
                0,
                0,
                0xFFFF_FFFF_0000_0000usize,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut out as *mut *mut c_void) as usize,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        let mut got_hp = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0;
        assert_eq!(
            resource_heap_properties(out, &mut got_hp, &mut got_flags),
            S_OK
        );
        assert_eq!(got_flags, D3D12_HEAP_FLAG_ALLOW_DISPLAY);
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert_eq!(
            host.created_textures.lock().unwrap()[0],
            expected_backbuffer_texture(ResourceState::Common)
        );
        assert_eq!(unsafe { com_release(out) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
    });
    assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// Trace formatter and gated capped emitter
// ---------------------------------------------------------------------------

#[test]
fn slot127_trace_observed_console_flags_line_is_privacy_safe() {
    let heap = default_heap_props();
    let observed = observed_console_desc();
    let line = format_xbox_create_committed_resource3_trace(
        0x6000usize as *mut c_void,
        Some(heap),
        D3D12_HEAP_FLAG_ALLOW_DISPLAY,
        Some(observed),
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        true,
        false,
        0,
        Some(&IID_ID3D12RESOURCE),
        false,
        "texture",
        S_OK,
    );
    let expected = "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x6000, heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x8, desc={dim=3, width=3840, height=2160, depthOrArray=1, mips=1, format=28, layout=0, flags=0x300005, align=0x0}, layout=3, clear=present, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=texture) -> hr=0x00000000 (S_OK)";
    assert_eq!(line, expected);
    assert_eq!(
        line,
        format_xbox_create_committed_resource3_trace(
            0x6000usize as *mut c_void,
            Some(heap),
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            Some(observed),
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            true,
            false,
            0,
            Some(&IID_ID3D12RESOURCE),
            false,
            "texture",
            S_OK,
        ),
        "observed console-flags trace line must be deterministic"
    );
    assert!(line.contains("heapFlags=0x8"));
    assert!(line.contains("flags=0x300005"));
    assert!(line.contains("layout=0, flags=0x300005"));
    assert!(line.contains("layout=3"));
    assert!(line.contains("backing=texture"));
    assert!(line.contains("hr=0x00000000 (S_OK)"));
    assert!(!line.contains("mipRegion"));
    assert!(!line.contains("tail"));
}

#[test]
fn slot127_trace_formatter_matrix() {
    let heap = default_heap_props();
    let buffer_desc = valid_buffer_desc();
    let display_desc = valid_display_desc();

    let buffer_line = format_xbox_create_committed_resource3_trace(
        0x2000usize as *mut c_void,
        Some(heap),
        D3D12_HEAP_FLAG_NONE,
        Some(buffer_desc),
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        false,
        0,
        Some(&IID_ID3D12RESOURCE),
        false,
        "buffer",
        S_OK,
    );
    assert_eq!(
        buffer_line,
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x2000, heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x0, desc={dim=1, width=16384, height=1, depthOrArray=1, mips=1, format=0, layout=1, flags=0x0, align=0x0}, layout=4294967295, clear=null, protected=null, castableFormats=0, riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}, probe=false, backing=buffer) -> hr=0x00000000 (S_OK)"
    );
    assert_eq!(
        buffer_line,
        format_xbox_create_committed_resource3_trace(
            0x2000usize as *mut c_void,
            Some(heap),
            D3D12_HEAP_FLAG_NONE,
            Some(buffer_desc),
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            false,
            false,
            0,
            Some(&IID_ID3D12RESOURCE),
            false,
            "buffer",
            S_OK,
        ),
        "formatter must be deterministic"
    );

    let probe_line = format_xbox_create_committed_resource3_trace(
        std::ptr::null_mut(),
        Some(heap),
        D3D12_HEAP_FLAG_ALLOW_DISPLAY,
        Some(display_desc),
        D3D12_BARRIER_LAYOUT_COMMON,
        true,
        false,
        0,
        None,
        true,
        "none",
        S_FALSE,
    );
    assert_eq!(
        probe_line,
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x0, heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x8, desc={dim=3, width=1920, height=1080, depthOrArray=1, mips=1, format=28, layout=0, flags=0x1, align=0x0}, layout=0, clear=present, protected=null, castableFormats=0, riid=null, probe=true, backing=none) -> hr=0x00000001 (S_FALSE)"
    );

    let bogus = bogus_guid();
    let empty_line = format_xbox_create_committed_resource3_trace(
        0x3000usize as *mut c_void,
        None,
        D3D12_HEAP_FLAGS_REFUSED_MASK,
        None,
        31,
        false,
        true,
        3,
        Some(&bogus),
        false,
        "none",
        E_INVALIDARG,
    );
    assert_eq!(
        empty_line,
        "[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x3000, heap=none, heapFlags=0x2f21, desc=none, layout=31, clear=null, protected=present, castableFormats=3, riid=unknown {01234567-89ab-cdef-0102-030405060708}, probe=false, backing=none) -> hr=0x80070057 (E_INVALIDARG)"
    );

    for (backing, hr, hr_text) in [
        ("none", E_OUTOFMEMORY, "0x8007000e (E_OUTOFMEMORY)"),
        ("buffer", E_FAIL, "0x80004005 (E_FAIL)"),
        ("texture", E_NOINTERFACE, "0x80004002 (E_NOINTERFACE)"),
        ("texture", E_NOTIMPL, "0x80004001 (E_NOTIMPL)"),
    ] {
        let line = format_xbox_create_committed_resource3_trace(
            0x4000usize as *mut c_void,
            Some(heap),
            D3D12_HEAP_FLAG_ALLOW_DISPLAY,
            Some(display_desc),
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            false,
            false,
            0,
            Some(&IID_ID3D12RESOURCE),
            false,
            backing,
            hr,
        );
        assert!(line.contains(&format!("backing={backing})")));
        assert!(line.ends_with(&format!("-> hr={hr_text}")));
    }

    // Descriptor1 tail values never appear in the formatted line.
    let desc1 = D3D12_RESOURCE_DESC1 {
        sampler_feedback_mip_region: D3D12_MIP_REGION {
            width: 0x1234_5678,
            height: 0x9abc_def0,
            depth: 0x1357_2468,
        },
        ..D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        )
    };
    let prefix_line = format_xbox_create_committed_resource3_trace(
        0x5000usize as *mut c_void,
        Some(heap),
        D3D12_HEAP_FLAG_NONE,
        Some(desc1.prefix()),
        D3D12_BARRIER_LAYOUT_COMMON,
        false,
        false,
        0,
        None,
        false,
        "texture",
        S_OK,
    );
    assert!(!prefix_line.contains("mipRegion"));
    assert!(!prefix_line.contains("tail"));
    assert!(!prefix_line.contains("305419896"));
    assert!(!prefix_line.contains("9abc"));
}

#[test]
fn slot127_trace_child_mode() {
    if std::env::var_os("NYXIA_SLOT127_TRACE_CHILD").is_none() {
        return;
    }
    let ctx = make_ctx(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
    let f127 = slot127_fn(dev_ptr);
    let hp = default_heap_props();
    let desc1 = D3D12_RESOURCE_DESC1::from_prefix(valid_display_desc());
    // One valid capability probe first, then 70 invalid-device calls exercising early refusal.
    let probe_hr = unsafe {
        f127(
            dev_ptr,
            (&hp as *const D3D12_HEAP_PROPERTIES) as usize,
            D3D12_HEAP_FLAG_ALLOW_DISPLAY as usize,
            (&desc1 as *const D3D12_RESOURCE_DESC1) as usize,
            D3D12_BARRIER_LAYOUT_COMMON as usize,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(probe_hr, S_FALSE);
    for _ in 0..70 {
        let hr = unsafe {
            f127(
                0xDEAD_BEEFusize as *mut c_void,
                1,
                D3D12_HEAP_FLAG_ALLOW_DISPLAY as usize,
                1,
                0,
                1,
                1,
                1,
                1,
                1,
                0,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
    }
    println!("SLOT127_TRACE_CHILD_RAN");
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn slot127_trace_enabled_emitters_bounded_and_disabled_silent() {
    let exe = std::env::current_exe().expect("current test executable");
    let child_test = "slot127_trace_child_mode";
    let run_child = |enabled: bool| {
        let mut command = Command::new(&exe);
        command
            .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
            .env("NYXIA_SLOT127_TRACE_CHILD", "1");
        if enabled {
            command.env("NYXIA_TRACE_D3D12", "1");
        } else {
            command.env_remove("NYXIA_TRACE_D3D12");
        }
        let output = command.output().expect("spawn slot-127 trace child");
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    let enabled_text = run_child(true);
    assert!(enabled_text.contains("SLOT127_TRACE_CHILD_RAN"));
    assert_eq!(
        enabled_text
            .matches("[nyxia-d3d12] CreateCommittedResource3(slot=127,")
            .count(),
        64
    );
    assert_eq!(enabled_text.matches("probe=true").count(), 1);
    assert!(enabled_text.contains("heapFlags=0x8"));
    assert!(enabled_text.contains("hr=0x00000001 (S_FALSE)"));

    let disabled_text = run_child(false);
    assert!(disabled_text.contains("SLOT127_TRACE_CHILD_RAN"));
    assert_eq!(
        disabled_text
            .matches("[nyxia-d3d12] CreateCommittedResource3(slot=127,")
            .count(),
        0
    );
    assert!(!disabled_text.contains("[nyxia-d3d12]"));
}
