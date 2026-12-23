//! Clean-room synthetic tests for M8L issue #135: device slots 78/79 (`CreateReservedResource2`
//! / `CreateSampler2` on Windows-origin devices and observed console `SetFrameIntervalX` /
//! `ScheduleFrameEventX` handlers on Xbox-origin devices) and slot 15 descriptor increments.
//!
//! All descriptors, GUIDs, handles, and host values are synthetic; no live data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, CompareOp, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind,
    DescriptorRange, Filter, SamplerBorder, SamplerReduction,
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
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc, ResourceState,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE_CHILD, IID_ID3D12DEVICE11, IID_ID3D12HEAP,
    IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE, IID_IUNKNOWN, IUnknownVtbl, S_FALSE,
    S_OK,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device, create_device};
use nyxia_d3d12::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap, decode_gpu_handle,
};
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::{
    format_create_reserved_resource2_trace, format_create_sampler2_trace,
    format_xbox_schedule_frame_event_x_trace, format_xbox_set_frame_interval_x_trace,
    guid_to_bytes, trace_create_reserved_resource2, trace_create_sampler2,
    trace_xbox_schedule_frame_event_x, trace_xbox_set_frame_interval_x,
};
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
    D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON, D3D12_BARRIER_LAYOUT_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_RESOLVE_DEST, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ, D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ, D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ, D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON, D3D12_CONSTANT_BUFFER_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_DIMENSION_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
    D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, D3D12_SAMPLER_BORDER_COLOR,
    D3D12_SAMPLER_DESC, D3D12_SAMPLER_DESC2, D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
    D3D12_SAMPLER_FLAG_NONE, D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
    D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, d3d12_barrier_layout_to_gantry,
    d3d12_sampler_desc2_to_gantry, d3d12_sampler_to_gantry, dxgi_to_format,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn make_ctx(host: Arc<dyn HostGpu>) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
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

fn with_xbox_device<R>(
    host: Arc<dyn HostGpu>,
    f: impl FnOnce(*mut c_void, &Arc<D3D12RuntimeContext>) -> R,
) -> R {
    let ctx = make_ctx(host);
    let _guard = ctx.enter();
    let dev_ptr = create_xbox_device_ptr(&ctx);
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

fn heap_cpu_handle(heap_ptr: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap_ptr` is a live ID3D12DescriptorHeap COM pointer.
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) }
}

fn heap_gpu_handle(heap_ptr: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap_ptr` is a live ID3D12DescriptorHeap COM pointer.
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    unsafe { ((*heap.vtbl).get_gpu_handle)(heap_ptr) }
}

fn create_descriptor_heap(dev_ptr: *mut c_void, desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> *mut c_void {
    // SAFETY: `dev_ptr` is a live ID3D12Device COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev_ptr,
            desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut heap_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!heap_ptr.is_null());
    heap_ptr
}

fn check_tiled_tier(dev_ptr: *mut c_void) -> u32 {
    // SAFETY: `dev_ptr` is a live ID3D12Device COM pointer.
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let hr = unsafe {
        ((*dev.vtbl).check_feature_support)(
            dev_ptr,
            D3D12_FEATURE_D3D12_OPTIONS,
            (&mut opts as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS).cast::<c_void>(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    };
    assert_eq!(hr, S_OK);
    opts.tiled_resources_tier
}

macro_rules! slot_fn {
    ($dev:expr, $slot:expr, $ty:ty) => {{
        let vtbl = unsafe { *($dev as *const *const usize) };
        let raw = unsafe { *vtbl.add($slot) };
        // SAFETY: Tests read the live vtable slot word and call it with the documented ABI.
        unsafe { transmute::<usize, $ty>(raw) }
    }};
}

type CreateReservedResource2Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_RESOURCE_DESC,
        D3D12_BARRIER_LAYOUT,
        *const c_void,
        *mut c_void,
        u32,
        *const DXGI_FORMAT,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

type CreateSampler2Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const D3D12_SAMPLER_DESC2, D3D12_CPU_DESCRIPTOR_HANDLE)
);

type SetFrameIntervalXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *const c_void, u32, u32, u32) -> HRESULT
);

type ScheduleFrameEventXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, u32, u32, *mut c_void, u32) -> HRESULT
);

type Slot15Fn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> u32);

#[allow(clippy::too_many_arguments)]
fn call_windows_reserved2(
    dev_ptr: *mut c_void,
    p_desc: *const D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
    p_clear: *const c_void,
    p_protected: *mut c_void,
    num_castable: u32,
    p_castable: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    let f = slot_fn!(dev_ptr, 78usize, CreateReservedResource2Fn);
    // SAFETY: `dev_ptr` is a live Windows-origin device and all pointers follow the test contract.
    unsafe {
        f(
            dev_ptr,
            p_desc,
            layout,
            p_clear,
            p_protected,
            num_castable,
            p_castable,
            riid,
            ppv,
        )
    }
}

fn call_windows_sampler2(
    dev_ptr: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC2,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let f = slot_fn!(dev_ptr, 79usize, CreateSampler2Fn);
    // SAFETY: `dev_ptr` is a live Windows-origin device and `dest` is a test handle.
    unsafe { f(dev_ptr, p_desc, dest) };
}

fn valid_buffer_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE)
}

fn valid_reserved_texture_desc() -> D3D12_RESOURCE_DESC {
    let mut desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        256,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    desc.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    desc
}

fn expected_buffer_desc() -> BufferDesc {
    BufferDesc::new(
        4096,
        BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: false,
            indirect: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(ResourceState::Common)
}

fn expected_texture_desc(initial_state: ResourceState) -> TextureDesc {
    let mut desc = TextureDesc::texture_2d(
        256,
        256,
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

fn valid_sampler_desc2() -> D3D12_SAMPLER_DESC2 {
    D3D12_SAMPLER_DESC2 {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: -0.5,
        max_anisotropy: 4,
        comparison_func: 8,
        border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([0.0, 0.0, 0.0, 0.0]),
        min_lod: 0.0,
        max_lod: 8.0,
        flags: D3D12_SAMPLER_FLAG_NONE,
    }
}

// ---------------------------------------------------------------------------
// Host wrappers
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

struct ResourceTestHost {
    inner: MockHost,
    features: Features,
    created_buffers: Mutex<Vec<BufferDesc>>,
    created_reserved_buffers: Mutex<Vec<BufferDesc>>,
    created_textures: Mutex<Vec<TextureDesc>>,
    created_reserved_textures: Mutex<Vec<TextureDesc>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    destroyed_textures: Mutex<Vec<TextureId>>,
    address_calls: AtomicU32,
    fail_create_buffer: Mutex<Option<GpuError>>,
    fail_create_reserved_buffer: Mutex<Option<GpuError>>,
    fail_create_texture: Mutex<Option<GpuError>>,
    fail_create_reserved_texture: Mutex<Option<GpuError>>,
    next_buffer: AtomicU32,
    next_texture: AtomicU32,
}

impl ResourceTestHost {
    fn new(sparse_resources: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.sparse_resources = sparse_resources;
        Self {
            inner,
            features,
            created_buffers: Mutex::new(Vec::new()),
            created_reserved_buffers: Mutex::new(Vec::new()),
            created_textures: Mutex::new(Vec::new()),
            created_reserved_textures: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            destroyed_textures: Mutex::new(Vec::new()),
            address_calls: AtomicU32::new(0),
            fail_create_buffer: Mutex::new(None),
            fail_create_reserved_buffer: Mutex::new(None),
            fail_create_texture: Mutex::new(None),
            fail_create_reserved_texture: Mutex::new(None),
            next_buffer: AtomicU32::new(0),
            next_texture: AtomicU32::new(0),
        }
    }

    fn set_fail_create_buffer(&self, error: Option<GpuError>) {
        *self.fail_create_buffer.lock().unwrap() = error;
    }

    fn set_fail_create_reserved_buffer(&self, error: Option<GpuError>) {
        *self.fail_create_reserved_buffer.lock().unwrap() = error;
    }

    fn set_fail_create_texture(&self, error: Option<GpuError>) {
        *self.fail_create_texture.lock().unwrap() = error;
    }

    fn set_fail_create_reserved_texture(&self, error: Option<GpuError>) {
        *self.fail_create_reserved_texture.lock().unwrap() = error;
    }

    fn mint_buffer(&self) -> BufferId {
        let index = self.next_buffer.fetch_add(1, Ordering::Relaxed);
        BufferId::new(index, 1)
    }

    fn mint_texture(&self) -> TextureId {
        let index = self.next_texture.fetch_add(1, Ordering::Relaxed);
        TextureId::new(index, 1)
    }
}

impl HostGpu for ResourceTestHost {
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
        Ok(0x1000_0000 + u64::from(buffer.index()) * 0x1_0000)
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
        self.created_reserved_buffers.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_reserved_buffer.lock().unwrap() {
            return Err(error);
        }
        Ok(self.mint_buffer())
    }

    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_reserved_textures.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_reserved_texture.lock().unwrap() {
            return Err(error);
        }
        Ok(self.mint_texture())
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

struct SamplerTestHost {
    inner: MockHost,
    features: Features,
    heap_kinds: Mutex<HashMap<DescriptorHeapId, DescriptorKind>>,
    writes: Mutex<Vec<(DescriptorHeapId, u32, Descriptor)>>,
    flushes: Mutex<Vec<DescriptorRange>>,
    fail_write: Mutex<Option<GpuError>>,
}

impl SamplerTestHost {
    fn new(
        extended_samplers: bool,
        sampler_reduction: bool,
        sampler_custom_border_colors: bool,
    ) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.extended_samplers = extended_samplers;
        features.sampler_reduction = sampler_reduction;
        features.sampler_custom_border_colors = sampler_custom_border_colors;
        features.max_custom_border_colors = if sampler_custom_border_colors { 16 } else { 0 };
        Self {
            inner,
            features,
            heap_kinds: Mutex::new(HashMap::new()),
            writes: Mutex::new(Vec::new()),
            flushes: Mutex::new(Vec::new()),
            fail_write: Mutex::new(None),
        }
    }

    fn set_fail_write(&self, error: Option<GpuError>) {
        *self.fail_write.lock().unwrap() = error;
    }

    fn descriptor_flushes(&self, heap: DescriptorHeapId) -> GpuResult<u32> {
        self.inner.descriptor_flushes(heap)
    }
}

impl HostGpu for SamplerTestHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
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

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let id = self.inner.create_descriptor_heap(desc)?;
        self.heap_kinds.lock().unwrap().insert(id, desc.kind);
        Ok(id)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.heap_kinds.lock().unwrap().remove(&heap);
        self.inner.destroy_descriptor_heap(heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let is_sampler_heap =
            self.heap_kinds.lock().unwrap().get(&heap).copied() == Some(DescriptorKind::Sampler);
        for (index, descriptor) in descriptors.iter().enumerate() {
            let slot = first
                .checked_add(index as u32)
                .ok_or(GpuError::OutOfRange)?;
            self.writes.lock().unwrap().push((heap, slot, *descriptor));
        }
        for descriptor in descriptors {
            match descriptor {
                Descriptor::Sampler(_) => {
                    if !is_sampler_heap {
                        return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                    }
                }
                Descriptor::SamplerEx(ex) => {
                    if !is_sampler_heap {
                        return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                    }
                    if !self.features.extended_samplers {
                        return Err(GpuError::Unsupported("extended samplers"));
                    }
                    if ex.reduction != SamplerReduction::WeightedAverage
                        && !self.features.sampler_reduction
                    {
                        return Err(GpuError::Unsupported("sampler reduction"));
                    }
                    if matches!(ex.border.canonical(), SamplerBorder::CustomFloat(_))
                        && !self.features.sampler_custom_border_colors
                    {
                        return Err(GpuError::Unsupported("custom border colors"));
                    }
                }
                Descriptor::Buffer(_) | Descriptor::Texture(_) | Descriptor::StorageTexture(_) => {
                    if is_sampler_heap {
                        return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                    }
                }
                _ => {
                    if is_sampler_heap {
                        return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
                    }
                }
            }
        }
        if let Some(error) = *self.fail_write.lock().unwrap() {
            return Err(error);
        }
        Ok(())
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.flushes.lock().unwrap().push(range);
        self.inner.descriptors_written(range);
    }
}

fn resource_host_dyn(host: &Arc<ResourceTestHost>) -> Arc<dyn HostGpu> {
    let cloned: Arc<ResourceTestHost> = Arc::clone(host);
    let dyn_host: Arc<dyn HostGpu> = cloned;
    dyn_host
}

fn sampler_host_dyn(host: &Arc<SamplerTestHost>) -> Arc<dyn HostGpu> {
    let cloned: Arc<SamplerTestHost> = Arc::clone(host);
    let dyn_host: Arc<dyn HostGpu> = cloned;
    dyn_host
}

// ---------------------------------------------------------------------------
// Test 1: sampler DESC2 layout, constants, conversions, barrier layout mapping
// ---------------------------------------------------------------------------

#[test]
fn sampler_desc2_layout_flags_and_conversion() {
    assert_eq!(size_of::<D3D12_SAMPLER_DESC2>(), 56);
    assert_eq!(align_of::<D3D12_SAMPLER_DESC2>(), 4);
    assert_eq!(size_of::<D3D12_SAMPLER_BORDER_COLOR>(), 16);
    assert_eq!(align_of::<D3D12_SAMPLER_BORDER_COLOR>(), 4);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, filter), 0);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, address_u), 4);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, address_v), 8);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, address_w), 12);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, mip_lod_bias), 16);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, max_anisotropy), 20);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, comparison_func), 24);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, border_color), 28);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, min_lod), 44);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, max_lod), 48);
    assert_eq!(offset_of!(D3D12_SAMPLER_DESC2, flags), 52);

    assert_eq!(D3D12_SAMPLER_FLAG_NONE, 0);
    assert_eq!(D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR, 0x1);
    assert_eq!(D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES, 0x2);
    assert_eq!(D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, 2);
    assert_eq!(D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE, 3);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, 0x10);
    assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, 0x20);
    assert_eq!(D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY, 0x40);
    assert_eq!(D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, 0x80);
    assert_eq!(D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE, 0x100);
    assert_eq!(D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES, 4);

    assert_eq!(D3D12_BARRIER_LAYOUT_UNDEFINED, 0xffff_ffff);
    assert_eq!(D3D12_BARRIER_LAYOUT_COMMON, 0);
    assert_eq!(D3D12_BARRIER_LAYOUT_PRESENT, 0);
    assert_eq!(D3D12_BARRIER_LAYOUT_GENERIC_READ, 1);
    assert_eq!(D3D12_BARRIER_LAYOUT_RENDER_TARGET, 2);
    assert_eq!(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, 3);
    assert_eq!(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, 4);
    assert_eq!(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, 5);
    assert_eq!(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, 6);
    assert_eq!(D3D12_BARRIER_LAYOUT_COPY_SOURCE, 7);
    assert_eq!(D3D12_BARRIER_LAYOUT_COPY_DEST, 8);
    assert_eq!(D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE, 9);
    assert_eq!(D3D12_BARRIER_LAYOUT_RESOLVE_DEST, 10);
    assert_eq!(D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE, 11);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ, 12);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE, 13);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ, 14);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE, 15);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ, 16);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE, 17);
    assert_eq!(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON, 18);
    assert_eq!(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON, 24);
    assert_eq!(D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON, 30);

    // Standard linear sampler matches the legacy conversion exactly.
    let desc2 = valid_sampler_desc2();
    let ex = d3d12_sampler_desc2_to_gantry(&desc2).expect("valid sampler desc2");
    let legacy = D3D12_SAMPLER_DESC {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: -0.5,
        max_anisotropy: 4,
        comparison_func: 8,
        border_color: [0.0, 0.0, 0.0, 0.0],
        min_lod: 0.0,
        max_lod: 8.0,
    };
    assert_eq!(ex.to_legacy(), Some(d3d12_sampler_to_gantry(&legacy)));
    assert_eq!(ex.min_filter, Filter::Linear);
    assert_eq!(ex.mag_filter, Filter::Linear);
    assert_eq!(ex.mip_filter, Filter::Linear);
    assert_eq!(ex.reduction, SamplerReduction::WeightedAverage);
    assert_eq!(ex.address_u, AddressMode::Wrap);
    // Non-anisotropic filters normalize MaxAnisotropy to 1 in both conversions.
    assert_eq!(ex.max_anisotropy, 1);
    assert_eq!(d3d12_sampler_to_gantry(&legacy).max_anisotropy, 1);
    assert_eq!(ex.mip_lod_bias, -0.5);
    assert_eq!(ex.border, SamplerBorder::TransparentBlack);

    // Public D3D12 semantics: MaxAnisotropy only applies to anisotropic filters.
    // Every non-anisotropic family normalizes the guest field to 1.
    for filter in [0x15u32, 0x80, 0x95, 0x100, 0x115, 0x180, 0x195] {
        let non_aniso = D3D12_SAMPLER_DESC2 {
            filter,
            max_anisotropy: 16,
            ..D3D12_SAMPLER_DESC2::default()
        };
        let ex = d3d12_sampler_desc2_to_gantry(&non_aniso)
            .unwrap_or_else(|| panic!("non-anisotropic filter {filter:#x} must convert"));
        assert_eq!(ex.max_anisotropy, 1, "filter {filter:#x}");
        assert!(ex.to_legacy().is_none() || ex.to_legacy().unwrap().max_anisotropy == 1);
        let legacy = D3D12_SAMPLER_DESC {
            filter,
            max_anisotropy: 16,
            ..D3D12_SAMPLER_DESC::default()
        };
        assert_eq!(
            d3d12_sampler_to_gantry(&legacy).max_anisotropy,
            1,
            "legacy filter {filter:#x}"
        );
    }
    // "Regardless of the guest field": out-of-range values on non-anisotropic filters are ignored.
    for max_anisotropy in [0u32, 17, 255] {
        let non_aniso = D3D12_SAMPLER_DESC2 {
            filter: 0x15,
            max_anisotropy,
            ..D3D12_SAMPLER_DESC2::default()
        };
        let ex = d3d12_sampler_desc2_to_gantry(&non_aniso)
            .expect("non-anisotropic filter ignores MaxAnisotropy");
        assert_eq!(ex.max_anisotropy, 1);
    }
    // Anisotropic filters preserve the guest value and agree with the legacy slot-22 helper.
    for (filter, max_aniso, comparison_func, expected_compare) in [
        (0x55u32, 8u32, 8u32, None),
        (0xd5, 16, 4, Some(CompareOp::LessEqual)),
    ] {
        let aniso = D3D12_SAMPLER_DESC2 {
            filter,
            max_anisotropy: max_aniso,
            comparison_func,
            ..D3D12_SAMPLER_DESC2::default()
        };
        let ex = d3d12_sampler_desc2_to_gantry(&aniso).expect("valid anisotropic sampler");
        assert_eq!(ex.max_anisotropy, max_aniso);
        assert_eq!(ex.compare, expected_compare);
        let legacy = D3D12_SAMPLER_DESC {
            filter,
            max_anisotropy: max_aniso,
            comparison_func,
            ..D3D12_SAMPLER_DESC::default()
        };
        assert_eq!(d3d12_sampler_to_gantry(&legacy).max_anisotropy, max_aniso);
        assert_eq!(ex.to_legacy(), Some(d3d12_sampler_to_gantry(&legacy)));
    }

    // Comparison filter 0x80 + comparison func 4 -> LessEqual.
    let comparison = D3D12_SAMPLER_DESC2 {
        filter: 0x80,
        comparison_func: 4,
        ..D3D12_SAMPLER_DESC2::default()
    };
    let ex = d3d12_sampler_desc2_to_gantry(&comparison).expect("comparison sampler");
    assert_eq!(ex.compare, Some(CompareOp::LessEqual));
    assert_eq!(ex.min_filter, Filter::Nearest);
    assert_eq!(ex.mag_filter, Filter::Nearest);
    assert_eq!(ex.mip_filter, Filter::Nearest);

    // Minimum / maximum reduction filters.
    let min_filter = D3D12_SAMPLER_DESC2 {
        filter: 0x100,
        comparison_func: 0, // ignored outside comparison reduction
        ..D3D12_SAMPLER_DESC2::default()
    };
    let ex = d3d12_sampler_desc2_to_gantry(&min_filter).expect("minimum sampler");
    assert_eq!(ex.reduction, SamplerReduction::Min);
    assert_eq!(ex.compare, None);
    let max_filter = D3D12_SAMPLER_DESC2 {
        filter: 0x1d5,
        max_anisotropy: 12,
        ..D3D12_SAMPLER_DESC2::default()
    };
    let ex = d3d12_sampler_desc2_to_gantry(&max_filter).expect("maximum aniso sampler");
    assert_eq!(ex.reduction, SamplerReduction::Max);
    assert_eq!(ex.max_anisotropy, 12);
    assert_eq!(ex.min_filter, Filter::Linear);
    assert_eq!(ex.mag_filter, Filter::Linear);
    assert_eq!(ex.mip_filter, Filter::Linear);

    // Separate min/mag filter 0x05 -> min point, mag linear, mip linear.
    let split_filter = D3D12_SAMPLER_DESC2 {
        filter: 0x05,
        ..D3D12_SAMPLER_DESC2::default()
    };
    let ex = d3d12_sampler_desc2_to_gantry(&split_filter).expect("split filter sampler");
    assert_eq!(ex.min_filter, Filter::Nearest);
    assert_eq!(ex.mag_filter, Filter::Linear);
    assert_eq!(ex.mip_filter, Filter::Linear);

    // Address modes 1..=5 map accurately.
    for (mode, expected) in [
        (1, AddressMode::Wrap),
        (2, AddressMode::Mirror),
        (3, AddressMode::Clamp),
        (4, AddressMode::Border),
        (5, AddressMode::MirrorOnce),
    ] {
        let desc = D3D12_SAMPLER_DESC2 {
            address_u: mode,
            address_v: mode,
            address_w: mode,
            ..D3D12_SAMPLER_DESC2::default()
        };
        let ex = d3d12_sampler_desc2_to_gantry(&desc).expect("address mode sampler");
        assert_eq!(ex.address_u, expected);
        assert_eq!(ex.address_v, expected);
        assert_eq!(ex.address_w, expected);
    }

    // Built-in border colors canonicalize; custom finite floats preserve bits.
    for (floats, expected_border) in [
        ([0.0, 0.0, 0.0, 0.0], SamplerBorder::TransparentBlack),
        ([0.0, 0.0, 0.0, 1.0], SamplerBorder::OpaqueBlack),
        ([1.0, 1.0, 1.0, 1.0], SamplerBorder::OpaqueWhite),
    ] {
        let desc = D3D12_SAMPLER_DESC2 {
            border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats(floats),
            ..D3D12_SAMPLER_DESC2::default()
        };
        let ex = d3d12_sampler_desc2_to_gantry(&desc).expect("built-in border color");
        assert_eq!(ex.border, expected_border);
    }
    let custom_floats = [0.25, 0.5, 0.75, 1.0];
    let custom = D3D12_SAMPLER_DESC2 {
        border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats(custom_floats),
        ..D3D12_SAMPLER_DESC2::default()
    };
    let ex = d3d12_sampler_desc2_to_gantry(&custom).expect("custom border color");
    assert_eq!(ex.border, SamplerBorder::custom_float(custom_floats));
    assert!(ex.to_legacy().is_none());

    // Unsupported flags, invalid fields, and unrepresentable descriptors return None.
    for flags in [
        D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
        D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
        D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR | D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
        0x4,
    ] {
        let desc = D3D12_SAMPLER_DESC2 {
            flags,
            ..D3D12_SAMPLER_DESC2::default()
        };
        assert_eq!(d3d12_sampler_desc2_to_gantry(&desc), None);
    }
    for invalid in [
        D3D12_SAMPLER_DESC2 {
            address_u: 0,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            address_v: 6,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            address_w: 0,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x2,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x8,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x20,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x200,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x40,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x44,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x50,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x55,
            max_anisotropy: 0,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x55,
            max_anisotropy: 17,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            mip_lod_bias: f32::NAN,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            min_lod: f32::INFINITY,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            max_lod: f32::NAN,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            min_lod: 5.0,
            max_lod: 1.0,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([0.0, f32::INFINITY, 0.0, 0.0]),
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x80,
            comparison_func: 0,
            ..D3D12_SAMPLER_DESC2::default()
        },
        D3D12_SAMPLER_DESC2 {
            filter: 0x80,
            comparison_func: 9,
            ..D3D12_SAMPLER_DESC2::default()
        },
    ] {
        assert_eq!(d3d12_sampler_desc2_to_gantry(&invalid), None);
    }

    // Barrier layout mapping table.
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_UNDEFINED),
        Some(ResourceState::Undefined)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_COMMON),
        Some(ResourceState::Common)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_PRESENT),
        Some(ResourceState::Common)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_GENERIC_READ),
        Some(ResourceState::ShaderResource)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
        Some(ResourceState::RenderTarget)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
        Some(ResourceState::UnorderedAccess)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE),
        Some(ResourceState::DepthStencilWrite)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ),
        Some(ResourceState::DepthStencilRead)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
        Some(ResourceState::ShaderResource)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_COPY_SOURCE),
        Some(ResourceState::CopySource)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_COPY_DEST),
        Some(ResourceState::CopyDest)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE),
        Some(ResourceState::CopySource)
    );
    assert_eq!(
        d3d12_barrier_layout_to_gantry(D3D12_BARRIER_LAYOUT_RESOLVE_DEST),
        Some(ResourceState::CopyDest)
    );
    for unsupported in 11..=30u32 {
        assert_eq!(d3d12_barrier_layout_to_gantry(unsupported), None);
    }
    assert_eq!(d3d12_barrier_layout_to_gantry(0x1234), None);
}

// ---------------------------------------------------------------------------
// Test 2: Windows public CreateReservedResource2 sparse success and lifecycle
// ---------------------------------------------------------------------------

#[test]
fn create_reserved_resource2_windows_sparse_success_and_lifecycle() {
    let host = Arc::new(ResourceTestHost::new(true));
    let host_dyn = resource_host_dyn(&host);

    let buffer_out = with_windows_device(host_dyn, |dev_ptr, _| {
        assert_eq!(check_tiled_tier(dev_ptr), 1);
        let desc = valid_buffer_desc();
        let mut out = 0x1234usize as *mut c_void;
        let hr = call_windows_reserved2(
            dev_ptr,
            &desc,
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
        assert_ne!(out, 0x1234usize as *mut c_void);
        out
    });

    // Inspect host recordings after the device context is gone; the resource remains live.
    {
        let reserved = host.created_reserved_buffers.lock().unwrap().clone();
        assert_eq!(reserved, vec![expected_buffer_desc()]);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert!(host.address_calls.load(Ordering::Relaxed) >= 1);
    }
    assert_eq!(resource_desc(buffer_out), valid_buffer_desc());
    let gpu_va = resource_gpu_va(buffer_out);
    assert_ne!(gpu_va, 0);
    assert_eq!(resource_ref_count(buffer_out), 1);

    // Reserved GetHeapProperties returns E_INVALIDARG without writing either output.
    let sentinel_props = D3D12_HEAP_PROPERTIES {
        ty: 0xABCD,
        cpu_page_property: 0x1111,
        memory_pool_preference: 0x2222,
        creation_node_mask: 0x3333,
        visible_node_mask: 0x4444,
    };
    let mut hp = sentinel_props;
    let mut hf = 0xABCD_1234u32;
    assert_eq!(
        resource_heap_properties(buffer_out, &mut hp, &mut hf),
        E_INVALIDARG
    );
    assert_eq!(hp, sentinel_props);
    assert_eq!(hf, 0xABCD_1234);

    for iid in [
        IID_ID3D12RESOURCE,
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
    ] {
        let mut qi: *mut c_void = std::ptr::null_mut();
        assert_eq!(com_qi(buffer_out, &iid, &mut qi), S_OK);
        assert_eq!(qi, buffer_out);
        assert_eq!(resource_ref_count(buffer_out), 2);
        assert_eq!(unsafe { com_release(qi) }, 1);
        assert_eq!(resource_ref_count(buffer_out), 1);
    }
    for iid in [bogus_guid(), IID_ID3D12HEAP] {
        let mut qi = 0x5678usize as *mut c_void;
        assert_eq!(com_qi(buffer_out, &iid, &mut qi), E_NOINTERFACE);
        assert!(qi.is_null());
        assert_eq!(resource_ref_count(buffer_out), 1);
    }
    assert_eq!(unsafe { com_release(buffer_out) }, 0);
    assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
    assert!(host.destroyed_textures.lock().unwrap().is_empty());

    // Raw widened field call for a reserved 2D texture with RENDER_TARGET layout.
    let tex_host = Arc::new(ResourceTestHost::new(true));
    let tex_host_dyn = resource_host_dyn(&tex_host);
    let texture_out = with_windows_device(tex_host_dyn, |dev_ptr, _| {
        let desc = valid_reserved_texture_desc();
        let mut out = 0x2222usize as *mut c_void;
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hr = unsafe {
            ((*dev.vtbl).create_reserved_resource2)(
                dev_ptr,
                (&desc as *const D3D12_RESOURCE_DESC) as usize,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                0,
                0,
                0,
                0,
                (&IID_ID3D12RESOURCE as *const GUID) as usize,
                (&mut out as *mut *mut c_void) as usize,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    });
    {
        let reserved = tex_host.created_reserved_textures.lock().unwrap().clone();
        assert_eq!(
            reserved,
            vec![expected_texture_desc(ResourceState::RenderTarget)]
        );
        assert!(tex_host.created_textures.lock().unwrap().is_empty());
    }
    assert_eq!(resource_desc(texture_out), valid_reserved_texture_desc());
    assert_eq!(resource_gpu_va(texture_out), 0);
    let mut hp = sentinel_props;
    let mut hf = 0x5555_AAAAu32;
    assert_eq!(
        resource_heap_properties(texture_out, &mut hp, &mut hf),
        E_INVALIDARG
    );
    assert_eq!(hp, sentinel_props);
    assert_eq!(hf, 0x5555_AAAA);
    let mut qi: *mut c_void = std::ptr::null_mut();
    assert_eq!(com_qi(texture_out, &IID_IUNKNOWN, &mut qi), S_OK);
    assert_eq!(qi, texture_out);
    assert_eq!(resource_ref_count(texture_out), 2);
    assert_eq!(unsafe { com_release(qi) }, 1);
    assert_eq!(unsafe { com_release(texture_out) }, 0);
    assert_eq!(tex_host.destroyed_textures.lock().unwrap().len(), 1);

    // Non-sparse host reports tiled tier 0 (MockHost and ResourceTestHost both).
    let non_sparse = Arc::new(ResourceTestHost::new(false));
    let non_sparse_dyn = resource_host_dyn(&non_sparse);
    with_windows_device(non_sparse_dyn, |dev_ptr, _| {
        assert_eq!(check_tiled_tier(dev_ptr), 0);
    });
    with_windows_device(Arc::new(MockHost::new()), |dev_ptr, _| {
        assert_eq!(check_tiled_tier(dev_ptr), 0);
    });

    // Ordinary create hooks remain independently injectable on the recording test host.
    let injected = ResourceTestHost::new(true);
    injected.set_fail_create_buffer(Some(GpuError::OutOfMemory));
    injected.set_fail_create_texture(Some(GpuError::OutOfMemory));
    assert_eq!(
        injected.create_buffer(&expected_buffer_desc()),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(
        injected.create_texture(&expected_texture_desc(ResourceState::Common)),
        Err(GpuError::OutOfMemory)
    );
}

// ---------------------------------------------------------------------------
// Test 3: Windows public CreateReservedResource2 validation and output contract
// ---------------------------------------------------------------------------

#[test]
fn create_reserved_resource2_validation_errors_and_output_contract() {
    let host = Arc::new(ResourceTestHost::new(true));
    let host_dyn = resource_host_dyn(&host);
    with_windows_device(host_dyn, |dev_ptr, _| {
        let f = slot_fn!(dev_ptr, 78usize, CreateReservedResource2Fn);
        let desc = valid_buffer_desc();
        let tex = valid_reserved_texture_desc();

        // Misaligned non-null ppvResource -> E_INVALIDARG and no bytes written.
        let mut guard = [0x5Au8; 24];
        let base = guard.as_mut_ptr();
        let offset = (8 - (base as usize % 8)) % 8;
        let misaligned_ppv = unsafe { base.add(offset + 1) } as *mut *mut c_void;
        let hr = call_windows_reserved2(
            dev_ptr,
            &desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            misaligned_ppv,
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(guard.iter().all(|&b| b == 0x5A));

        // Null/inactive this with sentinel pointer args: no dereference, output zeroed.
        let mut out = 0x7777usize as *mut c_void;
        let sentinel_desc = 0x1usize as *const D3D12_RESOURCE_DESC;
        let sentinel_clear = 0x2usize as *const c_void;
        let sentinel_session = 0x3usize as *mut c_void;
        let sentinel_castable = 0x4usize as *const DXGI_FORMAT;
        let sentinel_riid = 0x5usize as *const GUID;
        let hr = unsafe {
            f(
                std::ptr::null_mut(),
                sentinel_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                sentinel_clear,
                sentinel_session,
                1,
                sentinel_castable,
                sentinel_riid,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        out = 0x7778usize as *mut c_void;
        let hr = unsafe {
            f(
                0x1000usize as *mut c_void,
                sentinel_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                sentinel_clear,
                sentinel_session,
                1,
                sentinel_castable,
                sentinel_riid,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());

        // Null pDesc with valid out -> E_INVALIDARG and out zeroed; with null out too.
        out = 0x7779usize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                std::ptr::null(),
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                std::ptr::null(),
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );

        // Capability probe (null ppvResource): S_FALSE with no host allocation; invalid desc fails.
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );
        let mut zero_width = desc;
        zero_width.width = 0;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &zero_width,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            ),
            E_INVALIDARG
        );

        // Buffer validation errors.
        out = 0x8888usize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                0x1usize as *const c_void,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        for layout in [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
        ] {
            out = 0x8889usize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &desc,
                    layout,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_INVALIDARG
            );
            assert!(out.is_null());
        }
        for mutated in [
            {
                let mut d = desc;
                d.width = 0;
                d
            },
            {
                let mut d = desc;
                d.height = 2;
                d
            },
            {
                let mut d = desc;
                d.depth_or_array_size = 2;
                d
            },
            {
                let mut d = desc;
                d.mip_levels = 2;
                d
            },
            {
                let mut d = desc;
                d.format = DXGI_FORMAT_R8G8B8A8_UNORM;
                d
            },
            {
                let mut d = desc;
                d.sample_desc.count = 2;
                d
            },
            {
                let mut d = desc;
                d.sample_desc.quality = 1;
                d
            },
            {
                let mut d = desc;
                d.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
                d
            },
            {
                let mut d = desc;
                d.alignment = 0x1000;
                d
            },
            {
                let mut d = desc;
                d.dimension = D3D12_RESOURCE_DIMENSION_UNKNOWN;
                d
            },
            {
                let mut d = desc;
                d.dimension = 5;
                d
            },
        ] {
            out = 0x888Ausize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &mutated,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_INVALIDARG
            );
            assert!(out.is_null());
        }
        for flag in [
            D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY,
            D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        ] {
            let mut d = desc;
            d.flags = flag;
            out = 0x888Busize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &d,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());
        }
        let mut unknown_flags = desc;
        unknown_flags.flags = 0x200;
        out = 0x888Cusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &unknown_flags,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Observed Xbox console-only resource flags are not accepted by the Windows slot-78
        // reserved-resource validator, which keeps its public-only mask.
        for flags in [0x0030_0000u32, 0x0030_0005] {
            let mut console_flags = desc;
            console_flags.flags = flags;
            out = 0x888Cusize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &console_flags,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_INVALIDARG
            );
            assert!(out.is_null());
        }
        let mut console_tex = tex;
        console_tex.flags = 0x0030_0000;
        out = 0x888Dusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &console_tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert!(host.created_reserved_buffers.lock().unwrap().is_empty());
        assert!(host.created_reserved_textures.lock().unwrap().is_empty());

        // Texture validation errors and layout classes.
        for mutated in [
            {
                let mut d = tex;
                d.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
                d
            },
            {
                let mut d = tex;
                d.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                d
            },
            {
                let mut d = tex;
                d.width = 0;
                d
            },
            {
                let mut d = tex;
                d.height = 0;
                d
            },
            {
                let mut d = tex;
                d.width = u64::from(u32::MAX) + 1;
                d
            },
            {
                let mut d = tex;
                d.depth_or_array_size = 0;
                d
            },
            {
                let mut d = tex;
                d.format = DXGI_FORMAT_UNKNOWN;
                d
            },
            {
                let mut d = tex;
                d.format = 0xFFFF;
                d
            },
            {
                let mut d = tex;
                d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
                d.height = 2;
                d
            },
            {
                let mut d = tex;
                d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                d.height = 0;
                d
            },
        ] {
            out = 0x9999usize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &mutated,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_INVALIDARG
            );
            assert!(out.is_null());
        }
        for unsupported_layout in [
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON,
        ] {
            out = 0x999Ausize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &tex,
                    unsupported_layout,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());
        }
        out = 0x999Busize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &tex,
                0x1234,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        // Texture accepts a non-null opaque clear pointer without dereferencing it.
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                0x1usize as *const c_void,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );

        // Protected session and relaxed-castable-format rules.
        out = 0xAAAAusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                0x1usize as *mut c_void,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_NOTIMPL
        );
        assert!(out.is_null());
        out = 0xAAABusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        out = 0xAAACusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                0x1usize as *const DXGI_FORMAT,
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_NOTIMPL
        );
        assert!(out.is_null());
        out = 0xAAADusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                u32::MAX,
                0x1usize as *const DXGI_FORMAT,
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_NOTIMPL
        );
        assert!(out.is_null());

        // Count 0 ignores a non-null pCastableFormats sentinel pointer and succeeds.
        let mut ok_count_zero = std::ptr::null_mut();
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                0x1usize as *const DXGI_FORMAT,
                &IID_ID3D12RESOURCE,
                &mut ok_count_zero,
            ),
            S_OK
        );
        assert!(!ok_count_zero.is_null());
        assert_eq!(unsafe { com_release(ok_count_zero) }, 0);

        // Misaligned pDesc and riid pointers are read with read_unaligned.
        let mut desc_storage = [0u8; 64];
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&desc as *const D3D12_RESOURCE_DESC).cast::<u8>(),
                size_of::<D3D12_RESOURCE_DESC>(),
            )
        };
        desc_storage[1..1 + size_of::<D3D12_RESOURCE_DESC>()].copy_from_slice(desc_bytes);
        let misaligned_desc = unsafe { desc_storage.as_ptr().add(1) }.cast::<D3D12_RESOURCE_DESC>();
        let mut misaligned_out = std::ptr::null_mut();
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                misaligned_desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut misaligned_out,
            ),
            S_OK
        );
        assert!(!misaligned_out.is_null());
        assert_eq!(resource_desc(misaligned_out), desc);
        assert_eq!(unsafe { com_release(misaligned_out) }, 0);

        let mut riid_storage = [0u8; 24];
        riid_storage[1..17].copy_from_slice(&guid_to_bytes(&IID_ID3D12RESOURCE));
        let misaligned_riid = unsafe { riid_storage.as_ptr().add(1) }.cast::<GUID>();
        let mut misaligned_riid_out = std::ptr::null_mut();
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                misaligned_riid,
                &mut misaligned_riid_out,
            ),
            S_OK
        );
        assert!(!misaligned_riid_out.is_null());
        assert_eq!(unsafe { com_release(misaligned_riid_out) }, 0);

        // Null riid -> raw resource pointer; unsupported riid -> E_NOINTERFACE and no leak.
        let mut raw_out = std::ptr::null_mut();
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut raw_out,
            ),
            S_OK
        );
        assert!(!raw_out.is_null());
        assert_eq!(resource_desc(raw_out), desc);
        assert_eq!(unsafe { com_release(raw_out) }, 0);

        let created_before = host.created_reserved_buffers.lock().unwrap().len();
        let destroyed_before = host.destroyed_buffers.lock().unwrap().len();
        for iid in [bogus_guid(), IID_ID3D12HEAP] {
            let mut bad_out = 0xBBBBusize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &iid,
                    &mut bad_out,
                ),
                E_NOINTERFACE
            );
            assert!(bad_out.is_null());
        }
        assert_eq!(
            host.created_reserved_buffers.lock().unwrap().len(),
            created_before + 2
        );
        assert_eq!(
            host.destroyed_buffers.lock().unwrap().len(),
            destroyed_before + 2
        );
    });

    // Non-sparse host: default honest E_NOTIMPL, no allocation, tier 0.
    let non_sparse = Arc::new(ResourceTestHost::new(false));
    let non_sparse_dyn = resource_host_dyn(&non_sparse);
    with_windows_device(non_sparse_dyn, |dev_ptr, _| {
        let desc = valid_buffer_desc();
        let mut out = 0xCCCCusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_NOTIMPL
        );
        assert!(out.is_null());
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            ),
            E_NOTIMPL
        );
        assert_eq!(check_tiled_tier(dev_ptr), 0);
    });
    assert!(
        non_sparse
            .created_reserved_buffers
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(non_sparse.destroyed_buffers.lock().unwrap().is_empty());

    // Host create error mapping for buffer and texture reserved paths.
    for (error, expected_hr) in [
        (GpuError::OutOfMemory, E_OUTOFMEMORY),
        (GpuError::Unsupported("no sparse"), E_NOTIMPL),
        (GpuError::InvalidArgument("bad"), E_INVALIDARG),
        (GpuError::OutOfRange, E_INVALIDARG),
        (GpuError::DeviceLost, E_FAIL),
    ] {
        let error_host = Arc::new(ResourceTestHost::new(true));
        error_host.set_fail_create_reserved_buffer(Some(error));
        let error_host_dyn = resource_host_dyn(&error_host);
        with_windows_device(error_host_dyn, |dev_ptr, _| {
            let desc = valid_buffer_desc();
            let mut out = 0xDDDDusize as *mut c_void;
            assert_eq!(
                call_windows_reserved2(
                    dev_ptr,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                ),
                expected_hr
            );
            assert!(out.is_null());
        });
        assert_eq!(error_host.created_reserved_buffers.lock().unwrap().len(), 1);
        assert!(error_host.destroyed_buffers.lock().unwrap().is_empty());
    }
    let error_tex_host = Arc::new(ResourceTestHost::new(true));
    error_tex_host.set_fail_create_reserved_texture(Some(GpuError::OutOfMemory));
    let error_tex_host_dyn = resource_host_dyn(&error_tex_host);
    with_windows_device(error_tex_host_dyn, |dev_ptr, _| {
        let tex = valid_reserved_texture_desc();
        let mut out = 0xEEEEusize as *mut c_void;
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                &tex,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_OUTOFMEMORY
        );
        assert!(out.is_null());
    });
    assert_eq!(
        error_tex_host
            .created_reserved_textures
            .lock()
            .unwrap()
            .len(),
        1
    );
    assert!(error_tex_host.destroyed_textures.lock().unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// Test 4: Windows public CreateSampler2 success and descriptor writes
// ---------------------------------------------------------------------------

#[test]
fn create_sampler2_windows_success_descriptor_write() {
    let host = Arc::new(SamplerTestHost::new(false, false, false));
    let host_dyn = sampler_host_dyn(&host);
    with_windows_device(host_dyn, |dev_ptr, _| {
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let heap_ptr = create_descriptor_heap(dev_ptr, &heap_desc);
        let start = heap_cpu_handle(heap_ptr);
        let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + DESCRIPTOR_HANDLE_INCREMENT,
        };
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let Some(resolved) = dev.state.descriptors.resolve_cpu_handle(start) else {
            panic!("CPU heap handle must resolve to a live heap slot");
        };
        assert_eq!(resolved.slot, 0);
        let heap_id = resolved.heap_id;
        let heap_entry = dev.state.descriptors.get(heap_id).expect("heap registered");
        let host_heap = heap_entry
            .host_heap_id()
            .expect("sampler heap has host heap");
        assert!(matches!(
            heap_entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Empty
        ));
        assert!(matches!(
            heap_entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Empty
        ));

        let desc2 = valid_sampler_desc2();
        call_windows_sampler2(dev_ptr, &desc2, slot1);
        let expected_legacy = D3D12_SAMPLER_DESC {
            filter: 0x15,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: -0.5,
            max_anisotropy: 4,
            comparison_func: 8,
            border_color: [0.0, 0.0, 0.0, 0.0],
            min_lod: 0.0,
            max_lod: 8.0,
        };
        let expected = d3d12_sampler_to_gantry(&expected_legacy);
        assert_eq!(expected.max_anisotropy, 1);
        {
            let slots = heap_entry.slots.read().unwrap();
            assert!(matches!(slots[0], CpuDescriptorSlot::Empty));
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("unexpected slot content: {other:?}"),
            }
        }
        {
            let writes = host.writes.lock().unwrap().clone();
            assert_eq!(writes.len(), 1);
            assert_eq!(writes[0].0, host_heap);
            assert_eq!(writes[0].1, 1);
            assert_eq!(writes[0].2, Descriptor::Sampler(expected));
        }
        {
            let flushes = host.flushes.lock().unwrap().clone();
            assert_eq!(flushes, vec![DescriptorRange::new(host_heap, 1, 1)]);
        }
        assert_eq!(host.descriptor_flushes(host_heap), Ok(1));

        // Comparison, border, mip and LOD fields round-trip through the second write path.
        let compare_desc = D3D12_SAMPLER_DESC2 {
            filter: 0x80,
            address_u: 4,
            address_v: 4,
            address_w: 4,
            mip_lod_bias: 0.25,
            max_anisotropy: 1,
            comparison_func: 4,
            border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([1.0, 1.0, 1.0, 1.0]),
            min_lod: 1.0,
            max_lod: 3.5,
            flags: D3D12_SAMPLER_FLAG_NONE,
        };
        call_windows_sampler2(dev_ptr, &compare_desc, slot1);
        let expected_compare = d3d12_sampler_desc2_to_gantry(&compare_desc)
            .expect("comparison desc2")
            .to_legacy()
            .expect("legacy-compatible comparison sampler");
        {
            let slots = heap_entry.slots.read().unwrap();
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected_compare);
                    assert_eq!(actual.compare, Some(CompareOp::LessEqual));
                    assert_eq!(
                        actual.border_color,
                        gantry_host_api::descriptor::BorderColor::OpaqueWhite
                    );
                    assert_eq!(actual.mip_lod_bias, 0.25);
                    assert_eq!(actual.min_lod, 1.0);
                    assert_eq!(actual.max_lod, 3.5);
                }
                other => panic!("unexpected slot content: {other:?}"),
            }
        }
        assert_eq!(host.writes.lock().unwrap().len(), 2);
        assert_eq!(host.flushes.lock().unwrap().len(), 2);
        assert_eq!(host.descriptor_flushes(host_heap), Ok(2));

        // Raw widened vtable field call returns S_OK and writes the descriptor as well.
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let hr = unsafe {
            ((*dev.vtbl).create_sampler2)(
                dev_ptr,
                (&desc2 as *const D3D12_SAMPLER_DESC2) as usize,
                slot1.ptr,
                0,
                0,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(host.writes.lock().unwrap().len(), 3);
        assert_eq!(host.flushes.lock().unwrap().len(), 3);

        assert_eq!(unsafe { com_release(heap_ptr) }, 0);
    });
}

// ---------------------------------------------------------------------------
// Test 5: extended sampler feature gating
// ---------------------------------------------------------------------------

#[test]
fn create_sampler2_extended_feature_gating() {
    let split_desc = D3D12_SAMPLER_DESC2 {
        filter: 0x05,
        ..D3D12_SAMPLER_DESC2::default()
    };
    let min_desc = D3D12_SAMPLER_DESC2 {
        filter: 0x100,
        ..D3D12_SAMPLER_DESC2::default()
    };
    let custom_floats = [0.25, 0.5, 0.75, 1.0];
    let custom_desc = D3D12_SAMPLER_DESC2 {
        border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats(custom_floats),
        ..D3D12_SAMPLER_DESC2::default()
    };
    let legacy_desc = valid_sampler_desc2();

    struct Case {
        extended: bool,
        reduction: bool,
        custom: bool,
        desc: D3D12_SAMPLER_DESC2,
        expect_written: bool,
        expect_sampler_ex: bool,
    }
    let cases = [
        Case {
            extended: false,
            reduction: false,
            custom: false,
            desc: split_desc,
            expect_written: false,
            expect_sampler_ex: false,
        },
        Case {
            extended: true,
            reduction: false,
            custom: false,
            desc: split_desc,
            expect_written: true,
            expect_sampler_ex: true,
        },
        Case {
            extended: true,
            reduction: false,
            custom: false,
            desc: min_desc,
            expect_written: false,
            expect_sampler_ex: false,
        },
        Case {
            extended: true,
            reduction: true,
            custom: false,
            desc: min_desc,
            expect_written: true,
            expect_sampler_ex: true,
        },
        Case {
            extended: true,
            reduction: true,
            custom: false,
            desc: custom_desc,
            expect_written: false,
            expect_sampler_ex: false,
        },
        Case {
            extended: true,
            reduction: true,
            custom: true,
            desc: custom_desc,
            expect_written: true,
            expect_sampler_ex: true,
        },
        Case {
            extended: true,
            reduction: true,
            custom: true,
            desc: legacy_desc,
            expect_written: true,
            expect_sampler_ex: false,
        },
    ];

    for case in cases {
        let host = Arc::new(SamplerTestHost::new(
            case.extended,
            case.reduction,
            case.custom,
        ));
        let host_dyn = sampler_host_dyn(&host);
        with_windows_device(host_dyn, |dev_ptr, _| {
            let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            };
            let heap_ptr = create_descriptor_heap(dev_ptr, &heap_desc);
            let start = heap_cpu_handle(heap_ptr);
            let dest = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + DESCRIPTOR_HANDLE_INCREMENT,
            };
            call_windows_sampler2(dev_ptr, &case.desc, dest);
            let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
            let resolved = dev.state.descriptors.resolve_cpu_handle(start).unwrap();
            let heap_id = resolved.heap_id;
            let entry = dev.state.descriptors.get(heap_id).unwrap();
            let expected_ex = d3d12_sampler_desc2_to_gantry(&case.desc).unwrap();
            let slots = entry.slots.read().unwrap();
            if case.expect_written {
                assert_eq!(host.writes.lock().unwrap().len(), 1);
                assert_eq!(host.flushes.lock().unwrap().len(), 1);
                let expected_descriptor = if case.expect_sampler_ex {
                    Descriptor::SamplerEx(expected_ex)
                } else {
                    Descriptor::Sampler(expected_ex.to_legacy().unwrap())
                };
                match slots[1] {
                    CpuDescriptorSlot::Shader(actual) => assert_eq!(actual, expected_descriptor),
                    other => panic!("expected written slot, got {other:?}"),
                }
                assert_eq!(host.writes.lock().unwrap()[0].2, expected_descriptor);
            } else {
                assert!(host.writes.lock().unwrap().is_empty());
                assert!(host.flushes.lock().unwrap().is_empty());
                assert!(matches!(slots[1], CpuDescriptorSlot::Empty));
            }
            drop(slots);
            assert_eq!(unsafe { com_release(heap_ptr) }, 0);
        });
    }
}

// ---------------------------------------------------------------------------
// Test 6: Xbox-origin slots 78/79 observed console frame-pacing contract
// ---------------------------------------------------------------------------

#[test]
fn xbox_slots_78_79_observed_frame_pacing_contract() {
    let xbox_host = Arc::new(ResourceTestHost::new(false));
    let xbox_host_dyn = resource_host_dyn(&xbox_host);
    let (slot78_raw, slot79_raw) = with_xbox_device(xbox_host_dyn, |dev_ptr, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        assert_eq!(dev.state.device_origin, DeviceOrigin::Xbox);
        let set_interval = slot_fn!(dev_ptr, 78usize, SetFrameIntervalXFn);
        let schedule_event = slot_fn!(dev_ptr, 79usize, ScheduleFrameEventXFn);

        // Observed shape: output null, nonzero period, small latency, flags zero.
        let hr = unsafe { set_interval(dev_ptr, std::ptr::null(), 16667, 2, 0) };
        assert_eq!(hr, S_OK);
        assert_eq!(
            dev.state.xbox_frame_interval_us.load(Ordering::Relaxed),
            16667
        );
        assert_eq!(dev.state.xbox_frame_latency.load(Ordering::Relaxed), 2);
        // Opaque non-null output pointer is accepted without dereference.
        let hr = unsafe { set_interval(dev_ptr, 0x1000usize as *const c_void, 8333, 1, 0) };
        assert_eq!(hr, S_OK);
        assert_eq!(
            dev.state.xbox_frame_interval_us.load(Ordering::Relaxed),
            8333
        );
        assert_eq!(dev.state.xbox_frame_latency.load(Ordering::Relaxed), 1);
        // Widened vtable field raw call.
        let hr =
            unsafe { ((*dev.vtbl).create_reserved_resource2)(dev_ptr, 0, 16667, 3, 0, 0, 0, 0, 0) };
        assert_eq!(hr, S_OK);
        assert_eq!(
            dev.state.xbox_frame_interval_us.load(Ordering::Relaxed),
            16667
        );
        assert_eq!(dev.state.xbox_frame_latency.load(Ordering::Relaxed), 3);

        // Observed ScheduleFrameEventX shapes: small event words, zero delay/handle/flags.
        assert_eq!(
            unsafe { schedule_event(dev_ptr, 0, 0, std::ptr::null_mut(), 0) },
            S_OK
        );
        assert_eq!(
            unsafe { schedule_event(dev_ptr, 2, 0, std::ptr::null_mut(), 0) },
            S_OK
        );
        // Opaque non-null event handle pointer is accepted without dereference.
        assert_eq!(
            unsafe { schedule_event(dev_ptr, 2, 0, 0x1000usize as *mut c_void, 0) },
            S_OK
        );
        let hr = unsafe { ((*dev.vtbl).create_sampler2)(dev_ptr, 2, 0, 0, 0) };
        assert_eq!(hr, S_OK);
        assert_eq!(dev.state.xbox_frame_event_count.load(Ordering::Relaxed), 4);

        // Invalid null/inactive `this` refuses without dereference.
        assert_eq!(
            unsafe { set_interval(std::ptr::null_mut(), std::ptr::null(), 16667, 2, 0) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { set_interval(0x1000usize as *mut c_void, std::ptr::null(), 16667, 2, 0,) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { schedule_event(std::ptr::null_mut(), 2, 0, std::ptr::null_mut(), 0) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { schedule_event(0x1000usize as *mut c_void, 2, 0, std::ptr::null_mut(), 0,) },
            E_INVALIDARG
        );

        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        (unsafe { *vtbl.add(78) }, unsafe { *vtbl.add(79) })
    });

    // Dedicated Xbox handlers refuse forged calls with a Windows-origin device pointer.
    let windows_host = Arc::new(ResourceTestHost::new(false));
    let windows_host_dyn = resource_host_dyn(&windows_host);
    with_windows_device(windows_host_dyn, |dev_ptr, _| {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        assert_eq!(dev.state.device_origin, DeviceOrigin::Windows);
        let set_interval: SetFrameIntervalXFn = unsafe { transmute(slot78_raw) };
        assert_eq!(
            unsafe { set_interval(dev_ptr, std::ptr::null(), 16667, 2, 0) },
            E_INVALIDARG
        );
        let schedule_event: ScheduleFrameEventXFn = unsafe { transmute(slot79_raw) };
        assert_eq!(
            unsafe { schedule_event(dev_ptr, 2, 0, std::ptr::null_mut(), 0) },
            E_INVALIDARG
        );
        assert_eq!(dev.state.xbox_frame_interval_us.load(Ordering::Relaxed), 0);
        assert_eq!(dev.state.xbox_frame_latency.load(Ordering::Relaxed), 0);
        assert_eq!(dev.state.xbox_frame_event_count.load(Ordering::Relaxed), 0);

        // Windows-origin slots use the public handlers (null pDesc -> E_INVALIDARG).
        let mut out = std::ptr::null_mut();
        assert_eq!(
            call_windows_reserved2(
                dev_ptr,
                std::ptr::null(),
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
        call_windows_sampler2(
            dev_ptr,
            std::ptr::null(),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 },
        );
        assert_eq!(dev.state.xbox_frame_event_count.load(Ordering::Relaxed), 0);
    });
}

// ---------------------------------------------------------------------------
// Test 7: Windows public CreateSampler2 validation and void safety
// ---------------------------------------------------------------------------

#[test]
fn create_sampler2_validation_void_safety() {
    let host = Arc::new(SamplerTestHost::new(true, true, true));
    let host_dyn = sampler_host_dyn(&host);
    with_windows_device(host_dyn, |dev_ptr, _| {
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let heap_ptr = create_descriptor_heap(dev_ptr, &heap_desc);
        let start = heap_cpu_handle(heap_ptr);
        let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + DESCRIPTOR_HANDLE_INCREMENT,
        };
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let resolved = dev.state.descriptors.resolve_cpu_handle(start).unwrap();
        let heap_id = resolved.heap_id;
        let entry = dev.state.descriptors.get(heap_id).unwrap();
        let host_heap = entry.host_heap_id().unwrap();
        let desc2 = valid_sampler_desc2();
        let f = slot_fn!(dev_ptr, 79usize, CreateSampler2Fn);

        // Null/inactive this with sentinel descriptor pointer: no deref, no host writes.
        unsafe {
            f(
                std::ptr::null_mut(),
                0x1usize as *const D3D12_SAMPLER_DESC2,
                slot1,
            )
        };
        unsafe {
            f(
                0x1000usize as *mut c_void,
                0x1usize as *const D3D12_SAMPLER_DESC2,
                slot1,
            )
        };
        assert!(host.writes.lock().unwrap().is_empty());
        assert!(host.flushes.lock().unwrap().is_empty());

        // Invalid destination handles are rejected before reading p_desc.
        let bad_handles = [
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: (999usize << 32) | 0,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + 10 * DESCRIPTOR_HANDLE_INCREMENT,
            },
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + 1 },
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + 16,
            },
        ];
        for bad in bad_handles {
            unsafe { f(dev_ptr, 0x1usize as *const D3D12_SAMPLER_DESC2, bad) };
            assert!(host.writes.lock().unwrap().is_empty());
            assert!(host.flushes.lock().unwrap().is_empty());
            assert!(matches!(
                entry.slots.read().unwrap()[1],
                CpuDescriptorSlot::Empty
            ));
        }

        // Wrong heap types (CBV_SRV_UAV, RTV, DSV) are rejected.
        let cbv_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
        );
        let cbv_handle = heap_cpu_handle(cbv_heap);
        call_windows_sampler2(dev_ptr, &desc2, cbv_handle);
        let rtv_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                node_mask: 0,
            },
        );
        call_windows_sampler2(dev_ptr, &desc2, heap_cpu_handle(rtv_heap));
        let dsv_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                node_mask: 0,
            },
        );
        call_windows_sampler2(dev_ptr, &desc2, heap_cpu_handle(dsv_heap));
        assert!(host.writes.lock().unwrap().is_empty());
        assert!(host.flushes.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(cbv_heap) }, 0);
        assert_eq!(unsafe { com_release(rtv_heap) }, 0);
        assert_eq!(unsafe { com_release(dsv_heap) }, 0);

        // Destroyed/stale heap handle -> registry missing, safe no-op.
        let stale_heap = create_descriptor_heap(dev_ptr, &heap_desc);
        let stale_handle = heap_cpu_handle(stale_heap);
        assert_eq!(unsafe { com_release(stale_heap) }, 0);
        call_windows_sampler2(dev_ptr, &desc2, stale_handle);
        assert!(host.writes.lock().unwrap().is_empty());
        assert!(host.flushes.lock().unwrap().is_empty());

        // Null pDesc with valid handle -> safe no-op.
        call_windows_sampler2(dev_ptr, std::ptr::null(), slot1);
        assert!(host.writes.lock().unwrap().is_empty());
        assert!(host.flushes.lock().unwrap().is_empty());

        // Misaligned pDesc pointer succeeds via read_unaligned.
        let mut desc_storage = [0u8; 64];
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&desc2 as *const D3D12_SAMPLER_DESC2).cast::<u8>(),
                size_of::<D3D12_SAMPLER_DESC2>(),
            )
        };
        desc_storage[1..1 + size_of::<D3D12_SAMPLER_DESC2>()].copy_from_slice(desc_bytes);
        let misaligned_desc = unsafe { desc_storage.as_ptr().add(1) }.cast::<D3D12_SAMPLER_DESC2>();
        call_windows_sampler2(dev_ptr, misaligned_desc, slot1);
        let expected = d3d12_sampler_desc2_to_gantry(&desc2)
            .unwrap()
            .to_legacy()
            .unwrap();
        {
            let slots = entry.slots.read().unwrap();
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("expected written slot, got {other:?}"),
            }
        }
        assert_eq!(host.writes.lock().unwrap().len(), 1);
        assert_eq!(host.flushes.lock().unwrap().len(), 1);
        assert_eq!(host.descriptor_flushes(host_heap), Ok(1));

        // Unsupported flags are rejected regardless of host features; slot stays unchanged.
        for flags in [
            D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR,
            D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES,
            0x4,
        ] {
            let bad = D3D12_SAMPLER_DESC2 { flags, ..desc2 };
            call_windows_sampler2(dev_ptr, &bad, slot1);
        }
        // Invalid fields are safe no-ops and never overwrite slot 1 or flush.
        for bad in [
            D3D12_SAMPLER_DESC2 {
                filter: 0x200,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                address_u: 0,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                address_v: 6,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                address_w: 0,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                filter: 0x55,
                max_anisotropy: 0,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                filter: 0x55,
                max_anisotropy: 17,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                mip_lod_bias: f32::NAN,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                min_lod: 9.0,
                max_lod: 1.0,
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                border_color: D3D12_SAMPLER_BORDER_COLOR::from_floats([
                    0.0,
                    f32::INFINITY,
                    0.0,
                    0.0,
                ]),
                ..desc2
            },
            D3D12_SAMPLER_DESC2 {
                filter: 0x80,
                comparison_func: 0,
                ..desc2
            },
        ] {
            call_windows_sampler2(dev_ptr, &bad, slot1);
        }
        assert_eq!(host.writes.lock().unwrap().len(), 1);
        assert_eq!(host.flushes.lock().unwrap().len(), 1);
        assert_eq!(host.descriptor_flushes(host_heap), Ok(1));
        {
            let slots = entry.slots.read().unwrap();
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("expected preserved slot, got {other:?}"),
            }
        }

        // Host write error: no descriptors_written and no local slot update; retry succeeds.
        for error in [
            GpuError::InvalidArgument("reject"),
            GpuError::Unsupported("reject"),
            GpuError::OutOfRange,
            GpuError::DeviceLost,
        ] {
            host.set_fail_write(Some(error));
            let desc_alt = D3D12_SAMPLER_DESC2 {
                filter: 0x00,
                ..desc2
            };
            call_windows_sampler2(dev_ptr, &desc_alt, slot1);
            assert_eq!(host.flushes.lock().unwrap().len(), 1);
            assert_eq!(host.descriptor_flushes(host_heap), Ok(1));
            let slots = entry.slots.read().unwrap();
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("failed write must not replace slot: {other:?}"),
            }
        }
        host.set_fail_write(None);
        call_windows_sampler2(dev_ptr, &desc2, slot1);
        assert_eq!(host.flushes.lock().unwrap().len(), 2);
        assert_eq!(host.descriptor_flushes(host_heap), Ok(2));

        // Tracing disabled (or enabled) entry point with synthetic values is safe.
        trace_create_sampler2(dev_ptr, Some(desc2), slot1, "skipped-invalid-handle");

        assert_eq!(unsafe { com_release(heap_ptr) }, 0);
    });
}

// ---------------------------------------------------------------------------
// Test 8: slot 15 uniform 32-byte increment and handle arithmetic
// ---------------------------------------------------------------------------

#[test]
fn slot15_returns_uniform_32_for_handle_encoding() {
    fn assert_slot15(dev_ptr: *mut c_void) {
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let raw = slot_fn!(dev_ptr, 15usize, Slot15Fn);
        for ty in [
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES,
            u32::MAX,
        ] {
            assert_eq!(
                unsafe { ((*dev.vtbl).get_descriptor_handle_increment_size)(dev_ptr, ty) },
                DESCRIPTOR_HANDLE_INCREMENT as u32
            );
            assert_eq!(
                unsafe { raw(dev_ptr, ty) },
                DESCRIPTOR_HANDLE_INCREMENT as u32
            );
        }
    }

    // Windows origin: sampler + CBV heap arithmetic and descriptor writes via computed handles.
    let win_host = Arc::new(SamplerTestHost::new(false, false, false));
    let win_host_dyn = sampler_host_dyn(&win_host);
    with_windows_device(win_host_dyn, |dev_ptr, _| {
        assert_slot15(dev_ptr);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let step = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_ptr,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            )
        };
        assert_eq!(step, 32);
        let step = step as usize;

        let sampler_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
        );
        let cpu_start = heap_cpu_handle(sampler_heap);
        let gpu_start = heap_gpu_handle(sampler_heap);
        let resolved = dev.state.descriptors.resolve_cpu_handle(cpu_start).unwrap();
        let heap_id = resolved.heap_id;
        let slot2_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_start.ptr + step * 2,
        };
        let slot2_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu_start.ptr + step as u64 * 2,
        };
        assert_eq!(
            dev.state
                .descriptors
                .resolve_cpu_handle(slot2_cpu)
                .map(|r| (r.heap_id, r.slot)),
            Some((heap_id, 2))
        );
        assert_eq!(decode_gpu_handle(slot2_gpu), Some((heap_id, 2)));
        let sampler_desc = D3D12_SAMPLER_DESC::default();
        unsafe { ((*dev.vtbl).create_sampler)(dev_ptr, &sampler_desc, slot2_cpu) };
        let entry = dev.state.descriptors.get(heap_id).unwrap();
        let expected = d3d12_sampler_to_gantry(&sampler_desc);
        {
            let slots = entry.slots.read().unwrap();
            assert!(matches!(slots[0], CpuDescriptorSlot::Empty));
            match slots[2] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("expected sampler at slot 2, got {other:?}"),
            }
        }
        assert_eq!(win_host.writes.lock().unwrap().len(), 1);
        assert_eq!(win_host.writes.lock().unwrap()[0].1, 2);
        assert_eq!(unsafe { com_release(sampler_heap) }, 0);

        let cbv_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
        );
        let cbv_cpu_start = heap_cpu_handle(cbv_heap);
        let cbv_gpu_start = heap_gpu_handle(cbv_heap);
        let cbv_resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cbv_cpu_start)
            .unwrap();
        let cbv_heap_id = cbv_resolved.heap_id;
        let cbv_slot1_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cbv_cpu_start.ptr + step,
        };
        let cbv_slot1_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: cbv_gpu_start.ptr + step as u64,
        };
        assert_eq!(
            dev.state
                .descriptors
                .resolve_cpu_handle(cbv_slot1_cpu)
                .map(|r| (r.heap_id, r.slot)),
            Some((cbv_heap_id, 1))
        );
        assert_eq!(decode_gpu_handle(cbv_slot1_gpu), Some((cbv_heap_id, 1)));
        let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: 0x1000_0000,
            size_in_bytes: 256,
        };
        unsafe { ((*dev.vtbl).create_constant_buffer_view)(dev_ptr, &cbv_desc, cbv_slot1_cpu) };
        let cbv_entry = dev.state.descriptors.get(cbv_heap_id).unwrap();
        {
            let slots = cbv_entry.slots.read().unwrap();
            assert!(matches!(slots[0], CpuDescriptorSlot::Empty));
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Buffer(view)) => {
                    assert_eq!(
                        view,
                        gantry_host_api::descriptor::BufferView::raw(0x1000_0000, 256)
                    );
                }
                other => panic!("expected CBV at slot 1, got {other:?}"),
            }
        }
        assert_eq!(unsafe { com_release(cbv_heap) }, 0);

        // RTV/DSV heaps encode CPU handles with the same uniform stride.
        let rtv_heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                node_mask: 0,
            },
        );
        let rtv_start = heap_cpu_handle(rtv_heap);
        let rtv_resolved = dev.state.descriptors.resolve_cpu_handle(rtv_start).unwrap();
        let rtv_id = rtv_resolved.heap_id;
        let rtv_slot1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_start.ptr + step,
        };
        assert_eq!(
            dev.state
                .descriptors
                .resolve_cpu_handle(rtv_slot1)
                .map(|r| (r.heap_id, r.slot)),
            Some((rtv_id, 1))
        );
        assert_eq!(heap_gpu_handle(rtv_heap).ptr, 0);
        assert_eq!(unsafe { com_release(rtv_heap) }, 0);
    });

    // Xbox origin: slot 15 still returns 32 and sampler handle arithmetic/writes work.
    let xbox_host = Arc::new(SamplerTestHost::new(false, false, false));
    let xbox_host_dyn = sampler_host_dyn(&xbox_host);
    with_xbox_device(xbox_host_dyn, |dev_ptr, _| {
        assert_slot15(dev_ptr);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let step = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_ptr,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            )
        } as usize;
        assert_eq!(step, 32);
        let heap = create_descriptor_heap(
            dev_ptr,
            &D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
        );
        let start = heap_cpu_handle(heap);
        let resolved = dev.state.descriptors.resolve_cpu_handle(start).unwrap();
        let heap_id = resolved.heap_id;
        let slot1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + step,
        };
        assert_eq!(
            dev.state
                .descriptors
                .resolve_cpu_handle(slot1)
                .map(|r| (r.heap_id, r.slot)),
            Some((heap_id, 1))
        );
        let sampler_desc = D3D12_SAMPLER_DESC::default();
        unsafe { ((*dev.vtbl).create_sampler)(dev_ptr, &sampler_desc, slot1) };
        let entry = dev.state.descriptors.get(heap_id).unwrap();
        let expected = d3d12_sampler_to_gantry(&sampler_desc);
        {
            let slots = entry.slots.read().unwrap();
            match slots[1] {
                CpuDescriptorSlot::Shader(Descriptor::Sampler(actual)) => {
                    assert_eq!(actual, expected);
                }
                other => panic!("expected sampler at slot 1, got {other:?}"),
            }
        }
        assert_eq!(xbox_host.writes.lock().unwrap().len(), 1);
        assert_eq!(xbox_host.writes.lock().unwrap()[0].1, 1);
        assert_eq!(unsafe { com_release(heap) }, 0);
    });
}

// ---------------------------------------------------------------------------
// Test 9: trace formatters/new-slot trace entry points (synthetic only)
// ---------------------------------------------------------------------------

#[test]
fn trace_formatters_new_slots_synthetic() {
    let this = 0x1000usize as *mut c_void;
    let desc = valid_reserved_texture_desc();
    let line = format_create_reserved_resource2_trace(
        this,
        Some(desc),
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        true,
        false,
        0,
        Some(IID_ID3D12RESOURCE),
        false,
        "sparse",
        S_OK,
    );
    assert!(
        line.starts_with("[nyxia-d3d12] CreateReservedResource2(this=0x1000, desc={dimension=3,")
    );
    assert!(line.contains("layout=2, clear=present, protected=null, castableFormats=0,"));
    assert!(line.contains("riid=ID3D12Resource {696442be-a72e-4059-bc79-5b5c98040fad}"));
    assert!(line.ends_with("probe=false, backing=sparse) -> hr=0x00000000 (S_OK)"));

    let probe_line = format_create_reserved_resource2_trace(
        std::ptr::null_mut(),
        None,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        true,
        2,
        Some(bogus_guid()),
        true,
        "none",
        E_NOTIMPL,
    );
    assert!(probe_line.contains("desc=none, layout=4294967295, clear=null, protected=present"));
    assert!(
        probe_line
            .contains("castableFormats=2, riid=unknown {01234567-89ab-cdef-0102-030405060708}")
    );
    assert!(probe_line.ends_with("probe=true, backing=none) -> hr=0x80004001 (E_NOTIMPL)"));

    let sampler = D3D12_SAMPLER_DESC2::default();
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x20 };
    let sampler_line = format_create_sampler2_trace(this, Some(sampler), dest, "written");
    assert_eq!(
        sampler_line,
        "[nyxia-d3d12] CreateSampler2(this=0x1000, desc={filter=0x15, u=1, v=1, w=1, biasBits=0x0, maxAniso=1, compare=8, borderBits=[0x0,0x0,0x0,0x0], minLodBits=0x0, maxLodBits=0x7f7fffff, flags=0x0}, dest=0x20, status=written)"
    );
    for status in [
        "written",
        "skipped-invalid-device",
        "skipped-invalid-handle",
        "skipped-null-desc",
        "skipped-unsupported-desc",
        "skipped-unsupported-feature",
        "skipped-invalid",
        "skipped-unsupported",
        "skipped-out-of-range",
        "skipped-host-error",
    ] {
        let line = format_create_sampler2_trace(this, None, dest, status);
        assert!(line.ends_with(&format!("status={status})")));
    }

    assert_eq!(
        format_xbox_set_frame_interval_x_trace(this, false, 16667, 2, 0, S_OK),
        "[nyxia-d3d12] SetFrameIntervalX(this=0x1000, output=null, periodUs=16667, maxFrameLatency=2, flags=0x0) -> hr=0x00000000 (S_OK)"
    );
    assert_eq!(
        format_xbox_schedule_frame_event_x_trace(this, 2, 0, false, 0, S_OK),
        "[nyxia-d3d12] ScheduleFrameEventX(this=0x1000, event=2, delayUs=0, handle=null, flags=0x0) -> hr=0x00000000 (S_OK)"
    );

    // Disabled trace entry points are safe with synthetic values.
    trace_create_reserved_resource2(
        this,
        None,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        false,
        false,
        0,
        None,
        false,
        "none",
        E_NOTIMPL,
    );
    trace_create_sampler2(this, None, dest, "skipped-invalid-handle");
    trace_xbox_set_frame_interval_x(this, false, 16667, 2, 0, S_OK);
    trace_xbox_schedule_frame_event_x(this, 0, 0, false, 0, S_OK);

    // create_device smoke: Windows factory still yields a live device with the public vtable.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let vtbl = unsafe { *(dp as *const *const usize) };
    for slot in [78usize, 79] {
        assert_ne!(unsafe { *vtbl.add(slot) }, 0);
    }
    drop(dev);
    let _ = (
        D3D12_RESOURCE_DIMENSION_TEXTURE2D as u32,
        D3D12_RESOURCE_DIMENSION_BUFFER as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D as u32,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ,
        D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE,
        D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ,
        D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE,
        D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ,
        D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE,
        D3D12_HEAP_TYPE_DEFAULT as u32,
        D3D12_HEAP_FLAG_NONE,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
}
