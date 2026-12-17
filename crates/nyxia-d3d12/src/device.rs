//! `ID3D12Device` COM object and `create_device` / `d3d12_create_device` entry points.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RenderTargetState, ShaderCode, ShaderDesc,
    ShaderStage, VertexElement,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, MemoryRequirements, TextureDesc,
    TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu, RootSignatureId};

use crate::allocator::new_command_allocator;
use crate::cmdlist::{BufferAddressRegistry, new_command_list};
use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT,
    IID_ID3D12DEVICE, IID_ID3D12OBJECT, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::fence::{FenceEventSignaler, new_fence};
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DescriptorRegistry, ID3D12Heap,
    decode_cpu_handle, new_descriptor_heap, new_memory_heap,
};
use crate::pipeline::{GraphicsPipelineTemplate, new_compute_pipeline, new_graphics_pipeline};
use crate::queue::new_command_queue;
use crate::resource::{ID3D12Resource, ResourceHandle, UploadTracker, new_resource};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature, new_root_signature};
use crate::shader::ShaderCache;
use crate::types::{
    D3D_FEATURE_LEVEL_12_2, D3D_ROOT_SIGNATURE_VERSION_1_1, D3D_SHADER_MODEL_6_6,
    D3D12_APPEND_ALIGNED_ELEMENT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CONSTANT_BUFFER_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FEATURE,
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_D3D12_OPTIONS,
    D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_D3D12_OPTIONS7,
    D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_ARCHITECTURE,
    D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS12,
    D3D12_FEATURE_DATA_FEATURE_LEVELS, D3D12_FEATURE_DATA_FORMAT_SUPPORT,
    D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_DATA_ROOT_SIGNATURE, D3D12_FEATURE_DATA_SHADER_MODEL,
    D3D12_FEATURE_FEATURE_LEVELS, D3D12_FEATURE_FORMAT_SUPPORT,
    D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_SHADER_MODEL, D3D12_FENCE_FLAGS,
    D3D12_FORMAT_SUPPORT1_BLENDABLE, D3D12_FORMAT_SUPPORT1_BUFFER,
    D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
    D3D12_FORMAT_SUPPORT1_DISPLAY, D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER,
    D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER, D3D12_FORMAT_SUPPORT1_MIP,
    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET,
    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    D3D12_FORMAT_SUPPORT1_SHADER_LOAD, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE,
    D3D12_FORMAT_SUPPORT1_TEXTURE1D, D3D12_FORMAT_SUPPORT1_TEXTURE2D,
    D3D12_FORMAT_SUPPORT1_TEXTURE3D, D3D12_FORMAT_SUPPORT1_TEXTURECUBE,
    D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW, D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE, D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX, D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD,
    D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    D3D12_RESOURCE_STATES, D3D12_SAMPLER_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB,
    DXGI_FORMAT_BC2_UNORM, DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC3_UNORM,
    DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC4_SNORM, DXGI_FORMAT_BC4_UNORM,
    DXGI_FORMAT_BC5_SNORM, DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC6H_SF16, DXGI_FORMAT_BC6H_UF16,
    DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_D24_UNORM_S8_UINT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN, d3d12_depth_to_gantry,
    d3d12_raster_to_gantry, d3d12_rt_blend_to_gantry, d3d12_sampler_to_gantry,
    d3d12_state_to_gantry, d3d12_topology_type_to_gantry, dxgi_format_block_info, dxgi_to_format,
    dxgi_to_vertex_format, vertex_format_byte_size,
};

/// `ID3D12Device` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12DeviceVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12Device::GetNodeCount`.
    pub get_node_count: unsafe extern "win64" fn(*mut c_void) -> u32,
    /// `ID3D12Device::CreateCommandQueue`.
    pub create_command_queue: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_COMMAND_QUEUE_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateCommandAllocator`.
    pub create_command_allocator: unsafe extern "win64" fn(
        *mut c_void,
        D3D12_COMMAND_LIST_TYPE,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateGraphicsPipelineState`.
    pub create_graphics_pipeline_state: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateComputePipelineState`.
    pub create_compute_pipeline_state: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateCommandList`.
    pub create_command_list: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        D3D12_COMMAND_LIST_TYPE,
        *mut c_void,
        *mut c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CheckFeatureSupport`.
    pub check_feature_support:
        unsafe extern "win64" fn(*mut c_void, D3D12_FEATURE, *mut c_void, u32) -> HRESULT,
    /// `ID3D12Device::CreateDescriptorHeap`.
    pub create_descriptor_heap: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_DESCRIPTOR_HEAP_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::GetDescriptorHandleIncrementSize`.
    pub get_descriptor_handle_increment_size:
        unsafe extern "win64" fn(*mut c_void, D3D12_DESCRIPTOR_HEAP_TYPE) -> u32,
    /// `ID3D12Device::CreateRootSignature`.
    pub create_root_signature: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const c_void,
        usize,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateConstantBufferView`.
    pub create_constant_buffer_view: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateShaderResourceView`.
    pub create_shader_resource_view: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateUnorderedAccessView`.
    pub create_unordered_access_view: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateRenderTargetView`.
    pub create_render_target_view: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const D3D12_RENDER_TARGET_VIEW_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateDepthStencilView`.
    pub create_depth_stencil_view: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const D3D12_DEPTH_STENCIL_VIEW_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateSampler`.
    pub create_sampler: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_SAMPLER_DESC,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    ),
    /// `ID3D12Device::CreateCommittedResource`.
    pub create_committed_resource: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_FLAGS,
        *const D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_STATES,
        *const c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateFence`.
    pub create_fence: unsafe extern "win64" fn(
        *mut c_void,
        u64,
        D3D12_FENCE_FLAGS,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreateHeap`.
    pub create_heap: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_HEAP_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::CreatePlacedResource`.
    pub create_placed_resource: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u64,
        *const D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_STATES,
        *const c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT,
    /// `ID3D12Device::GetResourceAllocationInfo`.
    pub get_resource_allocation_info: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
    )
        -> D3D12_RESOURCE_ALLOCATION_INFO,
    /// `ID3D12Device::GetCopyableFootprints`.
    pub get_copyable_footprints: unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_RESOURCE_DESC,
        u32,
        u32,
        u64,
        *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        *mut u32,
        *mut u64,
        *mut u64,
    ),
}

/// Inner state of `ID3D12Device`.
pub struct DeviceState {
    /// Backing Gantry `HostGpu`.
    pub host: Arc<dyn HostGpu>,
    /// BLAKE3 shader module cache.
    pub shader_cache: Arc<ShaderCache>,
    /// Descriptor heap registry.
    pub descriptors: Arc<DescriptorRegistry>,
    /// Live upload buffer tracker.
    pub upload_tracker: Arc<UploadTracker>,
    /// Buffer GPU VA registry.
    pub buffer_addrs: Arc<BufferAddressRegistry>,
    /// Optional host event signaler for `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<FenceEventSignaler>,
}

impl ComImpl for DeviceState {
    const IIDS: &'static [GUID] = &[IID_ID3D12OBJECT, IID_ID3D12DEVICE];
}

/// `ID3D12Device` COM object type.
pub type ID3D12Device = ComObject<ID3D12DeviceVtbl, DeviceState>;

static DEVICE_VTBL: ID3D12DeviceVtbl = ID3D12DeviceVtbl {
    unknown: unknown_vtbl::<ID3D12DeviceVtbl, DeviceState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_node_count: dev_get_node_count,
    create_command_queue: dev_create_command_queue,
    create_command_allocator: dev_create_command_allocator,
    create_graphics_pipeline_state: dev_create_graphics_pipeline_state,
    create_compute_pipeline_state: dev_create_compute_pipeline_state,
    create_command_list: dev_create_command_list,
    check_feature_support: dev_check_feature_support,
    create_descriptor_heap: dev_create_descriptor_heap,
    get_descriptor_handle_increment_size: dev_get_descriptor_handle_increment_size,
    create_root_signature: dev_create_root_signature,
    create_constant_buffer_view: dev_create_constant_buffer_view,
    create_shader_resource_view: dev_create_shader_resource_view,
    create_unordered_access_view: dev_create_unordered_access_view,
    create_render_target_view: dev_create_render_target_view,
    create_depth_stencil_view: dev_create_depth_stencil_view,
    create_sampler: dev_create_sampler,
    create_committed_resource: dev_create_committed_resource,
    create_fence: dev_create_fence,
    create_heap: dev_create_heap,
    create_placed_resource: dev_create_placed_resource,
    get_resource_allocation_info: dev_get_resource_allocation_info,
    get_copyable_footprints: dev_get_copyable_footprints,
};

/// Create a new `ID3D12Device` COM object backed by `host`.
pub fn create_device(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12Device> {
    create_device_with_event_signaler(host, None)
}

/// Create a new `ID3D12Device` COM object with an optional Win32 event signaler
/// callback invoked by `ID3D12Fence::SetEventOnCompletion`.
pub fn create_device_with_event_signaler(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Device> {
    ComObject::new(
        &DEVICE_VTBL,
        DeviceState {
            host,
            shader_cache: Arc::new(ShaderCache::new()),
            descriptors: Arc::new(DescriptorRegistry::new()),
            upload_tracker: Arc::new(UploadTracker::default()),
            buffer_addrs: Arc::new(BufferAddressRegistry::default()),
            event_signaler,
        },
    )
}

/// `extern "win64"` ABI helper for `D3D12CreateDevice`-style HLE dispatch.
///
/// # Safety
/// `host_raw` must be a valid `Arc<dyn HostGpu>` pointer (borrowed as `&Arc<dyn HostGpu>`
/// or null to fail with `E_INVALIDARG`), and `pp_device` must be a valid writable pointer.
pub unsafe extern "win64" fn d3d12_create_device(
    host: *const Arc<dyn HostGpu>,
    _minimum_feature_level: u32,
    riid: *const GUID,
    pp_device: *mut *mut c_void,
) -> HRESULT {
    if pp_device.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = std::ptr::null_mut() };
    if host.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller guarantees `host` points to a valid `Arc<dyn HostGpu>`.
    let dev = create_device(Arc::clone(unsafe { &*host }));
    if !riid.is_null() {
        let hr =
            unsafe { ((*dev.vtbl).unknown.query_interface)(dev.as_void_ptr(), riid, pp_device) };
        drop(dev);
        return hr;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_device = dev.into_raw() as *mut c_void };
    S_OK
}

unsafe extern "win64" fn dev_get_node_count(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "win64" fn dev_create_command_queue(
    this: *mut c_void,
    desc: *const D3D12_COMMAND_QUEUE_DESC,
    riid: *const GUID,
    pp_command_queue: *mut *mut c_void,
) -> HRESULT {
    if pp_command_queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_command_queue = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let q = new_command_queue(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.upload_tracker),
        unsafe { *desc },
    );
    return_com_interface(q, riid, pp_command_queue)
}

unsafe extern "win64" fn dev_create_command_allocator(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    riid: *const GUID,
    pp_allocator: *mut *mut c_void,
) -> HRESULT {
    if pp_allocator.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_allocator = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(_dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let alloc = new_command_allocator(ty);
    return_com_interface(alloc, riid, pp_allocator)
}

unsafe extern "win64" fn dev_create_command_list(
    this: *mut c_void,
    _node_mask: u32,
    ty: D3D12_COMMAND_LIST_TYPE,
    _allocator: *mut c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    if pp_command_list.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_command_list = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(cl) = new_command_list(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        ty,
        initial_state,
    ) else {
        return E_FAIL;
    };
    return_com_interface(cl, riid, pp_command_list)
}

fn format_support_for_dxgi(format: DXGI_FORMAT) -> (u32, u32) {
    let color_rt_s1 = D3D12_FORMAT_SUPPORT1_TEXTURE1D
        | D3D12_FORMAT_SUPPORT1_TEXTURE2D
        | D3D12_FORMAT_SUPPORT1_TEXTURE3D
        | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
        | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
        | D3D12_FORMAT_SUPPORT1_MIP
        | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
        | D3D12_FORMAT_SUPPORT1_BLENDABLE
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE
        | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
        | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD;
    let uav_rw_s2 = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    let bc_s1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D
        | D3D12_FORMAT_SUPPORT1_TEXTURE3D
        | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
        | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
        | D3D12_FORMAT_SUPPORT1_MIP
        | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;

    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_DISPLAY
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2,
        ),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
            (color_rt_s1 | D3D12_FORMAT_SUPPORT1_DISPLAY, 0)
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2,
        ),
        DXGI_FORMAT_R32_FLOAT => (
            color_rt_s1
                | D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2 | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE,
        ),
        DXGI_FORMAT_R32_UINT => (
            D3D12_FORMAT_SUPPORT1_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER
                | D3D12_FORMAT_SUPPORT1_TEXTURE1D
                | D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURE3D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_MIP
                | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
            uav_rw_s2
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX,
        ),
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_D24_UNORM_S8_UINT => (
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
                | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_MIP
                | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET
                | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD,
            0,
        ),
        DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => (bc_s1, 0),
        _ => (0, 0),
    }
}

unsafe extern "win64" fn dev_check_feature_support(
    this: *mut c_void,
    feature: D3D12_FEATURE,
    p_feature_support_data: *mut c_void,
    feature_support_data_size: u32,
) -> HRESULT {
    const DXGI_ERROR_UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

    if p_feature_support_data.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `ID3D12Device`.
    let Some(_dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };

    let size = feature_support_data_size as usize;
    match feature {
        D3D12_FEATURE_D3D12_OPTIONS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS {
                double_precision_float_shader_ops: 0,
                output_merger_logic_op: 0,
                min_precision_support: 0,
                tiled_resources_tier: 3,
                resource_binding_tier: 3,
                ps_specified_stencil_ref_supported: 1,
                typed_uav_load_additional_formats: 1,
                rovs_supported: 0,
                conservative_rasterization_tier: 3,
                max_gpu_virtual_address_bits_per_resource: 40,
                standard_swizzle_64kb_supported: 0,
                cross_node_sharing_tier: 0,
                cross_adapter_row_major_texture_supported: 0,
                vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation: 1,
                resource_heap_tier: 2,
            };
            S_OK
        }
        D3D12_FEATURE_ARCHITECTURE => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ARCHITECTURE>() };
            out.tile_based_renderer = 0;
            out.uma = 0;
            out.cache_coherent_uma = 0;
            S_OK
        }
        D3D12_FEATURE_ARCHITECTURE1 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ARCHITECTURE1>() };
            out.tile_based_renderer = 0;
            out.uma = 0;
            out.cache_coherent_uma = 0;
            out.isolated_mmu = 0;
            S_OK
        }
        D3D12_FEATURE_FEATURE_LEVELS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() };
            if out.num_feature_levels == 0 || out.p_feature_levels_requested.is_null() {
                return E_INVALIDARG;
            }
            // SAFETY: Caller guarantees `num_feature_levels` elements are readable.
            let requested = unsafe {
                std::slice::from_raw_parts(
                    out.p_feature_levels_requested,
                    out.num_feature_levels as usize,
                )
            };
            let best = requested
                .iter()
                .copied()
                .filter(|&lvl| lvl <= D3D_FEATURE_LEVEL_12_2)
                .max();
            match best {
                Some(lvl) => {
                    out.max_supported_feature_level = lvl;
                    S_OK
                }
                None => {
                    out.max_supported_feature_level = 0;
                    DXGI_ERROR_UNSUPPORTED
                }
            }
        }
        D3D12_FEATURE_FORMAT_SUPPORT => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() };
            let (s1, s2) = format_support_for_dxgi(out.format);
            out.support1 = s1;
            out.support2 = s2;
            S_OK
        }
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>()
            };
            let (s1, _) = format_support_for_dxgi(out.format);
            let supports_msaa = (s1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0;
            out.num_quality_levels = match out.sample_count {
                1 if out.format != DXGI_FORMAT_UNKNOWN => 1,
                2 | 4 | 8 if supports_msaa => 1,
                _ => 0,
            };
            S_OK
        }
        D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data
                    .cast::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>()
            };
            out.max_gpu_virtual_address_bits_per_resource = 40;
            out.max_gpu_virtual_address_bits_per_process = 48;
            S_OK
        }
        D3D12_FEATURE_SHADER_MODEL => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_SHADER_MODEL>() };
            out.highest_shader_model = out.highest_shader_model.min(D3D_SHADER_MODEL_6_6);
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS1 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                wave_ops: 1,
                wave_lane_count_min: 32,
                wave_lane_count_max: 64,
                total_lane_count: 64,
                expanded_compute_resource_states: 1,
                int64_shader_ops: 1,
            };
            S_OK
        }
        D3D12_FEATURE_ROOT_SIGNATURE => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() };
            out.highest_version = out.highest_version.min(D3D_ROOT_SIGNATURE_VERSION_1_1);
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS5 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
                srv_only_tiled_resource_tier3: 0,
                render_passes_tier: 0,
                raytracing_tier: 0,
            };
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS7 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
                mesh_shader_tier: 0,
                sampler_feedback_tier: 0,
            };
            S_OK
        }
        D3D12_FEATURE_D3D12_OPTIONS12 => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out = unsafe {
                &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>()
            };
            *out = D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
                ms_primitives_pipeline_statistic_includes_culled_primitives: 0,
                enhanced_barriers_supported: 1,
                relaxed_format_casting_supported: 1,
            };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
) -> HRESULT {
    if pp_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_heap = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { *desc };
    if d.num_descriptors == 0 {
        return E_INVALIDARG;
    }
    let host_heap = match d.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
            let mut hd =
                DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, d.num_descriptors);
            hd.shader_visible = (d.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => Some(id),
                Err(_) => return E_FAIL,
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let mut hd = DescriptorHeapDesc::new(DescriptorKind::Sampler, d.num_descriptors);
            hd.shader_visible = (d.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => Some(id),
                Err(_) => return E_FAIL,
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => None,
        _ => return E_INVALIDARG,
    };

    let heap = new_descriptor_heap(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        d,
        host_heap,
    );
    return_com_interface(heap, riid, pp_heap)
}

unsafe extern "win64" fn dev_get_descriptor_handle_increment_size(
    _this: *mut c_void,
    _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> u32 {
    DESCRIPTOR_HANDLE_INCREMENT as u32
}

unsafe extern "win64" fn dev_create_root_signature(
    this: *mut c_void,
    _node_mask: u32,
    blob_with_root_signature: *const c_void,
    blob_length_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature: *mut *mut c_void,
) -> HRESULT {
    if pp_root_signature.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if blob_with_root_signature.is_null() || blob_length_in_bytes == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes valid blob pointer of `blob_length_in_bytes`.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob_with_root_signature as *const u8, blob_length_in_bytes)
    };
    let Some(nyrs) = NyrsRootSignature::decode(bytes) else {
        return E_INVALIDARG;
    };
    let Ok(id) = nyrs.create_on_host(&*dev.state.host) else {
        return E_FAIL;
    };
    let rs = new_root_signature(
        Arc::clone(&dev.state.host),
        id,
        nyrs.parameters,
        nyrs.static_samplers,
    );
    return_com_interface(rs, riid, pp_root_signature)
}

unsafe extern "win64" fn dev_create_compute_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    if pp_pipeline_state.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { &*desc };
    if d.cs.shader_bytecode.is_null() || d.cs.byte_length == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(d.root_signature) }) else {
        return E_INVALIDARG;
    };
    let root_sig: RootSignatureId = rs.state.id;
    // SAFETY: Caller passes valid shader bytecode slice.
    let cs_bytes =
        unsafe { std::slice::from_raw_parts(d.cs.shader_bytecode as *const u8, d.cs.byte_length) };
    let rs_meta = NyrsRootSignature {
        parameters: rs.state.parameters.clone(),
        static_samplers: rs.state.static_samplers.clone(),
    };
    let Ok(words) = dev.state.shader_cache.get_or_compile_with_root(
        cs_bytes,
        ShaderStage::Compute,
        Some(&rs_meta),
    ) else {
        return E_FAIL;
    };
    let pipe_desc = ComputePipelineDesc::new(
        root_sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
    );
    let Ok(id) = dev.state.host.create_compute_pipeline(&pipe_desc) else {
        return E_FAIL;
    };
    let pso = new_compute_pipeline(Arc::clone(&dev.state.host), id);
    return_com_interface(pso, riid, pp_pipeline_state)
}

unsafe extern "win64" fn dev_create_graphics_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    if pp_pipeline_state.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { &*desc };
    if d.vs.shader_bytecode.is_null()
        || d.vs.byte_length == 0
        || d.ps.shader_bytecode.is_null()
        || d.ps.byte_length == 0
    {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(d.root_signature) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Caller passes valid VS bytecode slice.
    let vs_bytes =
        unsafe { std::slice::from_raw_parts(d.vs.shader_bytecode as *const u8, d.vs.byte_length) };
    // SAFETY: Caller passes valid PS bytecode slice.
    let ps_bytes =
        unsafe { std::slice::from_raw_parts(d.ps.shader_bytecode as *const u8, d.ps.byte_length) };
    let rs_meta = NyrsRootSignature {
        parameters: rs.state.parameters.clone(),
        static_samplers: rs.state.static_samplers.clone(),
    };
    let Ok(vs_words) = dev.state.shader_cache.get_or_compile_with_root(
        vs_bytes,
        ShaderStage::Vertex,
        Some(&rs_meta),
    ) else {
        return E_FAIL;
    };
    let Ok(ps_words) = dev.state.shader_cache.get_or_compile_with_root(
        ps_bytes,
        ShaderStage::Fragment,
        Some(&rs_meta),
    ) else {
        return E_FAIL;
    };

    let mut vertices = Vec::new();
    if d.input_layout.num_elements > 0 && !d.input_layout.input_element_descs.is_null() {
        // SAFETY: Caller passes `num_elements` valid `D3D12_INPUT_ELEMENT_DESC` structs.
        let elems = unsafe {
            std::slice::from_raw_parts(
                d.input_layout.input_element_descs,
                d.input_layout.num_elements as usize,
            )
        };
        let mut slot_offsets: HashMap<u32, u32> = HashMap::new();
        for (idx, elem) in elems.iter().enumerate() {
            let Some(vfmt) = dxgi_to_vertex_format(elem.format) else {
                return E_INVALIDARG;
            };
            let offset = if elem.aligned_byte_offset == D3D12_APPEND_ALIGNED_ELEMENT {
                *slot_offsets.get(&elem.input_slot).unwrap_or(&0)
            } else {
                elem.aligned_byte_offset
            };
            slot_offsets.insert(elem.input_slot, offset + vertex_format_byte_size(vfmt));
            vertices.push(VertexElement::new(
                idx as u32,
                elem.input_slot,
                offset,
                vfmt,
            ));
        }
    }

    let rt_count = (d.num_render_targets as usize).min(8);
    let mut render_targets = Vec::with_capacity(rt_count);
    for i in 0..rt_count {
        let Some(fmt) = dxgi_to_format(d.rtv_formats[i]) else {
            return E_INVALIDARG;
        };
        let blend_idx = if d.blend_state.independent_blend_enable != 0 {
            i
        } else {
            0
        };
        let (blend, write_mask) = d3d12_rt_blend_to_gantry(&d.blend_state.render_target[blend_idx]);
        render_targets.push(
            RenderTargetState::new(fmt)
                .with_blend(blend)
                .with_write_mask(write_mask),
        );
    }

    let depth_format = if d.dsv_format == DXGI_FORMAT_UNKNOWN {
        None
    } else {
        match dxgi_to_format(d.dsv_format) {
            Some(f) => Some(f),
            None => return E_INVALIDARG,
        }
    };

    let base_topology = d3d12_topology_type_to_gantry(d.primitive_topology_type);
    let depth = d3d12_depth_to_gantry(&d.depth_stencil_state);
    let raster = d3d12_raster_to_gantry(&d.rasterizer_state);
    let sample_count = d.sample_desc.count.max(1);

    let pipe_desc = GraphicsPipelineDesc {
        root_signature: rs.state.id,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&ps_words), "main"),
        vertices: &vertices,
        topology: base_topology,
        render_targets: &render_targets,
        depth_format,
        depth,
        raster,
        sample_count,
    };

    let Ok(id) = dev.state.host.create_graphics_pipeline(&pipe_desc) else {
        return E_FAIL;
    };
    let mut variants = HashMap::new();
    variants.insert(base_topology, id);
    let template = GraphicsPipelineTemplate {
        root_signature: rs.state.id,
        vs_words,
        ps_words,
        vertices,
        render_targets,
        depth_format,
        depth,
        raster,
        sample_count,
        base_topology,
        variants: Mutex::new(variants),
    };
    let pso = new_graphics_pipeline(Arc::clone(&dev.state.host), template);
    return_com_interface(pso, riid, pp_pipeline_state)
}

unsafe extern "win64" fn dev_create_constant_buffer_view(
    this: *mut c_void,
    desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if desc.is_null() {
        return;
    }
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    // SAFETY: Checked non-null.
    let d = unsafe { *desc };
    let view = Descriptor::Buffer(BufferView::raw(
        d.buffer_location,
        u64::from(d.size_in_bytes),
    ));
    write_shader_descriptor(&*dev.state.host, &heap, slot, view);
}

unsafe extern "win64" fn dev_create_shader_resource_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    match res.state.inner.handle {
        ResourceHandle::Buffer(_) => {
            let (offset, size, stride) = if desc.is_null() {
                (0u64, res.state.inner.desc.width, 0u32)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let stride = d.structure_byte_stride;
                let elem_bytes = if stride > 0 { u64::from(stride) } else { 4 };
                (
                    d.first_element_or_mip * elem_bytes,
                    u64::from(d.num_elements_or_mips) * elem_bytes,
                    stride,
                )
            };
            let bv = if stride > 0 {
                BufferView::structured(res.state.inner.gpu_address + offset, size, stride)
            } else {
                BufferView::raw(res.state.inner.gpu_address + offset, size)
            };
            write_shader_descriptor(&*dev.state.host, &heap, slot, Descriptor::Buffer(bv));
        }
        ResourceHandle::Texture { id, format } => {
            let (view_fmt, base_mip, mip_count) = if desc.is_null() {
                (format, 0, 1)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                    format
                } else {
                    dxgi_to_format(d.format).unwrap_or(format)
                };
                (
                    fmt,
                    d.first_element_or_mip as u32,
                    d.num_elements_or_mips.max(1),
                )
            };
            let view_desc =
                TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, mip_count);
            if let Ok(view_id) = dev.state.host.create_texture_view(&view_desc) {
                write_shader_descriptor(
                    &*dev.state.host,
                    &heap,
                    slot,
                    Descriptor::Texture(view_id),
                );
            }
        }
    }
}

unsafe extern "win64" fn dev_create_unordered_access_view(
    this: *mut c_void,
    resource: *mut c_void,
    _counter_resource: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    match res.state.inner.handle {
        ResourceHandle::Buffer(_) => {
            let (offset, size, stride) = if desc.is_null() {
                (0u64, res.state.inner.desc.width, 0u32)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let stride = d.structure_byte_stride;
                let elem_bytes = if stride > 0 { u64::from(stride) } else { 4 };
                (
                    d.first_element_or_mip * elem_bytes,
                    u64::from(d.num_elements_or_plane) * elem_bytes,
                    stride,
                )
            };
            let bv = if stride > 0 {
                BufferView::structured(res.state.inner.gpu_address + offset, size, stride)
            } else {
                BufferView::raw(res.state.inner.gpu_address + offset, size)
            };
            write_shader_descriptor(&*dev.state.host, &heap, slot, Descriptor::Buffer(bv));
        }
        ResourceHandle::Texture { id, format } => {
            let (view_fmt, base_mip) = if desc.is_null() {
                (format, 0)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                    format
                } else {
                    dxgi_to_format(d.format).unwrap_or(format)
                };
                (fmt, d.first_element_or_mip as u32)
            };
            let view_desc = TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, 1);
            if let Ok(view_id) = dev.state.host.create_texture_view(&view_desc) {
                write_shader_descriptor(
                    &*dev.state.host,
                    &heap,
                    slot,
                    Descriptor::StorageTexture(view_id),
                );
            }
        }
    }
}

unsafe extern "win64" fn dev_create_render_target_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        return;
    };
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    let (view_fmt, base_mip) = if desc.is_null() {
        (format, 0)
    } else {
        // SAFETY: Checked non-null.
        let d = unsafe { &*desc };
        let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
            format
        } else {
            dxgi_to_format(d.format).unwrap_or(format)
        };
        (fmt, d.mip_slice)
    };
    let Ok(view_id) = dev
        .state
        .host
        .create_texture_view(&TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, 1))
    else {
        return;
    };
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    if let Some(target) = slots.get_mut(slot as usize) {
        if let CpuDescriptorSlot::Rtv { view: old, .. } = *target {
            dev.state.host.destroy_texture_view(old);
        }
        *target = CpuDescriptorSlot::Rtv {
            view: view_id,
            texture: id,
            format: view_fmt,
            width: res.state.inner.desc.width as u32,
            height: res.state.inner.desc.height,
        };
    } else {
        dev.state.host.destroy_texture_view(view_id);
    }
}

unsafe extern "win64" fn dev_create_depth_stencil_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        return;
    };
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    let (view_fmt, base_mip) = if desc.is_null() {
        (format, 0)
    } else {
        // SAFETY: Checked non-null.
        let d = unsafe { &*desc };
        let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
            format
        } else {
            dxgi_to_format(d.format).unwrap_or(format)
        };
        (fmt, d.mip_slice)
    };
    let Ok(view_id) = dev
        .state
        .host
        .create_texture_view(&TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, 1))
    else {
        return;
    };
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    if let Some(target) = slots.get_mut(slot as usize) {
        if let CpuDescriptorSlot::Dsv { view: old, .. } = *target {
            dev.state.host.destroy_texture_view(old);
        }
        *target = CpuDescriptorSlot::Dsv {
            view: view_id,
            texture: id,
            format: view_fmt,
        };
    } else {
        dev.state.host.destroy_texture_view(view_id);
    }
}

unsafe extern "win64" fn dev_create_sampler(
    this: *mut c_void,
    desc: *const D3D12_SAMPLER_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if desc.is_null() {
        return;
    }
    let Some((heap_id, slot)) = decode_cpu_handle(dest) else {
        return;
    };
    let Some(heap) = dev.state.descriptors.get(heap_id) else {
        return;
    };
    // SAFETY: Checked non-null.
    let sampler = d3d12_sampler_to_gantry(unsafe { &*desc });
    write_shader_descriptor(&*dev.state.host, &heap, slot, Descriptor::Sampler(sampler));
}

fn write_shader_descriptor(
    host: &dyn HostGpu,
    heap: &crate::heap::HeapEntry,
    slot: u32,
    desc: Descriptor,
) {
    if let Some(host_heap) = heap.host_heap {
        if host.write_descriptors(host_heap, slot, &[desc]).is_ok() {
            host.descriptors_written(DescriptorRange::new(host_heap, slot, 1));
        }
    }
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    if let Some(target) = slots.get_mut(slot as usize) {
        *target = CpuDescriptorSlot::Shader(desc);
    }
}

enum GantryResourceDesc {
    Buffer(BufferDesc),
    Texture(TextureDesc, Format),
}

fn d3d12_resource_desc_to_gantry(
    rd: &D3D12_RESOURCE_DESC,
    memory_class: MemoryClass,
    initial_resource_state: D3D12_RESOURCE_STATES,
) -> Result<GantryResourceDesc, HRESULT> {
    let initial_state = d3d12_state_to_gantry(initial_resource_state);
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0 {
                return Err(E_INVALIDARG);
            }
            let usage = match memory_class {
                MemoryClass::Upload => BufferUsage {
                    copy_source: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
                MemoryClass::Readback => BufferUsage::STAGING,
                MemoryClass::Device => BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                    indirect: true,
                },
            };
            let buf_desc = BufferDesc::new(rd.width, usage)
                .in_memory(memory_class)
                .starting_in(initial_state);
            Ok(GantryResourceDesc::Buffer(buf_desc))
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            let Some(format) = dxgi_to_format(rd.format) else {
                return Err(E_INVALIDARG);
            };
            let is_ds = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
            let usage = TextureUsage {
                sampled: !is_ds && (rd.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0,
                render_target: (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
                depth_stencil: is_ds,
                unordered_access: (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                copy_source: true,
                copy_dest: true,
            };
            let mut tex_desc = match rd.dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                    TextureDesc::texture_1d(rd.width as u32, format, usage)
                        .with_layers(u32::from(rd.depth_or_array_size).max(1))
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => TextureDesc::texture_3d(
                    rd.width as u32,
                    rd.height,
                    u32::from(rd.depth_or_array_size).max(1),
                    format,
                    usage,
                ),
                _ => TextureDesc::texture_2d(rd.width as u32, rd.height, format, usage)
                    .with_layers(u32::from(rd.depth_or_array_size).max(1)),
            }
            .with_mips(u32::from(rd.mip_levels).max(1))
            .in_memory(memory_class)
            .starting_in(initial_state);
            tex_desc.sample_count = rd.sample_desc.count.max(1);
            Ok(GantryResourceDesc::Texture(tex_desc, format))
        }
        _ => Err(E_INVALIDARG),
    }
}

unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    _heap_flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    _optimized_clear_value: *const c_void,
    riid: *const GUID,
    pp_resource: *mut *mut c_void,
) -> HRESULT {
    if pp_resource.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if heap_properties.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let hp = unsafe { *heap_properties };
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    let Some(memory_class) = hp.to_memory_class() else {
        return E_INVALIDARG;
    };

    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return hr,
    };

    let (handle, gpu_address) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let Ok(buf_id) = dev.state.host.create_buffer(&buf_desc) else {
                return E_FAIL;
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            (ResourceHandle::Buffer(buf_id), addr)
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let Ok(tex_id) = dev.state.host.create_texture(&tex_desc) else {
                return E_FAIL;
            };
            (ResourceHandle::Texture { id: tex_id, format }, 0)
        }
    };

    let res = new_resource(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
    );
    return_com_interface(res, riid, pp_resource)
}

unsafe extern "win64" fn dev_create_fence(
    this: *mut c_void,
    initial_value: u64,
    _flags: D3D12_FENCE_FLAGS,
    riid: *const GUID,
    pp_fence: *mut *mut c_void,
) -> HRESULT {
    if pp_fence.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_fence = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(fence_id) = dev.state.host.create_fence(initial_value) else {
        return E_FAIL;
    };
    let fence = new_fence(
        Arc::clone(&dev.state.host),
        fence_id,
        initial_value,
        dev.state.event_signaler.clone(),
    );
    return_com_interface(fence, riid, pp_fence)
}

unsafe extern "win64" fn dev_create_heap(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    // SAFETY: Checked non-null.
    let hd = unsafe { *desc };
    let Some(memory_class) = hd.properties.to_memory_class() else {
        return E_INVALIDARG;
    };
    let mut heap_desc = MemoryHeapDesc::new(hd.size_in_bytes, memory_class);
    if hd.alignment != 0 {
        heap_desc = heap_desc.with_alignment(hd.alignment);
    }
    let heap_id = match dev.state.host.create_heap(&heap_desc) {
        Ok(id) => id,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(Arc::clone(&dev.state.host), heap_id, hd, memory_class);
    return_com_interface(heap, riid, ppv_heap)
}

unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    _optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    if ppv_resource.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    let memory_class = heap.state.memory_class;
    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return hr,
    };

    let (handle, gpu_address) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
                Err(_) => return E_FAIL,
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            (ResourceHandle::Buffer(buf_id), addr)
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
                Err(_) => return E_FAIL,
            };
            (ResourceHandle::Texture { id: tex_id, format }, 0)
        }
    };

    let res = new_resource(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        heap.state.desc.properties,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
    );
    return_com_interface(res, riid, ppv_resource)
}

unsafe extern "win64" fn dev_get_resource_allocation_info(
    this: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    resource_descs: *const D3D12_RESOURCE_DESC,
) -> D3D12_RESOURCE_ALLOCATION_INFO {
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return D3D12_RESOURCE_ALLOCATION_INFO::default();
    };
    if num_resource_descs == 0 || resource_descs.is_null() {
        return D3D12_RESOURCE_ALLOCATION_INFO::default();
    }
    // SAFETY: Caller guarantees `num_resource_descs` valid elements at `resource_descs`.
    let descs = unsafe { std::slice::from_raw_parts(resource_descs, num_resource_descs as usize) };
    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for rd in descs {
        let req = match d3d12_resource_desc_to_gantry(rd, MemoryClass::Device, 0) {
            Ok(GantryResourceDesc::Buffer(buf_desc)) => dev
                .state
                .host
                .buffer_memory_requirements(&buf_desc)
                .unwrap_or(MemoryRequirements {
                    size: rd.width.max(1),
                    alignment: rd.alignment.max(MemoryHeapDesc::DEFAULT_ALIGNMENT),
                }),
            Ok(GantryResourceDesc::Texture(tex_desc, _)) => dev
                .state
                .host
                .texture_memory_requirements(&tex_desc)
                .unwrap_or(MemoryRequirements {
                    size: rd
                        .width
                        .saturating_mul(u64::from(rd.height).max(1))
                        .saturating_mul(u64::from(rd.depth_or_array_size).max(1))
                        .saturating_mul(4)
                        .max(MemoryHeapDesc::DEFAULT_ALIGNMENT),
                    alignment: rd.alignment.max(MemoryHeapDesc::DEFAULT_ALIGNMENT),
                }),
            Err(_) => {
                return D3D12_RESOURCE_ALLOCATION_INFO {
                    size_in_bytes: u64::MAX,
                    alignment: 0,
                };
            }
        };
        let align = req.alignment.max(1);
        max_align = max_align.max(align);
        let aligned_offset = (total_size + align - 1) & !(align - 1);
        total_size = aligned_offset.saturating_add(req.size);
    }
    D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: total_size,
        alignment: max_align,
    }
}

unsafe extern "win64" fn dev_get_copyable_footprints(
    _this: *mut c_void,
    resource_desc: *const D3D12_RESOURCE_DESC,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    num_rows: *mut u32,
    row_size_in_bytes: *mut u64,
    total_bytes: *mut u64,
) {
    if resource_desc.is_null() {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { &*resource_desc };
    let align_up_u32 = |v: u32, align: u32| -> u32 { (v + align - 1) & !(align - 1) };
    let align_up_u64 = |v: u64, align: u64| -> u64 { (v + align - 1) & !(align - 1) };

    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if first_subresource == 0 && num_subresources > 0 {
            let width = rd.width as u32;
            let row_pitch = align_up_u32(width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            if !layouts.is_null() {
                // SAFETY: Caller provides at least `num_subresources` entries.
                unsafe {
                    *layouts = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        offset: base_offset,
                        format: rd.format,
                        width,
                        height: 1,
                        depth: 1,
                        row_pitch,
                    };
                }
            }
            if !num_rows.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *num_rows = 1 };
            }
            if !row_size_in_bytes.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *row_size_in_bytes = rd.width };
            }
        }
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = rd.width };
        }
        return;
    }

    let Some((block_dim, block_bytes)) = dxgi_format_block_info(rd.format) else {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    };

    let base_w = (rd.width as u32).max(1);
    let base_h = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        rd.height.max(1)
    };
    let base_d = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let mip_levels = if rd.mip_levels == 0 {
        let max_dim = base_w.max(base_h).max(base_d);
        32 - max_dim.leading_zeros()
    } else {
        u32::from(rd.mip_levels)
    };
    let array_size = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let total_subresources = mip_levels.saturating_mul(array_size);
    let mut cur_offset = base_offset;
    let mut computed_total = 0u64;

    for i in 0..num_subresources {
        let sub = first_subresource + i;
        if sub >= total_subresources {
            if !total_bytes.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *total_bytes = u64::MAX };
            }
            return;
        }
        let mip = sub % mip_levels;
        let w = (base_w >> mip).max(1);
        let h = (base_h >> mip).max(1);
        let d = (base_d >> mip).max(1);

        let blocks_w = w.div_ceil(block_dim);
        let rows = h.div_ceil(block_dim);
        let footprint_w = blocks_w.saturating_mul(block_dim);
        let footprint_h = rows.saturating_mul(block_dim);
        let row_size = blocks_w.saturating_mul(block_bytes);
        let row_pitch = align_up_u32(row_size, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

        if i > 0 {
            cur_offset = align_up_u64(cur_offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        }

        if !layouts.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe {
                *layouts.add(i as usize) = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: cur_offset,
                    format: rd.format,
                    width: footprint_w,
                    height: footprint_h,
                    depth: d,
                    row_pitch,
                };
            }
        }
        if !num_rows.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe { *num_rows.add(i as usize) = rows };
        }
        if !row_size_in_bytes.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe { *row_size_in_bytes.add(i as usize) = u64::from(row_size) };
        }

        let total_rows = u64::from(rows).saturating_mul(u64::from(d));
        let sub_tight_bytes = total_rows
            .saturating_sub(1)
            .saturating_mul(u64::from(row_pitch))
            .saturating_add(u64::from(row_size));
        computed_total = (cur_offset - base_offset).saturating_add(sub_tight_bytes);
        cur_offset = cur_offset.saturating_add(total_rows.saturating_mul(u64::from(row_pitch)));
    }

    if !total_bytes.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *total_bytes = computed_total };
    }
}

fn return_com_interface<V: 'static, S: ComImpl>(
    ptr: ComPtr<ComObject<V, S>>,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !riid.is_null() {
        // SAFETY: `ptr` is a valid `ComObject` whose first field is `*const V`,
        // and `V`'s first field is `IUnknownVtbl`.
        let hr = unsafe {
            let vtbl = *(ptr.as_ptr() as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).query_interface)(ptr.as_void_ptr(), riid, ppv)
        };
        drop(ptr);
        hr
    } else {
        // SAFETY: `ppv` checked non-null by caller.
        unsafe { *ppv = ptr.into_raw() as *mut c_void };
        S_OK
    }
}

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
