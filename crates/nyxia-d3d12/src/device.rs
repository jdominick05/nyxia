//! `ID3D12Device` COM object and `create_device` / `d3d12_create_device` entry points.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerBorder, SamplerReduction,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, RenderTargetState, ShaderCode,
    ShaderDesc, ShaderStage, VertexElement,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, ResourceState, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{
    BufferId, DescriptorHeapId, GpuError, HostGpu, RootSignatureId, TextureId, TextureViewId,
};

#[cfg(test)]
use crate::allocator::new_command_allocator;
use crate::allocator::new_command_allocator_for_origin;
use crate::cmdlist::{
    BufferAddressRegistry, UmaAutoImporter, new_command_list, new_xbox_command_list_with_uma,
};
#[cfg(test)]
#[cfg(test)]
use crate::cmdlist::{MAX_UMA_AUTO_IMPORT_WINDOW, compute_uma_auto_import_window};
use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID,
    HRESULT, IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST, IID_ID3D12DEVICE, IID_ID3D12DEVICE1,
    IID_ID3D12DEVICE2, IID_ID3D12DEVICE3, IID_ID3D12DEVICE4, IID_ID3D12DEVICE5, IID_ID3D12DEVICE6,
    IID_ID3D12DEVICE7, IID_ID3D12DEVICE8, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12OBJECT, IUnknownVtbl, S_FALSE,
    S_OK, unknown_vtbl,
};
use crate::command_signature::{
    new_command_signature, parse_and_validate_desc as parse_command_signature_desc,
    sample_trace_info as sample_command_signature_trace_info,
};
use crate::device_registry;
use crate::device_stubs::{
    dev_add_to_state_object, dev_check_driver_matching_identifier, dev_create_command_list1,
    dev_create_command_queue1, dev_create_committed_resource1, dev_create_lifetime_tracker,
    dev_create_meta_command, dev_create_pipeline_library, dev_create_protected_resource_session,
    dev_create_protected_resource_session1, dev_create_reserved_resource,
    dev_create_reserved_resource1, dev_create_sampler_feedback_unordered_access_view,
    dev_create_shared_handle, dev_create_state_object, dev_enqueue_make_resident,
    dev_enumerate_meta_command_parameters, dev_enumerate_meta_commands, dev_evict,
    dev_get_adapter_luid, dev_get_copyable_footprints1, dev_get_custom_heap_properties,
    dev_get_device_removed_reason, dev_get_raytracing_acceleration_structure_prebuild_info,
    dev_get_resource_allocation_info1, dev_get_resource_allocation_info2, dev_get_resource_tiling,
    dev_make_resident, dev_open_existing_heap_from_file_mapping, dev_open_shared_handle,
    dev_open_shared_handle_by_name, dev_remove_device, dev_set_background_processing_mode,
    dev_set_event_on_multiple_fence_completion, dev_set_residency_priority,
    dev_set_stable_power_state, dev_shader_cache_control,
};
use crate::dxgi::LUID;
use crate::exports::{GuestAllocationOutcome, GuestMemoryPinner, GuestResourceAllocator};
use crate::fence::{FenceEventSignaler, new_fence_with_flags};
#[cfg(test)]
use crate::heap::new_descriptor_heap;
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DescriptorRegistry, HeapCpuBacking, HeapEntry,
    ID3D12Heap, MAX_DESCRIPTOR_HEAP_DESCRIPTORS, RegistryInsertError, ResolvedCpuDescriptor,
    UavTextureSubresource, new_descriptor_heap_with_last_synced, new_memory_heap,
    try_alloc_descriptor_heap_backing_or_release, try_alloc_descriptor_heap_last_synced,
    try_alloc_descriptor_heap_mirror, try_alloc_descriptor_heap_storage,
};
use crate::pipeline::{
    GraphicsPipelineTemplate, ID3D12PipelineState, create_host_graphics_pipeline,
    new_compute_pipeline, new_graphics_pipeline,
};
use crate::placement::{
    DescriptorPlacementExtension, classify_placement_extension, read_placement_extension,
    validate_placement_range,
};
use crate::query_heap::{new_query_heap, validate_query_heap_desc};
use crate::queue::new_command_queue_for_origin_with_descriptors;
use crate::resource::{
    DualDepthUavRegistry, DualDepthUavState, GuestAllocation, GuestVaSync, ID3D12Resource,
    ResourceHandle, UploadTracker, XboxTextureGuestBacking, compute_xbox_texture_layout,
    has_any_nonzero_byte, is_committed_readable_guest_range, new_reserved_resource, new_resource,
    new_resource_with_aliased_host_import, new_resource_with_drop_hook,
    new_resource_with_dual_depth_uav, new_resource_with_external_host_import,
    new_resource_with_guest_allocation, new_resource_with_guest_va_sync,
    new_resource_with_xbox_texture_backing,
};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature, new_root_signature};
use crate::shader::ShaderCache;
use crate::shader_cache::new_shader_cache_session;
use crate::trace::{
    CreateResourceFailureDiag, DepthUavViewDiag, PsoDiagEvent, PsoFailureCategory,
    PsoHostErrDetail, PsoStreamRejectDetail, PsoTraceStage, ResourceHeapDiag,
    ResourceInitialSpecDiag, XboxCreateSrvXInlineMeta, classify_host_pipeline_error,
    classify_shader_bridge_error, d3d12_trace_enabled, is_depth_or_typeless_texture,
    next_pso_ordinal, record_successful_compute_pso, record_successful_graphics_pso,
    snapshot_gpu_execution_milestones, trace_create_command_signature,
    trace_create_descriptor_heap, trace_create_pipeline_state, trace_create_pipeline_state_slot,
    trace_create_query_heap, trace_create_reserved_resource2, trace_create_resource_failure,
    trace_create_root_signature_failure, trace_create_sampler2, trace_create_shader_cache_session,
    trace_depth_uav_view, trace_device_slot, trace_open_existing_heap_from_address, trace_pso_diag,
    trace_pso_host_err_detail, trace_pso_slow_compile, trace_pso_spirv_budget_exceeded,
    trace_pso_stream_reject, trace_rtv_dsv_create, trace_va_translate_miss_with_span,
    trace_xbox_copy_desc_sv, trace_xbox_create_command_list, trace_xbox_create_command_queue,
    trace_xbox_create_committed_resource3, trace_xbox_create_compute_pipeline_state_x,
    trace_xbox_create_placed_resource_x, trace_xbox_create_sampler_x,
    trace_xbox_create_shader_resource_view_x_with_meta, trace_xbox_create_unordered_access_view_x,
    trace_xbox_get_resource_allocation_info1, trace_xbox_map_virtual_memory_x,
    trace_xbox_schedule_frame_event_x, trace_xbox_set_frame_interval_x,
};
use crate::types::{
    D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_2, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D_SHADER_MODEL_6_6, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_BARRIER_LAYOUT,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BLEND_DESC, D3D12_BUFFER_SRV_FLAG_RAW,
    D3D12_BUFFER_UAV_FLAG_RAW, D3D12_CACHED_PIPELINE_STATE, D3D12_COMMAND_LIST_TYPE,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_DESC1, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_DSV_DIMENSION_TEXTURE1D,
    D3D12_DSV_DIMENSION_TEXTURE1DARRAY, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DSV_DIMENSION_TEXTURE2DMS,
    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY, D3D12_DSV_DIMENSION_UNKNOWN, D3D12_FEATURE,
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_D3D12_OPTIONS,
    D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_D3D12_OPTIONS7,
    D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_ARCHITECTURE,
    D3D12_FEATURE_DATA_ARCHITECTURE1, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS12,
    D3D12_FEATURE_DATA_EXISTING_HEAPS, D3D12_FEATURE_DATA_FEATURE_LEVELS,
    D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT,
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_DATA_ROOT_SIGNATURE,
    D3D12_FEATURE_DATA_SHADER_CACHE, D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_EXISTING_HEAPS,
    D3D12_FEATURE_FEATURE_LEVELS, D3D12_FEATURE_FORMAT_SUPPORT,
    D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_SHADER_CACHE, D3D12_FEATURE_SHADER_MODEL,
    D3D12_FENCE_FLAGS, D3D12_FORMAT_SUPPORT1_BLENDABLE, D3D12_FORMAT_SUPPORT1_BUFFER,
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
    D3D12_HEAP_FLAG_ALLOW_DISPLAY, D3D12_HEAP_FLAG_DENY_BUFFERS,
    D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    D3D12_HEAP_FLAGS, D3D12_HEAP_FLAGS_DOCUMENTED_MASK, D3D12_HEAP_FLAGS_REFUSED_MASK,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_INPUT_LAYOUT_DESC, D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_UNKNOWN,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED, D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE, D3D12_QUERY_HEAP_DESC, D3D12_RASTERIZER_DESC,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY,
    D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES,
    D3D12_RT_FORMAT_ARRAY, D3D12_SAMPLER_DESC, D3D12_SAMPLER_DESC_X, D3D12_SAMPLER_DESC2,
    D3D12_SHADER_BYTECODE, D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED,
    D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR, D3D12_SHADER_CACHE_MODE_DISK,
    D3D12_SHADER_CACHE_MODE_MEMORY, D3D12_SHADER_CACHE_SESSION_DESC,
    D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE1D,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT, DXGI_FORMAT_B4G4R4A4_UNORM,
    DXGI_FORMAT_B5G5R5A1_UNORM, DXGI_FORMAT_B5G6R5_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
    DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB, DXGI_FORMAT_BC2_UNORM,
    DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC3_UNORM_SRGB,
    DXGI_FORMAT_BC4_SNORM, DXGI_FORMAT_BC4_UNORM, DXGI_FORMAT_BC5_SNORM, DXGI_FORMAT_BC5_UNORM,
    DXGI_FORMAT_BC6H_SF16, DXGI_FORMAT_BC6H_UF16, DXGI_FORMAT_BC7_UNORM,
    DXGI_FORMAT_BC7_UNORM_SRGB, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT,
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN,
    DXGI_FORMAT_X16_TYPELESS_G8_UINT, DXGI_SAMPLE_DESC, XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
    d3d12_barrier_layout_to_gantry, d3d12_committed_resource_footprint, d3d12_depth_to_gantry,
    d3d12_guest_committed_resource_attributes, d3d12_raster_to_gantry, d3d12_rt_blend_to_gantry,
    d3d12_sampler_desc2_to_gantry, d3d12_sampler_to_gantry, d3d12_sampler_x_to_gantry,
    d3d12_state_to_gantry, d3d12_topology_type_to_gantry, dxgi_format_block_info,
    dxgi_resource_to_format, dxgi_to_format, dxgi_to_vertex_format, is_linear_texture_layout,
    vertex_format_byte_size,
};

/// Slot-73 `ID3D12Device` vtable entry for both device origins.
///
/// Windows-origin devices use the public 4-register `ID3D12Device9::CreateShaderCacheSession`
/// ABI (`this`, `pDesc`, `riid`, `ppvSession`); the trailing two stack parameters are unread.
/// Xbox-origin devices use the observed console command-list extension call shape with two
/// stack arguments (`riid`, `ppCommandList`).
pub type ID3D12DeviceSlot73Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

/// ABI-widened slot-78 vtable entry covering both observed device origins.
///
/// Windows-origin devices call the public `ID3D12Device10::CreateReservedResource2` layout:
/// `rcx = this`, `rdx = pDesc`, `r8d = InitialLayout`, `r9 = pOptimizedClearValue`,
/// `[rsp+0x28] = pProtectedSession`, `[rsp+0x30] = NumCastableFormats`,
/// `[rsp+0x38] = pCastableFormats`, `[rsp+0x40] = riid`, `[rsp+0x48] = ppvResource`;
/// returns `HRESULT`.
///
/// Xbox-origin devices call the observed console `SetFrameIntervalX` layout:
/// `rcx = this`, `rdx = pOutput` (opaque), `r8d = PeriodMicroseconds`,
/// `r9d = MaxFrameLatency`, `[rsp+0x28] = Flags`; returns `HRESULT`. Trailing words are
/// unread by the console handler. Both origins therefore share one raw Win64 word signature
/// without casting between incompatible function-pointer types.
pub type ID3D12DeviceSlot78Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> HRESULT
);

/// ABI-widened slot-79 vtable entry covering both observed device origins.
///
/// Windows-origin devices call the public `ID3D12Device11::CreateSampler2` layout:
/// `rcx = this`, `rdx = pDesc` (`*const D3D12_SAMPLER_DESC2`), `r8 = DestDescriptor`
/// (8-byte `D3D12_CPU_DESCRIPTOR_HANDLE` value) and ignore the return value (the public
/// wrapper returns `S_OK` in `eax`).
///
/// Xbox-origin devices call the observed console `ScheduleFrameEventX` layout:
/// `rcx = this`, `edx = Event`, `r8d = DelayMicroseconds`, `r9 = hEvent` (opaque),
/// `[rsp+0x28] = Flags`; returns `HRESULT`.
pub type ID3D12DeviceSlot79Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, usize, usize, usize, usize) -> HRESULT
);

/// ABI-widened slot-62 vtable entry covering both device origins.
///
/// Windows-origin devices call public `ID3D12Device5::CreateStateObject`:
/// `rcx = this`, `rdx = pDesc`, `r8 = riid`, `r9 = ppStateObject`; trailing stack words unread.
///
/// Xbox-origin devices call observed console `CreateComputePipelineStateX`:
/// `rcx = this`, `rdx = desc`, `r8d = extension_count`, `r9 = extensions`,
/// `[rsp+0x28] = riid`, `[rsp+0x30] = pp_pipeline_state`; returns `HRESULT`.
pub type ID3D12DeviceSlot62Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, usize, usize, usize, usize, usize) -> HRESULT
);

/// `ID3D12Device` Win64 COM vtable: the canonical 80-slot public `ID3D12Device11` prefix
/// (slots 0..=79) followed by the nyxia-owned 64-slot Xbox discovery region (slots 80..=143).
#[repr(C)]
pub struct ID3D12DeviceVtbl {
    /// `IUnknown` base (slots 0..=2).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12Device::GetNodeCount` (slot 7).
    pub get_node_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// `ID3D12Device::CreateCommandQueue` (slot 8).
    pub create_command_queue: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_COMMAND_QUEUE_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateCommandAllocator` (slot 9).
    pub create_command_allocator: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            D3D12_COMMAND_LIST_TYPE,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateGraphicsPipelineState` (slot 10).
    pub create_graphics_pipeline_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateComputePipelineState` (slot 11).
    pub create_compute_pipeline_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateCommandList` (slot 12).
    pub create_command_list: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            D3D12_COMMAND_LIST_TYPE,
            *mut c_void,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CheckFeatureSupport` (slot 13).
    pub check_feature_support: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, D3D12_FEATURE, *mut c_void, u32) -> HRESULT
    ),
    /// `ID3D12Device::CreateDescriptorHeap` (slot 14).
    pub create_descriptor_heap: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_DESCRIPTOR_HEAP_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::GetDescriptorHandleIncrementSize` (slot 15).
    pub get_descriptor_handle_increment_size: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, D3D12_DESCRIPTOR_HEAP_TYPE) -> u32
    ),
    /// `ID3D12Device::CreateRootSignature` (slot 16).
    pub create_root_signature: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const c_void,
            usize,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateConstantBufferView` (slot 17).
    pub create_constant_buffer_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CreateShaderResourceView` (slot 18).
    pub create_shader_resource_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D3D12_SHADER_RESOURCE_VIEW_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CreateUnorderedAccessView` (slot 19).
    pub create_unordered_access_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CreateRenderTargetView` (slot 20).
    pub create_render_target_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D3D12_RENDER_TARGET_VIEW_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CreateDepthStencilView` (slot 21).
    pub create_depth_stencil_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const D3D12_DEPTH_STENCIL_VIEW_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CreateSampler` (slot 22).
    pub create_sampler: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_SAMPLER_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device::CopyDescriptors` (slot 23, immediate CPU-timeline copy).
    pub copy_descriptors: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const c_void,
            *const u32,
            u32,
            *const c_void,
            *const u32,
            u32,
        )
    ),
    /// `ID3D12Device::CopyDescriptorsSimple` (slot 24, immediate CPU-timeline copy).
    pub copy_descriptors_simple: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            D3D12_CPU_DESCRIPTOR_HANDLE,
            u32,
        )
    ),
    /// `ID3D12Device::GetResourceAllocationInfo` (slot 25, dual-convention sret: `arg1` is either
    /// the registered device `this` with `result` in `arg2`, or the guest result buffer with
    /// `this` in `arg2`).
    pub get_resource_allocation_info: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    ),
    /// `ID3D12Device::GetCustomHeapProperties` (slot 26, dual-convention sret: `arg1` is either
    /// the registered device `this` with `result` in `arg2`, or the guest result buffer with
    /// `this` in `arg2`).
    pub get_custom_heap_properties: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            D3D12_HEAP_TYPE,
        ) -> *mut D3D12_HEAP_PROPERTIES
    ),
    /// `ID3D12Device::CreateCommittedResource` (slot 27).
    pub create_committed_resource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_STATES,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateHeap` (slot 28).
    pub create_heap: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreatePlacedResource` (slot 29).
    pub create_placed_resource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_STATES,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::CreateReservedResource` (slot 30, `E_NOTIMPL` stub).
    pub create_reserved_resource:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device::CreateSharedHandle` (slot 31, `E_NOTIMPL` stub).
    pub create_shared_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device::OpenSharedHandle` (slot 32, `E_NOTIMPL` stub).
    pub open_shared_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device::OpenSharedHandleByName` (slot 33, `E_NOTIMPL` stub).
    pub open_shared_handle_by_name:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device::MakeResident` (slot 34).
    pub make_resident: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT
    ),
    /// `ID3D12Device::Evict` (slot 35).
    pub evict: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT
    ),
    /// `ID3D12Device::CreateFence` (slot 36).
    pub create_fence: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u64,
            D3D12_FENCE_FLAGS,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::GetDeviceRemovedReason` (slot 37).
    pub get_device_removed_reason:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT),
    /// `ID3D12Device::GetCopyableFootprints` (slot 38).
    pub get_copyable_footprints: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_RESOURCE_DESC,
            u32,
            u32,
            u64,
            *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            *mut u32,
            *mut u64,
            *mut u64,
        )
    ),
    /// `ID3D12Device::CreateQueryHeap` (slot 39).
    pub create_query_heap: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_QUERY_HEAP_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::SetStablePowerState` (slot 40, `E_NOTIMPL` stub).
    pub set_stable_power_state:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device::CreateCommandSignature` (slot 41).
    pub create_command_signature: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_COMMAND_SIGNATURE_DESC,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device::GetResourceTiling` (slot 42, void no-op).
    pub get_resource_tiling: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut u32,
            *mut c_void,
            *mut c_void,
            *mut u32,
            u32,
            *mut c_void,
        )
    ),
    /// `ID3D12Device::GetAdapterLuid` (slot 43, Windows `LUID *` return branch).
    pub get_adapter_luid:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut LUID) -> *mut LUID),
    /// `ID3D12Device1::CreatePipelineLibrary` (slot 44, `E_NOTIMPL` stub).
    pub create_pipeline_library:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device1::SetEventOnMultipleFenceCompletion` (slot 45, `E_NOTIMPL` stub).
    pub set_event_on_multiple_fence_completion:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device1::SetResidencyPriority` (slot 46, `E_NOTIMPL` stub).
    pub set_residency_priority:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device2::CreatePipelineState` (slot 47).
    pub create_pipeline_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_PIPELINE_STATE_STREAM_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device3::OpenExistingHeapFromAddress` (slot 48).
    pub open_existing_heap_from_address: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device3::OpenExistingHeapFromFileMapping` (slot 49, `E_NOTIMPL` stub).
    pub open_existing_heap_from_file_mapping:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device3::EnqueueMakeResident` (slot 50, `E_NOTIMPL` stub).
    pub enqueue_make_resident:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device4::CreateCommandList1` (slot 51, `E_NOTIMPL` stub).
    pub create_command_list1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device4::CreateProtectedResourceSession` (slot 52, `E_NOTIMPL` stub).
    pub create_protected_resource_session:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device4::CreateCommittedResource1` (slot 53, `E_NOTIMPL` stub).
    pub create_committed_resource1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device4::CreateHeap1` (slot 54).
    pub create_heap1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_DESC,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device4::CreateReservedResource1` (slot 55, `E_NOTIMPL` stub).
    pub create_reserved_resource1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device4::GetResourceAllocationInfo1` (slot 56, dual-convention sret sentinel
    /// `{u64::MAX, 0}`).
    pub get_resource_allocation_info1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const D3D12_RESOURCE_DESC,
            *mut c_void,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    ),
    /// `ID3D12Device5::CreateLifetimeTracker` (slot 57, `E_NOTIMPL` stub).
    pub create_lifetime_tracker:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device5::RemoveDevice` (slot 58, void no-op).
    pub remove_device: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    /// `ID3D12Device5::EnumerateMetaCommands` (slot 59, `E_NOTIMPL` stub).
    pub enumerate_meta_commands:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device5::EnumerateMetaCommandParameters` (slot 60, `E_NOTIMPL` stub).
    pub enumerate_meta_command_parameters:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// Slot 61: Windows-origin `ID3D12Device5::CreateMetaCommand` (`E_NOTIMPL` stub) /
    /// Xbox-origin observed console `CreateSamplerX`.
    pub create_meta_command:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// Slot 62: Windows-origin `ID3D12Device5::CreateStateObject` (`E_NOTIMPL` stub) /
    /// Xbox-origin observed console `CreateComputePipelineStateX` (ABI-widened word signature).
    pub create_state_object: ID3D12DeviceSlot62Fn,
    /// `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo` (slot 63, void no-op).
    pub get_raytracing_acceleration_structure_prebuild_info:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void)),
    /// `ID3D12Device5::CheckDriverMatchingIdentifier` (slot 64, returns `1` unsupported).
    pub check_driver_matching_identifier:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void) -> i32),
    /// `ID3D12Device6::SetBackgroundProcessingMode` (slot 65, `E_NOTIMPL` stub).
    pub set_background_processing_mode:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device7::AddToStateObject` (slot 66, `E_NOTIMPL` stub).
    pub add_to_state_object:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device7::CreateProtectedResourceSession1` (slot 67, `E_NOTIMPL` stub).
    pub create_protected_resource_session1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device8::GetResourceAllocationInfo2` (slot 68, dual-convention sret sentinel
    /// `{u64::MAX, 0}`).
    pub get_resource_allocation_info2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            *mut c_void,
        ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
    ),
    /// `ID3D12Device8::CreateCommittedResource2` (slot 69).
    pub create_committed_resource2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC1,
            D3D12_RESOURCE_STATES,
            *const c_void,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device8::CreatePlacedResource1` (slot 70).
    pub create_placed_resource1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3D12_RESOURCE_DESC1,
            D3D12_RESOURCE_STATES,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView` (slot 71, void no-op).
    pub create_sampler_feedback_unordered_access_view: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    ),
    /// `ID3D12Device8::GetCopyableFootprints1` (slot 72, void no-op).
    pub get_copyable_footprints1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            u32,
            u32,
            u64,
            *mut c_void,
            *mut u32,
            *mut u64,
            *mut u64,
        )
    ),
    /// `ID3D12Device9::CreateShaderCacheSession` (slot 73, Windows origin) /
    /// observed console command-list extension (slot 73, Xbox origin).
    pub create_shader_cache_session: ID3D12DeviceSlot73Fn,
    /// Slot 74: Windows-origin `ID3D12Device9::ShaderCacheControl` (`E_NOTIMPL` stub) /
    /// Xbox-origin virtual memory GPU page mapping extension.
    pub shader_cache_control:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device9::CreateCommandQueue1` (slot 75, `E_NOTIMPL` stub).
    pub create_command_queue1:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT),
    /// `ID3D12Device10::CreateCommittedResource3` (slot 76).
    pub create_committed_resource3: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT,
            *const c_void,
            *mut c_void,
            u32,
            *const DXGI_FORMAT,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// `ID3D12Device10::CreatePlacedResource2` (slot 77).
    pub create_placed_resource2: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT,
            *const c_void,
            u32,
            *const DXGI_FORMAT,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
    /// Slot 78: Windows-origin `ID3D12Device10::CreateReservedResource2` /
    /// Xbox-origin observed console `SetFrameIntervalX` (ABI-widened word signature).
    pub create_reserved_resource2: ID3D12DeviceSlot78Fn,
    /// Slot 79: Windows-origin `ID3D12Device11::CreateSampler2` /
    /// Xbox-origin observed console `ScheduleFrameEventX` (ABI-widened word signature).
    pub create_sampler2: ID3D12DeviceSlot79Fn,
    /// Nyxia-owned Xbox discovery region for slots 80..=143 (byte offset 640, 64 slots).
    pub xbox_discovery: crate::xbox_device::ID3D12DeviceXboxDiscoveryVtbl,
}

/// Creation origin of an `ID3D12Device`, selecting Windows vs Xbox slot-48 semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceOrigin {
    /// Created through the Windows `D3D12CreateDevice` path (public 80-slot layout).
    Windows,
    /// Created through `D3D12XboxCreateDevice` (console slot-48 queue-creation extension).
    Xbox,
}

/// Recorded Xbox-origin slot-74 virtual memory GPU page mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XboxVirtualMemoryMapping {
    /// Guest virtual base address passed to slot 74.
    pub va: u64,
    /// Number of 64 KiB pages requested.
    pub num_pages: u32,
    /// Mapped byte length (`u64::from(num_pages) * 65536`).
    pub byte_len: u64,
}

/// Registered placed-texture entry indexed by guest GPU virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureVaEntry {
    /// Backing Gantry texture handle.
    pub texture_id: TextureId,
    /// Backing Gantry texture format.
    pub format: Format,
    /// D3D12 resource dimension (`D3D12_RESOURCE_DIMENSION_TEXTURE1D/2D/3D`).
    pub dimension: u32,
    /// Texture width in texels.
    pub width: u64,
    /// Texture height in texels.
    pub height: u32,
    /// Depth (for 3D textures) or array layer count (for 1D/2D textures).
    pub depth_or_array: u16,
    /// Expanded mip level count (always `>= 1`).
    pub mip_levels: u16,
}

/// Device-scoped registry of live placed textures keyed by guest GPU virtual address.
///
/// Placed textures registered by Xbox-origin `CreatePlacedResourceX` are removed before their
/// backing host handle is destroyed on `ID3D12Resource::Release`, preventing stale `TextureId`
/// lookups.
#[derive(Default)]
pub struct TextureAddressRegistry {
    entries: RwLock<Vec<(u64, TextureVaEntry)>>,
}

impl TextureAddressRegistry {
    /// Register a live placed texture at `gpu_va`.
    pub fn insert(&self, gpu_va: u64, entry: TextureVaEntry) {
        if gpu_va != 0 {
            self.entries
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .push((gpu_va, entry));
        }
    }

    /// Unregister the entry matching `(gpu_va, texture_id)`.
    pub fn remove(&self, gpu_va: u64, texture_id: TextureId) {
        let mut guard = self.entries.write().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = guard
            .iter()
            .rposition(|&(va, entry)| va == gpu_va && entry.texture_id == texture_id)
        {
            guard.remove(pos);
        }
    }

    /// Look up the most recently registered placed texture at `gpu_va`.
    pub fn resolve(&self, gpu_va: u64) -> Option<TextureVaEntry> {
        let guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        guard
            .iter()
            .rev()
            .find(|&&(va, _)| va == gpu_va)
            .map(|&(_, entry)| entry)
    }
}

/// Cache key for device-owned textures synthesized inline by Xbox-origin
/// `CreateShaderResourceViewX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct InlineTextureKey {
    guest_va: u64,
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: Format,
    layout: u32,
    unordered_access: bool,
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
    /// Placed texture GPU VA registry.
    pub texture_addrs: Arc<TextureAddressRegistry>,
    /// Live Xbox slot-133 dual depth+UAV companion texture states keyed by primary `depth_id`.
    pub dual_depth_uav_textures: Arc<DualDepthUavRegistry>,
    /// Device-owned textures synthesized inline by Xbox-origin `CreateShaderResourceViewX` and
    /// `CreateUnorderedAccessViewX`, paired with their optional guest UMA upload backing.
    pub(crate) xbox_inline_textures:
        Mutex<HashMap<InlineTextureKey, (TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)>>,
    /// Device-owned texture views created over `xbox_inline_textures`, destroyed before them on drop.
    pub(crate) xbox_inline_texture_views: Mutex<Vec<TextureViewId>>,
    /// Optional host event signaler for `ID3D12Fence::SetEventOnCompletion`.
    pub event_signaler: Option<FenceEventSignaler>,
    /// Optional guest virtual-allocation query for `ID3D12Device3::OpenExistingHeapFromAddress`.
    pub virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    /// Optional guest allocator for committed-resource creation (slots 27 and 127).
    pub resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    /// Optional guest virtual-memory pinner gating zero-copy host buffer imports.
    pub memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    /// Origin of this device; selects Windows vs Xbox slot-48/61/73/74/78/79 semantics.
    pub device_origin: DeviceOrigin,
    /// Last Xbox-origin slot-78 `SetFrameIntervalX` period in microseconds (`0` before first call).
    pub xbox_frame_interval_us: AtomicU32,
    /// Last Xbox-origin slot-78 `SetFrameIntervalX` maximum frame latency.
    pub xbox_frame_latency: AtomicU32,
    /// Accepted Xbox-origin slot-79 `ScheduleFrameEventX` calls recorded on this device.
    pub xbox_frame_event_count: AtomicU32,
    /// Monotonic counter backing Xbox-origin slot-80 `WaitFrameEventX` pipeline tokens.
    pub(crate) frame_pipeline_token: AtomicU64,
    /// Virtual memory ranges registered via Xbox-origin slot 74.
    pub xbox_virtual_mappings: Mutex<Vec<XboxVirtualMemoryMapping>>,
    /// Shared Xbox UMA guest-VA auto-importer retaining pins until after `wait_idle()` and
    /// `destroy_buffer()` across both this device and any live Xbox command lists.
    pub(crate) uma_importer: Arc<UmaAutoImporter>,
    /// Device-wide active imported host-buffer range tracker enforcing non-overlap across
    /// committed, placed, and auto-imported host buffers.
    pub(crate) active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    /// Exact heap address of this COM object as registered in the live-device registry.
    ///
    /// Kept private so registration cannot be bypassed by external literal construction.
    com_this: AtomicUsize,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            device_registry::unregister_device(this as *mut c_void);
        }
        let inline_views = self
            .xbox_inline_texture_views
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        let inline_textures = self
            .xbox_inline_textures
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        if !inline_views.is_empty() || !inline_textures.is_empty() {
            if self.host.wait_idle().is_ok() {
                for view in inline_views.drain(..) {
                    self.host.destroy_texture_view(view);
                }
                for (_, (entry, backing)) in inline_textures.drain() {
                    let can_destroy = backing
                        .as_ref()
                        .is_none_or(|b| b.destroy_host_resources(&*self.host));
                    if can_destroy {
                        self.host.destroy_texture(entry.texture_id);
                    }
                }
            } else {
                for (_, (_, backing)) in inline_textures.drain() {
                    if let Some(b) = backing.as_ref() {
                        b.mark_destroyed();
                    }
                }
                inline_views.clear();
            }
        }
    }
}

impl ComImpl for DeviceState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE,
        IID_ID3D12DEVICE1,
        IID_ID3D12DEVICE2,
        IID_ID3D12DEVICE3,
        IID_ID3D12DEVICE4,
        IID_ID3D12DEVICE5,
        IID_ID3D12DEVICE6,
        IID_ID3D12DEVICE7,
        IID_ID3D12DEVICE8,
        IID_ID3D12DEVICE9,
        IID_ID3D12DEVICE10,
        IID_ID3D12DEVICE11,
    ];
}

/// `ID3D12Device` COM object type.
pub type ID3D12Device = ComObject<ID3D12DeviceVtbl, DeviceState>;

macro_rules! device_vtbl {
    ($slot48:ident, $slot61:ident, $slot62:ident, $slot70:ident, $slot71:ident, $slot73:ident, $slot74:ident, $slot78:ident, $slot79:ident, $discovery:expr) => {
        ID3D12DeviceVtbl {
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
            copy_descriptors: dev_copy_descriptors,
            copy_descriptors_simple: dev_copy_descriptors_simple,
            get_resource_allocation_info: dev_get_resource_allocation_info,
            get_custom_heap_properties: dev_get_custom_heap_properties,
            create_committed_resource: dev_create_committed_resource,
            create_heap: dev_create_heap,
            create_placed_resource: dev_create_placed_resource,
            create_reserved_resource: dev_create_reserved_resource,
            create_shared_handle: dev_create_shared_handle,
            open_shared_handle: dev_open_shared_handle,
            open_shared_handle_by_name: dev_open_shared_handle_by_name,
            make_resident: dev_make_resident,
            evict: dev_evict,
            create_fence: dev_create_fence,
            get_device_removed_reason: dev_get_device_removed_reason,
            get_copyable_footprints: dev_get_copyable_footprints,
            create_query_heap: dev_create_query_heap,
            set_stable_power_state: dev_set_stable_power_state,
            create_command_signature: dev_create_command_signature,
            get_resource_tiling: dev_get_resource_tiling,
            get_adapter_luid: dev_get_adapter_luid,
            create_pipeline_library: dev_create_pipeline_library,
            set_event_on_multiple_fence_completion: dev_set_event_on_multiple_fence_completion,
            set_residency_priority: dev_set_residency_priority,
            create_pipeline_state: dev_create_pipeline_state,
            open_existing_heap_from_address: $slot48,
            open_existing_heap_from_file_mapping: dev_open_existing_heap_from_file_mapping,
            enqueue_make_resident: dev_enqueue_make_resident,
            create_command_list1: dev_create_command_list1,
            create_protected_resource_session: dev_create_protected_resource_session,
            create_committed_resource1: dev_create_committed_resource1,
            create_heap1: dev_create_heap1,
            create_reserved_resource1: dev_create_reserved_resource1,
            get_resource_allocation_info1: dev_get_resource_allocation_info1,
            create_lifetime_tracker: dev_create_lifetime_tracker,
            remove_device: dev_remove_device,
            enumerate_meta_commands: dev_enumerate_meta_commands,
            enumerate_meta_command_parameters: dev_enumerate_meta_command_parameters,
            create_meta_command: $slot61,
            create_state_object: $slot62,
            get_raytracing_acceleration_structure_prebuild_info:
                dev_get_raytracing_acceleration_structure_prebuild_info,
            check_driver_matching_identifier: dev_check_driver_matching_identifier,
            set_background_processing_mode: dev_set_background_processing_mode,
            add_to_state_object: dev_add_to_state_object,
            create_protected_resource_session1: dev_create_protected_resource_session1,
            get_resource_allocation_info2: dev_get_resource_allocation_info2,
            create_committed_resource2: dev_create_committed_resource2,
            create_placed_resource1: $slot70,
            create_sampler_feedback_unordered_access_view: $slot71,
            get_copyable_footprints1: dev_get_copyable_footprints1,
            create_shader_cache_session: $slot73,
            shader_cache_control: $slot74,
            create_command_queue1: dev_create_command_queue1,
            create_committed_resource3: dev_create_committed_resource3,
            create_placed_resource2: dev_create_placed_resource2,
            create_reserved_resource2: $slot78,
            create_sampler2: $slot79,
            xbox_discovery: $discovery,
        }
    };
}

static DEVICE_VTBL: ID3D12DeviceVtbl = device_vtbl!(
    dev_open_existing_heap_from_address,
    dev_create_meta_command,
    dev_create_state_object,
    dev_create_placed_resource1,
    dev_create_sampler_feedback_unordered_access_view,
    dev_create_shader_cache_session,
    dev_shader_cache_control,
    dev_create_reserved_resource2,
    dev_create_sampler2,
    crate::xbox_device::discovery_vtbl()
);
static XBOX_DEVICE_VTBL: ID3D12DeviceVtbl = device_vtbl!(
    dev_xbox_create_command_queue_x,
    dev_xbox_create_sampler_x,
    dev_xbox_create_compute_pipeline_state_x,
    dev_xbox_create_shader_resource_view_x,
    dev_xbox_create_unordered_access_view_x,
    dev_xbox_create_command_list_x,
    dev_xbox_map_virtual_memory_x,
    dev_xbox_set_frame_interval_x,
    dev_xbox_schedule_frame_event_x,
    crate::xbox_device::discovery_vtbl_xbox()
);

/// Create a new `ID3D12Device` COM object backed by `host`.
pub fn create_device(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks(host, None, None)
}

/// Create a new `ID3D12Device` COM object with an optional Win32 event signaler
/// callback invoked by `ID3D12Fence::SetEventOnCompletion`.
pub fn create_device_with_event_signaler(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks(host, event_signaler, None)
}

/// Create a new `ID3D12Device` COM object with an optional Win32 event signaler
/// callback and an optional guest virtual-allocation query for
/// `ID3D12Device3::OpenExistingHeapFromAddress`.
pub fn create_device_with_callbacks(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin(
        host,
        event_signaler,
        virtual_allocation_query,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    )
}

/// Create a new `ID3D12Device` COM object for the requested creation origin.
///
/// Windows-origin devices use the public 80-slot vtable including
/// `ID3D12Device3::OpenExistingHeapFromAddress` at slot 48. Xbox-origin devices use the
/// console slot-48 queue-creation extension (`CreateCommandQueueX`) selected by
/// `D3D12XboxCreateDevice`.
pub(crate) fn create_device_with_callbacks_and_origin(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    create_device_with_callbacks_and_origin_and_shader_cache(
        host,
        event_signaler,
        virtual_allocation_query,
        resource_allocator,
        memory_pinner,
        dirty_page_tracker,
        None,
        device_origin,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_device_with_callbacks_and_origin_and_shader_cache(
    host: Arc<dyn HostGpu>,
    event_signaler: Option<FenceEventSignaler>,
    virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    resource_allocator: Option<Arc<dyn GuestResourceAllocator>>,
    memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    dirty_page_tracker: Option<Arc<dyn crate::exports::DirtyPageTracker>>,
    shader_cache: Option<Arc<ShaderCache>>,
    device_origin: DeviceOrigin,
) -> ComPtr<ID3D12Device> {
    let vtbl: &'static ID3D12DeviceVtbl = match device_origin {
        DeviceOrigin::Windows => &DEVICE_VTBL,
        DeviceOrigin::Xbox => &XBOX_DEVICE_VTBL,
    };
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let active_host_imports = Arc::new(crate::resource::ActiveHostImportRegistry::default());
    let upload_tracker = Arc::new(UploadTracker::with_dirty_page_tracker(dirty_page_tracker));
    let uma_importer = Arc::new(
        UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            virtual_allocation_query.clone(),
            memory_pinner.clone(),
            device_origin == DeviceOrigin::Xbox,
        )
        .with_active_host_imports(Arc::clone(&active_host_imports))
        .with_upload_tracker(Arc::clone(&upload_tracker)),
    );
    let descriptors = Arc::new(DescriptorRegistry::new());
    if device_origin == DeviceOrigin::Xbox {
        descriptors.set_memory_hooks(virtual_allocation_query.clone(), memory_pinner.clone());
    }
    let dev = ComObject::new(
        vtbl,
        DeviceState {
            host,
            shader_cache: shader_cache.unwrap_or_else(|| Arc::new(ShaderCache::new())),
            descriptors,
            upload_tracker,
            buffer_addrs,
            texture_addrs: Arc::new(TextureAddressRegistry::default()),
            dual_depth_uav_textures: Arc::new(RwLock::new(HashMap::new())),
            xbox_inline_textures: Mutex::new(HashMap::new()),
            xbox_inline_texture_views: Mutex::new(Vec::new()),
            event_signaler,
            virtual_allocation_query,
            resource_allocator,
            memory_pinner,
            device_origin,
            xbox_frame_interval_us: AtomicU32::new(0),
            xbox_frame_latency: AtomicU32::new(0),
            xbox_frame_event_count: AtomicU32::new(0),
            frame_pipeline_token: AtomicU64::new(0),
            xbox_virtual_mappings: Mutex::new(Vec::new()),
            uma_importer,
            active_host_imports,
            com_this: AtomicUsize::new(0),
        },
    );
    let this = dev.as_void_ptr() as usize;
    dev.state.com_this.store(this, Ordering::Release);
    device_registry::register_device(this as *mut c_void);
    dev
}

/// Return whether `this` is a currently live `ID3D12Device` COM pointer.
///
/// Pointer-value-only diagnostic/test hook: the argument is cast to `usize` for live-device
/// registry membership and is never dereferenced.
pub fn is_active_device(this: *const c_void) -> bool {
    device_registry::is_active_device(this)
}

nyxia_guest_fn! {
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
}

/// Number of adapter nodes exposed by the synthetic device (`GetNodeCount`).
const DEVICE_NODE_COUNT: u32 = 1;

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_node_count(this: *mut c_void) -> u32 {
    trace_device_slot(7, "GetNodeCount", this);
    DEVICE_NODE_COUNT
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_command_queue(
    this: *mut c_void,
    desc: *const D3D12_COMMAND_QUEUE_DESC,
    riid: *const GUID,
    pp_command_queue: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(8, "CreateCommandQueue", this);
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
    let q = new_command_queue_for_origin_with_descriptors(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        unsafe { *desc },
        dev.state.device_origin,
    );
    return_com_interface(q, riid, pp_command_queue)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_command_allocator(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    riid: *const GUID,
    pp_allocator: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(9, "CreateCommandAllocator", this);
    if pp_allocator.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_allocator = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let alloc = new_command_allocator_for_origin(ty, dev.state.device_origin);
    return_com_interface(alloc, riid, pp_allocator)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_command_list(
    this: *mut c_void,
    _node_mask: u32,
    ty: D3D12_COMMAND_LIST_TYPE,
    _allocator: *mut c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(12, "CreateCommandList", this);
    if pp_command_list.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_command_list = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let cl_res = match dev.state.device_origin {
        DeviceOrigin::Windows => new_command_list(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            ty,
            initial_state,
        ),
        DeviceOrigin::Xbox => new_xbox_command_list_with_uma(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            ty,
            initial_state,
        ),
    };
    let Ok(cl) = cl_res else {
        return E_FAIL;
    };
    return_com_interface(cl, riid, pp_command_list)
}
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
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => (color_rt_s1 | D3D12_FORMAT_SUPPORT1_DISPLAY, 0),
        DXGI_FORMAT_B5G6R5_UNORM | DXGI_FORMAT_B5G5R5A1_UNORM | DXGI_FORMAT_B4G4R4A4_UNORM => {
            (color_rt_s1, 0)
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
        DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_D16_UNORM_S8_UINT => (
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

nyxia_guest_fn! {
unsafe extern "win64" fn dev_check_feature_support(
    this: *mut c_void,
    feature: D3D12_FEATURE,
    p_feature_support_data: *mut c_void,
    feature_support_data_size: u32,
) -> HRESULT {
    trace_device_slot(13, "CheckFeatureSupport", this);
    const DXGI_ERROR_UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

    if p_feature_support_data.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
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
                tiled_resources_tier: u32::from(dev.state.host.features().sparse_resources),
                resource_binding_tier: 3,
                ps_specified_stencil_ref_supported: 1,
                typed_uav_load_additional_formats: 1,
                rovs_supported: 0,
                conservative_rasterization_tier: 0,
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
                .filter(|&lvl| (D3D_FEATURE_LEVEL_11_0..=D3D_FEATURE_LEVEL_12_2).contains(&lvl))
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
                1 if s1 != 0 => 1,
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
                wave_ops: 0,
                wave_lane_count_min: 0,
                wave_lane_count_max: 0,
                total_lane_count: 0,
                expanded_compute_resource_states: 1,
                int64_shader_ops: 0,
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
        D3D12_FEATURE_EXISTING_HEAPS => {
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_EXISTING_HEAPS>() };
            out.supported = i32::from(
                dev.state.device_origin == DeviceOrigin::Windows
                    && dev.state.host.features().placed_resources
                    && dev.state.virtual_allocation_query.is_some(),
            );
            S_OK
        }
        D3D12_FEATURE_SHADER_CACHE => {
            if dev.state.device_origin != DeviceOrigin::Windows {
                return E_INVALIDARG;
            }
            if size != std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() {
                return E_INVALIDARG;
            }
            // SAFETY: Size and non-null checked above.
            let out =
                unsafe { &mut *p_feature_support_data.cast::<D3D12_FEATURE_DATA_SHADER_CACHE>() };
            out.support_flags = D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE;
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
                enhanced_barriers_supported: 0,
                relaxed_format_casting_supported: 0,
            };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
}

const DESCRIPTOR_HEAP_BACKING_NONE: &str = "none";
const DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV: &str = "host-cbv-srv-uav";
const DESCRIPTOR_HEAP_BACKING_SAMPLER: &str = "host-sampler";
const DESCRIPTOR_HEAP_BACKING_CPU_ONLY: &str = "cpu-only";
const DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV: &str = "placed-cbv-srv-uav";
const DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER: &str = "placed-sampler";
const DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY: &str = "placed-cpu-only";

fn is_valid_node_mask(node_mask: u32, node_count: u32) -> bool {
    if node_mask == 0 {
        return true;
    }
    if node_mask.count_ones() != 1 {
        return false;
    }
    if node_count >= 32 {
        return true;
    }
    let valid_bits = (1u32 << node_count) - 1;
    node_mask & !valid_bits == 0
}

fn validate_descriptor_heap_desc(desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> HRESULT {
    if desc.num_descriptors == 0 {
        return E_INVALIDARG;
    }
    if desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return E_OUTOFMEMORY;
    }
    if desc.flags & !D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
        return E_INVALIDARG;
    }
    if !is_valid_node_mask(desc.node_mask, DEVICE_NODE_COUNT) {
        return E_INVALIDARG;
    }
    match desc.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => S_OK,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
                E_INVALIDARG
            } else {
                S_OK
            }
        }
        _ => E_INVALIDARG,
    }
}

fn map_descriptor_heap_host_error(error: GpuError) -> HRESULT {
    match error {
        GpuError::OutOfMemory => E_OUTOFMEMORY,
        _ => E_FAIL,
    }
}

fn create_descriptor_heap_inner(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
) -> (HRESULT, &'static str) {
    create_descriptor_heap_inner_with_probe(
        this,
        desc,
        riid,
        pp_heap,
        desc_out,
        riid_out,
        read_placement_extension,
        validate_placement_range,
    )
}

fn create_descriptor_heap_inner_with_probe<R, V>(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
    read_extension: R,
    validate_range: V,
) -> (HRESULT, &'static str)
where
    R: FnOnce(*const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<DescriptorPlacementExtension>,
    V: FnOnce(usize, usize) -> bool,
{
    if !is_active_device(this) {
        if !pp_heap.is_null() && (pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            // SAFETY: Checked non-null and pointer-aligned caller output slot.
            unsafe { *pp_heap = std::ptr::null_mut() };
        }
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    };
    if pp_heap.is_null() {
        // Capability-test path: validate the descriptor but never read `riid`, probe the
        // extension, allocate storage, or call the host.
        if desc.is_null() {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        *desc_out = Some(d);
        let hr = validate_descriptor_heap_desc(&d);
        if hr != S_OK {
            return (hr, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        return (S_FALSE, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    if !(pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // Clear the caller output before any fallible work.
    // SAFETY: `pp_heap` was checked non-null and pointer-aligned.
    unsafe { *pp_heap = std::ptr::null_mut() };
    if desc.is_null() {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    *desc_out = Some(d);
    let validation = validate_descriptor_heap_desc(&d);
    if validation != S_OK {
        return (validation, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    let riid_copy = if riid.is_null() {
        None
    } else {
        // SAFETY: Checked non-null caller IID; copied once with an unaligned read.
        let guid = unsafe { std::ptr::read_unaligned(riid) };
        *riid_out = Some(guid);
        Some(guid)
    };
    // Placement detection happens only after descriptor validation and only for real creation.
    let extension = read_extension(desc);
    let placement_backing = match classify_placement_extension(&d, extension, validate_range) {
        Ok(backing) => backing,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    if let Some(backing) = placement_backing {
        if !dev
            .state
            .descriptors
            .cpu_range_available(backing.address, backing.byte_len)
        {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    }
    let placed = placement_backing.is_some();
    let shader_visible = d.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    // Create the host heap before allocating local storage/mirror so a host size/memory refusal
    // cannot trigger an eager multi-MiB local allocation first.
    let mut host_heap: Option<DescriptorHeapId> = None;
    let backing_label = match d.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
            let mut hd =
                DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV
                    } else {
                        DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let mut hd = DescriptorHeapDesc::new(DescriptorKind::Sampler, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER
                    } else {
                        DESCRIPTOR_HEAP_BACKING_SAMPLER
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if placed {
                DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY
            } else {
                DESCRIPTOR_HEAP_BACKING_CPU_ONLY
            }
        }
        _ => return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let allocate_last_synced = dev.state.device_origin == DeviceOrigin::Xbox;
    let allocated: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>, Vec<u64>), HRESULT> =
        match placement_backing {
            Some(placed_backing) => try_alloc_descriptor_heap_backing_or_release(
                host_heap,
                || {
                    let mirror = try_alloc_descriptor_heap_mirror(d.num_descriptors)?;
                    let last_synced =
                        try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                    Ok((HeapCpuBacking::Placed(placed_backing), mirror, last_synced))
                },
                |id| dev.state.host.destroy_descriptor_heap(id),
            ),
            None => try_alloc_descriptor_heap_backing_or_release(
                host_heap,
                || {
                    let (storage, mirror) = try_alloc_descriptor_heap_storage(d.num_descriptors)?;
                    let last_synced =
                        try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                    Ok((HeapCpuBacking::Owned(storage), mirror, last_synced))
                },
                |id| dev.state.host.destroy_descriptor_heap(id),
            ),
        };
    let (cpu_backing, slots, last_synced) = match allocated {
        Ok(allocated) => allocated,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let heap = match new_descriptor_heap_with_last_synced(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        d,
        host_heap,
        cpu_backing,
        slots,
        last_synced,
    ) {
        Ok(heap) => heap,
        Err(RegistryInsertError::RangeConflict) => {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        Err(RegistryInsertError::IdExhausted) => {
            return (E_OUTOFMEMORY, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    };
    let hr = match riid_copy {
        Some(guid) => return_com_interface(heap, &guid as *const GUID, pp_heap),
        None => return_com_interface(heap, std::ptr::null(), pp_heap),
    };
    (hr, backing_label)
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(14, "CreateDescriptorHeap", this);
    let mut desc_copy = None;
    let mut riid_copy = None;
    let (hr, backing) =
        create_descriptor_heap_inner(this, desc, riid, pp_heap, &mut desc_copy, &mut riid_copy);
    trace_create_descriptor_heap(this, desc_copy, pp_heap.is_null(), riid_copy, backing, hr);
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device::GetDescriptorHandleIncrementSize` (slot 15): uniform `32` bytes per slot.
///
/// Public docs leave the increment implementation/device specific (it includes padding), but
/// this crate's CPU/GPU handles are self-encoded by `heap.rs` with the single stride
/// `DESCRIPTOR_HANDLE_INCREMENT = 32`, so every `D3D12_DESCRIPTOR_HEAP_TYPE` (including valid
/// types `0..=3`) returns `32` to keep guest handle arithmetic and decoding consistent.
unsafe extern "win64" fn dev_get_descriptor_handle_increment_size(
    this: *mut c_void,
    _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> u32 {
    trace_device_slot(15, "GetDescriptorHandleIncrementSize", this);
    DESCRIPTOR_HANDLE_INCREMENT as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_root_signature(
    this: *mut c_void,
    _node_mask: u32,
    blob_with_root_signature: *const c_void,
    blob_length_in_bytes: usize,
    riid: *const GUID,
    pp_root_signature: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(16, "CreateRootSignature", this);
    if pp_root_signature.is_null() {
        trace_create_root_signature_failure("arg", E_POINTER, "null_pp_root_signature", None);
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_root_signature = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "invalid_device", None);
        return E_INVALIDARG;
    };
    if blob_with_root_signature.is_null() || blob_length_in_bytes == 0 {
        trace_create_root_signature_failure("arg", E_INVALIDARG, "null_or_empty_blob", None);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes valid blob pointer of `blob_length_in_bytes`.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob_with_root_signature as *const u8, blob_length_in_bytes)
    };
    let Some(nyrs) = NyrsRootSignature::decode(bytes) else {
        trace_create_root_signature_failure("decode", E_INVALIDARG, "nyrs_decode_failed", None);
        return E_INVALIDARG;
    };
    let id = match nyrs.create_on_host(&*dev.state.host) {
        Ok(id) => id,
        Err(err) => {
            if d3d12_trace_enabled() {
                trace_create_root_signature_failure("host", E_FAIL, &err.to_string(), Some(&nyrs));
            }
            return E_FAIL;
        }
    };
    let rs_for_trace = d3d12_trace_enabled().then(|| nyrs.clone());
    let rs = new_root_signature(
        Arc::clone(&dev.state.host),
        id,
        nyrs.parameters,
        nyrs.static_samplers,
    );
    let hr = return_com_interface(rs, riid, pp_root_signature);
    if hr < 0 {
        trace_create_root_signature_failure(
            "com",
            hr,
            "return_com_interface_failed",
            rs_for_trace.as_ref(),
        );
    }
    hr
}
}

/// Validate the shared compute-PSO descriptor fields for slots 11 and Xbox slot 62.
///
/// Checks the compute shader bytecode pointer/length and resolves the live root signature
/// COM object, returning its host handle and copied root-signature metadata. No host calls
/// or shader compilation happen here.
unsafe fn validate_compute_pipeline_state(
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> Result<(RootSignatureId, NyrsRootSignature), HRESULT> {
    if desc.cs.shader_bytecode.is_null() || desc.cs.byte_length == 0 {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(desc.root_signature) }) else {
        return Err(E_INVALIDARG);
    };
    let root_sig: RootSignatureId = rs.state.id;
    let rs_meta = NyrsRootSignature {
        parameters: rs.state.parameters.clone(),
        static_samplers: rs.state.static_samplers.clone(),
    };
    Ok((root_sig, rs_meta))
}

/// Default maximum SPIR-V module size (in 32-bit words, i.e. 4 MiB) accepted for host pipeline
/// creation before failing closed with `E_FAIL`.
pub const DEFAULT_MAX_HOST_SPIRV_WORDS: usize = 1_000_000;

const COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR: &str = "compiled_spirv_exceeds_budget";

/// Parse the optional `NYXIA_MAX_SPIRV_WORDS` setting.
///
/// Whitespace is trimmed before parsing as `usize`. A value of `0` disables the budget (unlimited);
/// `None` or any parse error falls back to [`DEFAULT_MAX_HOST_SPIRV_WORDS`].
#[must_use]
pub fn parse_max_host_spirv_words(raw: Option<&str>) -> usize {
    let Some(text) = raw else {
        return DEFAULT_MAX_HOST_SPIRV_WORDS;
    };
    text.trim()
        .parse::<usize>()
        .unwrap_or(DEFAULT_MAX_HOST_SPIRV_WORDS)
}

/// Cached process-wide host SPIR-V word-count budget read from `NYXIA_MAX_SPIRV_WORDS`.
#[must_use]
pub fn max_host_spirv_words() -> usize {
    static MAX_WORDS: OnceLock<usize> = OnceLock::new();
    *MAX_WORDS.get_or_init(|| {
        let raw = std::env::var("NYXIA_MAX_SPIRV_WORDS").ok();
        parse_max_host_spirv_words(raw.as_deref())
    })
}

/// Returns `true` when `limit` is non-zero and `word_len` exceeds `limit`.
#[inline]
#[must_use]
pub(crate) const fn exceeds_host_spirv_word_budget(word_len: usize, limit: usize) -> bool {
    limit > 0 && word_len > limit
}

/// Compile and create the shared compute pipeline object for slots 11 and Xbox slot 62.
///
/// Compiles the compute shader through the device shader cache with root metadata and creates
/// the Gantry compute pipeline, mapping every compile or host error to `E_FAIL`.
unsafe fn create_compute_pipeline_state_object(
    dev: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root_signature: RootSignatureId,
    rs_meta: &NyrsRootSignature,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe {
        create_compute_pipeline_state_object_with_budget(
            dev,
            desc,
            root_signature,
            rs_meta,
            max_host_spirv_words(),
        )
    }
}

unsafe fn create_compute_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    root_signature: RootSignatureId,
    rs_meta: &NyrsRootSignature,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    // SAFETY: Caller validated non-null shader bytecode pointer and non-zero length.
    let cs_bytes = unsafe {
        std::slice::from_raw_parts(desc.cs.shader_bytecode as *const u8, desc.cs.byte_length)
    };
    let trace_on = d3d12_trace_enabled();
    let ordinal = trace_on.then(next_pso_ordinal);
    let started = trace_on.then(std::time::Instant::now);
    let compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_info_and_budget(
            cs_bytes,
            ShaderStage::Compute,
            Some(rs_meta),
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let exceeded_words = compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(compiled.words.len(), max_spirv_words)
            .then_some(compiled.words.len())
    });
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_slow_compile(
            ord,
            PsoTraceStage::Compute,
            compile_us,
            exceeded_words.unwrap_or(compiled.words.len()),
            compiled.required_subgroup_size,
            compiled.cache_hit,
        );
    }
    if let Some(word_count) = exceeded_words {
        if let (Some(ord), Some(t0)) = (ordinal, started) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
            trace_pso_spirv_budget_exceeded(
                ord,
                PsoTraceStage::Compute,
                word_count,
                max_spirv_words,
            );
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Compute,
                duration_us,
                cache_hit: compiled.cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }
    let mut pipe_desc = ComputePipelineDesc::new(
        root_signature,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&compiled.words),
            "main",
        ),
    );
    if let Some(size) = compiled.required_subgroup_size {
        pipe_desc = pipe_desc.with_subgroup_size(size);
    }
    let id = match dev.state.host.create_compute_pipeline(&pipe_desc) {
        Ok(id) => id,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, started) {
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Compute,
                    duration_us,
                    cache_hit: compiled.cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: classify_host_pipeline_error(&err),
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let ok_count = record_successful_compute_pso();
    if let (Some(ord), Some(t0)) = (ordinal, started) {
        let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Compute,
            duration_us,
            cache_hit: compiled.cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
    }
    Ok(new_compute_pipeline(Arc::clone(&dev.state.host), id))
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_compute_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(11, "CreateComputePipelineState", this);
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
    let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(d) } {
        Ok(validated) => validated,
        Err(hr) => return hr,
    };
    let pso = match unsafe { create_compute_pipeline_state_object(dev, d, root_sig, &rs_meta) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    return_com_interface(pso, riid, pp_pipeline_state)
}
}

/// Build the paired Vertex/Pixel diagnostic events emitted when graphics PSO descriptor
/// validation rejects a pipeline after both shaders have already compiled.
fn graphics_pso_validation_failure_events(
    ordinal: u64,
    vs_duration_us: u64,
    vs_cache_hit: bool,
    ps_duration_us: u64,
    ps_cache_hit: bool,
    error: &'static str,
    ok_count: u64,
) -> [PsoDiagEvent; 2] {
    [
        PsoDiagEvent {
            ordinal,
            stage: PsoTraceStage::Vertex,
            duration_us: vs_duration_us,
            cache_hit: vs_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        },
        PsoDiagEvent {
            ordinal,
            stage: PsoTraceStage::Pixel,
            duration_us: ps_duration_us,
            cache_hit: ps_cache_hit,
            category: PsoFailureCategory::InvalidDescriptor,
            error,
            ok_count,
        },
    ]
}

fn trace_graphics_pso_validation_failure(
    ordinal: Option<u64>,
    vs_duration_us: Option<u64>,
    vs_cache_hit: bool,
    ps_duration_us: Option<u64>,
    ps_cache_hit: bool,
    error: &'static str,
) {
    if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
        let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
        for event in graphics_pso_validation_failure_events(
            ord,
            vs_us,
            vs_cache_hit,
            ps_us,
            ps_cache_hit,
            error,
            ok_count,
        ) {
            trace_pso_diag(event);
        }
    }
}

/// Normalize a translated D3D12 [`DepthState`] against the pipeline's depth attachment format.
///
/// Per D3D12 pipeline semantics:
/// - With no depth/stencil attachment (`None` / `DXGI_FORMAT_UNKNOWN`), depth testing, depth
///   writes, and stencil testing are all inactive.
/// - With a depth-only attachment (`!format.has_stencil()`), stencil testing is inactive.
/// - With a combined depth/stencil attachment (`format.has_stencil()`), the state is preserved.
pub(crate) fn sanitize_d3d12_depth_state(
    mut depth: DepthState,
    depth_format: Option<Format>,
) -> DepthState {
    match depth_format {
        None => {
            depth.test = false;
            depth.write = false;
            depth.stencil = None;
        }
        Some(fmt) if !fmt.has_stencil() => {
            depth.stencil = None;
        }
        Some(_) => {}
    }
    depth
}

/// Compile and create the shared graphics pipeline object for slots 10 and 47.
///
/// Preserves exact error ordering and paired Vertex/Pixel `NYXIA_TRACE_D3D12` PSO diagnostics.
unsafe fn create_graphics_pipeline_state_object(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe { create_graphics_pipeline_state_object_with_budget(dev, d, max_host_spirv_words()) }
}

unsafe fn create_graphics_pipeline_state_object_with_budget(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    unsafe { create_graphics_pipeline_state_object_with_budget_slot(dev, d, max_spirv_words, 10) }
}

unsafe fn create_graphics_pipeline_state_object_with_budget_slot(
    dev: &ID3D12Device,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    max_spirv_words: usize,
    slot: u32,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    if d.vs.shader_bytecode.is_null() || d.vs.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_vs",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    if d.ps.shader_bytecode.is_null() || d.ps.byte_length == 0 {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "missing_ps",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
    }
    // SAFETY: Valid `ID3D12RootSignature` pointer.
    let Some(rs) = (unsafe { ID3D12RootSignature::from_raw(d.root_signature) }) else {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason: "invalid_desc",
            subobject_type: None,
            mask: 0,
            ds1_bounds: false,
            ib_cut: 0,
            rts_count: d.num_render_targets,
            rejected_topo: None,
            hr: E_INVALIDARG,
        });
        return Err(E_INVALIDARG);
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
    let trace_on = d3d12_trace_enabled();
    let ordinal = trace_on.then(next_pso_ordinal);
    let vs_started = trace_on.then(std::time::Instant::now);
    let vs_compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_info_and_budget(
            vs_bytes,
            ShaderStage::Vertex,
            Some(&rs_meta),
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(t0)) = (ordinal, vs_started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let duration_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let vs_duration_us =
        vs_started.map(|t0| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
    let vs_cache_hit = vs_compiled.cache_hit;
    let vs_exceeded = vs_compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(vs_compiled.words.len(), max_spirv_words)
            .then_some(vs_compiled.words.len())
    });
    if let Some(word_count) = vs_exceeded {
        if let (Some(ord), Some(vs_us)) = (ordinal, vs_duration_us) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            trace_pso_spirv_budget_exceeded(
                ord,
                PsoTraceStage::Vertex,
                word_count,
                max_spirv_words,
            );
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Vertex,
                duration_us: vs_us,
                cache_hit: vs_cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }

    let ps_started = trace_on.then(std::time::Instant::now);
    let ps_compiled = match dev
        .state
        .shader_cache
        .get_or_compile_with_root_info_and_budget(
            ps_bytes,
            ShaderStage::Fragment,
            Some(&rs_meta),
            max_spirv_words,
        ) {
        Ok(res) => res,
        Err(err) => {
            if let (Some(ord), Some(vs_us), Some(t0)) = (ordinal, vs_duration_us, ps_started) {
                let (category, error) = classify_shader_bridge_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let ps_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us: vs_us,
                    cache_hit: vs_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: false,
                    category,
                    error,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let ps_duration_us =
        ps_started.map(|t0| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
    let ps_cache_hit = ps_compiled.cache_hit;
    let ps_exceeded = ps_compiled.exceeded_budget_words.or_else(|| {
        exceeds_host_spirv_word_budget(ps_compiled.words.len(), max_spirv_words)
            .then_some(ps_compiled.words.len())
    });
    if let Some(word_count) = ps_exceeded {
        if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
            let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
            trace_pso_spirv_budget_exceeded(ord, PsoTraceStage::Pixel, word_count, max_spirv_words);
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Vertex,
                duration_us: vs_us,
                cache_hit: vs_cache_hit,
                category: PsoFailureCategory::Ok,
                error: "none",
                ok_count,
            });
            trace_pso_diag(PsoDiagEvent {
                ordinal: ord,
                stage: PsoTraceStage::Pixel,
                duration_us: ps_us,
                cache_hit: ps_cache_hit,
                category: PsoFailureCategory::UnsupportedShader,
                error: COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR,
                ok_count,
            });
        }
        return Err(E_FAIL);
    }
    let vs_subgroup_size = vs_compiled.required_subgroup_size;
    let ps_subgroup_size = ps_compiled.required_subgroup_size;
    let vs_words = vs_compiled.words;
    let ps_words = ps_compiled.words;

    let mut vertices = Vec::new();
    let mut per_instance_slots = Vec::new();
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
                trace_graphics_pso_validation_failure(
                    ordinal,
                    vs_duration_us,
                    vs_cache_hit,
                    ps_duration_us,
                    ps_cache_hit,
                    "unsupported_vertex_format",
                );
                return Err(E_INVALIDARG);
            };
            let offset = if elem.aligned_byte_offset == D3D12_APPEND_ALIGNED_ELEMENT {
                *slot_offsets.get(&elem.input_slot).unwrap_or(&0)
            } else {
                elem.aligned_byte_offset
            };
            slot_offsets.insert(elem.input_slot, offset + vertex_format_byte_size(vfmt));
            if elem.input_slot_class == 1 && !per_instance_slots.contains(&elem.input_slot) {
                per_instance_slots.push(elem.input_slot);
            }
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
            trace_graphics_pso_validation_failure(
                ordinal,
                vs_duration_us,
                vs_cache_hit,
                ps_duration_us,
                ps_cache_hit,
                "unsupported_rtv_format",
            );
            return Err(E_INVALIDARG);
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
            None => {
                trace_graphics_pso_validation_failure(
                    ordinal,
                    vs_duration_us,
                    vs_cache_hit,
                    ps_duration_us,
                    ps_cache_hit,
                    "unsupported_dsv_format",
                );
                return Err(E_INVALIDARG);
            }
        }
    };

    let base_topology = d3d12_topology_type_to_gantry(d.primitive_topology_type);
    let depth =
        sanitize_d3d12_depth_state(d3d12_depth_to_gantry(&d.depth_stencil_state), depth_format);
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

    let id = match create_host_graphics_pipeline(
        dev.state.host.as_ref(),
        &pipe_desc,
        vs_subgroup_size,
        ps_subgroup_size,
    ) {
        Ok(id) => id,
        Err(err) => {
            if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us)
            {
                let err_name = classify_host_pipeline_error(&err);
                let ok_count = snapshot_gpu_execution_milestones().total_successful_psos();
                let mut rt_fmt_names = [""; 8];
                let rt_len = render_targets.len().min(rt_fmt_names.len());
                for (dst, rt) in rt_fmt_names[..rt_len]
                    .iter_mut()
                    .zip(&render_targets[..rt_len])
                {
                    *dst = format_name(rt.format);
                }
                trace_pso_host_err_detail(&PsoHostErrDetail {
                    ordinal: ord,
                    vs_sg: vs_subgroup_size,
                    ps_sg: ps_subgroup_size,
                    rt_formats: &rt_fmt_names[..rt_len],
                    dsv_format: depth_format.map(format_name),
                    err: err_name,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Vertex,
                    duration_us: vs_us,
                    cache_hit: vs_cache_hit,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count,
                });
                trace_pso_diag(PsoDiagEvent {
                    ordinal: ord,
                    stage: PsoTraceStage::Pixel,
                    duration_us: ps_us,
                    cache_hit: ps_cache_hit,
                    category: PsoFailureCategory::HostPipelineError,
                    error: err_name,
                    ok_count,
                });
            }
            return Err(E_FAIL);
        }
    };
    let ok_count = record_successful_graphics_pso();
    if let (Some(ord), Some(vs_us), Some(ps_us)) = (ordinal, vs_duration_us, ps_duration_us) {
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Vertex,
            duration_us: vs_us,
            cache_hit: vs_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
        trace_pso_diag(PsoDiagEvent {
            ordinal: ord,
            stage: PsoTraceStage::Pixel,
            duration_us: ps_us,
            cache_hit: ps_cache_hit,
            category: PsoFailureCategory::Ok,
            error: "none",
            ok_count,
        });
    }
    let mut variants = HashMap::new();
    variants.insert(base_topology, id);
    let template = GraphicsPipelineTemplate {
        root_signature: rs.state.id,
        vs_words,
        ps_words,
        vertices,
        per_instance_slots,
        render_targets,
        depth_format,
        depth,
        raster,
        sample_count,
        base_topology,
        vertex_subgroup_size: vs_subgroup_size,
        fragment_subgroup_size: ps_subgroup_size,
        variants: Mutex::new(variants),
    };
    Ok(new_graphics_pipeline(Arc::clone(&dev.state.host), template))
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_graphics_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(10, "CreateGraphicsPipelineState", this);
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
    let pso = match unsafe { create_graphics_pipeline_state_object(dev, d) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    return_com_interface(pso, riid, pp_pipeline_state)
}
}

const STREAM_ALIGN: usize = align_of::<*mut c_void>();

#[inline]
fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    Some(value.checked_add(mask)? & !mask)
}

/// Win64 `(payload_align, payload_size)` for a valid `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE`.
///
/// Returns `None` for reserved (`23`) or out-of-range (`>= 30`) discriminants.
const fn pipeline_stream_subobject_layout(
    subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
) -> Option<(usize, usize)> {
    Some(match subobject_type {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => (8, 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE => (8, 16),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT => (8, 32),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => (4, 328),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => (4, 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 => (4, 44),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => (4, 52),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => (4, 36),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => (4, 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => (4, 56),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING => (8, 24),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2 => (4, 60),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2 => (4, 40),
        _ => return None,
    })
}

#[derive(Default)]
struct CreatePipelineStateTrace {
    stream_present: bool,
    kind: &'static str,
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<GUID>,
    reject_reason: Option<&'static str>,
    reject_subobj: Option<u32>,
    ds1_bounds: bool,
    ib_cut: u32,
    rts_count: u32,
    rejected_topo: Option<u32>,
}

impl CreatePipelineStateTrace {
    fn note_first_unsupported(&mut self, reason: &'static str, subobj: u32) {
        if self.reject_reason.is_none() {
            self.reject_reason = Some(reason);
            self.reject_subobj = Some(subobj);
        }
    }

    fn set_reject(&mut self, reason: &'static str, subobj: Option<u32>) {
        self.reject_reason = Some(reason);
        self.reject_subobj = subobj;
    }

    fn emit_reject(&self, slot: u32, reason: &'static str, hr: HRESULT) {
        trace_pso_stream_reject(&PsoStreamRejectDetail {
            slot,
            reason,
            subobject_type: self.reject_subobj,
            mask: self.subobject_mask,
            ds1_bounds: self.ds1_bounds,
            ib_cut: self.ib_cut,
            rts_count: self.rts_count,
            rejected_topo: self.rejected_topo,
            hr,
        });
    }
}

struct ParsedPipelineStateStream {
    seen_mask: u32,
    effective_shader_mask: u32,
    saw_unsupported: bool,
    root_signature: Option<*mut c_void>,
    vs: Option<D3D12_SHADER_BYTECODE>,
    ps: Option<D3D12_SHADER_BYTECODE>,
    cs: Option<D3D12_SHADER_BYTECODE>,
    blend: Option<D3D12_BLEND_DESC>,
    sample_mask: Option<u32>,
    rasterizer: Option<D3D12_RASTERIZER_DESC>,
    depth_stencil: Option<D3D12_DEPTH_STENCIL_DESC>,
    input_layout: Option<D3D12_INPUT_LAYOUT_DESC>,
    primitive_topology: Option<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    rt_formats: D3D12_RT_FORMAT_ARRAY,
    dsv_format: Option<DXGI_FORMAT>,
    sample_desc: Option<DXGI_SAMPLE_DESC>,
    node_mask: Option<u32>,
    flags: Option<u32>,
}

/// Parse and validate a `D3D12_PIPELINE_STATE_STREAM_DESC` buffer sequentially using unaligned
/// reads only, never constructing a `&[u8]` slice spanning unparsed bytes.
unsafe fn parse_pipeline_state_stream(
    base: *const u8,
    size_in_bytes: usize,
    origin: DeviceOrigin,
    trace: &mut CreatePipelineStateTrace,
) -> Result<ParsedPipelineStateStream, HRESULT> {
    const DS_FAMILY_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2);
    const RS_FAMILY_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2);

    let mut out = ParsedPipelineStateStream {
        seen_mask: 0,
        effective_shader_mask: 0,
        saw_unsupported: false,
        root_signature: None,
        vs: None,
        ps: None,
        cs: None,
        blend: None,
        sample_mask: None,
        rasterizer: None,
        depth_stencil: None,
        input_layout: None,
        primitive_topology: None,
        rt_formats: D3D12_RT_FORMAT_ARRAY::default(),
        dsv_format: None,
        sample_desc: None,
        node_mask: None,
        flags: None,
    };

    let mut cursor = 0usize;
    while cursor < size_in_bytes {
        if size_in_bytes - cursor < 4 {
            trace.set_reject("invalid_desc", None);
            return Err(E_INVALIDARG);
        }
        // SAFETY: `cursor + 4 <= size_in_bytes` within the validated stream buffer.
        let subobject_type = unsafe { std::ptr::read_unaligned(base.add(cursor).cast::<u32>()) };
        if subobject_type == 23 || subobject_type >= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID {
            trace.set_reject("unknown_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        let bit = 1u32 << subobject_type;
        if out.seen_mask & bit != 0 {
            trace.set_reject("duplicate_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        let next_mask = out.seen_mask | bit;
        if (next_mask & DS_FAMILY_MASK).count_ones() > 1
            || (next_mask & RS_FAMILY_MASK).count_ones() > 1
        {
            trace.set_reject("duplicate_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        out.seen_mask = next_mask;
        trace.subobject_mask = next_mask;
        trace.subobject_count += 1;

        let Some((payload_align, payload_size)) = pipeline_stream_subobject_layout(subobject_type)
        else {
            trace.set_reject("unknown_subobject", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        let Some(payload_off) = checked_align_up(cursor + 4, payload_align) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        let Some(payload_end) = payload_off.checked_add(payload_size) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        if payload_end > size_in_bytes {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        }

        // SAFETY: Every read below is bounded by `payload_off + size_of::<T>() <= payload_end <= size_in_bytes`
        // and uses `ptr::read_unaligned`.
        unsafe {
            let ptr = base.add(payload_off);
            match subobject_type {
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => {
                    out.root_signature = Some(std::ptr::read_unaligned(ptr.cast::<*mut c_void>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS => {
                    out.vs = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS => {
                    out.ps = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS => {
                    out.cs = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_SHADER_BYTECODE>(),
                    ));
                    out.effective_shader_mask |= bit;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => {
                    out.blend = Some(std::ptr::read_unaligned(ptr.cast::<D3D12_BLEND_DESC>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK => {
                    out.sample_mask = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => {
                    out.rasterizer = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_RASTERIZER_DESC>(),
                    ));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
                    out.depth_stencil = Some(std::ptr::read_unaligned(
                        ptr.cast::<D3D12_DEPTH_STENCIL_DESC>(),
                    ));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
                    let il = std::ptr::read_unaligned(ptr.cast::<D3D12_INPUT_LAYOUT_DESC>());
                    if il.num_elements > 0 && il.input_element_descs.is_null() {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.input_layout = Some(il);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE => {
                    match std::ptr::read_unaligned(ptr.cast::<u32>()) {
                        0 => {}
                        val @ (1 | 2) => {
                            trace.ib_cut = val;
                            trace
                                .note_first_unsupported("unsupported_ib_strip_cut", subobject_type);
                            out.saw_unsupported = true;
                        }
                        _ => {
                            trace.set_reject("invalid_desc", Some(subobject_type));
                            return Err(E_INVALIDARG);
                        }
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY => {
                    let topo = std::ptr::read_unaligned(ptr.cast::<u32>());
                    match topo {
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE => {
                            out.primitive_topology = Some(topo);
                        }
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE
                        | D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD
                            if origin == DeviceOrigin::Xbox =>
                        {
                            out.primitive_topology = Some(topo);
                        }
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH => {
                            if trace.reject_reason.is_none() {
                                trace.rejected_topo = Some(topo);
                            }
                            trace.note_first_unsupported(
                                "unsupported_patch_topology",
                                subobject_type,
                            );
                            out.saw_unsupported = true;
                        }
                        _ => {
                            trace.rejected_topo = Some(topo);
                            trace.set_reject("invalid_desc", Some(subobject_type));
                            return Err(E_INVALIDARG);
                        }
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
                    let rt = std::ptr::read_unaligned(ptr.cast::<D3D12_RT_FORMAT_ARRAY>());
                    trace.rts_count = rt.num_render_targets;
                    if rt.num_render_targets > 8 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.rt_formats = rt;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => {
                    out.dsv_format = Some(std::ptr::read_unaligned(ptr.cast::<DXGI_FORMAT>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => {
                    let sd = std::ptr::read_unaligned(ptr.cast::<DXGI_SAMPLE_DESC>());
                    if sd.count == 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    out.sample_desc = Some(sd);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK => {
                    out.node_mask = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO => {
                    let cached =
                        std::ptr::read_unaligned(ptr.cast::<D3D12_CACHED_PIPELINE_STATE>());
                    if cached.p_cached_blob.is_null() && cached.cached_blob_size_in_bytes != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {
                    out.flags = Some(std::ptr::read_unaligned(ptr.cast::<u32>()));
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
                    let ds1 = std::ptr::read_unaligned(ptr.cast::<D3D12_DEPTH_STENCIL_DESC1>());
                    if ds1.depth_bounds_test_enable != 0 {
                        trace.ds1_bounds = true;
                        trace.note_first_unsupported("unsupported_depth_bounds", subobject_type);
                        out.saw_unsupported = true;
                    } else {
                        out.depth_stencil = Some(ds1.prefix());
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => {
                    let bc = std::ptr::read_unaligned(ptr.cast::<D3D12_SHADER_BYTECODE>());
                    if bc.shader_bytecode.is_null() && bc.byte_length != 0 {
                        trace.set_reject("invalid_desc", Some(subobject_type));
                        return Err(E_INVALIDARG);
                    }
                    if bc.byte_length != 0 {
                        out.effective_shader_mask |= bit;
                        trace.note_first_unsupported("unsupported_shader_stage", subobject_type);
                        out.saw_unsupported = true;
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE => {
                    trace.note_first_unsupported("unsupported_subobject", subobject_type);
                    out.saw_unsupported = true;
                }
                _ => {
                    trace.set_reject("unknown_subobject", Some(subobject_type));
                    return Err(E_INVALIDARG);
                }
            }
        }

        let Some(next_cursor) = checked_align_up(payload_end, STREAM_ALIGN) else {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        };
        if next_cursor > size_in_bytes && payload_end < size_in_bytes {
            trace.set_reject("invalid_desc", Some(subobject_type));
            return Err(E_INVALIDARG);
        }
        cursor = next_cursor;
    }

    Ok(out)
}

unsafe fn create_pipeline_state_inner(
    this: *mut c_void,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
    trace: &mut CreatePipelineStateTrace,
    slot: u32,
) -> HRESULT {
    const GFX_SHADER_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS);
    const GFX_ONLY_STATE_MASK: u32 = (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1)
        | (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2);

    trace_device_slot(slot, "CreatePipelineState", this);
    if pp_pipeline_state.is_null() {
        trace.emit_reject(slot, "invalid_desc", E_POINTER);
        return E_POINTER;
    }
    if !(pp_pipeline_state as usize).is_multiple_of(STREAM_ALIGN) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Non-null, aligned out pointer; zeroed before any other validation.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    };
    if desc.is_null() {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Non-null descriptor pointer; copied with an unaligned read.
    let stream_desc = unsafe { std::ptr::read_unaligned(desc) };
    if stream_desc.size_in_bytes == 0 || stream_desc.p_pipeline_state_subobject_stream.is_null() {
        trace.emit_reject(slot, "empty_stream", E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace.stream_present = true;
    if stream_desc.size_in_bytes > isize::MAX as usize {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    let base = stream_desc.p_pipeline_state_subobject_stream as *const u8;
    if !(base as usize).is_multiple_of(STREAM_ALIGN) {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if (base as usize)
        .checked_add(stream_desc.size_in_bytes)
        .is_none()
    {
        trace.emit_reject(slot, "invalid_desc", E_INVALIDARG);
        return E_INVALIDARG;
    }

    let parsed = match unsafe {
        parse_pipeline_state_stream(
            base,
            stream_desc.size_in_bytes,
            dev.state.device_origin,
            trace,
        )
    } {
        Ok(parsed) => parsed,
        Err(hr) => {
            trace.emit_reject(slot, trace.reject_reason.unwrap_or("invalid_desc"), hr);
            return hr;
        }
    };

    let has_cs = parsed.seen_mask & (1 << D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS) != 0;
    let has_gfx_shader = parsed.effective_shader_mask & GFX_SHADER_MASK != 0;
    let has_gfx_only_state = parsed.seen_mask & GFX_ONLY_STATE_MASK != 0;

    if has_cs && (has_gfx_shader || has_gfx_only_state) {
        trace.kind = "mixed";
        trace.emit_reject(slot, "mixed_cs_gfx", E_INVALIDARG);
        return E_INVALIDARG;
    }
    if parsed.saw_unsupported {
        trace.kind = "unsupported";
        trace.emit_reject(
            slot,
            trace.reject_reason.unwrap_or("unsupported_subobject"),
            E_NOTIMPL,
        );
        return E_NOTIMPL;
    }

    let pso = if has_cs {
        trace.kind = "compute";
        let Some(cs) = parsed.cs else {
            trace.emit_reject(slot, "missing_cs", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: parsed.root_signature.unwrap_or(std::ptr::null_mut()),
            cs,
            node_mask: parsed.node_mask.unwrap_or(0),
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: parsed.flags.unwrap_or(0),
        };
        let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(&cs_desc) } {
            Ok(validated) => validated,
            Err(hr) => {
                let reason = if cs_desc.cs.shader_bytecode.is_null() || cs_desc.cs.byte_length == 0
                {
                    "missing_cs"
                } else {
                    "invalid_desc"
                };
                trace.emit_reject(slot, reason, hr);
                return hr;
            }
        };
        match unsafe { create_compute_pipeline_state_object(dev, &cs_desc, root_sig, &rs_meta) } {
            Ok(pso) => pso,
            Err(hr) => return hr,
        }
    } else if parsed.vs.is_some() || parsed.ps.is_some() {
        trace.kind = "graphics";
        let Some(vs) = parsed.vs else {
            trace.emit_reject(slot, "missing_vs", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let Some(ps) = parsed.ps else {
            trace.emit_reject(slot, "missing_ps", E_INVALIDARG);
            return E_INVALIDARG;
        };
        let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: parsed.root_signature.unwrap_or(std::ptr::null_mut()),
            vs,
            ps,
            blend_state: parsed.blend.unwrap_or_default(),
            sample_mask: parsed.sample_mask.unwrap_or(u32::MAX),
            rasterizer_state: parsed.rasterizer.unwrap_or_default(),
            depth_stencil_state: parsed.depth_stencil.unwrap_or_default(),
            input_layout: parsed.input_layout.unwrap_or_default(),
            primitive_topology_type: parsed
                .primitive_topology
                .unwrap_or(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
            num_render_targets: parsed.rt_formats.num_render_targets,
            rtv_formats: parsed.rt_formats.rt_formats,
            dsv_format: parsed.dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN),
            sample_desc: parsed.sample_desc.unwrap_or_default(),
            node_mask: parsed.node_mask.unwrap_or(0),
            flags: parsed.flags.unwrap_or(0),
        };
        match unsafe {
            create_graphics_pipeline_state_object_with_budget_slot(
                dev,
                &gfx_desc,
                max_host_spirv_words(),
                slot,
            )
        } {
            Ok(pso) => pso,
            Err(hr) => return hr,
        }
    } else {
        trace.kind = "none";
        let reason = if trace.subobject_count == 0 {
            "empty_stream"
        } else {
            "invalid_desc"
        };
        trace.emit_reject(slot, reason, E_INVALIDARG);
        return E_INVALIDARG;
    };

    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null; unaligned read allowed.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(pso, riid_ptr, pp_pipeline_state)
}

nyxia_guest_fn! {
/// `ID3D12Device2::CreatePipelineState` (slot 47).
pub(crate) unsafe extern "win64" fn dev_create_pipeline_state(
    this: *mut c_void,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
) -> HRESULT {
    let mut trace = CreatePipelineStateTrace {
        kind: "none",
        ..Default::default()
    };
    let hr =
        unsafe { create_pipeline_state_inner(this, desc, riid, pp_pipeline_state, &mut trace, 47) };
    trace_create_pipeline_state(
        this,
        trace.stream_present,
        trace.kind,
        trace.subobject_count,
        trace.subobject_mask,
        trace.riid.as_ref(),
        !pp_pipeline_state.is_null(),
        hr,
    );
    hr
}
}

nyxia_guest_fn! {
/// Xbox-origin device discovery slot 86 (`CreatePipelineState` stream handler).
///
/// Shares the widened [`crate::xbox_device::XboxDeviceExtensionFn`] signature; only the first
/// four register words (`this`, `desc`, `riid`, `pp_pipeline_state`) are interpreted and all
/// trailing stack words are ignored. Windows-origin callers receive `E_NOTIMPL` without
/// dereferencing any argument other than checking the live device header.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_pipeline_state(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    _arg4: usize,
    _arg5: usize,
    _arg6: usize,
    _arg7: usize,
    _arg8: usize,
    _arg9: usize,
    _arg10: usize,
) -> i32 {
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_NOTIMPL;
    }
    let desc = arg1 as *const D3D12_PIPELINE_STATE_STREAM_DESC;
    let riid = arg2 as *const GUID;
    let pp_pipeline_state = arg3 as *mut *mut c_void;
    let mut trace = CreatePipelineStateTrace {
        kind: "none",
        ..Default::default()
    };
    // SAFETY: Same pointer validation contract as `dev_create_pipeline_state`.
    let hr =
        unsafe { create_pipeline_state_inner(this, desc, riid, pp_pipeline_state, &mut trace, 86) };
    trace_create_pipeline_state_slot(
        86,
        this,
        trace.stream_present,
        trace.kind,
        trace.subobject_count,
        trace.subobject_mask,
        trace.riid.as_ref(),
        !pp_pipeline_state.is_null(),
        hr,
    );
    hr
}
}

fn resolve_descriptor_destination(
    dev: &ID3D12Device,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    expected_type: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> Option<ResolvedCpuDescriptor> {
    let resolved = dev.state.descriptors.resolve_cpu_handle(dest)?;
    if resolved.entry.desc.ty != expected_type {
        return None;
    }
    if resolved.slot >= resolved.entry.desc.num_descriptors {
        return None;
    }
    Some(resolved)
}

fn resolve_or_auto_import_xbox_host_address(
    dev: &DeviceState,
    guest_va: u64,
    min_span_bytes: u64,
) -> Result<(u64, u64), &'static str> {
    dev.uma_importer
        .resolve_or_auto_import_host_address(guest_va, min_span_bytes)
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_constant_buffer_view(
    this: *mut c_void,
    desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(17, "CreateConstantBufferView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    let null_view = Descriptor::Buffer(BufferView::raw(0, 0));
    if desc.is_null() {
        let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, null_view);
        return;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { *desc };
    if d.buffer_location == 0 || d.size_in_bytes == 0 {
        let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, null_view);
        return;
    }
    let (address, size) = match resolve_or_auto_import_xbox_host_address(
        &dev.state,
        d.buffer_location,
        u64::from(d.size_in_bytes).max(1),
    ) {
        Ok((host_addr, rem)) => {
            let clamped = u64::from(d.size_in_bytes).min(rem);
            if clamped == 0 && dev.state.device_origin == DeviceOrigin::Xbox {
                return;
            }
            (host_addr, clamped)
        }
        Err(reason) if dev.state.device_origin == DeviceOrigin::Xbox => {
            trace_va_translate_miss_with_span(
                "CreateConstantBufferView",
                reason,
                u64::from(d.size_in_bytes),
            );
            return;
        }
        Err(_) => (d.buffer_location, u64::from(d.size_in_bytes)),
    };
    let view = Descriptor::Buffer(BufferView::raw(address, size));
    let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, view);
}
}

const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: DXGI_FORMAT = 21;
const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: DXGI_FORMAT = 22;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: DXGI_FORMAT = 46;
const DXGI_FORMAT_X24_TYPELESS_G8_UINT: DXGI_FORMAT = 47;

/// Returns the combined depth-stencil [`Format`] when `view_dxgi_fmt` is a DXGI
/// single-plane depth-only or stencil-only SRV view format matching `resource_fmt`.
fn depth_stencil_plane_srv_format(
    view_dxgi_fmt: DXGI_FORMAT,
    resource_fmt: Format,
) -> Option<Format> {
    match (view_dxgi_fmt, resource_fmt) {
        (
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
            | DXGI_FORMAT_R16_UNORM_X8_TYPELESS
            | DXGI_FORMAT_X16_TYPELESS_G8_UINT,
            Format::D32FloatS8Uint,
        ) => Some(Format::D32FloatS8Uint),
        (
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS | DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            Format::D24UnormS8Uint,
        ) => Some(Format::D24UnormS8Uint),
        _ => None,
    }
}

/// Resolves the storage companion format requested for a dual depth+UAV resource view.
///
/// Maps depth/stencil plane alias formats to their bit-compatible color companion formats
/// (`R32Float` for depth aliases on `D32FloatS8Uint`, `R32Uint` for `R24_UNORM_X8_TYPELESS` on
/// `D24UnormS8Uint`, and `R8Uint` for stencil aliases on combined depth-stencil formats), and
/// applies lossless `R16_UNORM`/`R16_UNORM_X8_TYPELESS` -> `R32Float` promotion on Xbox
/// `DXGI_FORMAT_D16_UNORM_S8_UINT` resources backed by `Format::D32FloatS8Uint`.
fn resolve_dual_uav_storage_format(
    dual: &DualDepthUavState,
    view_dxgi_fmt: DXGI_FORMAT,
) -> Result<Format, &'static str> {
    if view_dxgi_fmt == DXGI_FORMAT_UNKNOWN {
        return dual.sole_storage_format().ok_or("unknown_uav_format");
    }
    let mapped = match (dual.depth_format, view_dxgi_fmt) {
        (
            Format::D32FloatS8Uint,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS | DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
        ) => Some(Format::R32Float),
        (Format::D24UnormS8Uint, DXGI_FORMAT_R24_UNORM_X8_TYPELESS) => Some(Format::R32Uint),
        (
            Format::D32FloatS8Uint,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X16_TYPELESS_G8_UINT,
        )
        | (Format::D24UnormS8Uint, DXGI_FORMAT_X24_TYPELESS_G8_UINT) => Some(Format::R8Uint),
        _ => dxgi_to_format(view_dxgi_fmt),
    };
    mapped
        .map(|fmt| {
            DualDepthUavState::resolve_storage_view_format(
                dual.guest_dxgi_format,
                dual.depth_format,
                view_dxgi_fmt,
                fmt,
            )
        })
        .ok_or("unsupported_format")
}

/// Maps D3D12 depth-aliasing SRV formats (`R16_UNORM` on `D16Unorm`, `R32_FLOAT` on
/// `D32Float`) to the backing depth format for non-dual depth textures.
///
/// Dual depth+UAV textures route `R16_UNORM` and `R32_FLOAT` SRVs to their color storage
/// companion instead, so callers must only invoke this on non-dual textures.
fn resolve_non_dual_depth_srv_format(resource_fmt: Format, view_fmt: Format) -> Format {
    match (resource_fmt, view_fmt) {
        (Format::D16Unorm, Format::R16Unorm) => Format::D16Unorm,
        (Format::D32Float, Format::R32Float) => Format::D32Float,
        _ => view_fmt,
    }
}

/// Selects the [`TextureAspect`] for a shader resource view.
///
/// Sampled image descriptors cannot use combined `TextureAspect::DepthStencil`.
/// For `D32FloatS8Uint` and `D24UnormS8Uint`, stencil-plane DXGI view formats
/// (`22` / `47` / `120`) select [`TextureAspect::Stencil`], while depth-plane formats
/// (`21` / `46` / `119`), `DXGI_FORMAT_UNKNOWN`, and combined formats select
/// [`TextureAspect::Depth`].
fn srv_aspect_for_format(view_dxgi_fmt: DXGI_FORMAT, target_fmt: Format) -> TextureAspect {
    match target_fmt {
        Format::D32FloatS8Uint
            if matches!(
                view_dxgi_fmt,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X16_TYPELESS_G8_UINT
            ) =>
        {
            TextureAspect::Stencil
        }
        Format::D32FloatS8Uint => TextureAspect::Depth,
        Format::D24UnormS8Uint if view_dxgi_fmt == DXGI_FORMAT_X24_TYPELESS_G8_UINT => {
            TextureAspect::Stencil
        }
        Format::D24UnormS8Uint => TextureAspect::Depth,
        _ => target_fmt.aspect(),
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_shader_resource_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(18, "CreateShaderResourceView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    if resource.is_null() {
        let _ = write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(BufferView::raw(0, 0)),
        );
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    match res.state.inner.handle {
        ResourceHandle::Buffer(buf_id) => {
            let (offset, size, stride) = if desc.is_null() {
                (0u64, res.state.inner.desc.width, 0u32)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let stride = d.structure_byte_stride;
                let elem_bytes = if stride > 0 { u64::from(stride) } else { 4 };
                (
                    d.first_element_or_mip.saturating_mul(elem_bytes),
                    u64::from(d.num_elements_or_mips).saturating_mul(elem_bytes),
                    stride,
                )
            };
            let base = if let Some(addr) = dev
                .state
                .host
                .buffer_address(buf_id)
                .ok()
                .filter(|&b| b != 0)
            {
                let Some(addr) = addr.checked_add(res.state.inner.host_buffer_offset()) else {
                    return;
                };
                addr
            } else if dev.state.device_origin == DeviceOrigin::Xbox {
                let min_span = offset.saturating_add(size).max(1);
                match resolve_or_auto_import_xbox_host_address(
                    &dev.state,
                    res.state.inner.gpu_address,
                    min_span,
                ) {
                    Ok((addr, _)) => addr,
                    Err(reason) => {
                        trace_va_translate_miss_with_span(
                            "CreateShaderResourceView",
                            reason,
                            min_span,
                        );
                        return;
                    }
                }
            } else {
                res.state.inner.gpu_address
            };
            let Some(address) = base.checked_add(offset) else {
                return;
            };
            let bv = if stride > 0 {
                BufferView::structured(address, size, stride)
            } else {
                BufferView::raw(address, size)
            };
            let _ = write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(bv),
            );
        }
        ResourceHandle::Texture { id, format } => {
            let rd = res.state.inner.desc;
            let dual = res.state.inner.dual_depth_uav.as_ref();
            let tex_mips = u32::from(rd.mip_levels).max(1);
            let tex_layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                u32::from(rd.depth_or_array_size).max(1)
            };
            let should_trace =
                dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
            let (view_fmt, view_dxgi_fmt, view_dim, view_dimension, base_mip, mip_count, base_layer, layer_count, sub_err) =
                if desc.is_null() {
                    let vdim = match rd.dimension {
                        D3D12_RESOURCE_DIMENSION_TEXTURE1D => TextureViewDimension::D1,
                        D3D12_RESOURCE_DIMENSION_TEXTURE3D => TextureViewDimension::D3,
                        _ if tex_layers > 1 => TextureViewDimension::D2Array,
                        _ => TextureViewDimension::D2,
                    };
                    (
                        format,
                        DXGI_FORMAT_UNKNOWN,
                        0,
                        vdim,
                        0,
                        1,
                        0,
                        if tex_layers > 1 { tex_layers } else { 1 },
                        None,
                    )
                } else {
                    // SAFETY: Checked non-null.
                    let d = unsafe { &*desc };
                    let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                        format
                    } else {
                        dxgi_to_format(d.format)
                            .or_else(|| depth_stencil_plane_srv_format(d.format, format))
                            .unwrap_or(format)
                    };
                    let base_mip = (d.first_element_or_mip & 0xFFFF_FFFF) as u32;
                    let raw_mip_hi = (d.first_element_or_mip >> 32) as u32;
                    let vdim = match (rd.dimension, d.view_dimension) {
                        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D) => {
                            TextureViewDimension::D1
                        }
                        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY) => {
                            TextureViewDimension::D2Array
                        }
                        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURE3D) => {
                            TextureViewDimension::D3
                        }
                        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBE) => {
                            TextureViewDimension::Cube
                        }
                        (
                            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        ) => TextureViewDimension::CubeArray,
                        _ => TextureViewDimension::D2,
                    };
                    let remaining_mips = tex_mips.saturating_sub(base_mip);
                    let is_array_or_cube = matches!(
                        d.view_dimension,
                        D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURECUBE
                            | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY
                    );
                    let mip_count = if raw_mip_hi != 0 {
                        if raw_mip_hi == u32::MAX {
                            remaining_mips.max(1)
                        } else {
                            raw_mip_hi.min(remaining_mips.max(1))
                        }
                    } else if !is_array_or_cube && d.num_elements_or_mips != 0 {
                        if d.num_elements_or_mips == u32::MAX {
                            remaining_mips.max(1)
                        } else {
                            d.num_elements_or_mips.max(1)
                        }
                    } else {
                        1
                    };
                    let (base_layer, layer_count, err) = if base_mip >= tex_mips && is_array_or_cube {
                        (0, 0, Some("invalid_subresource"))
                    } else {
                        match d.view_dimension {
                            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                                let first = d.num_elements_or_mips;
                                if first >= tex_layers {
                                    (first, 0, Some("invalid_subresource"))
                                } else {
                                    let rem = tex_layers - first;
                                    let raw = d.structure_byte_stride;
                                    let count = if raw == 0 || raw == u32::MAX {
                                        rem
                                    } else {
                                        raw.min(rem)
                                    };
                                    if count == 0 {
                                        (first, 0, Some("invalid_subresource"))
                                    } else {
                                        (first, count, None)
                                    }
                                }
                            }
                            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                                if tex_layers < 6 || rd.width != u64::from(rd.height) {
                                    (0, 6, Some("invalid_subresource"))
                                } else {
                                    (0, 6, None)
                                }
                            }
                            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                                let first = d.num_elements_or_mips;
                                let rem = tex_layers.saturating_sub(first);
                                if first % 6 != 0
                                    || first >= tex_layers
                                    || rd.width != u64::from(rd.height)
                                    || rem < 6
                                {
                                    (first, 0, Some("invalid_subresource"))
                                } else {
                                    let raw_cubes = d.structure_byte_stride;
                                    let count = if raw_cubes == 0 || raw_cubes == u32::MAX {
                                        Some((rem / 6) * 6)
                                    } else {
                                        raw_cubes.checked_mul(6).filter(|&n| n > 0 && n <= rem)
                                    };
                                    match count {
                                        Some(c) => (first, c, None),
                                        None => (first, 0, Some("invalid_subresource")),
                                    }
                                }
                            }
                            _ => (0, 1, None),
                        }
                    };
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        vdim,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        err,
                    )
                };
            let (target_id, target_fmt, backing, route_err) = if let Some(dual) = dual {
                if view_dxgi_fmt == DXGI_FORMAT_UNKNOWN || view_fmt == dual.depth_format {
                    (dual.depth_id, dual.depth_format, Some("depth"), None)
                } else {
                    let storage_fmt = DualDepthUavState::resolve_storage_view_format(
                        dual.guest_dxgi_format,
                        dual.depth_format,
                        view_dxgi_fmt,
                        view_fmt,
                    );
                    if DualDepthUavState::compatible_storage_format(dual.depth_format, storage_fmt)
                    {
                        match dual.ensure_storage(&*dev.state.host, storage_fmt) {
                            Ok((sid, _)) => (sid, storage_fmt, Some("storage"), None),
                            Err(e) => (dual.depth_id, storage_fmt, Some("storage"), Some(e)),
                        }
                    } else {
                        (
                            dual.depth_id,
                            storage_fmt,
                            None,
                            Some("incompatible_view_format"),
                        )
                    }
                }
            } else {
                (id, resolve_non_dual_depth_srv_format(format, view_fmt), None, None)
            };
            let status = if let Some(err) = sub_err.or(route_err) {
                err
            } else {
                let view_desc = TextureViewDesc {
                    texture: target_id,
                    dimension: view_dimension,
                    format: target_fmt,
                    aspect: srv_aspect_for_format(view_dxgi_fmt, target_fmt),
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                };
                match dev.state.host.create_texture_view(&view_desc) {
                    Ok(view_id) => {
                        if !write_shader_descriptor(
                            &dev.state,
                            &resolved.entry,
                            resolved.slot,
                            Descriptor::Texture(view_id),
                        ) {
                            dev.state.host.destroy_texture_view(view_id);
                            "host_write_failed"
                        } else {
                            if let Some(dual) = dual {
                                if backing == Some("depth") {
                                    dual.has_depth_srv.store(true, Ordering::Release);
                                } else if backing == Some("storage")
                                    && let Some(aspect) = DualDepthUavState::storage_sync_aspect(
                                        dual.depth_format,
                                        target_fmt,
                                    )
                                {
                                    dual.mark_storage_srv_for_aspect(aspect);
                                }
                            }
                            "ok"
                        }
                    }
                    Err(err) => classify_host_pipeline_error(&err),
                }
            };
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 18,
                    method: "CreateShaderResourceView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim,
                    view_dxgi_fmt,
                    resolved_fmt: format_name(target_fmt),
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_unordered_access_view(
    this: *mut c_void,
    resource: *mut c_void,
    _counter_resource: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(19, "CreateUnorderedAccessView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    if resource.is_null() {
        let _ = write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(BufferView::raw(0, 0)),
        );
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    match res.state.inner.handle {
        ResourceHandle::Buffer(buf_id) => {
            let (offset, size, stride, buf_fmt) = if desc.is_null() {
                (0u64, res.state.inner.desc.width, 0u32, None)
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let stride = d.structure_byte_stride;
                let typed_fmt = if stride == 0 && d.format != DXGI_FORMAT_UNKNOWN {
                    dxgi_to_format(d.format)
                } else {
                    None
                };
                let elem_bytes = if stride > 0 {
                    u64::from(stride)
                } else if let Some(fmt) = typed_fmt {
                    u64::from(fmt.bytes_per_pixel().unwrap_or(4))
                } else {
                    4
                };
                (
                    d.first_element_or_mip.saturating_mul(elem_bytes),
                    u64::from(d.num_elements_or_plane).saturating_mul(elem_bytes),
                    stride,
                    typed_fmt,
                )
            };
            let base = if let Some(addr) = dev
                .state
                .host
                .buffer_address(buf_id)
                .ok()
                .filter(|&b| b != 0)
            {
                let Some(addr) = addr.checked_add(res.state.inner.host_buffer_offset()) else {
                    return;
                };
                addr
            } else if dev.state.device_origin == DeviceOrigin::Xbox {
                let min_span = offset.saturating_add(size).max(1);
                match resolve_or_auto_import_xbox_host_address(
                    &dev.state,
                    res.state.inner.gpu_address,
                    min_span,
                ) {
                    Ok((addr, _)) => addr,
                    Err(reason) => {
                        trace_va_translate_miss_with_span(
                            "CreateUnorderedAccessView",
                            reason,
                            min_span,
                        );
                        return;
                    }
                }
            } else {
                res.state.inner.gpu_address
            };
            let Some(address) = base.checked_add(offset) else {
                return;
            };
            let bv = BufferView {
                address,
                size,
                stride,
                format: buf_fmt,
            };
            let _ = write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(bv),
            );
        }
        ResourceHandle::Texture { id, format } => {
            let rd = res.state.inner.desc;
            let res_dim = rd.dimension;
            let total_layers = u32::from(rd.depth_or_array_size).max(1);
            let (view_fmt, view_dxgi_fmt, view_dim, base_mip, base_layer, layer_count, is_array, uav_sub) =
                if desc.is_null() {
                    let sub = (res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D).then_some(
                        UavTextureSubresource {
                            base_mip: 0,
                            base_layer: 0,
                            layer_count: total_layers,
                        },
                    );
                    (
                        format,
                        DXGI_FORMAT_UNKNOWN,
                        0,
                        0,
                        0,
                        total_layers,
                        total_layers > 1,
                        sub,
                    )
                } else {
                    // SAFETY: Checked non-null.
                    let d = unsafe { &*desc };
                    let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                        format
                    } else {
                        dxgi_to_format(d.format).unwrap_or(format)
                    };
                    let mip_slice = (d.first_element_or_mip & 0xFFFF_FFFF) as u32;
                    match d.view_dimension {
                        4 if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                            let sub = UavTextureSubresource {
                                base_mip: mip_slice,
                                base_layer: 0,
                                layer_count: 1,
                            };
                            (fmt, d.format, d.view_dimension, mip_slice, 0, 1, false, Some(sub))
                        }
                        5 if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                            let first_layer = (d.first_element_or_mip >> 32) as u32;
                            let count = if d.num_elements_or_plane == u32::MAX
                                || d.num_elements_or_plane == 0
                            {
                                total_layers.saturating_sub(first_layer).max(1)
                            } else {
                                d.num_elements_or_plane
                            };
                            let sub = UavTextureSubresource {
                                base_mip: mip_slice,
                                base_layer: first_layer,
                                layer_count: count,
                            };
                            (
                                fmt,
                                d.format,
                                d.view_dimension,
                                mip_slice,
                                first_layer,
                                count,
                                true,
                                Some(sub),
                            )
                        }
                        _ => (fmt, d.format, d.view_dimension, mip_slice, 0, 1, false, None),
                    }
                };
            let dual = res.state.inner.dual_depth_uav.as_ref();
            let should_trace =
                dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
            let (target_id, target_fmt, backing, route_err) = if let Some(dual) = dual {
                match resolve_dual_uav_storage_format(dual, view_dxgi_fmt) {
                    Err(e) => (dual.depth_id, view_fmt, Some("storage"), Some(e)),
                    Ok(rf) => match dual.ensure_storage(&*dev.state.host, rf) {
                        Ok((sid, _)) => (sid, rf, Some("storage"), None),
                        Err(e) => (dual.depth_id, rf, Some("storage"), Some(e)),
                    },
                }
            } else {
                (id, view_fmt, None, None)
            };
            let status = if let Some(err) = route_err {
                err
            } else {
                let mut view_desc =
                    TextureViewDesc::level_zero(target_id, target_fmt).with_mips(base_mip, 1);
                view_desc.base_layer = base_layer;
                view_desc.layer_count = layer_count;
                if is_array {
                    view_desc.dimension = TextureViewDimension::D2Array;
                }
                match dev.state.host.create_texture_view(&view_desc) {
                    Ok(view_id) => {
                        if write_shader_descriptor_with_uav_subresource(
                            &dev.state,
                            &resolved.entry,
                            resolved.slot,
                            Descriptor::StorageTexture(view_id),
                            uav_sub,
                        ) {
                            if let Some(dual) = dual
                                && let Some(aspect) = DualDepthUavState::storage_sync_aspect(
                                    dual.depth_format,
                                    target_fmt,
                                )
                            {
                                dual.register_uav_view_aspect(view_id, aspect);
                            }
                            "ok"
                        } else {
                            dev.state.host.destroy_texture_view(view_id);
                            "host_write_failed"
                        }
                    }
                    Err(err) => classify_host_pipeline_error(&err),
                }
            };
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 19,
                    method: "CreateUnorderedAccessView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim,
                    view_dxgi_fmt,
                    resolved_fmt: format_name(target_fmt),
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        }
    }
}
}

/// Return a static privacy-safe name for a Gantry [`Format`].
const fn format_name(fmt: Format) -> &'static str {
    match fmt {
        Format::R32G32B32A32Float => "R32G32B32A32Float",
        Format::R32G32B32A32Uint => "R32G32B32A32Uint",
        Format::R32G32B32A32Sint => "R32G32B32A32Sint",
        Format::R32G32B32Float => "R32G32B32Float",
        Format::R16G16B16A16Float => "R16G16B16A16Float",
        Format::R16G16B16A16Unorm => "R16G16B16A16Unorm",
        Format::R16G16B16A16Uint => "R16G16B16A16Uint",
        Format::R16G16B16A16Snorm => "R16G16B16A16Snorm",
        Format::R16G16B16A16Sint => "R16G16B16A16Sint",
        Format::R32G32Float => "R32G32Float",
        Format::R32G32Uint => "R32G32Uint",
        Format::R32G32Sint => "R32G32Sint",
        Format::D32FloatS8Uint => "D32FloatS8Uint",
        Format::R10G10B10A2Unorm => "R10G10B10A2Unorm",
        Format::R10G10B10A2Uint => "R10G10B10A2Uint",
        Format::R11G11B10Float => "R11G11B10Float",
        Format::R8G8B8A8Unorm => "R8G8B8A8Unorm",
        Format::R8G8B8A8UnormSrgb => "R8G8B8A8UnormSrgb",
        Format::R8G8B8A8Uint => "R8G8B8A8Uint",
        Format::R8G8B8A8Snorm => "R8G8B8A8Snorm",
        Format::R8G8B8A8Sint => "R8G8B8A8Sint",
        Format::R16G16Float => "R16G16Float",
        Format::R16G16Unorm => "R16G16Unorm",
        Format::R16G16Uint => "R16G16Uint",
        Format::R16G16Snorm => "R16G16Snorm",
        Format::R16G16Sint => "R16G16Sint",
        Format::D32Float => "D32Float",
        Format::R32Float => "R32Float",
        Format::R32Uint => "R32Uint",
        Format::R32Sint => "R32Sint",
        Format::D24UnormS8Uint => "D24UnormS8Uint",
        Format::R8G8Unorm => "R8G8Unorm",
        Format::R8G8Uint => "R8G8Uint",
        Format::R8G8Snorm => "R8G8Snorm",
        Format::R8G8Sint => "R8G8Sint",
        Format::R16Float => "R16Float",
        Format::D16Unorm => "D16Unorm",
        Format::R16Unorm => "R16Unorm",
        Format::R16Uint => "R16Uint",
        Format::R16Snorm => "R16Snorm",
        Format::R16Sint => "R16Sint",
        Format::R8Unorm => "R8Unorm",
        Format::R8Uint => "R8Uint",
        Format::R8Snorm => "R8Snorm",
        Format::R8Sint => "R8Sint",
        Format::A8Unorm => "A8Unorm",
        Format::R9G9B9E5Ufloat => "R9G9B9E5Ufloat",
        Format::Bc1Unorm => "Bc1Unorm",
        Format::Bc1UnormSrgb => "Bc1UnormSrgb",
        Format::Bc2Unorm => "Bc2Unorm",
        Format::Bc2UnormSrgb => "Bc2UnormSrgb",
        Format::Bc3Unorm => "Bc3Unorm",
        Format::Bc3UnormSrgb => "Bc3UnormSrgb",
        Format::Bc4Unorm => "Bc4Unorm",
        Format::Bc4Snorm => "Bc4Snorm",
        Format::Bc5Unorm => "Bc5Unorm",
        Format::Bc5Snorm => "Bc5Snorm",
        Format::B5G6R5Unorm => "B5G6R5Unorm",
        Format::B5G5R5A1Unorm => "B5G5R5A1Unorm",
        Format::B8G8R8A8Unorm => "B8G8R8A8Unorm",
        Format::B8G8R8A8UnormSrgb => "B8G8R8A8UnormSrgb",
        Format::Bc6hUfloat => "Bc6hUfloat",
        Format::Bc6hSfloat => "Bc6hSfloat",
        Format::Bc7Unorm => "Bc7Unorm",
        Format::Bc7UnormSrgb => "Bc7UnormSrgb",
        _ => "Unknown",
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_render_target_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(20, "CreateRenderTargetView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_rtv_dsv_create("RTV", "null_dev", "none", "none", 0, 0);
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        trace_rtv_dsv_create("RTV", "null_res", "none", "none", 0, 0);
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        trace_rtv_dsv_create("RTV", "not_texture", "none", "none", 0, 0);
        return;
    };
    let tex_fmt = format_name(format);
    let Some(resolved) = resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
    else {
        trace_rtv_dsv_create("RTV", "bad_dest", tex_fmt, "none", 0, 0);
        return;
    };
    let (view_fmt, dim, base_mip) = if desc.is_null() {
        (format, 0, 0)
    } else {
        // SAFETY: Checked non-null.
        let d = unsafe { &*desc };
        let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
            format
        } else {
            dxgi_to_format(d.format).unwrap_or(format)
        };
        (fmt, d.view_dimension, d.mip_slice)
    };
    let view_fmt_name = format_name(view_fmt);
    let view_id = match dev
        .state
        .host
        .create_texture_view(&TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, 1))
    {
        Ok(view_id) => view_id,
        Err(err) => {
            trace_rtv_dsv_create(
                "RTV",
                classify_host_pipeline_error(&err),
                tex_fmt,
                view_fmt_name,
                dim,
                base_mip,
            );
            return;
        }
    };
    let old_view = {
        let mut slots = resolved
            .entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(target) = slots.get_mut(resolved.slot as usize) else {
            drop(slots);
            dev.state.host.destroy_texture_view(view_id);
            trace_rtv_dsv_create("RTV", "slot_oob", tex_fmt, view_fmt_name, dim, base_mip);
            return;
        };
        let old = match *target {
            CpuDescriptorSlot::Rtv { view, .. } => Some(view),
            _ => None,
        };
        *target = CpuDescriptorSlot::Rtv {
            view: view_id,
            texture: id,
            format: view_fmt,
            width: res.state.inner.desc.width as u32,
            height: res.state.inner.desc.height,
            mip: base_mip,
        };
        old
    };
    if let Some(old) = old_view {
        if old != view_id {
            dev.state.host.destroy_texture_view(old);
        }
    }
    crate::resource::register_trace_rtv_resource(&dev.state.host, id, &res.state.inner);
    trace_rtv_dsv_create("RTV", "ok", tex_fmt, view_fmt_name, dim, base_mip);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_depth_stencil_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(21, "CreateDepthStencilView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_rtv_dsv_create("DSV", "null_dev", "none", "none", 0, 0);
        return;
    };
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        trace_rtv_dsv_create("DSV", "null_res", "none", "none", 0, 0);
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        trace_rtv_dsv_create("DSV", "not_texture", "none", "none", 0, 0);
        return;
    };
    let rd = res.state.inner.desc;
    let dual = res.state.inner.dual_depth_uav.as_ref();
    let backing = dual.map(|_| "depth");
    let should_trace =
        dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
    let tex_fmt = format_name(format);
    let Some(resolved) = resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
    else {
        trace_rtv_dsv_create("DSV", "bad_dest", tex_fmt, "none", 0, 0);
        if should_trace {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 21,
                method: "CreateDepthStencilView",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                res_width: rd.width,
                res_height: rd.height,
                res_depth_or_array: rd.depth_or_array_size,
                res_mips: rd.mip_levels,
                view_dim: 0,
                view_dxgi_fmt: DXGI_FORMAT_UNKNOWN,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
                status: "bad_dest",
                backing,
            });
        }
        return;
    };
    let tex_mips = u32::from(rd.mip_levels).max(1);
    let tex_layers = u32::from(rd.depth_or_array_size).max(1);
    let (view_fmt, view_dxgi_fmt, dim, view_dimension, base_mip, base_layer, layer_count, sub_err) =
        if desc.is_null() {
            let vdim = match rd.dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D if tex_layers > 1 => {
                    TextureViewDimension::D1Array
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => TextureViewDimension::D1,
                _ if tex_layers > 1 => TextureViewDimension::D2Array,
                _ => TextureViewDimension::D2,
            };
            (
                format,
                DXGI_FORMAT_UNKNOWN,
                D3D12_DSV_DIMENSION_UNKNOWN,
                vdim,
                0,
                0,
                tex_layers,
                None,
            )
        } else {
            // SAFETY: Checked non-null.
            let d = unsafe { &*desc };
            let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                format
            } else {
                dxgi_to_format(d.format).unwrap_or(format)
            };
            match d.view_dimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D1,
                    d.mip_slice,
                    0,
                    1,
                    (d.mip_slice >= tex_mips).then_some("invalid_subresource"),
                ),
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                    let first = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if d.array_size == 0 || d.array_size == u32::MAX {
                        rem
                    } else {
                        d.array_size.min(rem)
                    };
                    let err = (d.mip_slice >= tex_mips || first >= tex_layers || count == 0)
                        .then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D1Array,
                        d.mip_slice,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                    let first = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if d.array_size == 0 || d.array_size == u32::MAX {
                        rem
                    } else {
                        d.array_size.min(rem)
                    };
                    let err = (d.mip_slice >= tex_mips || first >= tex_layers || count == 0)
                        .then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D2Array,
                        d.mip_slice,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2DMS => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D2,
                    0,
                    0,
                    1,
                    None,
                ),
                D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                    // Win32 `D3D12_TEX2DMS_ARRAY_DSV` starts at `+0x0C` with `FirstArraySlice`,
                    // followed by `ArraySize` at `+0x10`.
                    let first = d.mip_slice;
                    let raw_size = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if raw_size == 0 || raw_size == u32::MAX {
                        rem
                    } else {
                        raw_size.min(rem)
                    };
                    let err =
                        (first >= tex_layers || count == 0).then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D2Array,
                        0,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_UNKNOWN | D3D12_DSV_DIMENSION_TEXTURE2D | _ => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D2,
                    d.mip_slice,
                    0,
                    1,
                    (d.mip_slice >= tex_mips).then_some("invalid_subresource"),
                ),
            }
        };
    let view_fmt_name = format_name(view_fmt);
    let dual_err = dual.and_then(|d| {
        if view_fmt != d.depth_format {
            Some("incompatible_depth_format")
        } else {
            None
        }
    });
    if let Some(status) = sub_err.or(dual_err) {
        trace_rtv_dsv_create("DSV", status, tex_fmt, view_fmt_name, dim, base_mip);
        if should_trace {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 21,
                method: "CreateDepthStencilView",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                res_width: rd.width,
                res_height: rd.height,
                res_depth_or_array: rd.depth_or_array_size,
                res_mips: rd.mip_levels,
                view_dim: dim,
                view_dxgi_fmt,
                resolved_fmt: view_fmt_name,
                base_mip,
                mip_count: 1,
                base_layer,
                layer_count,
                status,
                backing,
            });
        }
        return;
    }
    let target_id = dual.map_or(id, |d| d.depth_id);
    let view_desc = TextureViewDesc {
        texture: target_id,
        dimension: view_dimension,
        format: view_fmt,
        aspect: view_fmt.aspect(),
        base_mip,
        mip_count: 1,
        base_layer,
        layer_count,
    };
    let view_id = match dev.state.host.create_texture_view(&view_desc) {
        Ok(view_id) => view_id,
        Err(err) => {
            let status = classify_host_pipeline_error(&err);
            trace_rtv_dsv_create("DSV", status, tex_fmt, view_fmt_name, dim, base_mip);
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 21,
                    method: "CreateDepthStencilView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim: dim,
                    view_dxgi_fmt,
                    resolved_fmt: view_fmt_name,
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
            return;
        }
    };
    let old_view = {
        let mut slots = resolved
            .entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(target) = slots.get_mut(resolved.slot as usize) else {
            drop(slots);
            dev.state.host.destroy_texture_view(view_id);
            trace_rtv_dsv_create("DSV", "slot_oob", tex_fmt, view_fmt_name, dim, base_mip);
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 21,
                    method: "CreateDepthStencilView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim: dim,
                    view_dxgi_fmt,
                    resolved_fmt: view_fmt_name,
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status: "slot_oob",
                    backing,
                });
            }
            return;
        };
        let old = match *target {
            CpuDescriptorSlot::Dsv { view, .. } => Some(view),
            _ => None,
        };
        *target = CpuDescriptorSlot::Dsv {
            view: view_id,
            texture: target_id,
            format: view_fmt,
            mip: base_mip,
            base_layer,
            layer_count,
            res_dxgi_fmt: rd.format,
            res_flags: rd.flags,
        };
        old
    };
    if let Some(old) = old_view {
        if old != view_id {
            dev.state.host.destroy_texture_view(old);
        }
    }
    trace_rtv_dsv_create("DSV", "ok", tex_fmt, view_fmt_name, dim, base_mip);
    if should_trace {
        trace_depth_uav_view(&DepthUavViewDiag {
            slot: 21,
            method: "CreateDepthStencilView",
            res_dxgi_fmt: rd.format,
            res_flags: rd.flags,
            res_width: rd.width,
            res_height: rd.height,
            res_depth_or_array: rd.depth_or_array_size,
            res_mips: rd.mip_levels,
            view_dim: dim,
            view_dxgi_fmt,
            resolved_fmt: view_fmt_name,
            base_mip,
            mip_count: 1,
            base_layer,
            layer_count,
            status: "ok",
            backing,
        });
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_sampler(
    this: *mut c_void,
    desc: *const D3D12_SAMPLER_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(22, "CreateSampler", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if desc.is_null() {
        return;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        return;
    };
    // SAFETY: Checked non-null.
    let sampler = d3d12_sampler_to_gantry(unsafe { &*desc });
    let _ = write_shader_descriptor(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        Descriptor::Sampler(sampler),
    );
}
}

fn write_shader_descriptor(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
) -> bool {
    write_shader_descriptor_with_uav_subresource(state, heap, slot, desc, None)
}

fn write_shader_descriptor_with_uav_subresource(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
    uav_sub: Option<UavTextureSubresource>,
) -> bool {
    if slot >= heap.desc.num_descriptors {
        return false;
    }
    let Some(host_heap) = heap.host_heap else {
        return false;
    };
    let is_xbox = state.device_origin == DeviceOrigin::Xbox;
    // Intern token BEFORE locking `heap.slots` to preserve strict lock order (`tokens` alone).
    let token_words = is_xbox
        .then(|| {
            state
                .descriptors
                .intern_xbox_token(heap.desc.ty, desc, uav_sub)
        })
        .flatten();
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let Some(target) = slots.get_mut(slot as usize) else {
        return false;
    };
    if state
        .host
        .write_descriptors(host_heap, slot, &[desc])
        .is_err()
    {
        return false;
    }
    state
        .host
        .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
    *target = CpuDescriptorSlot::Shader(desc);
    heap.set_uav_subresource(slot, uav_sub);
    if is_xbox {
        let words = token_words.unwrap_or([0; 4]);
        let _ = state.descriptors.write_xbox_slot_token(heap, slot, words);
    }
    true
}

/// Maximum descriptor-copy ranges accepted per call.
///
/// Aligned with the per-heap descriptor safety cap so copies covering a maximum-size heap
/// (including one single-descriptor range per slot) are not rejected. Larger range arrays are
/// refused safely before dereferencing guest arrays.
const MAX_DESCRIPTOR_COPY_RANGES: u32 = MAX_DESCRIPTOR_HEAP_DESCRIPTORS;

/// Maximum total descriptors copied in one call (bounded snapshot/copy memory).
///
/// This is eight times the per-heap safety cap; a copy spanning more total descriptors across
/// many heaps hits this documented bounded implementation cap rather than allocating unbounded
/// memory.
const MAX_DESCRIPTOR_COPY_TOTAL: u64 = (MAX_DESCRIPTOR_HEAP_DESCRIPTORS as u64) * 8;

#[derive(Clone)]
struct DescriptorCopyRange {
    entry: Arc<HeapEntry>,
    start_slot: u32,
    count: u32,
}

struct DescriptorCopyChunk {
    dst_entry: Arc<HeapEntry>,
    dst_slot: u32,
    src_entry: Arc<HeapEntry>,
    src_slot: u32,
    count: u32,
}

struct PreparedDescriptorWrite {
    dst_entry: Arc<HeapEntry>,
    dst_slot: u32,
    replacement: CpuDescriptorSlot,
}

fn validate_copy_range(
    resolved: ResolvedCpuDescriptor,
    count: u32,
    heaps_type: u32,
    is_source: bool,
    device_origin: DeviceOrigin,
) -> Option<DescriptorCopyRange> {
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return None;
    }
    let entry = resolved.entry;
    if entry.desc.ty != heaps_type {
        return None;
    }
    if is_source
        && device_origin == DeviceOrigin::Windows
        && (entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0
    {
        return None;
    }
    let end = resolved.slot.checked_add(count)?;
    if end > entry.desc.num_descriptors {
        return None;
    }
    Some(DescriptorCopyRange {
        entry,
        start_slot: resolved.slot,
        count,
    })
}

unsafe fn parse_copy_ranges(
    dev: &ID3D12Device,
    num_ranges: u32,
    starts: *const c_void,
    sizes: *const u32,
    heaps_type: u32,
    is_source: bool,
    total: &mut u64,
) -> Option<Vec<DescriptorCopyRange>> {
    if num_ranges > MAX_DESCRIPTOR_COPY_RANGES {
        return None;
    }
    if num_ranges == 0 {
        return Some(Vec::new());
    }
    if starts.is_null() || (starts as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>() != 0 {
        return None;
    }
    if !sizes.is_null() && (sizes as usize) % align_of::<u32>() != 0 {
        return None;
    }
    let mut ranges = Vec::new();
    ranges.try_reserve_exact(num_ranges as usize).ok()?;
    for i in 0..num_ranges {
        let idx = i as usize;
        // SAFETY: `starts` was checked non-null and aligned for `num_ranges` handles.
        let handle = unsafe {
            std::ptr::read_unaligned((starts as *const D3D12_CPU_DESCRIPTOR_HANDLE).add(idx))
        };
        let count = if sizes.is_null() {
            1
        } else {
            // SAFETY: `sizes` was checked non-null and aligned for `num_ranges` u32 values.
            unsafe { std::ptr::read_unaligned(sizes.add(idx)) }
        };
        let resolved = dev.state.descriptors.resolve_cpu_handle(handle)?;
        let range = validate_copy_range(
            resolved,
            count,
            heaps_type,
            is_source,
            dev.state.device_origin,
        )?;
        *total = total.checked_add(u64::from(count))?;
        if *total > MAX_DESCRIPTOR_COPY_TOTAL {
            return None;
        }
        ranges.push(range);
    }
    Some(ranges)
}

fn build_copy_chunks(
    dest: &[DescriptorCopyRange],
    src: &[DescriptorCopyRange],
    total: u64,
) -> Option<Vec<DescriptorCopyChunk>> {
    if total == 0 {
        return Some(Vec::new());
    }
    let cap = dest.len().checked_add(src.len())?;
    let mut chunks = Vec::new();
    chunks.try_reserve(cap).ok()?;
    let mut di = 0usize;
    let mut si = 0usize;
    let mut d_off = 0u32;
    let mut s_off = 0u32;
    let mut copied = 0u64;
    loop {
        while di < dest.len() && d_off >= dest[di].count {
            di += 1;
            d_off = 0;
        }
        while si < src.len() && s_off >= src[si].count {
            si += 1;
            s_off = 0;
        }
        if di >= dest.len() || si >= src.len() {
            break;
        }
        let d_rem = dest[di].count - d_off;
        let s_rem = src[si].count - s_off;
        let n = d_rem.min(s_rem);
        if n == 0 {
            return None;
        }
        let dst_slot = dest[di].start_slot.checked_add(d_off)?;
        let src_slot = src[si].start_slot.checked_add(s_off)?;
        let dst_end = dst_slot.checked_add(n)?;
        let src_end = src_slot.checked_add(n)?;
        if dst_end > dest[di].entry.desc.num_descriptors
            || src_end > src[si].entry.desc.num_descriptors
        {
            return None;
        }
        chunks.push(DescriptorCopyChunk {
            dst_entry: Arc::clone(&dest[di].entry),
            dst_slot,
            src_entry: Arc::clone(&src[si].entry),
            src_slot,
            count: n,
        });
        d_off = d_off.checked_add(n)?;
        s_off = s_off.checked_add(n)?;
        copied = copied.checked_add(u64::from(n))?;
        if copied > total {
            return None;
        }
    }
    if copied != total {
        return None;
    }
    Some(chunks)
}

fn snapshot_copy_sources(
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> Option<Vec<CpuDescriptorSlot>> {
    let total_usize = usize::try_from(total).ok()?;
    let mut snapshot = Vec::new();
    snapshot.try_reserve_exact(total_usize).ok()?;
    for chunk in chunks {
        let src_slots = chunk
            .src_entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let start = chunk.src_slot as usize;
        let end = start.checked_add(chunk.count as usize)?;
        let range = src_slots.get(start..end)?;
        let new_len = snapshot.len().checked_add(range.len())?;
        if new_len > total_usize {
            return None;
        }
        snapshot.extend_from_slice(range);
    }
    Some(snapshot)
}

fn copy_host_descriptor_chunks(
    host: &dyn HostGpu,
    descriptors: &DescriptorRegistry,
    device_origin: DeviceOrigin,
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> bool {
    if chunks.is_empty() {
        return true;
    }
    let is_xbox = device_origin == DeviceOrigin::Xbox;
    if is_xbox {
        let mut sv_copied = 0u64;
        for chunk in chunks {
            // Mirror any raw-copied Xbox tokens in the source range before snapshotting or
            // copying so chained `Create*View -> memcpy -> CopyDescriptors*` stays coherent.
            descriptors.sync_heap_range(
                host,
                &chunk.src_entry,
                chunk.src_slot,
                chunk.count,
                "copy_src",
            );
            if (chunk.src_entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
                sv_copied = sv_copied.saturating_add(u64::from(chunk.count));
            }
        }
        if sv_copied > 0 {
            trace_xbox_copy_desc_sv(sv_copied);
        }
    }
    let mut copies = Vec::new();
    if copies.try_reserve_exact(chunks.len()).is_err() {
        return false;
    }
    for chunk in chunks {
        let (Some(dst_heap), Some(src_heap)) =
            (chunk.dst_entry.host_heap, chunk.src_entry.host_heap)
        else {
            return false;
        };
        copies.push(DescriptorCopy::new(
            DescriptorRange::new(dst_heap, chunk.dst_slot, chunk.count),
            DescriptorRange::new(src_heap, chunk.src_slot, chunk.count),
        ));
    }
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let uav_snapshot: Option<Vec<Option<UavTextureSubresource>>> = is_xbox.then(|| {
        let mut out = Vec::with_capacity(snapshot.len());
        for chunk in chunks {
            for i in 0..chunk.count {
                out.push(chunk.src_entry.get_uav_subresource(chunk.src_slot + i));
            }
        }
        out
    });
    if host.copy_descriptors(&copies).is_err() {
        return false;
    }
    let mut cursor = 0usize;
    for chunk in chunks {
        let count = chunk.count as usize;
        let Some(slice_end) = cursor.checked_add(count) else {
            return false;
        };
        let Some(src_slice) = snapshot.get(cursor..slice_end) else {
            return false;
        };
        if let Some(dst_heap) = chunk.dst_entry.host_heap {
            host.descriptors_written(DescriptorRange::new(dst_heap, chunk.dst_slot, chunk.count));
        }
        let start = chunk.dst_slot as usize;
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        let mut dst_slots = chunk
            .dst_entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(dst_slice) = dst_slots.get_mut(start..end) else {
            return false;
        };
        dst_slice.copy_from_slice(src_slice);
        drop(dst_slots);
        chunk.dst_entry.copy_uav_subresources_from(
            &chunk.src_entry,
            chunk.src_slot,
            chunk.dst_slot,
            chunk.count,
        );
        if let Some(ref uavs) = uav_snapshot {
            for (i, slot_val) in src_slice.iter().enumerate() {
                let dst_slot = chunk.dst_slot + i as u32;
                match *slot_val {
                    CpuDescriptorSlot::Shader(desc) => {
                        let uav_sub = uavs.get(cursor + i).copied().flatten();
                        descriptors.record_xbox_slot_token(
                            &chunk.dst_entry,
                            dst_slot,
                            desc,
                            uav_sub,
                        );
                    }
                    CpuDescriptorSlot::Empty => {
                        let _ =
                            descriptors.write_xbox_slot_token(&chunk.dst_entry, dst_slot, [0; 4]);
                    }
                    _ => {}
                }
            }
        }
        cursor = slice_end;
    }
    cursor == snapshot.len()
}

fn destroy_texture_views(host: &dyn HostGpu, views: &[TextureViewId]) {
    for &view in views {
        host.destroy_texture_view(view);
    }
}

fn copy_cpu_view_descriptor_chunks(
    host: &dyn HostGpu,
    chunks: &[DescriptorCopyChunk],
    heaps_type: u32,
    total: u64,
) -> bool {
    if chunks.is_empty() {
        return true;
    }
    let Ok(total_usize) = usize::try_from(total) else {
        return false;
    };
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let mut writes = Vec::new();
    if writes.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut old_views = Vec::new();
    if old_views.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut prepared_views = Vec::new();
    if prepared_views.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut cursor = 0usize;
    for chunk in chunks {
        let count = chunk.count as usize;
        let Some(slice_end) = cursor.checked_add(count) else {
            destroy_texture_views(host, &prepared_views);
            return false;
        };
        let Some(src_slice) = snapshot.get(cursor..slice_end) else {
            destroy_texture_views(host, &prepared_views);
            return false;
        };
        for (offset, slot) in src_slice.iter().enumerate() {
            let Some(dst_slot) = chunk.dst_slot.checked_add(offset as u32) else {
                destroy_texture_views(host, &prepared_views);
                return false;
            };
            if dst_slot >= chunk.dst_entry.desc.num_descriptors {
                destroy_texture_views(host, &prepared_views);
                return false;
            }
            let replacement = match *slot {
                CpuDescriptorSlot::Empty => CpuDescriptorSlot::Empty,
                CpuDescriptorSlot::Rtv {
                    texture,
                    format,
                    width,
                    height,
                    mip,
                    ..
                } if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV => {
                    let Ok(view) = host.create_texture_view(
                        &TextureViewDesc::level_zero(texture, format).with_mips(mip, 1),
                    ) else {
                        destroy_texture_views(host, &prepared_views);
                        return false;
                    };
                    prepared_views.push(view);
                    CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        format,
                        width,
                        height,
                        mip,
                    }
                }
                CpuDescriptorSlot::Dsv {
                    texture,
                    format,
                    mip,
                    base_layer,
                    layer_count,
                    res_dxgi_fmt,
                    res_flags,
                    ..
                } if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
                    let mut view_desc =
                        TextureViewDesc::level_zero(texture, format).with_mips(mip, 1);
                    view_desc.base_layer = base_layer;
                    view_desc.layer_count = layer_count;
                    if layer_count > 1 {
                        view_desc.dimension = TextureViewDimension::D2Array;
                    }
                    let Ok(view) = host.create_texture_view(&view_desc) else {
                        destroy_texture_views(host, &prepared_views);
                        return false;
                    };
                    prepared_views.push(view);
                    CpuDescriptorSlot::Dsv {
                        view,
                        texture,
                        format,
                        mip,
                        base_layer,
                        layer_count,
                        res_dxgi_fmt,
                        res_flags,
                    }
                }
                _ => {
                    destroy_texture_views(host, &prepared_views);
                    return false;
                }
            };
            writes.push(PreparedDescriptorWrite {
                dst_entry: Arc::clone(&chunk.dst_entry),
                dst_slot,
                replacement,
            });
        }
        cursor = slice_end;
    }
    if cursor != snapshot.len() || writes.len() != total_usize {
        destroy_texture_views(host, &prepared_views);
        return false;
    }
    for write in &writes {
        let old_view = {
            let mut dst_slots = write
                .dst_entry
                .slots
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let Some(target) = dst_slots.get_mut(write.dst_slot as usize) else {
                drop(dst_slots);
                if let CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } =
                    write.replacement
                {
                    host.destroy_texture_view(view);
                }
                continue;
            };
            let old = match *target {
                CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } => {
                    Some(view)
                }
                _ => None,
            };
            *target = write.replacement;
            old
        };
        if let Some(old) = old_view {
            old_views.push(old);
        }
    }
    for old in old_views {
        host.destroy_texture_view(old);
    }
    true
}

fn copy_descriptor_ranges(
    dev: &ID3D12Device,
    heaps_type: u32,
    dest: &[DescriptorCopyRange],
    src: &[DescriptorCopyRange],
    total: u64,
) {
    if total == 0 {
        return;
    }
    let Some(chunks) = build_copy_chunks(dest, src, total) else {
        return;
    };
    if chunks.is_empty() {
        return;
    }
    match heaps_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let _ = copy_host_descriptor_chunks(
                &*dev.state.host,
                &dev.state.descriptors,
                dev.state.device_origin,
                &chunks,
                total,
            );
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            let _ = copy_cpu_view_descriptor_chunks(&*dev.state.host, &chunks, heaps_type, total);
        }
        _ => {}
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_copy_descriptors(
    this: *mut c_void,
    num_dest_ranges: u32,
    dest_range_starts: *const c_void,
    dest_range_sizes: *const u32,
    num_src_ranges: u32,
    src_range_starts: *const c_void,
    src_range_sizes: *const u32,
    heaps_type: u32,
) {
    trace_device_slot(23, "CopyDescriptors", this);
    if !is_active_device(this) {
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return;
    }
    let mut dest_total = 0u64;
    let mut src_total = 0u64;
    // SAFETY: `parse_copy_ranges` validates count caps, pointer presence/alignment, and reads
    // only within the validated range counts.
    let Some(dest_ranges) = (unsafe {
        parse_copy_ranges(
            dev,
            num_dest_ranges,
            dest_range_starts,
            dest_range_sizes,
            heaps_type,
            false,
            &mut dest_total,
        )
    }) else {
        return;
    };
    // SAFETY: Same as destination range parsing.
    let Some(src_ranges) = (unsafe {
        parse_copy_ranges(
            dev,
            num_src_ranges,
            src_range_starts,
            src_range_sizes,
            heaps_type,
            true,
            &mut src_total,
        )
    }) else {
        return;
    };
    if dest_total != src_total {
        return;
    }
    copy_descriptor_ranges(dev, heaps_type, &dest_ranges, &src_ranges, dest_total);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_copy_descriptors_simple(
    this: *mut c_void,
    num_descriptors: u32,
    dest_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    src_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    heaps_type: u32,
) {
    trace_device_slot(24, "CopyDescriptorsSimple", this);
    if !is_active_device(this) {
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return;
    }
    if num_descriptors == 0 || u64::from(num_descriptors) > MAX_DESCRIPTOR_COPY_TOTAL {
        return;
    }
    let Some(dst_resolved) = dev.state.descriptors.resolve_cpu_handle(dest_range_start) else {
        return;
    };
    let Some(src_resolved) = dev.state.descriptors.resolve_cpu_handle(src_range_start) else {
        return;
    };
    let Some(dst_range) = validate_copy_range(
        dst_resolved,
        num_descriptors,
        heaps_type,
        false,
        dev.state.device_origin,
    ) else {
        return;
    };
    let Some(src_range) = validate_copy_range(
        src_resolved,
        num_descriptors,
        heaps_type,
        true,
        dev.state.device_origin,
    ) else {
        return;
    };
    let dest_ranges = [dst_range];
    let src_ranges = [src_range];
    copy_descriptor_ranges(
        dev,
        heaps_type,
        &dest_ranges,
        &src_ranges,
        u64::from(num_descriptors),
    );
}
}

struct CreateSampler2Trace {
    desc: Option<D3D12_SAMPLER_DESC2>,
    status: &'static str,
}

nyxia_guest_fn! {
/// `ID3D12Device11::CreateSampler2` (slot 79, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx` is `pDesc` and `r8` is the 8-byte
/// `DestDescriptor` handle value; any trailing words are unread. The public method returns
/// `void`, so the wrapper returns `S_OK` in `eax` and callers ignore it.
unsafe extern "win64" fn dev_create_sampler2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
    _a4: usize,
) -> HRESULT {
    let mut trace = CreateSampler2Trace {
        desc: None,
        status: "skipped-invalid-device",
    };
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: a2 };
    // SAFETY: Windows-origin slot 79 passes the public `(pDesc, DestDescriptor)` layout.
    unsafe { sampler2_inner(this, a1 as *const D3D12_SAMPLER_DESC2, dest, &mut trace) };
    trace_create_sampler2(this, trace.desc, dest, trace.status);
    S_OK
}
}

/// Checked `CreateSampler2` core: validates the destination sampler-heap handle before reading
/// `p_desc`, converts `D3D12_SAMPLER_DESC2` to a legacy or extended Gantry sampler descriptor,
/// and only flushes/updates the local slot after a successful host descriptor write.
unsafe fn sampler2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC2,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut CreateSampler2Trace,
) {
    trace_device_slot(79, "CreateSampler2", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return;
    };
    // Validate the destination handle before touching `p_desc`.
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    let slot = resolved.slot;
    let heap = resolved.entry;
    if heap.host_heap.is_none() {
        trace.status = "skipped-invalid-handle";
        return;
    }
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        if slots.get(slot as usize).is_none() {
            trace.status = "skipped-invalid-handle";
            return;
        }
    }
    let Some(host_heap) = heap.host_heap else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    if p_desc.is_null() {
        trace.status = "skipped-null-desc";
        return;
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(desc);
    let Some(ex) = d3d12_sampler_desc2_to_gantry(&desc) else {
        trace.status = "skipped-unsupported-desc";
        return;
    };
    let descriptor = if let Some(legacy) = ex.to_legacy() {
        Descriptor::Sampler(legacy)
    } else {
        let features = dev.state.host.features();
        if !features.extended_samplers {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if ex.reduction != SamplerReduction::WeightedAverage && !features.sampler_reduction {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if matches!(ex.border.canonical(), SamplerBorder::CustomFloat(_))
            && !features.sampler_custom_border_colors
        {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        Descriptor::SamplerEx(ex)
    };
    match dev
        .state
        .host
        .write_descriptors(host_heap, slot, &[descriptor])
    {
        Ok(()) => {
            dev.state
                .host
                .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
            let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
            if let Some(target) = slots.get_mut(slot as usize) {
                *target = CpuDescriptorSlot::Shader(descriptor);
                heap.set_uav_subresource(slot, None);
            }
            trace.status = "written";
        }
        Err(error) => {
            trace.status = match error {
                GpuError::InvalidArgument(_) => "skipped-invalid",
                GpuError::Unsupported(_) => "skipped-unsupported",
                GpuError::OutOfRange => "skipped-out-of-range",
                _ => "skipped-host-error",
            };
        }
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
    d3d12_resource_desc_to_gantry_with_state(rd, memory_class, initial_state)
}

fn d3d12_resource_desc_to_gantry_with_state(
    rd: &D3D12_RESOURCE_DESC,
    memory_class: MemoryClass,
    initial_state: ResourceState,
) -> Result<GantryResourceDesc, HRESULT> {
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
            let Some(format) = dxgi_resource_to_format(rd.format, rd.flags) else {
                return Err(E_INVALIDARG);
            };
            let is_ds = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
            let allow_rt = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0;
            let allow_uav = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
            let is_ds_format = matches!(
                format,
                Format::D16Unorm
                    | Format::D24UnormS8Uint
                    | Format::D32Float
                    | Format::D32FloatS8Uint
            );
            if is_ds_format && (allow_rt || allow_uav) {
                return Err(E_INVALIDARG);
            }
            let usage = TextureUsage {
                sampled: (rd.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0,
                render_target: allow_rt,
                depth_stencil: is_ds,
                unordered_access: allow_uav,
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

struct CreateReservedResource2Trace {
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

const PUBLIC_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_NONE
    | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE
    | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
    | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
    | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
    | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
    | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;

const UNSUPPORTED_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS =
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS
        | D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY
        | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;

fn map_resource_host_error(error: GpuError) -> HRESULT {
    match error {
        GpuError::OutOfMemory => E_OUTOFMEMORY,
        GpuError::Unsupported(_) => E_NOTIMPL,
        GpuError::InvalidArgument(_) | GpuError::OutOfRange => E_INVALIDARG,
        _ => E_FAIL,
    }
}

#[inline]
fn fail_resource_create(
    diag: &mut CreateResourceFailureDiag,
    stage: &'static str,
    hr: HRESULT,
) -> HRESULT {
    diag.stage = stage;
    diag.hr = hr;
    trace_create_resource_failure(diag);
    hr
}

#[inline]
fn fail_resource_create_host(
    diag: &mut CreateResourceFailureDiag,
    stage: &'static str,
    error: GpuError,
    hr: HRESULT,
) -> HRESULT {
    diag.host_error = Some(error);
    fail_resource_create(diag, stage, hr)
}

/// Failure of committed-resource host/guest backing before any `ResourceInner` exists.
enum CommittedBackingError {
    /// Guest allocator failed or returned an unusable zero address.
    OutOfMemory,
    /// Host resource creation or fallback creation failed with the underlying error.
    Host(GpuError),
}

fn committed_buffer_import_eligible(
    host: &Arc<dyn HostGpu>,
    buf_desc: &BufferDesc,
    address: usize,
    footprint: u64,
) -> bool {
    // Host memory import is backed by host-visible/upload memory in the host backend, not
    // device-local VRAM. Only committed buffers on CPU-visible heaps (UPLOAD/READBACK)
    // semantically expect host memory; DEFAULT/device-local buffers must keep normal
    // device-local host allocations to preserve GPU locality and bandwidth.
    if !buf_desc.memory.is_host_visible() {
        return false;
    }
    let Some(alignment) = host.host_memory_import_alignment() else {
        return false;
    };
    if alignment == 0 || address == 0 || footprint < buf_desc.size {
        return false;
    }
    let Ok(address_u64) = u64::try_from(address) else {
        return false;
    };
    address_u64 % alignment == 0 && footprint % alignment == 0
}

fn create_committed_buffer_with_guest(
    host: &Arc<dyn HostGpu>,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    active_host_imports: &crate::resource::ActiveHostImportRegistry,
    buf_desc: &BufferDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(BufferId, Option<GuestAllocation>), CommittedBackingError> {
    let Some(allocator) = allocator else {
        return host
            .create_buffer(buf_desc)
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host);
    };
    let size = usize::try_from(footprint).map_err(|_| CommittedBackingError::OutOfMemory)?;
    match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Skipped => host
            .create_buffer(buf_desc)
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host),
        GuestAllocationOutcome::Failed => Err(CommittedBackingError::OutOfMemory),
        GuestAllocationOutcome::Allocated(address) if address != 0 => {
            let (host_result, import_range) =
                if committed_buffer_import_eligible(host, buf_desc, address, footprint)
                    && let Some(range_guard) = active_host_imports.try_reserve(address, size)
                {
                    let import_desc = BufferDesc {
                        size: footprint,
                        ..*buf_desc
                    };
                    // SAFETY: `address` was returned by the guest resource allocator for this
                    // footprint-sized committed guest allocation and stays valid through the
                    // paired free after `destroy_buffer` and device quiescence; `range_guard`
                    // reserves `[address .. address + size)` against overlapping live host
                    // imports across the device (leaked via `mem::forget` if `wait_idle()` fails),
                    // `address` and `footprint` are multiples of the host import alignment,
                    // host/device access is externally synchronized through the resource's
                    // Map/submit lifecycle, and only CPU-visible Upload/Readback heaps reach this
                    // import path (DEFAULT stays on device-local host allocations).
                    match unsafe { host.import_host_buffer(&import_desc, address) } {
                        Ok(id) => (Ok(id), Some(range_guard)),
                        Err(_) => {
                            drop(range_guard);
                            (host.create_buffer(buf_desc), None)
                        }
                    }
                } else {
                    (host.create_buffer(buf_desc), None)
                };
            match host_result {
                Ok(buf_id) => {
                    let allocation = match import_range {
                        Some(range_guard) => GuestAllocation::new_imported(
                            Arc::clone(allocator),
                            address,
                            attributes,
                            range_guard,
                        ),
                        None => {
                            GuestAllocation::new(Arc::clone(allocator), address, attributes, false)
                        }
                    };
                    Ok((buf_id, Some(allocation)))
                }
                Err(error) => {
                    drop(import_range);
                    allocator.free(address, attributes);
                    Err(CommittedBackingError::Host(error))
                }
            }
        }
        GuestAllocationOutcome::Allocated(_) => Err(CommittedBackingError::OutOfMemory),
    }
}

fn create_committed_texture_with_guest(
    host: &Arc<dyn HostGpu>,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    tex_desc: &TextureDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(TextureId, Option<GuestAllocation>), CommittedBackingError> {
    let tex_id = host
        .create_texture(tex_desc)
        .map_err(CommittedBackingError::Host)?;
    let Some(allocator) = allocator else {
        return Ok((tex_id, None));
    };
    let Ok(size) = usize::try_from(footprint) else {
        host.destroy_texture(tex_id);
        return Err(CommittedBackingError::OutOfMemory);
    };
    match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Skipped => Ok((tex_id, None)),
        GuestAllocationOutcome::Failed => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
        GuestAllocationOutcome::Allocated(address) if address != 0 => Ok((
            tex_id,
            Some(GuestAllocation::new(
                Arc::clone(allocator),
                address,
                attributes,
                false,
            )),
        )),
        GuestAllocationOutcome::Allocated(_) => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
    }
}

fn validate_resource_barrier_layout(
    rd: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
) -> Result<ResourceState, HRESULT> {
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if layout != D3D12_BARRIER_LAYOUT_UNDEFINED {
            return Err(E_INVALIDARG);
        }
        return Ok(ResourceState::Common);
    }
    match d3d12_barrier_layout_to_gantry(layout) {
        Some(state) => Ok(state),
        // Documented D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE (11) through VIDEO_QUEUE_COMMON (30).
        None if matches!(layout, 11..=30) => Err(E_NOTIMPL),
        None => Err(E_INVALIDARG),
    }
}

/// Read only the common 52-byte prefix of a `D3D12_RESOURCE_DESC` / `D3D12_RESOURCE_DESC1`.
///
/// # Safety
/// `p_desc` must point to readable storage covering byte offsets `0..52` with the public
/// `D3D12_RESOURCE_DESC` common field layout (a 56-byte prefix descriptor or the common
/// prefix of a 64-byte `D3D12_RESOURCE_DESC1`). Each field is loaded with `read_unaligned`;
/// the padding bytes at `4..8` and the trailing bytes at `52..64` (which hold the
/// `D3D12_RESOURCE_DESC1` sampler-feedback tail) are never read.
unsafe fn read_resource_desc_prefix(p_desc: *const D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    let base = p_desc.cast::<u8>();
    // SAFETY: Caller guarantees every common-prefix field range below is readable.
    unsafe {
        D3D12_RESOURCE_DESC {
            dimension: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, dimension))
                    .cast::<u32>(),
            ),
            alignment: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, alignment))
                    .cast::<u64>(),
            ),
            width: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, width))
                    .cast::<u64>(),
            ),
            height: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, height))
                    .cast::<u32>(),
            ),
            depth_or_array_size: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(
                    D3D12_RESOURCE_DESC,
                    depth_or_array_size
                ))
                .cast::<u16>(),
            ),
            mip_levels: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, mip_levels))
                    .cast::<u16>(),
            ),
            format: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, format))
                    .cast::<u32>(),
            ),
            sample_desc: DXGI_SAMPLE_DESC {
                count: std::ptr::read_unaligned(
                    base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, sample_desc))
                        .cast::<u32>(),
                ),
                quality: std::ptr::read_unaligned(
                    base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, sample_desc) + 4)
                        .cast::<u32>(),
                ),
            },
            layout: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, layout))
                    .cast::<u32>(),
            ),
            flags: std::ptr::read_unaligned(
                base.add(std::mem::offset_of!(D3D12_RESOURCE_DESC, flags))
                    .cast::<u32>(),
            ),
        }
    }
}

fn validate_committed_heap_properties(hp: &D3D12_HEAP_PROPERTIES) -> Result<MemoryClass, HRESULT> {
    let Some(memory_class) = hp.to_memory_class() else {
        return Err(E_INVALIDARG);
    };
    if hp.cpu_page_property != D3D12_CPU_PAGE_PROPERTY_UNKNOWN
        || hp.memory_pool_preference != D3D12_MEMORY_POOL_UNKNOWN
        || !is_valid_node_mask(hp.creation_node_mask, DEVICE_NODE_COUNT)
        || !is_valid_node_mask(hp.visible_node_mask, DEVICE_NODE_COUNT)
    {
        return Err(E_INVALIDARG);
    }
    Ok(memory_class)
}

fn classify_committed_heap_flags(heap_flags: D3D12_HEAP_FLAGS) -> Result<(), HRESULT> {
    if heap_flags & !D3D12_HEAP_FLAGS_DOCUMENTED_MASK != 0 {
        return Err(E_INVALIDARG);
    }
    if heap_flags & D3D12_HEAP_FLAGS_REFUSED_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    Ok(())
}

/// Validate the committed-resource descriptor shape for Xbox-origin slot 127.
///
/// `allowed_console_resource_flags` is origin-gated by its sole caller: the Xbox-origin slot-127
/// handler passes [`XBOX_CONSOLE_RESOURCE_FLAGS_MASK`] for opaque observed console bits
/// (accept/store/ignore, never mapped into host usage), while all public flag checks remain
/// strict and unknown bits outside the public-plus-allowed union are rejected with
/// `E_INVALIDARG`.
fn validate_committed_resource_shape(
    rd: &D3D12_RESOURCE_DESC,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    allowed_console_resource_flags: D3D12_RESOURCE_FLAGS,
) -> Result<(), HRESULT> {
    let known_resource_flags = PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags;
    if rd.flags & !known_resource_flags != 0 {
        return Err(E_INVALIDARG);
    }
    let allow_display = heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY != 0;
    if allow_display
        && rd.flags
            & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)
            != 0
    {
        return Err(E_INVALIDARG);
    }
    if rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    if rd.alignment != 0 && rd.alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        return Err(E_INVALIDARG);
    }
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0
                || rd.height != 1
                || rd.depth_or_array_size != 1
                || rd.mip_levels != 1
                || rd.format != DXGI_FORMAT_UNKNOWN
                || rd.sample_desc.count != 1
                || rd.sample_desc.quality != 0
                || rd.layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            {
                return Err(E_INVALIDARG);
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            if rd.width == 0
                || rd.width > u32::MAX as u64
                || rd.height == 0
                || rd.depth_or_array_size == 0
            {
                return Err(E_INVALIDARG);
            }
            if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd.height != 1 {
                return Err(E_INVALIDARG);
            }
            if dxgi_resource_to_format(rd.format, rd.flags).is_none() {
                return Err(E_INVALIDARG);
            }
            if rd.layout != D3D12_TEXTURE_LAYOUT_UNKNOWN {
                match rd.layout {
                    D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                    | D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
                    | D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE => {
                        if allow_display {
                            return Err(E_INVALIDARG);
                        }
                        return Err(E_NOTIMPL);
                    }
                    _ => return Err(E_INVALIDARG),
                }
            }
        }
        _ => return Err(E_INVALIDARG),
    }
    let has_rt_or_ds = rd.flags
        & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        != 0;
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && heap_flags & D3D12_HEAP_FLAG_DENY_BUFFERS != 0
    {
        return Err(E_INVALIDARG);
    }
    if rd.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        if heap_flags & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES != 0 && has_rt_or_ds {
            return Err(E_INVALIDARG);
        }
        if heap_flags & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES != 0 && !has_rt_or_ds {
            return Err(E_INVALIDARG);
        }
    }
    if allow_display {
        if memory_class != MemoryClass::Device
            || rd.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || rd.alignment != 0
            || !(1..=2).contains(&rd.depth_or_array_size)
            || rd.mip_levels != 1
            || rd.sample_desc.count != 1
            || rd.sample_desc.quality != 0
            || rd.layout != D3D12_TEXTURE_LAYOUT_UNKNOWN
            || format_support_for_dxgi(rd.format).0 & D3D12_FORMAT_SUPPORT1_DISPLAY == 0
        {
            return Err(E_INVALIDARG);
        }
    }
    Ok(())
}

fn validate_reserved_resource_shape(rd: &D3D12_RESOURCE_DESC) -> Result<(), HRESULT> {
    if rd.flags & !PUBLIC_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_INVALIDARG);
    }
    if rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    if rd.alignment != 0 && rd.alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        return Err(E_INVALIDARG);
    }
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0
                || rd.height != 1
                || rd.depth_or_array_size != 1
                || rd.mip_levels != 1
                || rd.format != DXGI_FORMAT_UNKNOWN
                || rd.sample_desc.count != 1
                || rd.sample_desc.quality != 0
                || rd.layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            if rd.width == 0
                || rd.width > u32::MAX as u64
                || rd.height == 0
                || rd.depth_or_array_size == 0
            {
                return Err(E_INVALIDARG);
            }
            if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd.height != 1 {
                return Err(E_INVALIDARG);
            }
            if dxgi_resource_to_format(rd.format, rd.flags).is_none() {
                return Err(E_INVALIDARG);
            }
            if rd.layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        _ => Err(E_INVALIDARG),
    }
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateReservedResource2` (slot 78, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx = pDesc`, `r8d = InitialLayout`,
/// `r9 = pOptimizedClearValue`, stack `[+0x28] = pProtectedSession`,
/// `[+0x30] = NumCastableFormats`, `[+0x38] = pCastableFormats`, `[+0x40] = riid`,
/// `[+0x48] = ppvResource`. Reinterprets those public register/stack positions, runs the
/// typed validation/backing core, and returns its `HRESULT`.
unsafe extern "win64" fn dev_create_reserved_resource2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
    a7: usize,
    a8: usize,
) -> HRESULT {
    let mut trace = CreateReservedResource2Trace {
        desc: None,
        layout: D3D12_BARRIER_LAYOUT_UNDEFINED,
        clear_present: false,
        protected_present: false,
        num_castable_formats: 0,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Windows-origin slot 78 passes the public nine-argument CreateReservedResource2
    // layout in the registers and stack words reinterpreted here.
    let hr = unsafe {
        create_reserved_resource2_inner(
            this,
            a1 as *const D3D12_RESOURCE_DESC,
            a2 as u32,
            a3 as *const c_void,
            a4 as *mut c_void,
            a5 as u32,
            a6 as *const DXGI_FORMAT,
            a7 as *const GUID,
            a8 as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_create_reserved_resource2(
        this,
        trace.desc,
        trace.layout,
        trace.clear_present,
        trace.protected_present,
        trace.num_castable_formats,
        trace.riid,
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_reserved_resource2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut CreateReservedResource2Trace,
) -> HRESULT {
    trace_device_slot(78, "CreateReservedResource2", this);
    let mut diag = CreateResourceFailureDiag::new("CreateReservedResource2", 78, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    diag.memory_class = Some(MemoryClass::Device);
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let rd = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(rd);
    trace.layout = initial_layout;
    trace.clear_present = !p_optimized_clear_value.is_null();
    trace.protected_present = !p_protected_session.is_null();
    diag.desc = Some(rd);
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    trace.num_castable_formats = num_castable_formats;
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    if let Err(hr) = validate_reserved_resource_shape(&rd) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, MemoryClass::Device, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    let sparse = dev.state.host.features().sparse_resources;
    let backing = if sparse { "sparse" } else { "none" };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        trace.backing = backing;
        return if sparse {
            S_FALSE
        } else {
            fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL)
        };
    }
    // Read `riid` exactly once after all pointer arguments have been validated.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    if !sparse {
        trace.backing = "none";
        return fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL);
    }
    trace.backing = "sparse";
    let (handle, gpu_address, initial_tex_state) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_reserved_buffer(&buf_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_reserved_texture(&tex_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                tex_desc.initial_state,
            )
        }
    };
    let res = new_reserved_resource(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        gpu_address,
        &dev.state.upload_tracker,
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let riid_ptr: *const GUID = match trace.riid.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let hr = return_com_interface(res, riid_ptr, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    pp_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(27, "CreateCommittedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreateCommittedResource", 27, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if pp_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if heap_properties.is_null() || desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Checked non-null.
    let hp = unsafe { *heap_properties };
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    diag.desc = Some(rd);
    let Some(memory_class) = hp.to_memory_class() else {
        return fail_resource_create(&mut diag, "invalid_heap_properties", E_INVALIDARG);
    };
    diag.memory_class = Some(memory_class);

    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
    };
    let Some(footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();

    let (handle, gpu_address, buffer_registration, guest_allocation, initial_tex_state) =
        match gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => {
                match create_committed_buffer_with_guest(
                    &dev.state.host,
                    allocator,
                    &dev.state.active_host_imports,
                    &buf_desc,
                    footprint,
                    attributes,
                ) {
                    Ok((buf_id, guest)) => {
                        let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                        (
                            ResourceHandle::Buffer(buf_id),
                            addr,
                            Some((addr, rd.width, buf_id)),
                            guest,
                            gantry_host_api::resource::ResourceState::Common,
                        )
                    }
                    Err(CommittedBackingError::OutOfMemory) => {
                        return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                    }
                    Err(CommittedBackingError::Host(error)) => {
                        return fail_resource_create_host(
                            &mut diag,
                            "host_create_buffer_failed",
                            error,
                            E_FAIL,
                        );
                    }
                }
            }
            GantryResourceDesc::Texture(tex_desc, format) => {
                match create_committed_texture_with_guest(
                    &dev.state.host,
                    allocator,
                    &tex_desc,
                    footprint,
                    attributes,
                ) {
                    Ok((tex_id, guest)) => (
                        ResourceHandle::Texture { id: tex_id, format },
                        0,
                        None,
                        guest,
                        tex_desc.initial_state,
                    ),
                    Err(CommittedBackingError::OutOfMemory) => {
                        return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                    }
                    Err(CommittedBackingError::Host(error)) => {
                        return fail_resource_create_host(
                            &mut diag,
                            "host_create_texture_failed",
                            error,
                            E_FAIL,
                        );
                    }
                }
            }
        };

    let res = new_resource_with_guest_allocation(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        D3D12_HEAP_FLAG_NONE,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
    );
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_interface(res, riid, pp_resource);
    if hr == S_OK
        && let Some((addr, width, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, width, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_fence(
    this: *mut c_void,
    initial_value: u64,
    flags: D3D12_FENCE_FLAGS,
    riid: *const GUID,
    pp_fence: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(36, "CreateFence", this);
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
    let fence = new_fence_with_flags(
        Arc::clone(&dev.state.host),
        fence_id,
        initial_value,
        flags,
        dev.state.event_signaler.clone(),
    );
    return_com_interface(fence, riid, pp_fence)
}
}

nyxia_guest_fn! {
/// `ID3D12Device::CreateQueryHeap` (slot 39).
unsafe extern "win64" fn dev_create_query_heap(
    this: *mut c_void,
    p_desc: *const D3D12_QUERY_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(39, "CreateQueryHeap", this);
    if ppv_heap.is_null() {
        trace_create_query_heap(this, None, None, E_POINTER);
        return E_POINTER;
    }
    // SAFETY: `ppv_heap` was checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace_create_query_heap(this, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if p_desc.is_null() || riid.is_null() {
        trace_create_query_heap(this, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `riid` was checked non-null; `read_unaligned` handles arbitrary alignment.
    let iid = unsafe { riid.read_unaligned() };
    // SAFETY: `p_desc` was checked non-null.
    let desc = match unsafe { validate_query_heap_desc(p_desc) } {
        Ok(d) => d,
        Err(hr) => {
            trace_create_query_heap(this, None, Some(iid), hr);
            return hr;
        }
    };
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev_ptr) = (unsafe { ComPtr::from_raw_addref(this as *mut ID3D12Device) }) else {
        trace_create_query_heap(this, Some(desc), Some(iid), E_INVALIDARG);
        return E_INVALIDARG;
    };
    let heap = new_query_heap(dev_ptr, desc);
    let hr = return_com_interface(heap, &iid, ppv_heap);
    trace_create_query_heap(this, Some(desc), Some(iid), hr);
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device::CreateCommandSignature` (slot 41).
unsafe extern "win64" fn dev_create_command_signature(
    this: *mut c_void,
    p_desc: *const D3D12_COMMAND_SIGNATURE_DESC,
    p_root_signature: *mut c_void,
    riid: *const GUID,
    ppv_command_signature: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(41, "CreateCommandSignature", this);
    let root_sig_present = !p_root_signature.is_null();
    if ppv_command_signature.is_null() {
        trace_create_command_signature(this, None, root_sig_present, None, "null_ppv", E_POINTER);
        return E_POINTER;
    }
    // SAFETY: `ppv_command_signature` was checked non-null.
    unsafe { *ppv_command_signature = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "null_desc",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    if riid.is_null() {
        // SAFETY: `p_desc` was checked non-null; `sample_command_signature_trace_info` only
        // reads `p_argument_descs` when non-null and within `1..=MAX_COMMAND_SIGNATURE_ARGS`.
        let raw_desc = unsafe { p_desc.read_unaligned() };
        let trace_info = unsafe { sample_command_signature_trace_info(&raw_desc) };
        trace_create_command_signature(
            this,
            Some(trace_info),
            root_sig_present,
            None,
            "null_riid",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `riid` was checked non-null; `read_unaligned` handles arbitrary alignment.
    let iid = unsafe { riid.read_unaligned() };
    // SAFETY: `p_desc` was checked non-null; caller guarantees valid argument slice and optional
    // root signature pointer when non-null.
    let (trace_info, validated) = match unsafe {
        parse_command_signature_desc(p_desc, p_root_signature, dev.state.device_origin)
    } {
        Ok(parsed) => parsed,
        Err(err) => {
            trace_create_command_signature(
                this,
                err.trace_info,
                root_sig_present,
                Some(iid),
                err.reason,
                err.hr,
            );
            return err.hr;
        }
    };
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev_ptr) = (unsafe { ComPtr::from_raw_addref(this as *mut ID3D12Device) }) else {
        trace_create_command_signature(
            this,
            Some(trace_info),
            root_sig_present,
            Some(iid),
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    let sig = new_command_signature(dev_ptr, validated);
    let hr = return_com_interface(sig, &iid, ppv_command_signature);
    let reason = if hr == S_OK { "ok" } else { "qi_failed" };
    trace_create_command_signature(
        this,
        Some(trace_info),
        root_sig_present,
        Some(iid),
        reason,
        hr,
    );
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_heap(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(28, "CreateHeap", this);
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(29, "CreatePlacedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreatePlacedResource", 29, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if ppv_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    // SAFETY: Valid `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    let memory_class = heap.state.memory_class;
    diag.memory_class = Some(memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class,
    });
    if desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.desc = Some(rd);
    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
    };

    let (handle, gpu_address, initial_tex_state) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        hr,
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        hr,
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                tex_desc.initial_state,
            )
        }
    };

    let res = new_resource(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        heap.state.desc.properties,
        heap.state.desc.flags,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
    );
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_interface(res, riid, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

/// Initial state or enhanced-barrier layout supplied to public `ResourceDesc1` creation methods.
enum InitialResourceSpec {
    State(D3D12_RESOURCE_STATES),
    Layout(D3D12_BARRIER_LAYOUT),
}

/// Read a full 64-byte public `D3D12_RESOURCE_DESC1` and refuse non-zero sampler-feedback regions.
///
/// Only public slots 69, 70, 76, and 77 call this helper. Xbox slot 127 intentionally keeps
/// [`read_resource_desc_prefix`] so console callers passing 56-byte descriptors never read bytes
/// `52..64`.
///
/// # Safety
/// `p_desc` must point to readable storage covering the full 64-byte `D3D12_RESOURCE_DESC1`.
unsafe fn read_and_validate_desc1(
    p_desc: *const D3D12_RESOURCE_DESC1,
    diag: &mut CreateResourceFailureDiag,
) -> Result<D3D12_RESOURCE_DESC, HRESULT> {
    // SAFETY: Caller guarantees `p_desc` is non-null and readable for `size_of::<D3D12_RESOURCE_DESC1>()`.
    let desc1 = unsafe { std::ptr::read_unaligned(p_desc) };
    let prefix = desc1.prefix();
    diag.desc = Some(prefix);
    let region = desc1.sampler_feedback_mip_region;
    if region.width != 0 || region.height != 0 || region.depth != 0 {
        return Err(E_NOTIMPL);
    }
    Ok(prefix)
}

nyxia_guest_fn! {
/// `ID3D12Device4::CreateHeap1` (slot 54).
unsafe extern "win64" fn dev_create_heap1(
    this: *mut c_void,
    p_desc: *const D3D12_HEAP_DESC,
    p_protected_session: *mut c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(54, "CreateHeap1", this);
    if !ppv_heap.is_null() {
        if !(ppv_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return E_INVALIDARG;
        }
        // SAFETY: Non-null, aligned out pointer; zeroed before fallible validation.
        unsafe { *ppv_heap = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !p_protected_session.is_null() {
        return E_NOTIMPL;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    if ppv_heap.is_null() {
        // SAFETY: `p_desc` is non-null; copied once with an unaligned read.
        let hd = unsafe { std::ptr::read_unaligned(p_desc) };
        if hd.properties.to_memory_class().is_none() {
            return E_INVALIDARG;
        }
        return S_FALSE;
    }
    // SAFETY: Protected session is null and `ppv_heap` is non-null and aligned; delegate to slot 28.
    unsafe { dev_create_heap(this, p_desc, riid, ppv_heap) }
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreateCommittedResource2` (slot 69).
unsafe extern "win64" fn dev_create_committed_resource2(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_resource_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(69, "CreateCommittedResource2", this);
    // SAFETY: Caller passes public Win64 `CreateCommittedResource2` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource2",
            69,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::State(initial_resource_state),
            p_optimized_clear_value,
            p_protected_session,
            0,
            std::ptr::null(),
            riid_resource,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateCommittedResource3` (slot 76).
unsafe extern "win64" fn dev_create_committed_resource3(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(76, "CreateCommittedResource3", this);
    // SAFETY: Caller passes public Win64 `CreateCommittedResource3` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource3",
            76,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            p_protected_session,
            num_castable_formats,
            p_castable_formats,
            riid_resource,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_committed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new(method, slot, "", S_OK);
    diag.initial = Some(match initial {
        InitialResourceSpec::State(state) => ResourceInitialSpecDiag::State(state),
        InitialResourceSpec::Layout(layout) => ResourceInitialSpecDiag::Layout(layout),
    });
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if !(ppv_resource as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any fallible validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_heap_properties.is_null() || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest heap-properties pointer; copied once with an unaligned read.
    let hp = unsafe { std::ptr::read_unaligned(p_heap_properties) };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    let memory_class = match validate_committed_heap_properties(&hp) {
        Ok(class) => class,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_heap_properties", hr),
    };
    diag.memory_class = Some(memory_class);
    if let Err(hr) = classify_committed_heap_flags(heap_flags) {
        return fail_resource_create(&mut diag, "invalid_heap_flags", hr);
    }
    // Public slots 69 and 76 strictly forbid console-only resource flag bits.
    if let Err(hr) =
        validate_committed_resource_shape(&rd, heap_flags, memory_class, D3D12_RESOURCE_FLAG_NONE)
    {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match initial {
        InitialResourceSpec::State(state) => d3d12_state_to_gantry(state),
        InitialResourceSpec::Layout(layout) => {
            match validate_resource_barrier_layout(&rd, layout) {
                Ok(state) => state,
                Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
            }
        }
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let Some(footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();
    let (handle, gpu_address, buffer_registration, guest_allocation, initial_tex_state) =
        match gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => match create_committed_buffer_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.active_host_imports,
                &buf_desc,
                footprint,
                attributes,
            ) {
                Ok((buf_id, guest)) => {
                    let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                    (
                        ResourceHandle::Buffer(buf_id),
                        addr,
                        Some((addr, rd.width, buf_id)),
                        guest,
                        gantry_host_api::resource::ResourceState::Common,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            },
            GantryResourceDesc::Texture(tex_desc, format) => {
                match create_committed_texture_with_guest(
                    &dev.state.host,
                    allocator,
                    &tex_desc,
                    footprint,
                    attributes,
                ) {
                    Ok((tex_id, guest)) => (
                        ResourceHandle::Texture { id: tex_id, format },
                        0,
                        None,
                        guest,
                        tex_desc.initial_state,
                    ),
                    Err(CommittedBackingError::OutOfMemory) => {
                        return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                    }
                    Err(CommittedBackingError::Host(error)) => {
                        return fail_resource_create_host(
                            &mut diag,
                            "host_create_texture_failed",
                            error,
                            map_resource_host_error(error),
                        );
                    }
                }
            }
        };
    let res = new_resource_with_guest_allocation(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        heap_flags,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_interface(res, riid_ptr, ppv_resource);
    if hr == S_OK
        && let Some((addr, size, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, size, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreatePlacedResource1` (slot 70).
unsafe extern "win64" fn dev_create_placed_resource1(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(70, "CreatePlacedResource1", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource1` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource1",
            70,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::State(initial_state),
            p_optimized_clear_value,
            0,
            std::ptr::null(),
            riid,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreatePlacedResource2` (slot 77).
unsafe extern "win64" fn dev_create_placed_resource2(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(77, "CreatePlacedResource2", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource2` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource2",
            77,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            num_castable_formats,
            p_castable_formats,
            riid,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_placed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new(method, slot, "", S_OK);
    diag.initial = Some(match initial {
        InitialResourceSpec::State(state) => ResourceInitialSpecDiag::State(state),
        InitialResourceSpec::Layout(layout) => ResourceInitialSpecDiag::Layout(layout),
    });
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if !(ppv_resource as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any fallible validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_heap.is_null() || !(p_heap as usize).is_multiple_of(align_of::<ID3D12Heap>()) {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    }
    // SAFETY: `p_heap` is non-null and aligned to `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    diag.memory_class = Some(heap.state.memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class: heap.state.memory_class,
    });
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    // Public slots 70 and 77 strictly forbid console-only resource flag bits.
    if let Err(hr) = validate_committed_resource_shape(
        &rd,
        heap.state.desc.flags,
        heap.state.memory_class,
        D3D12_RESOURCE_FLAG_NONE,
    ) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match initial {
        InitialResourceSpec::State(state) => d3d12_state_to_gantry(state),
        InitialResourceSpec::Layout(layout) => {
            match validate_resource_barrier_layout(&rd, layout) {
                Ok(state) => state,
                Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
            }
        }
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, heap.state.memory_class, initial_state)
        {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        let req = match &gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => {
                dev.state.host.buffer_memory_requirements(buf_desc)
            }
            GantryResourceDesc::Texture(tex_desc, _) => {
                dev.state.host.texture_memory_requirements(tex_desc)
            }
        };
        let req = match req {
            Ok(r) => r,
            Err(error) => {
                return fail_resource_create_host(
                    &mut diag,
                    "memory_requirements_failed",
                    error,
                    map_resource_host_error(error),
                );
            }
        };
        diag.footprint_bytes = Some(req.size);
        diag.alloc_align = Some(req.alignment);
        if req.alignment == 0
            || !heap_offset.is_multiple_of(req.alignment)
            || heap_offset
                .checked_add(req.size)
                .is_none_or(|end| end > heap.state.desc.size_in_bytes)
        {
            return fail_resource_create(&mut diag, "heap_offset_invalid", E_INVALIDARG);
        }
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let (handle, gpu_address, buffer_registration, initial_tex_state) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                Some((addr, rd.width, buf_id)),
                gantry_host_api::resource::ResourceState::Common,
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                None,
                tex_desc.initial_state,
            )
        }
    };
    let res = new_resource(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        heap.state.desc.properties,
        heap.state.desc.flags,
        heap.state.memory_class,
        gpu_address,
        &dev.state.upload_tracker,
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_interface(res, riid_ptr, ppv_resource);
    if hr == S_OK
        && let Some((addr, size, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, size, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

struct OpenExistingHeapTrace {
    allocation: Option<crate::exports::GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
}

nyxia_guest_fn! {
/// `ID3D12Device3::OpenExistingHeapFromAddress` (slot 48).
///
/// Reads `riid` once into a local copy; `pAddress` is opaque and never dereferenced.
unsafe extern "win64" fn dev_open_existing_heap_from_address(
    this: *mut c_void,
    p_address: *const c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    // Read the guest IID exactly once into a local copy; never dereference `riid` again.
    // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        Some(unsafe { *riid })
    };
    let mut trace = OpenExistingHeapTrace {
        allocation: None,
        desc: None,
    };
    // SAFETY: Same pointer contract as this thunk; opaque arguments are forwarded untouched.
    let hr = unsafe {
        open_existing_heap_inner(this, p_address, riid_copy.as_ref(), ppv_heap, &mut trace)
    };
    trace_open_existing_heap_from_address(
        this,
        p_address,
        riid_copy,
        trace.allocation,
        trace.desc,
        hr,
    );
    hr
}
}

unsafe fn open_existing_heap_inner(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<&GUID>,
    ppv_heap: *mut *mut c_void,
    trace: &mut OpenExistingHeapTrace,
) -> HRESULT {
    trace_device_slot(48, "OpenExistingHeapFromAddress", this);
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    if p_address.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Some(query) = dev.state.virtual_allocation_query.as_ref().cloned() else {
        return E_NOTIMPL;
    };
    let Some(geom) = query(p_address as usize) else {
        return E_INVALIDARG;
    };
    trace.allocation = Some(geom);

    let placement_alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as usize;
    if !geom.committed
        || geom.allocation_base != p_address as usize
        || geom.allocation_size == 0
        || geom.allocation_size % placement_alignment != 0
        || geom
            .allocation_base
            .checked_add(geom.allocation_size)
            .is_none()
    {
        return E_INVALIDARG;
    }
    let features = dev.state.host.features();
    let max_buffer_bytes = features.max_buffer_bytes;
    let size = match u64::try_from(geom.allocation_size) {
        Ok(size)
            if size <= i64::MAX as u64 && (max_buffer_bytes == 0 || size <= max_buffer_bytes) =>
        {
            size
        }
        _ => return E_OUTOFMEMORY,
    };
    if !features.placed_resources {
        return E_NOTIMPL;
    }
    let desc = D3D12_HEAP_DESC {
        size_in_bytes: size,
        properties: D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    };
    trace.desc = Some(desc);
    let heap_desc = MemoryHeapDesc::new(size, MemoryClass::Upload)
        .with_alignment(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let heap_id = match dev.state.host.create_heap(&heap_desc) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory) => return E_OUTOFMEMORY,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(
        Arc::clone(&dev.state.host),
        heap_id,
        desc,
        MemoryClass::Upload,
    );
    let riid_ptr: *const GUID = match riid {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(heap, riid_ptr, ppv_heap)
}

struct CreateShaderCacheSessionTrace {
    desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// `ID3D12Device9::CreateShaderCacheSession` (slot 73, Windows-origin public Windows ABI).
///
/// The public Windows call supplies only the first four registers (`this`, `pDesc`, `riid`,
/// `ppvSession`); the trailing console-extension stack parameters are unused on this path.
/// Reads `pDesc` and `riid` at most once each after pointer/device validation and never
/// dereferences `this` unless it is a live registered device.
unsafe extern "win64" fn dev_create_shader_cache_session(
    this: *mut c_void,
    desc: *const c_void,
    riid: *const c_void,
    ppv_session: *mut c_void,
    _console_riid: *const GUID,
    _console_out: *mut *mut c_void,
) -> HRESULT {
    let mut trace = CreateShaderCacheSessionTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Windows-origin slot 73 passes the public four-register argument layout.
    let hr = unsafe {
        create_shader_cache_session_inner(
            this,
            desc.cast::<D3D12_SHADER_CACHE_SESSION_DESC>(),
            riid.cast::<GUID>(),
            ppv_session.cast::<*mut c_void>(),
            &mut trace,
        )
    };
    trace_create_shader_cache_session(this, trace.desc, trace.riid, hr);
    hr
}
}

struct XboxCreateCommandListTrace {
    ty: Option<D3D12_COMMAND_LIST_TYPE>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-73 command-list creation extension (`CreateCommandListX`).
///
/// Observed live slot-73 Win64 layout: `rcx = this`, `rdx = console descriptor pointer whose
/// first little-endian `u32` is the [`D3D12_COMMAND_LIST_TYPE`]`, `r8 = ID3D12CommandAllocator`,
/// `r9 = optional initial ID3D12PipelineState`, stack arg 5 = `REFIID riid`, stack arg 6 =
/// `void **ppCommandList`. Only the first four bytes of the descriptor are read (unaligned);
/// `allocator` and `initial_state` are passed through without dereferencing by this handler.
unsafe extern "win64" fn dev_xbox_create_command_list_x(
    this: *mut c_void,
    desc: *const c_void,
    allocator: *const c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    let mut trace = XboxCreateCommandListTrace {
        ty: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside.
    let hr = unsafe {
        xbox_create_command_list_x_inner(
            this,
            desc,
            allocator,
            initial_state,
            riid,
            pp_command_list,
            &mut trace,
        )
    };
    trace_xbox_create_command_list(this, trace.ty, trace.riid, hr);
    hr
}
}

unsafe fn xbox_create_command_list_x_inner(
    this: *mut c_void,
    desc: *const c_void,
    allocator: *const c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
    trace: &mut XboxCreateCommandListTrace,
) -> HRESULT {
    trace_device_slot(73, "CreateCommandListX", this);
    if pp_command_list.is_null() {
        return E_POINTER;
    }
    if (pp_command_list as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `pp_command_list` is non-null and aligned; zero the out pointer once on every path.
    unsafe { *pp_command_list = std::ptr::null_mut() };
    if desc.is_null() || allocator.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Caller passes a readable console descriptor; only the first word is read unaligned.
    let ty = unsafe { std::ptr::read_unaligned(desc.cast::<D3D12_COMMAND_LIST_TYPE>()) };
    trace.ty = Some(ty);
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let Ok(command_list) = new_xbox_command_list_with_uma(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        Some(Arc::clone(&dev.state.uma_importer)),
        ty,
        initial_state,
    ) else {
        return E_FAIL;
    };
    let mapped_riid: Option<GUID> = match riid_copy {
        Some(guid) if guid == IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST => {
            Some(IID_ID3D12GRAPHICS_COMMAND_LIST)
        }
        other => other,
    };
    let riid_ptr: *const GUID = match mapped_riid.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(command_list, riid_ptr, pp_command_list)
}

unsafe fn create_shader_cache_session_inner(
    this: *mut c_void,
    desc: *const D3D12_SHADER_CACHE_SESSION_DESC,
    riid: *const GUID,
    ppv_session: *mut *mut c_void,
    trace: &mut CreateShaderCacheSessionTrace,
) -> HRESULT {
    trace_device_slot(73, "CreateShaderCacheSession", this);
    if ppv_session.is_null() {
        return E_POINTER;
    }
    if (ppv_session as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `ppv_session` is non-null and aligned; zero the out pointer once on every path.
    unsafe { *ppv_session = std::ptr::null_mut() };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(_dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Caller passes a readable 48-byte descriptor at `desc`; copied once unaligned.
    let desc_val = unsafe { std::ptr::read_unaligned(desc) };
    trace.desc = Some(desc_val);
    if desc_val.mode != D3D12_SHADER_CACHE_MODE_MEMORY
        && desc_val.mode != D3D12_SHADER_CACHE_MODE_DISK
    {
        return E_INVALIDARG;
    }
    if desc_val.flags
        & !(D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR)
        != 0
    {
        return E_INVALIDARG;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let session = new_shader_cache_session(desc_val);
    return_com_interface(session, riid_ptr, ppv_session)
}

struct XboxCommandQueueTrace {
    desc: Option<D3D12_COMMAND_QUEUE_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-48 command-queue creation extension (`CreateCommandQueueX`).
///
/// The live console descriptor maps directly to the public [`D3D12_COMMAND_QUEUE_DESC`] fields
/// (`Type` at +0, `Priority` at +4, `Flags` at +8, `NodeMask` at +12); it is read unaligned and
/// bounded to 16 bytes.
unsafe extern "win64" fn dev_xbox_create_command_queue_x(
    this: *mut c_void,
    desc_ptr: *const c_void,
    riid: *const GUID,
    ppv_queue: *mut *mut c_void,
) -> HRESULT {
    let mut trace = XboxCommandQueueTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside.
    let hr =
        unsafe { xbox_create_command_queue_x_inner(this, desc_ptr, riid, ppv_queue, &mut trace) };
    trace_xbox_create_command_queue(this, trace.desc, trace.riid, hr);
    hr
}
}

unsafe fn xbox_create_command_queue_x_inner(
    this: *mut c_void,
    desc_ptr: *const c_void,
    riid: *const GUID,
    ppv_queue: *mut *mut c_void,
    trace: &mut XboxCommandQueueTrace,
) -> HRESULT {
    trace_device_slot(48, "CreateCommandQueueX", this);
    if ppv_queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null; the out pointer is zeroed once on every path below.
    unsafe { *ppv_queue = std::ptr::null_mut() };
    if desc_ptr.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes a readable 16-byte console command-queue descriptor at `desc_ptr`;
    // the first 16 bytes are the public `D3D12_COMMAND_QUEUE_DESC` field order.
    let desc = unsafe { std::ptr::read_unaligned(desc_ptr.cast::<D3D12_COMMAND_QUEUE_DESC>()) };
    trace.desc = Some(desc);
    // Read the caller IID once, after pointer and device-origin validation has passed.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { *riid })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let queue = new_command_queue_for_origin_with_descriptors(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        desc,
        dev.state.device_origin,
    );
    return_com_interface(queue, riid_ptr, ppv_queue)
}

nyxia_guest_fn! {
/// Console-origin slot-78 `SetFrameIntervalX` (observed Xbox ABI, ABI-widened wrapper).
///
/// Observed live layout: `rcx = this`, `rdx = pOutput` (opaque output pointer, may be null),
/// `r8d = PeriodMicroseconds`, `r9d = MaxFrameLatency`, `[rsp+0x28] = Flags`; returns
/// `HRESULT`. Trailing words of the widened signature are unread. `pOutput` is never
/// dereferenced; the interval/latency values are recorded on the device as pacing state.
unsafe extern "win64" fn dev_xbox_set_frame_interval_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    _a5: usize,
    _a6: usize,
    _a7: usize,
    _a8: usize,
) -> HRESULT {
    let output_present = a1 != 0;
    let period_us = a2 as u32;
    let max_frame_latency = a3 as u32;
    let flags = a4 as u32;
    // SAFETY: Same pointer contract as this thunk; opaque output pointer is never read.
    let hr =
        unsafe { xbox_set_frame_interval_x_inner(this, a1, period_us, max_frame_latency, flags) };
    trace_xbox_set_frame_interval_x(
        this,
        output_present,
        period_us,
        max_frame_latency,
        flags,
        hr,
    );
    hr
}
}

unsafe fn xbox_set_frame_interval_x_inner(
    this: *mut c_void,
    p_output: usize,
    period_us: u32,
    max_frame_latency: u32,
    _flags: u32,
) -> HRESULT {
    trace_device_slot(78, "SetFrameIntervalX", this);
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    // `p_output` is an opaque output pointer and is never dereferenced in this handler.
    let _ = p_output;
    dev.state
        .xbox_frame_interval_us
        .store(period_us, Ordering::Relaxed);
    dev.state
        .xbox_frame_latency
        .store(max_frame_latency, Ordering::Relaxed);
    S_OK
}

nyxia_guest_fn! {
/// Console-origin slot-79 `ScheduleFrameEventX` (observed Xbox ABI, ABI-widened wrapper).
///
/// Observed live layout: `rcx = this`, `edx = Event`, `r8d = DelayMicroseconds`,
/// `r9 = hEvent` (opaque event handle, may be null), `[rsp+0x28] = Flags`; returns
/// `HRESULT`. `hEvent` is never dereferenced or signalled; accepted scheduling calls are
/// counted on the device.
unsafe extern "win64" fn dev_xbox_schedule_frame_event_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
) -> HRESULT {
    let event = a1 as u32;
    let delay_us = a2 as u32;
    let handle_present = a3 != 0;
    let flags = a4 as u32;
    // SAFETY: Same pointer contract as this thunk; opaque event handle is never read.
    let hr = unsafe { xbox_schedule_frame_event_x_inner(this, event, delay_us, a3, flags) };
    trace_xbox_schedule_frame_event_x(this, event, delay_us, handle_present, flags, hr);
    hr
}
}

unsafe fn xbox_schedule_frame_event_x_inner(
    this: *mut c_void,
    event: u32,
    _delay_us: u32,
    h_event: usize,
    _flags: u32,
) -> HRESULT {
    trace_device_slot(79, "ScheduleFrameEventX", this);
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    // `h_event` is opaque caller state and is never dereferenced or signalled.
    let _ = h_event;
    let _ = event;
    dev.state
        .xbox_frame_event_count
        .fetch_add(1, Ordering::Relaxed);
    S_OK
}

/// Cap on stderr trace lines emitted by Xbox-origin slot-80 `WaitFrameEventX`.
const XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP: u32 = 8;

/// Allocate the next monotonically increasing non-zero frame pipeline token.
fn allocate_frame_pipeline_token(counter: &AtomicU64) -> u64 {
    loop {
        let next = counter.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if next != 0 {
            return next;
        }
    }
}

fn trace_xbox_wait_frame_event_x(
    event: u32,
    timeout_ms: u32,
    flags: u32,
    token_out_present: bool,
    token: Option<u64>,
    hr: HRESULT,
) {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    if !d3d12_trace_enabled() {
        return;
    }
    if COUNT.load(Ordering::Relaxed) >= XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP {
        return;
    }
    if COUNT.fetch_add(1, Ordering::Relaxed) >= XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP {
        return;
    }
    let token_out_label = if token_out_present { "present" } else { "null" };
    let hr_str = crate::trace::format_hr(hr);
    match token {
        Some(value) => eprintln!(
            "[nyxia-d3d12] WaitFrameEventX(slot=80, event={event}, timeout_ms={timeout_ms}, flags={flags:#x}, token_out={token_out_label}, token={value}) -> hr={hr_str}"
        ),
        None => eprintln!(
            "[nyxia-d3d12] WaitFrameEventX(slot=80, event={event}, timeout_ms={timeout_ms}, flags={flags:#x}, token_out={token_out_label}, token=none) -> hr={hr_str}"
        ),
    }
}

nyxia_guest_fn! {
/// Console-origin slot-80 `WaitFrameEventX` (discovery index 0, byte offset `0x280`).
///
/// Matches the public Microsoft GDK `ID3D12Device::WaitFrameEventX` call shape:
/// `rcx = this`, `edx = Event`, `r8d = TimeoutInMilliseconds`, `r9 = pOpt` (opaque, ignored),
/// `[rsp+0x28] = Flags`, `[rsp+0x30] = pOutToken` (`*mut u64`, optional); trailing words of the
/// 11-word [`crate::xbox_device::XboxDeviceExtensionFn`] signature are ignored.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_wait_frame_event_x(
    this: *mut c_void,
    event: usize,
    timeout_ms: usize,
    _p_opt: usize,
    flags: usize,
    p_out_token: usize,
    _a6: usize,
    _a7: usize,
    _a8: usize,
    _a9: usize,
    _a10: usize,
) -> i32 {
    let event_u32 = event as u32;
    let timeout_u32 = timeout_ms as u32;
    let flags_u32 = flags as u32;
    let token_out_present = p_out_token != 0;
    // SAFETY: Caller follows the Win64 `XboxDeviceExtensionFn` ABI; `p_out_token` is only
    // written after checking non-null and 8-byte alignment.
    let (hr, token) = unsafe { xbox_wait_frame_event_x_inner(this, p_out_token) };
    trace_xbox_wait_frame_event_x(
        event_u32,
        timeout_u32,
        flags_u32,
        token_out_present,
        token,
        hr,
    );
    hr
}
}

unsafe fn xbox_wait_frame_event_x_inner(
    this: *mut c_void,
    p_out_token: usize,
) -> (HRESULT, Option<u64>) {
    if !is_active_device(this) {
        return (E_INVALIDARG, None);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return (E_INVALIDARG, None);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return (E_NOTIMPL, None);
    }
    let token = if p_out_token != 0 {
        if !p_out_token.is_multiple_of(align_of::<u64>()) {
            return (E_INVALIDARG, None);
        }
        let allocated = allocate_frame_pipeline_token(&dev.state.frame_pipeline_token);
        // SAFETY: `p_out_token` is non-null and 8-byte aligned; caller owns the output slot.
        unsafe {
            *(p_out_token as *mut u64) = allocated;
        }
        Some(allocated)
    } else {
        None
    };
    (S_OK, token)
}

/// Page size in bytes assumed by Xbox-origin slot-74 virtual memory mappings (`64 KiB`).
const XBOX_VIRTUAL_PAGE_SIZE: u64 = 65_536;

nyxia_guest_fn! {
/// Console-origin slot-74 virtual memory GPU page mapping (`MapVirtualMemoryX`).
///
/// Observed Win64 call shape: `rcx = this`, `rdx = virtual_address`,
/// `r8d = num_pages`, `r9 = p_out` (`*mut u64`); returns `HRESULT`.
unsafe extern "win64" fn dev_xbox_map_virtual_memory_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> HRESULT {
    let va = a1 as u64;
    let num_pages = a2 as u32;
    let p_out = a3 as *mut u64;
    let mut byte_len = 0u64;
    let mut out_va = 0u64;
    // SAFETY: Validation of `this` and `p_out` happens inside the inner helper.
    let hr = unsafe {
        xbox_map_virtual_memory_x_inner(
            this,
            a1 as *const c_void,
            num_pages,
            p_out,
            &mut byte_len,
            &mut out_va,
        )
    };
    trace_xbox_map_virtual_memory_x(this, va, num_pages, byte_len, out_va, hr);
    hr
}
}

unsafe fn xbox_map_virtual_memory_x_inner(
    this: *mut c_void,
    virtual_address: *const c_void,
    num_pages: u32,
    p_out: *mut u64,
    out_byte_len: &mut u64,
    out_va: &mut u64,
) -> HRESULT {
    trace_device_slot(74, "MapVirtualMemoryX", this);
    if p_out.is_null() {
        return E_POINTER;
    }
    if !(p_out as usize).is_multiple_of(align_of::<u64>()) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_out` was checked non-null and 8-byte aligned; zeroed before validation failures.
    unsafe { *p_out = 0 };
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    if virtual_address.is_null() || num_pages == 0 {
        return E_INVALIDARG;
    }
    let Some(byte_len) = u64::from(num_pages).checked_mul(XBOX_VIRTUAL_PAGE_SIZE) else {
        return E_INVALIDARG;
    };
    let va = virtual_address as u64;
    let mut mappings = dev
        .state
        .xbox_virtual_mappings
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    mappings.push(XboxVirtualMemoryMapping {
        va,
        num_pages,
        byte_len,
    });
    // SAFETY: `p_out` was checked non-null and 8-byte aligned.
    unsafe { *p_out = va };
    *out_byte_len = byte_len;
    *out_va = va;
    S_OK
}

struct XboxCreateSamplerXTrace {
    desc: Option<D3D12_SAMPLER_DESC_X>,
    status: &'static str,
}

nyxia_guest_fn! {
/// Console-origin slot-61 extended sampler descriptor creation (`CreateSamplerX`).
///
/// Observed Win64 call shape: `rcx = this`, `rdx = p_desc` (`*const D3D12_SAMPLER_DESC_X`),
/// `r8 = dest_descriptor` (8-byte `D3D12_CPU_DESCRIPTOR_HANDLE` value); trailing register word
/// is unread. Returns `S_OK` on success (zero in `rax` for void-like callers) or `E_INVALIDARG`
/// / `E_FAIL` on invalid arguments or write failure.
unsafe extern "win64" fn dev_xbox_create_sampler_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
) -> HRESULT {
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: a2 };
    let mut trace = XboxCreateSamplerXTrace {
        desc: None,
        status: "skipped-invalid-device",
    };
    // SAFETY: Validation of `this`, `dest`, and `p_desc` happens inside the inner helper.
    let hr = unsafe {
        xbox_create_sampler_x_inner(this, a1 as *const D3D12_SAMPLER_DESC_X, dest, &mut trace)
    };
    trace_xbox_create_sampler_x(this, trace.desc.as_ref(), dest, trace.status, hr);
    hr
}
}

unsafe fn xbox_create_sampler_x_inner(
    this: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateSamplerXTrace,
) -> HRESULT {
    trace_device_slot(61, "CreateSamplerX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return E_INVALIDARG;
    }
    if p_desc.is_null() {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        trace.status = "skipped-invalid-handle";
        return E_INVALIDARG;
    };
    // SAFETY: `p_desc` was checked non-null; copied once with an unaligned 84-byte read.
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(desc);
    let sampler = d3d12_sampler_x_to_gantry(&desc);
    if write_shader_descriptor(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        Descriptor::Sampler(sampler),
    ) {
        trace.status = "written";
        S_OK
    } else {
        trace.status = "host-write-failed";
        E_FAIL
    }
}

struct XboxCreateSrvXTrace {
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    status: &'static str,
    inline_meta: Option<XboxCreateSrvXInlineMeta>,
}

nyxia_guest_fn! {
/// Console-origin slot-70 extended shader resource view creation (`CreateShaderResourceViewX`).
///
/// Shares the Win64 `ID3D12Device8::CreatePlacedResource1` vtable signature; only the four
/// register arguments (`rcx = this`, `rdx = p_resource_desc`, `r8 = p_srv_desc_x`,
/// `r9 = dest_descriptor`) are read and trailing stack parameters are never touched.
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn dev_xbox_create_shader_resource_view_x(
    this: *mut c_void,
    p_resource_desc: *mut c_void,
    p_srv_desc_x: u64,
    dest_descriptor: *const D3D12_RESOURCE_DESC1,
    _arg4: D3D12_RESOURCE_STATES,
    _arg5: *const c_void,
    _arg6: *const GUID,
    _arg7: *mut *mut c_void,
) -> HRESULT {
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dest_descriptor as usize,
    };
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "skipped-invalid-device",
        inline_meta: None,
    };
    // SAFETY: Pointer validation happens inside the inner helper; trailing stack args are ignored.
    let hr = unsafe {
        xbox_create_shader_resource_view_x_inner(
            this,
            p_resource_desc.cast::<D3D12_RESOURCE_DESC>(),
            p_srv_desc_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X,
            dest,
            &mut trace,
        )
    };
    trace_xbox_create_shader_resource_view_x_with_meta(
        this,
        trace.desc.as_ref(),
        dest,
        trace.status,
        hr,
        trace.inline_meta,
    );
    hr
}
}

unsafe fn xbox_create_shader_resource_view_x_inner(
    this: *mut c_void,
    p_resource_desc: *const D3D12_RESOURCE_DESC,
    p_srv_desc_x: *const D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateSrvXTrace,
) -> HRESULT {
    trace_device_slot(70, "CreateShaderResourceViewX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return E_INVALIDARG;
    }
    if p_resource_desc.is_null() || p_srv_desc_x.is_null() {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        trace.status = "skipped-invalid-handle";
        return E_INVALIDARG;
    };
    // SAFETY: Both descriptor pointers were checked non-null; copied with unaligned reads.
    let res_desc = unsafe { std::ptr::read_unaligned(p_resource_desc) };
    let srv_desc = unsafe { std::ptr::read_unaligned(p_srv_desc_x) };
    trace.desc = Some(srv_desc);

    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && srv_desc.view_dimension == D3D12_SRV_DIMENSION_BUFFER
    {
        let is_raw = (srv_desc.flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
        let stride = if is_raw {
            0
        } else {
            srv_desc.structure_byte_stride
        };
        let typed_fmt = if !is_raw && stride == 0 && srv_desc.format != DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(srv_desc.format)
        } else {
            None
        };
        let elem_bytes = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            4
        };
        let offset = srv_desc.first_element_or_mip.saturating_mul(elem_bytes);
        let requested_size = if srv_desc.num_elements_or_mips > 0 {
            u64::from(srv_desc.num_elements_or_mips).saturating_mul(elem_bytes)
        } else {
            res_desc.width
        };
        if srv_desc.gpu_virtual_address == 0 {
            return if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                trace.status = "null-written";
                S_OK
            } else {
                trace.status = "host-write-failed";
                E_FAIL
            };
        }
        let Some(guest_addr) = srv_desc.gpu_virtual_address.checked_add(offset) else {
            trace_va_translate_miss_with_span(
                "CreateShaderResourceViewX",
                "overflow",
                requested_size,
            );
            trace.status = "unmapped-va";
            return S_OK;
        };
        let (address, rem) = match resolve_or_auto_import_xbox_host_address(
            &dev.state,
            guest_addr,
            requested_size.max(1),
        ) {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span(
                    "CreateShaderResourceViewX",
                    reason,
                    requested_size.max(1),
                );
                trace.status = "unmapped-va";
                return S_OK;
            }
        };
        let size = requested_size.min(rem);
        if size == 0 {
            trace_va_translate_miss_with_span(
                "CreateShaderResourceViewX",
                "empty_range",
                requested_size,
            );
            trace.status = "unmapped-va";
            return S_OK;
        }
        let bv = BufferView {
            address,
            size,
            stride,
            format: typed_fmt,
        };
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
        ) {
            trace.status = "written";
            S_OK
        } else {
            trace.status = "host-write-failed";
            E_FAIL
        }
    } else if let Some(view_dimension) = match (res_desc.dimension, srv_desc.view_dimension) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D) => {
            Some(TextureViewDimension::D1)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2D) => {
            Some(TextureViewDimension::D2)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY) => {
            Some(TextureViewDimension::D2Array)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURE3D) => {
            Some(TextureViewDimension::D3)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBE) => {
            Some(TextureViewDimension::Cube)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) => {
            Some(TextureViewDimension::CubeArray)
        }
        _ => None,
    } {
        let should_trace_desc = is_depth_or_typeless_texture(res_desc.format, res_desc.flags);
        let emit_trace = |entry_is_depth: bool,
                          res_depth_or_array: u16,
                          res_mips: u16,
                          resolved_fmt: &'static str,
                          base_mip: u32,
                          mip_count: u32,
                          base_layer: u32,
                          layer_count: u32,
                          status: &'static str,
                          backing: Option<&'static str>| {
            if should_trace_desc || entry_is_depth || backing.is_some() {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 70,
                    method: "XboxCreateShaderResourceViewX",
                    res_dxgi_fmt: res_desc.format,
                    res_flags: res_desc.flags,
                    res_width: res_desc.width,
                    res_height: res_desc.height,
                    res_depth_or_array,
                    res_mips,
                    view_dim: srv_desc.view_dimension,
                    view_dxgi_fmt: srv_desc.format,
                    resolved_fmt,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        };
        if srv_desc.gpu_virtual_address == 0 {
            return if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "null_written",
                    None,
                );
                trace.status = "null-written";
                S_OK
            } else {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "host_write_failed",
                    None,
                );
                trace.status = "host-write-failed";
                E_FAIL
            };
        }
        let (entry, is_inline, uploaded_bytes) = match resolve_or_create_xbox_texture(
            &dev.state,
            &res_desc,
            srv_desc.gpu_virtual_address,
            srv_desc.format,
            false,
        ) {
            Ok(resolved_tex) => resolved_tex,
            Err(status) => {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    status,
                    None,
                );
                trace.status = status;
                return S_OK;
            }
        };
        trace.inline_meta = Some(XboxCreateSrvXInlineMeta {
            inline: is_inline,
            layout: res_desc.layout,
            uploaded: uploaded_bytes,
        });
        let dual = dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&entry.texture_id)
            .cloned();
        let entry_is_depth = entry.format.is_depth() || dual.is_some();
        let view_fmt = if srv_desc.format == DXGI_FORMAT_UNKNOWN {
            entry.format
        } else if let Some(fmt) = dxgi_to_format(srv_desc.format)
            .or_else(|| depth_stencil_plane_srv_format(srv_desc.format, entry.format))
        {
            fmt
        } else {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                "none",
                0,
                0,
                0,
                0,
                "unsupported_format",
                None,
            );
            trace.status = "unsupported_format";
            return S_OK;
        };
        let view_fmt_name = format_name(view_fmt);
        let tex_mips = u32::from(entry.mip_levels).max(1);
        let tex_layers = if entry.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(entry.depth_or_array).max(1)
        };
        let base_mip = (srv_desc.first_element_or_mip & 0xFFFF_FFFF) as u32;
        let raw_mip_levels = (srv_desc.first_element_or_mip >> 32) as u32;
        if base_mip >= tex_mips {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                base_mip,
                0,
                0,
                0,
                "invalid_subresource",
                None,
            );
            trace.status = "invalid-subresource";
            return S_OK;
        }
        let remaining_mips = tex_mips - base_mip;
        let mip_count = if raw_mip_levels == u32::MAX {
            remaining_mips
        } else if raw_mip_levels == 0 {
            1
        } else {
            raw_mip_levels.min(remaining_mips)
        };
        let (base_layer, layer_count) = match view_dimension {
            TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::D3 => {
                (0u32, 1u32)
            }
            TextureViewDimension::D2Array => {
                let first = srv_desc.num_elements_or_mips;
                if first >= tex_layers {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let rem = tex_layers - first;
                let raw_count = srv_desc.structure_byte_stride;
                let count = if raw_count == 0 || raw_count == u32::MAX {
                    rem
                } else {
                    raw_count.min(rem)
                };
                if count == 0 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (first, count)
            }
            TextureViewDimension::Cube => {
                if tex_layers < 6 || entry.width != u64::from(entry.height) {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        0,
                        6,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (0, 6)
            }
            TextureViewDimension::CubeArray => {
                let first = srv_desc.num_elements_or_mips;
                if first % 6 != 0 || first >= tex_layers || entry.width != u64::from(entry.height) {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let rem = tex_layers - first;
                if rem < 6 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let raw_cubes = srv_desc.structure_byte_stride;
                let count = if raw_cubes == 0 || raw_cubes == u32::MAX {
                    (rem / 6) * 6
                } else {
                    match raw_cubes.checked_mul(6) {
                        Some(n) if n <= rem => n,
                        _ => {
                            emit_trace(
                                entry_is_depth,
                                entry.depth_or_array,
                                entry.mip_levels,
                                view_fmt_name,
                                base_mip,
                                mip_count,
                                first,
                                0,
                                "invalid_subresource",
                                None,
                            );
                            trace.status = "invalid-subresource";
                            return S_OK;
                        }
                    }
                };
                if count == 0 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (first, count)
            }
            _ => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    base_mip,
                    mip_count,
                    0,
                    0,
                    "unsupported_dimension",
                    None,
                );
                trace.status = "unsupported_dimension";
                return S_OK;
            }
        };
        let (target_id, target_fmt, backing) = if let Some(ref dual) = dual {
            if srv_desc.format == DXGI_FORMAT_UNKNOWN || view_fmt == dual.depth_format {
                (dual.depth_id, dual.depth_format, Some("depth"))
            } else {
                let storage_fmt = DualDepthUavState::resolve_storage_view_format(
                    dual.guest_dxgi_format,
                    dual.depth_format,
                    srv_desc.format,
                    view_fmt,
                );
                if DualDepthUavState::compatible_storage_format(dual.depth_format, storage_fmt) {
                    match dual.ensure_storage(&*dev.state.host, storage_fmt) {
                        Ok((sid, _)) => (sid, storage_fmt, Some("storage")),
                        Err(status) => {
                            emit_trace(
                                entry_is_depth,
                                entry.depth_or_array,
                                entry.mip_levels,
                                format_name(storage_fmt),
                                base_mip,
                                mip_count,
                                base_layer,
                                layer_count,
                                status,
                                Some("storage"),
                            );
                            trace.status = status;
                            return S_OK;
                        }
                    }
                } else {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        format_name(storage_fmt),
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        "incompatible_view_format",
                        None,
                    );
                    trace.status = "incompatible_view_format";
                    return S_OK;
                }
            }
        } else {
            (
                entry.texture_id,
                resolve_non_dual_depth_srv_format(entry.format, view_fmt),
                None,
            )
        };
        let target_fmt_name = format_name(target_fmt);
        let view_desc = TextureViewDesc {
            texture: target_id,
            dimension: view_dimension,
            format: target_fmt,
            aspect: srv_aspect_for_format(srv_desc.format, target_fmt),
            base_mip,
            mip_count,
            base_layer,
            layer_count,
        };
        let view_id = match dev.state.host.create_texture_view(&view_desc) {
            Ok(id) => id,
            Err(err) => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    target_fmt_name,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    classify_host_pipeline_error(&err),
                    backing,
                );
                trace.status = "host-view-failed";
                return S_OK;
            }
        };
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Texture(view_id),
        ) {
            if let Some(ref dual) = dual {
                if backing == Some("depth") {
                    dual.has_depth_srv.store(true, Ordering::Release);
                } else if backing == Some("storage")
                    && let Some(aspect) =
                        DualDepthUavState::storage_sync_aspect(dual.depth_format, target_fmt)
                {
                    dual.mark_storage_srv_for_aspect(aspect);
                }
            }
            if is_inline {
                dev.state
                    .xbox_inline_texture_views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(view_id);
            }
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                target_fmt_name,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                "ok",
                backing,
            );
            trace.status = "written";
            S_OK
        } else {
            dev.state.host.destroy_texture_view(view_id);
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                target_fmt_name,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                "host_write_failed",
                backing,
            );
            trace.status = "host-write-failed";
            E_FAIL
        }
    } else {
        if res_desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && is_depth_or_typeless_texture(res_desc.format, res_desc.flags)
        {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 70,
                method: "XboxCreateShaderResourceViewX",
                res_dxgi_fmt: res_desc.format,
                res_flags: res_desc.flags,
                res_width: res_desc.width,
                res_height: res_desc.height,
                res_depth_or_array: res_desc.depth_or_array_size,
                res_mips: res_desc.mip_levels,
                view_dim: srv_desc.view_dimension,
                view_dxgi_fmt: srv_desc.format,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 0,
                status: "unsupported_dimension",
                backing: None,
            });
        }
        trace.status = "unsupported_dimension";
        S_OK
    }
}

fn texture_va_entry_matches(entry: &TextureVaEntry, res_desc: &D3D12_RESOURCE_DESC) -> bool {
    let expected_depth_or_array = res_desc.depth_or_array_size.max(1);
    let expected_height = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        res_desc.height
    };
    let expected_mips = if res_desc.mip_levels == 0 {
        entry.mip_levels
    } else {
        res_desc.mip_levels
    };
    entry.dimension == res_desc.dimension
        && entry.width == res_desc.width
        && entry.height == expected_height
        && entry.depth_or_array == expected_depth_or_array
        && entry.mip_levels >= expected_mips
}

fn expanded_texture_mip_levels(res_desc: &D3D12_RESOURCE_DESC) -> Option<u16> {
    if res_desc.width == 0 || res_desc.width > u64::from(u32::MAX) {
        return None;
    }
    let width = res_desc.width as u32;
    let height = match res_desc.dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => 1,
        _ if res_desc.height == 0 => return None,
        _ => res_desc.height,
    };
    let depth = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(res_desc.depth_or_array_size.max(1))
    } else {
        1
    };
    let sample_count = res_desc.sample_desc.count.max(1);
    if res_desc.mip_levels == 0 {
        if sample_count > 1 {
            Some(1)
        } else {
            let largest = width.max(height).max(depth);
            let mips = u32::BITS - largest.leading_zeros();
            u16::try_from(mips).ok()
        }
    } else {
        Some(res_desc.mip_levels)
    }
}

fn resolve_or_create_xbox_texture(
    state: &DeviceState,
    res_desc: &D3D12_RESOURCE_DESC,
    guest_va: u64,
    desc_format: DXGI_FORMAT,
    require_uav: bool,
) -> Result<(TextureVaEntry, bool, u64), &'static str> {
    if let Some(entry) = state.texture_addrs.resolve(guest_va) {
        if texture_va_entry_matches(&entry, res_desc) {
            let is_dual = state
                .dual_depth_uav_textures
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&entry.texture_id);
            if require_uav && !is_dual {
                if entry.format.is_block_compressed() {
                    return Err("unsupported_format");
                }
                if !state
                    .host
                    .texture_desc(entry.texture_id)
                    .is_ok_and(|d| d.usage.unordered_access)
                {
                    return Err("unsupported_usage");
                }
            }
            return Ok((entry, false, 0));
        }
    }
    let Some(expanded_mips) = expanded_texture_mip_levels(res_desc) else {
        return Err("invalid-subresource");
    };
    let mut gantry_rd = *res_desc;
    gantry_rd.mip_levels = expanded_mips;
    if dxgi_to_format(res_desc.format).is_none()
        && desc_format != DXGI_FORMAT_UNKNOWN
        && dxgi_to_format(desc_format).is_some()
    {
        gantry_rd.format = desc_format;
    }
    let Ok(GantryResourceDesc::Texture(mut tex_desc, format)) =
        d3d12_resource_desc_to_gantry(&gantry_rd, MemoryClass::Device, 0)
    else {
        return Err("unsupported_format");
    };
    if require_uav {
        if tex_desc.format.is_block_compressed() {
            return Err("unsupported_format");
        }
        tex_desc.usage.unordered_access = true;
    } else {
        tex_desc.usage.sampled = true;
    }
    if !tex_desc.format.is_depth() {
        tex_desc.usage.depth_stencil = false;
    }
    if tex_desc.format.is_block_compressed() {
        tex_desc.usage.render_target = false;
        tex_desc.usage.depth_stencil = false;
        tex_desc.usage.unordered_access = false;
    }
    let key = InlineTextureKey {
        guest_va,
        dimension: res_desc.dimension,
        width: res_desc.width,
        height: tex_desc.height,
        depth_or_array: if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            tex_desc.depth as u16
        } else {
            tex_desc.array_layers as u16
        },
        mip_levels: tex_desc.mip_levels as u16,
        format,
        layout: res_desc.layout,
        unordered_access: tex_desc.usage.unordered_access,
    };
    let mut cache = state
        .xbox_inline_textures
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some((cached, backing)) = cache.get(&key).cloned() {
        // Release the inline cache mutex before submitting any GPU upload.
        drop(cache);
        let uploaded = backing
            .as_ref()
            .and_then(|b| b.upload_dirty_subresources(&state.host).ok())
            .unwrap_or(0);
        return Ok((cached, true, uploaded));
    }
    let backing_spec = state.virtual_allocation_query.as_ref().and_then(|query| {
        let base_addr = usize::try_from(guest_va).ok().filter(|&a| a != 0)?;
        let layout = compute_xbox_texture_layout(&gantry_rd)?;
        Some((base_addr, layout, query.clone()))
    });
    if backing_spec.is_some() {
        tex_desc.usage.copy_dest = true;
    }
    let Ok(tex_id) = state.host.create_texture(&tex_desc) else {
        return Err("host-create-failed");
    };
    let entry = TextureVaEntry {
        texture_id: tex_id,
        format,
        dimension: res_desc.dimension,
        width: u64::from(tex_desc.width),
        height: tex_desc.height,
        depth_or_array: key.depth_or_array,
        mip_levels: key.mip_levels,
    };
    let backing = backing_spec.map(|(base_addr, layout, query)| {
        let b = Arc::new(XboxTextureGuestBacking::new(
            base_addr,
            layout,
            query,
            gantry_rd.format,
            format,
            tex_id,
            tex_desc.initial_state,
        ));
        if !tex_desc.usage.render_target
            && !tex_desc.usage.depth_stencil
            && !tex_desc.usage.unordered_access
            && is_linear_texture_layout(gantry_rd.layout)
        {
            state
                .upload_tracker
                .register_inline_xbox_texture(&state.host, &b);
        }
        b
    });
    cache.insert(key, (entry, backing.clone()));
    // Release the inline cache mutex before submitting any GPU upload.
    drop(cache);
    let uploaded = if let Some(ref b) = backing
        && is_committed_readable_guest_range(
            &b.query,
            b.base_addr as u64,
            b.layout.total_size as u64,
        ) {
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[b.base_addr .. b.base_addr + b.layout.total_size)` is committed, readable, and
        // bounded by `isize::MAX`.
        let guest_bytes =
            unsafe { std::slice::from_raw_parts(b.base_addr as *const u8, b.layout.total_size) };
        if has_any_nonzero_byte(guest_bytes) {
            let all_subs: Vec<usize> = (0..b.layout.subresources.len()).collect();
            b.upload_subresources(&state.host, &all_subs).unwrap_or(0)
        } else {
            0
        }
    } else {
        0
    };
    Ok((entry, true, uploaded))
}

struct XboxCreateUavXTrace {
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC_X>,
    status: &'static str,
}

nyxia_guest_fn! {
/// Console-origin slot-71 extended unordered access view creation (`CreateUnorderedAccessViewX`).
///
/// Shares the Win64 `ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView` vtable signature
/// (`rcx = this`, `rdx = p_resource_desc`, `r8 = p_uav_desc_x`, `r9 = dest_descriptor`).
unsafe extern "win64" fn dev_xbox_create_unordered_access_view_x(
    this: *mut c_void,
    p_resource_desc: *mut c_void,
    p_uav_desc_x: *mut c_void,
    dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let mut trace = XboxCreateUavXTrace {
        desc: None,
        status: "skipped-invalid-device",
    };
    // SAFETY: Pointer validation happens inside the inner helper.
    unsafe {
        xbox_create_unordered_access_view_x_inner(
            this,
            p_resource_desc.cast::<D3D12_RESOURCE_DESC>(),
            p_uav_desc_x.cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC_X>(),
            dest_descriptor,
            &mut trace,
        );
    }
    trace_xbox_create_unordered_access_view_x(
        this,
        trace.desc.as_ref(),
        dest_descriptor,
        trace.status,
    );
}
}

unsafe fn xbox_create_unordered_access_view_x_inner(
    this: *mut c_void,
    p_resource_desc: *const D3D12_RESOURCE_DESC,
    p_uav_desc_x: *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateUavXTrace,
) {
    trace_device_slot(71, "CreateUnorderedAccessViewX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return;
    }
    if p_resource_desc.is_null() || p_uav_desc_x.is_null() {
        trace.status = "skipped-null-desc";
        return;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    // SAFETY: Both descriptor pointers were checked non-null; copied with unaligned reads.
    let res_desc = unsafe { std::ptr::read_unaligned(p_resource_desc) };
    let uav_desc = unsafe { std::ptr::read_unaligned(p_uav_desc_x) };
    trace.desc = Some(uav_desc);

    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && uav_desc.view_dimension == D3D12_UAV_DIMENSION_BUFFER
    {
        let is_raw = (uav_desc.flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0;
        let stride = if is_raw {
            0
        } else {
            uav_desc.structure_byte_stride
        };
        let typed_fmt = if !is_raw && stride == 0 && uav_desc.format != DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(uav_desc.format)
        } else {
            None
        };
        let elem_bytes = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            4
        };
        let offset = uav_desc.first_element_or_mip.saturating_mul(elem_bytes);
        let requested_size = if uav_desc.num_elements_or_plane > 0 {
            u64::from(uav_desc.num_elements_or_plane).saturating_mul(elem_bytes)
        } else {
            res_desc.width
        };
        if uav_desc.gpu_virtual_address == 0 {
            if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                trace.status = "null-written";
            } else {
                trace.status = "host-write-failed";
            }
            return;
        }
        let Some(guest_addr) = uav_desc.gpu_virtual_address.checked_add(offset) else {
            trace_va_translate_miss_with_span(
                "CreateUnorderedAccessViewX",
                "overflow",
                requested_size,
            );
            trace.status = "unmapped-va";
            return;
        };
        let (address, rem) = match resolve_or_auto_import_xbox_host_address(
            &dev.state,
            guest_addr,
            requested_size.max(1),
        ) {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span(
                    "CreateUnorderedAccessViewX",
                    reason,
                    requested_size.max(1),
                );
                trace.status = "unmapped-va";
                return;
            }
        };
        let size = requested_size.min(rem);
        if size == 0 {
            trace_va_translate_miss_with_span(
                "CreateUnorderedAccessViewX",
                "empty_range",
                requested_size,
            );
            trace.status = "unmapped-va";
            return;
        }
        let bv = BufferView {
            address,
            size,
            stride,
            format: typed_fmt,
        };
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
        ) {
            trace.status = "written";
        } else {
            trace.status = "host-write-failed";
        }
    } else if let Some(view_dimension) = match (res_desc.dimension, uav_desc.view_dimension) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 2) => Some(TextureViewDimension::D1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4) => Some(TextureViewDimension::D2),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 5) => Some(TextureViewDimension::D2Array),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8) => Some(TextureViewDimension::D3),
        _ => None,
    } {
        let should_trace_desc = is_depth_or_typeless_texture(res_desc.format, res_desc.flags);
        let emit_trace = |entry_is_depth: bool,
                          res_depth_or_array: u16,
                          res_mips: u16,
                          resolved_fmt: &'static str,
                          base_mip: u32,
                          mip_count: u32,
                          base_layer: u32,
                          layer_count: u32,
                          status: &'static str,
                          backing: Option<&'static str>| {
            if should_trace_desc || entry_is_depth || backing.is_some() {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 71,
                    method: "XboxCreateUnorderedAccessViewX",
                    res_dxgi_fmt: res_desc.format,
                    res_flags: res_desc.flags,
                    res_width: res_desc.width,
                    res_height: res_desc.height,
                    res_depth_or_array,
                    res_mips,
                    view_dim: uav_desc.view_dimension,
                    view_dxgi_fmt: uav_desc.format,
                    resolved_fmt,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        };
        if uav_desc.gpu_virtual_address == 0 {
            if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "null_written",
                    None,
                );
                trace.status = "null-written";
            } else {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "host_write_failed",
                    None,
                );
                trace.status = "host-write-failed";
            }
            return;
        }
        let (entry, is_inline, _uploaded_bytes) = match resolve_or_create_xbox_texture(
            &dev.state,
            &res_desc,
            uav_desc.gpu_virtual_address,
            uav_desc.format,
            true,
        ) {
            Ok(resolved_tex) => resolved_tex,
            Err(status) => {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    status,
                    None,
                );
                trace.status = status;
                return;
            }
        };
        let dual = dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&entry.texture_id)
            .cloned();
        let entry_is_depth = entry.format.is_depth() || dual.is_some();
        let view_fmt = if let Some(ref dual) = dual {
            match resolve_dual_uav_storage_format(dual, uav_desc.format) {
                Ok(fmt) => fmt,
                Err(status) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        "none",
                        0,
                        0,
                        0,
                        0,
                        status,
                        Some("storage"),
                    );
                    trace.status = status;
                    return;
                }
            }
        } else if uav_desc.format == DXGI_FORMAT_UNKNOWN {
            entry.format
        } else if let Some(fmt) = dxgi_to_format(uav_desc.format) {
            fmt
        } else {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                "none",
                0,
                0,
                0,
                0,
                "unsupported_format",
                None,
            );
            trace.status = "unsupported_format";
            return;
        };
        let view_fmt_name = format_name(view_fmt);
        let tex_mips = u32::from(entry.mip_levels).max(1);
        let tex_layers = if entry.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(entry.depth_or_array).max(1)
        };
        let mip_slice = (uav_desc.first_element_or_mip & 0xFFFF_FFFF) as u32;
        if mip_slice >= tex_mips {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                0,
                0,
                "invalid_subresource",
                dual.as_ref().map(|_| "storage"),
            );
            trace.status = "invalid-subresource";
            return;
        }
        let (base_layer, layer_count, uav_sub) = match view_dimension {
            TextureViewDimension::D1 | TextureViewDimension::D3 => (0u32, 1u32, None),
            TextureViewDimension::D2 => (
                0u32,
                1u32,
                Some(UavTextureSubresource {
                    base_mip: mip_slice,
                    base_layer: 0,
                    layer_count: 1,
                }),
            ),
            TextureViewDimension::D2Array => {
                let first_layer = (uav_desc.first_element_or_mip >> 32) as u32;
                if first_layer >= tex_layers {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        first_layer,
                        0,
                        "invalid_subresource",
                        dual.as_ref().map(|_| "storage"),
                    );
                    trace.status = "invalid-subresource";
                    return;
                }
                let rem = tex_layers - first_layer;
                let raw_count = uav_desc.num_elements_or_plane;
                let count = if raw_count == 0 || raw_count == u32::MAX {
                    rem
                } else {
                    raw_count.min(rem)
                };
                if count == 0 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        first_layer,
                        0,
                        "invalid_subresource",
                        dual.as_ref().map(|_| "storage"),
                    );
                    trace.status = "invalid-subresource";
                    return;
                }
                (
                    first_layer,
                    count,
                    Some(UavTextureSubresource {
                        base_mip: mip_slice,
                        base_layer: first_layer,
                        layer_count: count,
                    }),
                )
            }
            _ => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    mip_slice,
                    1,
                    0,
                    0,
                    "unsupported_dimension",
                    dual.as_ref().map(|_| "storage"),
                );
                trace.status = "unsupported_dimension";
                return;
            }
        };
        let (target_id, backing) = if let Some(ref dual) = dual {
            match dual.ensure_storage(&*dev.state.host, view_fmt) {
                Ok((sid, _)) => (sid, Some("storage")),
                Err(status) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        base_layer,
                        layer_count,
                        status,
                        Some("storage"),
                    );
                    trace.status = status;
                    return;
                }
            }
        } else {
            (entry.texture_id, None)
        };
        let view_desc = TextureViewDesc {
            texture: target_id,
            dimension: view_dimension,
            format: view_fmt,
            aspect: view_fmt.aspect(),
            base_mip: mip_slice,
            mip_count: 1,
            base_layer,
            layer_count,
        };
        let view_id = match dev.state.host.create_texture_view(&view_desc) {
            Ok(id) => id,
            Err(err) => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    mip_slice,
                    1,
                    base_layer,
                    layer_count,
                    classify_host_pipeline_error(&err),
                    backing,
                );
                trace.status = "host-view-failed";
                return;
            }
        };
        if write_shader_descriptor_with_uav_subresource(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::StorageTexture(view_id),
            uav_sub,
        ) {
            if let Some(ref dual) = dual
                && let Some(aspect) =
                    DualDepthUavState::storage_sync_aspect(dual.depth_format, view_fmt)
            {
                dual.register_uav_view_aspect(view_id, aspect);
            }
            if is_inline {
                dev.state
                    .xbox_inline_texture_views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(view_id);
            }
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                base_layer,
                layer_count,
                "ok",
                backing,
            );
            trace.status = "written";
        } else {
            dev.state.host.destroy_texture_view(view_id);
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                base_layer,
                layer_count,
                "host_write_failed",
                backing,
            );
            trace.status = "host-write-failed";
        }
    } else {
        if res_desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && is_depth_or_typeless_texture(res_desc.format, res_desc.flags)
        {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 71,
                method: "XboxCreateUnorderedAccessViewX",
                res_dxgi_fmt: res_desc.format,
                res_flags: res_desc.flags,
                res_width: res_desc.width,
                res_height: res_desc.height,
                res_depth_or_array: res_desc.depth_or_array_size,
                res_mips: res_desc.mip_levels,
                view_dim: uav_desc.view_dimension,
                view_dxgi_fmt: uav_desc.format,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 0,
                status: "unsupported_dimension",
                backing: None,
            });
        }
        trace.status = "unsupported_dimension";
    }
}

struct XboxCreatePlacedResourceXTrace {
    desc: Option<D3D12_RESOURCE_DESC>,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

nyxia_guest_fn! {
/// Console-origin device discovery slot 133 (`CreatePlacedResourceX`).
///
/// Public console call shape: `(this, D3D12_GPU_VIRTUAL_ADDRESS ResourceLocation,
/// const D3D12_RESOURCE_DESC* pDesc, D3D12_BARRIER_LAYOUT InitialLayout,
/// const D3D12_CLEAR_VALUE* pOptimizedClearValue, REFIID riid, void** ppvResource)`.
/// Stack words are consumed through the widened 11-word
/// [`crate::xbox_device::XboxDeviceExtensionFn`] signature; the four trailing words are
/// ignored and `pOptimizedClearValue` is observed only for presence.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_placed_resource_x(
    this: *mut c_void,
    resource_location: usize,
    p_desc: usize,
    initial_layout: usize,
    p_optimized_clear_value: usize,
    riid: usize,
    ppv_resource: usize,
    _arg7: usize,
    _arg8: usize,
    _arg9: usize,
    _arg10: usize,
) -> i32 {
    let initial_layout = initial_layout as D3D12_BARRIER_LAYOUT;
    let mut trace = XboxCreatePlacedResourceXTrace {
        desc: None,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_placed_resource_x_inner(
            this,
            resource_location as u64,
            p_desc as *const D3D12_RESOURCE_DESC,
            initial_layout,
            p_optimized_clear_value as *const c_void,
            riid as *const GUID,
            ppv_resource as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_placed_resource_x(
        this,
        resource_location as u64,
        trace.desc,
        initial_layout,
        p_optimized_clear_value != 0,
        trace.riid.as_ref(),
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

/// Clamp initial states incompatible with a dual depth+UAV primary depth backing.
///
/// Vulkan depth images cannot carry `STORAGE` or `COLOR_ATTACHMENT` usage, so an initial
/// `UnorderedAccess` or `RenderTarget` state must start the depth backing in `Common`.
fn clamp_dual_depth_initial_state(state: ResourceState) -> ResourceState {
    match state {
        ResourceState::UnorderedAccess | ResourceState::RenderTarget => ResourceState::Common,
        other => other,
    }
}

/// Xbox-origin slot-133 opt-in descriptor translation for single-sample depth+UAV textures
/// (single-aspect depth and combined depth-stencil formats).
///
/// Public PC paths MUST keep calling [`d3d12_resource_desc_to_gantry_with_state`] directly so
/// depth+RT/UAV continues returning `E_INVALIDARG`.
fn xbox_slot133_dual_depth_uav_desc(
    rd: &D3D12_RESOURCE_DESC,
    initial_state: ResourceState,
) -> Option<Result<GantryResourceDesc, HRESULT>> {
    let allow_ds = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    let allow_uav = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
    if !(allow_ds && allow_uav) {
        return None;
    }
    if (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0 {
        return Some(Err(E_INVALIDARG));
    }
    let depth_format = match rd.format {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => Format::D16Unorm,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Format::D32Float,
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_D16_UNORM_S8_UINT => Format::D32FloatS8Uint,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => Format::D24UnormS8Uint,
        _ => return None,
    };
    if rd.sample_desc.count > 1 {
        return Some(Err(E_NOTIMPL));
    }
    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D
    ) {
        return Some(Err(E_INVALIDARG));
    }
    let usage = TextureUsage {
        sampled: true,
        render_target: false,
        depth_stencil: true,
        unordered_access: false,
        copy_source: true,
        copy_dest: true,
    };
    let tex_desc = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        TextureDesc::texture_1d(rd.width as u32, depth_format, usage)
    } else {
        TextureDesc::texture_2d(rd.width as u32, rd.height, depth_format, usage)
    }
    .with_layers(u32::from(rd.depth_or_array_size).max(1))
    .with_mips(u32::from(rd.mip_levels).max(1))
    .in_memory(MemoryClass::Device)
    .starting_in(clamp_dual_depth_initial_state(initial_state));
    Some(Ok(GantryResourceDesc::Texture(tex_desc, depth_format)))
}

#[allow(clippy::too_many_arguments)]
fn compute_placed_buffer_import_size(
    resource_location: u64,
    logical_size: u64,
    align: Option<u64>,
) -> Option<u64> {
    let align = align.filter(|&a| a > 0)?;
    if resource_location == 0 || logical_size == 0 || resource_location % align != 0 {
        return None;
    }
    let import_size = logical_size.checked_next_multiple_of(align)?;
    let end = resource_location.checked_add(import_size)?;
    let _ = (
        usize::try_from(resource_location).ok()?,
        usize::try_from(import_size).ok()?,
        usize::try_from(end).ok()?,
    );
    Some(import_size)
}

unsafe fn xbox_create_placed_resource_x_inner(
    this: *mut c_void,
    resource_location: u64,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut XboxCreatePlacedResourceXTrace,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new("XboxCreatePlacedResourceX", 133, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.memory_class = Some(MemoryClass::Device);
    diag.heap = Some(ResourceHeapDiag::XboxPlacedX {
        memory_class: MemoryClass::Device,
        location_present: resource_location != 0,
    });
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return fail_resource_create(&mut diag, "invalid_origin", E_INVALIDARG);
    }
    if resource_location == 0 || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned read.
    let rd = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(rd);
    diag.desc = Some(rd);
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    let (gantry_desc, is_dual_depth_uav) =
        match xbox_slot133_dual_depth_uav_desc(&rd, initial_state) {
            Some(Ok(desc)) => (desc, true),
            Some(Err(hr)) => {
                return fail_resource_create(&mut diag, "dual_depth_uav_rejected", hr);
            }
            None => match d3d12_resource_desc_to_gantry_with_state(
                &rd,
                MemoryClass::Device,
                initial_state,
            ) {
                Ok(desc) => (desc, false),
                Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
            },
        };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let res = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            if let Some(query) = dev
                .state
                .virtual_allocation_query
                .as_ref()
                .cloned()
                .filter(|q| is_committed_readable_guest_range(q, resource_location, rd.width))
            {
                diag.memory_class = Some(MemoryClass::Upload);
                diag.heap = Some(ResourceHeapDiag::XboxPlacedX {
                    memory_class: MemoryClass::Upload,
                    location_present: true,
                });
                let upload_buf_desc = BufferDesc {
                    memory: MemoryClass::Upload,
                    ..buf_desc
                };
                if let Some((slab_buf_id, slab_offset)) = dev
                    .state
                    .uma_importer
                    .resolve_or_import_slab(resource_location, rd.width)
                {
                    // Do not insert `(resource_location, rd.width, slab_buf_id)` into
                    // `buffer_addrs`: `UmaAutoImporter` already registered the covering
                    // `(slab_base, slab_size, slab_buf_id)` entry so `resolve_covering` computes
                    // the exact `slab_offset` automatically.
                    trace.backing = "buffer-uma-alias";
                    new_resource_with_aliased_host_import(
                        Arc::clone(&dev.state.host),
                        ResourceHandle::Buffer(slab_buf_id),
                        slab_offset,
                        rd,
                        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                        D3D12_HEAP_FLAG_NONE,
                        MemoryClass::Upload,
                        resource_location,
                        &dev.state.upload_tracker,
                        resource_location as usize,
                        Arc::clone(&dev.state.uma_importer) as Arc<dyn std::any::Any + Send + Sync>,
                    )
                } else {
                    let import_size = compute_placed_buffer_import_size(
                        resource_location,
                        rd.width,
                        dev.state.host.host_memory_import_alignment(),
                    )
                    .filter(|&size| {
                        is_committed_readable_guest_range(&query, resource_location, size)
                    });
                    let imported_tuple = if let Some(import_size) = import_size {
                        if let Some(range_guard) = dev
                            .state
                            .active_host_imports
                            .try_reserve(resource_location as usize, import_size as usize)
                        {
                            // Tail pages past `rd.width` up to the rounded `import_size` stay pinned
                            // for the lifetime of the imported buffer.
                            if let Some(pin) = dev.state.memory_pinner.as_ref().and_then(|p| {
                                p.pin_readable(resource_location as usize, import_size as usize)
                            }) {
                                let import_buf_desc = BufferDesc {
                                    size: import_size,
                                    ..upload_buf_desc
                                };
                                // SAFETY: `is_committed_readable_guest_range` verified coverage for the
                                // full rounded `[resource_location .. resource_location + import_size)`
                                // range, `range_guard` reserves that range against overlapping live
                                // host imports across the device, and `pin` prevents release, decommit,
                                // or readability revocation until after `wait_idle()` and
                                // `destroy_buffer()` in `ResourceInner::drop` (both are leaked via
                                // `mem::forget` if `wait_idle()` fails); base and `import_size` are
                                // multiples of `host_memory_import_alignment()`.
                                match unsafe {
                                    dev.state.host.import_host_buffer(
                                        &import_buf_desc,
                                        resource_location as usize,
                                    )
                                } {
                                    Ok(buf_id) => Some((buf_id, pin, range_guard)),
                                    Err(_) => {
                                        drop(pin);
                                        drop(range_guard);
                                        None
                                    }
                                }
                            } else {
                                drop(range_guard);
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((buf_id, pin, range_guard)) = imported_tuple {
                        dev.state
                            .buffer_addrs
                            .insert(resource_location, rd.width, buf_id);
                        trace.backing = "buffer-imported";
                        new_resource_with_external_host_import(
                            Arc::clone(&dev.state.host),
                            ResourceHandle::Buffer(buf_id),
                            rd,
                            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                            D3D12_HEAP_FLAG_NONE,
                            MemoryClass::Upload,
                            resource_location,
                            &dev.state.upload_tracker,
                            resource_location as usize,
                            pin,
                            range_guard,
                        )
                    } else {
                        let buf_id = match dev.state.host.create_buffer(&upload_buf_desc) {
                            Ok(id) => id,
                            Err(error) => {
                                trace.backing = "none";
                                return fail_resource_create_host(
                                    &mut diag,
                                    "host_create_buffer_failed",
                                    error,
                                    map_resource_host_error(error),
                                );
                            }
                        };
                        let mut initial_snapshot = None;
                        if is_committed_readable_guest_range(&query, resource_location, rd.width) {
                            let mut mapped = match dev.state.host.map_buffer(buf_id, 0, rd.width) {
                                Ok(m) => m,
                                Err(error) => {
                                    dev.state.host.destroy_buffer(buf_id);
                                    trace.backing = "none";
                                    return fail_resource_create_host(
                                        &mut diag,
                                        "host_map_failed",
                                        error,
                                        map_resource_host_error(error),
                                    );
                                }
                            };
                            // SAFETY: `is_committed_readable_guest_range` verified that
                            // `[resource_location .. resource_location + rd.width)` is committed,
                            // CPU-readable, and fits in `usize`.
                            let src = unsafe {
                                std::slice::from_raw_parts(
                                    resource_location as usize as *const u8,
                                    rd.width as usize,
                                )
                            };
                            // Snapshot once so `last_flushed` matches the exact bytes uploaded to host
                            // even if the guest mutates `resource_location` concurrently.
                            let initial = src.to_vec();
                            let write_res = mapped.write(0, &initial);
                            dev.state.host.unmap_buffer(mapped);
                            if let Err(error) = write_res {
                                dev.state.host.destroy_buffer(buf_id);
                                trace.backing = "none";
                                return fail_resource_create_host(
                                    &mut diag,
                                    "host_write_failed",
                                    error,
                                    map_resource_host_error(error),
                                );
                            }
                            initial_snapshot = Some(initial);
                        }
                        dev.state
                            .buffer_addrs
                            .insert(resource_location, rd.width, buf_id);
                        trace.backing = "buffer-upload-sync";
                        let guest_va_sync = match initial_snapshot {
                            Some(initial) => GuestVaSync::with_initial(
                                resource_location as usize,
                                rd.width as usize,
                                query,
                                initial,
                            ),
                            None => GuestVaSync::new(
                                resource_location as usize,
                                rd.width as usize,
                                query,
                            ),
                        };
                        new_resource_with_guest_va_sync(
                            Arc::clone(&dev.state.host),
                            ResourceHandle::Buffer(buf_id),
                            rd,
                            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                            D3D12_HEAP_FLAG_NONE,
                            MemoryClass::Upload,
                            resource_location,
                            &dev.state.upload_tracker,
                            guest_va_sync,
                        )
                    }
                }
            } else {
                let buf_id = match dev.state.host.create_buffer(&buf_desc) {
                    Ok(id) => id,
                    Err(error) => {
                        trace.backing = "none";
                        return fail_resource_create_host(
                            &mut diag,
                            "host_create_buffer_failed",
                            error,
                            map_resource_host_error(error),
                        );
                    }
                };
                dev.state
                    .buffer_addrs
                    .insert(resource_location, rd.width, buf_id);
                trace.backing = "buffer";
                new_resource(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Buffer(buf_id),
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    resource_location,
                    &dev.state.upload_tracker,
                )
            }
        }
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            let maybe_xbox_backing = if !is_dual_depth_uav {
                dev.state
                    .virtual_allocation_query
                    .as_ref()
                    .cloned()
                    .and_then(|query| {
                        let layout = compute_xbox_texture_layout(&rd)?;
                        if !is_committed_readable_guest_range(
                            &query,
                            resource_location,
                            layout.total_size as u64,
                        ) {
                            return None;
                        }
                        Some((query, layout))
                    })
            } else {
                None
            };
            if let Some((_, ref layout)) = maybe_xbox_backing
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            let tex_id = match dev.state.host.create_texture(&tex_desc) {
                Ok(id) => id,
                Err(error) => {
                    trace.backing = "none";
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let entry = TextureVaEntry {
                texture_id: tex_id,
                format,
                dimension: rd.dimension,
                width: u64::from(tex_desc.width),
                height: tex_desc.height,
                depth_or_array: if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    tex_desc.depth as u16
                } else {
                    tex_desc.array_layers as u16
                },
                mip_levels: tex_desc.mip_levels as u16,
            };
            let texture_addrs = Arc::clone(&dev.state.texture_addrs);
            texture_addrs.insert(resource_location, entry);
            if is_dual_depth_uav {
                let dual = Arc::new(DualDepthUavState::new(
                    tex_id,
                    rd.format,
                    format,
                    rd.dimension,
                    tex_desc.width,
                    tex_desc.height,
                    tex_desc.array_layers,
                    tex_desc.mip_levels,
                    tex_desc.initial_state,
                ));
                let dual_registry = Arc::clone(&dev.state.dual_depth_uav_textures);
                dual_registry
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(tex_id, Arc::clone(&dual));
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    dual_registry
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&tex_id);
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture-dual-depth-uav";
                let res = new_resource_with_dual_depth_uav(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    0,
                    &dev.state.upload_tracker,
                    dual,
                    on_drop,
                );
                res.state
                    .inner
                    .set_tracked_texture_state(tex_desc.initial_state);
                res
            } else if let Some((query, layout)) = maybe_xbox_backing {
                let backing = Arc::new(XboxTextureGuestBacking::new(
                    resource_location as usize,
                    layout,
                    query,
                    rd.format,
                    format,
                    tex_id,
                    tex_desc.initial_state,
                ));
                let allow_initial_upload = (rd.flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    == 0;
                if allow_initial_upload
                    && is_committed_readable_guest_range(
                        &backing.query,
                        backing.base_addr as u64,
                        backing.layout.total_size as u64,
                    )
                {
                    // SAFETY: `is_committed_readable_guest_range` verified that
                    // `[backing.base_addr .. backing.base_addr + backing.layout.total_size)` is
                    // committed, CPU-readable, and bounded by `isize::MAX`.
                    let guest_bytes = unsafe {
                        std::slice::from_raw_parts(
                            backing.base_addr as *const u8,
                            backing.layout.total_size,
                        )
                    };
                    if has_any_nonzero_byte(guest_bytes) {
                        let all_subs: Vec<usize> = (0..backing.layout.subresources.len()).collect();
                        let _ = backing.upload_subresources(&dev.state.host, &all_subs);
                    }
                }
                let initial_sub0_state = backing.tracked_state(0).unwrap_or(tex_desc.initial_state);
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture-xbox-uma";
                let res = new_resource_with_xbox_texture_backing(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    0,
                    &dev.state.upload_tracker,
                    backing,
                    on_drop,
                );
                res.state
                    .inner
                    .set_tracked_texture_state(initial_sub0_state);
                res
            } else {
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture";
                let res = new_resource_with_drop_hook(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    0,
                    &dev.state.upload_tracker,
                    on_drop,
                );
                res.state
                    .inner
                    .set_tracked_texture_state(tex_desc.initial_state);
                res
            }
        }
    };
    let hr = return_com_interface(res, riid_ptr, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

struct XboxCreateCommittedResource3Trace {
    heap_properties: Option<D3D12_HEAP_PROPERTIES>,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

nyxia_guest_fn! {
/// Console-origin device discovery slot 127 (enhanced-barrier committed-resource creation).
///
/// Public `CreateCommittedResource3`-style Win64 call shape:
/// `rcx = this`, `rdx = pHeapProperties`, `r8d = HeapFlags`, `r9 = pDesc`,
/// `[rsp+0x28] = InitialLayout`, `[rsp+0x30] = pOptimizedClearValue`,
/// `[rsp+0x38] = pProtectedSession`, `[rsp+0x40] = NumCastableFormats`,
/// `[rsp+0x48] = pCastableFormats`, `[rsp+0x50] = riidResource`,
/// `[rsp+0x58] = ppvResource`. The descriptor is read only through its common 52-byte
/// prefix (through `Flags`); the `D3D12_RESOURCE_DESC1` sampler-feedback tail is never read.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_committed_resource3(
    this: *mut c_void,
    p_heap_properties: usize,
    heap_flags: usize,
    p_desc: usize,
    initial_layout: usize,
    p_optimized_clear_value: usize,
    p_protected_session: usize,
    num_castable_formats: usize,
    p_castable_formats: usize,
    riid: usize,
    ppv_resource: usize,
) -> i32 {
    let heap_flags = heap_flags as D3D12_HEAP_FLAGS;
    let initial_layout = initial_layout as D3D12_BARRIER_LAYOUT;
    let num_castable_formats = num_castable_formats as u32;
    let mut trace = XboxCreateCommittedResource3Trace {
        heap_properties: None,
        heap_flags,
        desc: None,
        layout: initial_layout,
        clear_present: p_optimized_clear_value != 0,
        protected_present: p_protected_session != 0,
        num_castable_formats,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_committed_resource3_inner(
            this,
            p_heap_properties as *const D3D12_HEAP_PROPERTIES,
            heap_flags,
            p_desc as *const D3D12_RESOURCE_DESC,
            initial_layout,
            p_optimized_clear_value as *const c_void,
            p_protected_session as *mut c_void,
            num_castable_formats,
            p_castable_formats as *const DXGI_FORMAT,
            riid as *const GUID,
            ppv_resource as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_committed_resource3(
        this,
        trace.heap_properties,
        trace.heap_flags,
        trace.desc,
        trace.layout,
        trace.clear_present,
        trace.protected_present,
        trace.num_castable_formats,
        trace.riid.as_ref(),
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn xbox_create_committed_resource3_inner(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut XboxCreateCommittedResource3Trace,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new("XboxCreateCommittedResource3", 127, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any other validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return fail_resource_create(&mut diag, "invalid_origin", E_INVALIDARG);
    }
    if p_heap_properties.is_null() || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest heap-properties pointer; copied once with an unaligned 20-byte read.
    let hp = unsafe { std::ptr::read_unaligned(p_heap_properties) };
    trace.heap_properties = Some(hp);
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    // SAFETY: Non-null guest descriptor pointer; only the common 52-byte prefix is read.
    let rd = unsafe { read_resource_desc_prefix(p_desc) };
    trace.desc = Some(rd);
    diag.desc = Some(rd);
    let memory_class = match validate_committed_heap_properties(&hp) {
        Ok(class) => class,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_heap_properties", hr),
    };
    diag.memory_class = Some(memory_class);
    if let Err(hr) = classify_committed_heap_flags(heap_flags) {
        return fail_resource_create(&mut diag, "invalid_heap_flags", hr);
    }
    let allowed_console_resource_flags = if dev.state.device_origin == DeviceOrigin::Xbox {
        XBOX_CONSOLE_RESOURCE_FLAGS_MASK
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    if let Err(hr) = validate_committed_resource_shape(
        &rd,
        heap_flags,
        memory_class,
        allowed_console_resource_flags,
    ) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        return S_FALSE;
    }
    // Read `riidResource` exactly once after all pointer arguments have been validated.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let Some(footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();
    let (handle, gpu_address, buffer_registration, guest_allocation, initial_tex_state) =
        match gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => match create_committed_buffer_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.active_host_imports,
                &buf_desc,
                footprint,
                attributes,
            ) {
                Ok((buf_id, guest)) => {
                    let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                    trace.backing = "buffer";
                    (
                        ResourceHandle::Buffer(buf_id),
                        addr,
                        Some((addr, rd.width, buf_id)),
                        guest,
                        gantry_host_api::resource::ResourceState::Common,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            },
            GantryResourceDesc::Texture(tex_desc, format) => {
                match create_committed_texture_with_guest(
                    &dev.state.host,
                    allocator,
                    &tex_desc,
                    footprint,
                    attributes,
                ) {
                    Ok((tex_id, guest)) => {
                        trace.backing = "texture";
                        (
                            ResourceHandle::Texture { id: tex_id, format },
                            0,
                            None,
                            guest,
                            tex_desc.initial_state,
                        )
                    }
                    Err(CommittedBackingError::OutOfMemory) => {
                        return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                    }
                    Err(CommittedBackingError::Host(error)) => {
                        return fail_resource_create_host(
                            &mut diag,
                            "host_create_texture_failed",
                            error,
                            map_resource_host_error(error),
                        );
                    }
                }
            }
        };
    let res = new_resource_with_guest_allocation(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        heap_flags,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_interface(res, riid_ptr, ppv_resource);
    if hr == S_OK {
        if let Some((addr, size, buf_id)) = buffer_registration {
            dev.state.buffer_addrs.insert(addr, size, buf_id);
        }
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

struct XboxCreateComputePipelineStateXTrace {
    desc: Option<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-62 compute pipeline-state creation extension
/// (`CreateComputePipelineStateX`).
///
/// Observed console Win64 call shape: `rcx = this`, `rdx = desc`
/// (`*const D3D12_COMPUTE_PIPELINE_STATE_DESC`), `r8d = extension_count`, `r9 = extensions`
/// (opaque, never dereferenced), `[rsp+0x28] = riid`, `[rsp+0x30] = pp_pipeline_state`.
/// Only the low 32 bits of `r8` are consumed; the two stack words are read by the widened
/// [`ID3D12DeviceSlot62Fn`] parameter list.
pub(crate) unsafe extern "win64" fn dev_xbox_create_compute_pipeline_state_x(
    this: *mut c_void,
    desc: usize,
    extension_count: usize,
    extensions: usize,
    riid: usize,
    pp_pipeline_state: usize,
) -> HRESULT {
    let extension_count = extension_count as u32;
    let mut trace = XboxCreateComputePipelineStateXTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_compute_pipeline_state_x_inner(
            this,
            desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
            extension_count,
            extensions as *const c_void,
            riid as *const GUID,
            pp_pipeline_state as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_compute_pipeline_state_x(
        this,
        extension_count,
        extensions != 0,
        trace.desc,
        trace.riid.as_ref(),
        pp_pipeline_state != 0,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn xbox_create_compute_pipeline_state_x_inner(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    extension_count: u32,
    extensions: *const c_void,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
    trace: &mut XboxCreateComputePipelineStateXTrace,
) -> HRESULT {
    trace_device_slot(62, "CreateComputePipelineStateX", this);
    if pp_pipeline_state.is_null() {
        return E_POINTER;
    }
    if (pp_pipeline_state as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null, aligned out pointer; zeroed once before any other validation.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let d = unsafe { std::ptr::read_unaligned(desc.cast::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) };
    trace.desc = Some(d);
    let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(&d) } {
        Ok(validated) => validated,
        Err(hr) => return hr,
    };
    if extension_count != 0 {
        if extensions.is_null() {
            return E_INVALIDARG;
        }
        return E_NOTIMPL;
    }
    let pso = match unsafe { create_compute_pipeline_state_object(dev, &d, root_sig, &rs_meta) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    // Read `riid` exactly once only after validation, compilation, and host creation succeed.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null; unaligned read allowed.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(pso, riid_ptr, pp_pipeline_state)
}

nyxia_guest_fn! {
/// `ID3D12Device::GetResourceAllocationInfo` (slot 25) with dual-convention sret support:
/// `rcx = arg1`, `rdx = arg2`, `r8d = visible_mask`, `r9d = num_resource_descs`, and
/// `resource_descs` on the stack. If `arg1` is a registered live device pointer this is the MSVC
/// member form (`this = arg1`, `result = arg2`); otherwise it is the guest sret-first form
/// (`result = arg1`, `this = arg2`). When both are registered devices the write is refused. The
/// aggregate is written only through a non-null, aligned, non-device `result`, which is returned
/// in `rax`; an unregistered `this` never dereferences device state. Per-descriptor sizing is
/// shared with Xbox discovery slot 108 via [`resource_alloc_info_for_desc`].
unsafe extern "win64" fn dev_get_resource_allocation_info(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    resource_descs: *const D3D12_RESOURCE_DESC,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let call = device_registry::resolve_sret_call(arg1, arg2);
    trace_device_slot(25, "GetResourceAllocationInfo", call.this);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    if !call.this_is_device {
        // SAFETY: `result` was resolved as non-device, checked non-null and aligned, and is
        // caller-provided writable out storage; `this` is never dereferenced.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    }
    let Some(dev) = (unsafe { ID3D12Device::from_raw(call.this) }) else {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    };
    if num_resource_descs == 0 || resource_descs.is_null() {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    }
    let write_invalid = || {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe {
            *result = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: u64::MAX,
                alignment: 0,
            };
        }
        result
    };
    let count = num_resource_descs as usize;
    let Some(desc_bytes) = count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_DESC>()) else {
        return write_invalid();
    };
    if desc_bytes > isize::MAX as usize {
        return write_invalid();
    }
    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for i in 0..count {
        // SAFETY: `resource_descs` is non-null, `count * size_of::<D3D12_RESOURCE_DESC>()` fits
        // in `isize`, and the caller supplies `num_resource_descs` readable descriptors.
        let rd = unsafe { std::ptr::read_unaligned(resource_descs.add(i)) };
        let Some((size, align)) =
            resource_alloc_info_for_desc(dev.state.host.as_ref(), dev.state.device_origin, &rd)
        else {
            return write_invalid();
        };
        let Some(aligned_offset) = align_up_checked(total_size, align) else {
            return write_invalid();
        };
        let Some(next_total) = aligned_offset.checked_add(size) else {
            return write_invalid();
        };
        total_size = next_total;
        max_align = max_align.max(align);
    }
    // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: total_size,
            alignment: max_align,
        };
    }
    result
}
}

fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

fn normalize_pow2_align(align: u64) -> Option<u64> {
    if align.is_power_of_two() {
        Some(align)
    } else {
        align.checked_next_power_of_two()
    }
}

fn xbox_fallback_format_block_info(fmt: DXGI_FORMAT) -> Option<(u64, u64)> {
    if let Some((dim, bytes)) = dxgi_format_block_info(fmt) {
        return Some((u64::from(dim), u64::from(bytes)));
    }
    match fmt {
        // Standard typeless and depth/stencil view DXGI formats not covered by
        // `dxgi_format_block_info`.
        1 => Some((1, 16)),              // DXGI_FORMAT_R32G32B32A32_TYPELESS
        5 => Some((1, 12)),              // DXGI_FORMAT_R32G32B32_TYPELESS
        9 => Some((1, 8)),               // DXGI_FORMAT_R16G16B16A16_TYPELESS
        15 => Some((1, 8)),              // DXGI_FORMAT_R32G32_TYPELESS
        19 => Some((1, 8)),              // DXGI_FORMAT_R32G8X24_TYPELESS
        21 => Some((1, 8)),              // DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        22 => Some((1, 8)),              // DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
        23 => Some((1, 4)),              // DXGI_FORMAT_R10G10B10A2_TYPELESS
        27 => Some((1, 4)),              // DXGI_FORMAT_R8G8B8A8_TYPELESS
        33 => Some((1, 4)),              // DXGI_FORMAT_R16G16_TYPELESS
        39 => Some((1, 4)),              // DXGI_FORMAT_R32_TYPELESS
        44 => Some((1, 4)),              // DXGI_FORMAT_R24G8_TYPELESS
        46 => Some((1, 4)),              // DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        47 => Some((1, 4)),              // DXGI_FORMAT_X24_TYPELESS_G8_UINT
        48 => Some((1, 2)),              // DXGI_FORMAT_R8G8_TYPELESS
        53 => Some((1, 2)),              // DXGI_FORMAT_R16_TYPELESS
        60 => Some((1, 1)),              // DXGI_FORMAT_R8_TYPELESS
        90 => Some((1, 4)),              // DXGI_FORMAT_B8G8R8A8_TYPELESS
        92 => Some((1, 4)),              // DXGI_FORMAT_B8G8R8X8_TYPELESS
        118 | 119 | 120 => Some((1, 4)), // Xbox D16_UNORM_S8_UINT & plane SRV views
        0 => None,
        _ => Some((1, 4)),
    }
}

fn expanded_mip_count(rd: &D3D12_RESOURCE_DESC) -> u64 {
    if rd.mip_levels != 0 {
        return u64::from(rd.mip_levels);
    }
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = rd.width.max(1);
    let base_h = if is_1d {
        1
    } else {
        u64::from(rd.height).max(1)
    };
    let base_d = if is_3d {
        u64::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let max_dim = base_w.max(base_h).max(base_d);
    64 - u64::from(max_dim.leading_zeros())
}

fn estimate_texture_size(rd: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if rd.width == 0 {
        return None;
    }
    let (block_dim, block_bytes) = xbox_fallback_format_block_info(rd.format)?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = rd.width;
    let base_h = if is_1d {
        1
    } else {
        u64::from(rd.height).max(1)
    };
    let base_d = if is_3d {
        u64::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let array = if is_3d {
        1
    } else {
        u64::from(rd.depth_or_array_size).max(1)
    };
    let mip_count = expanded_mip_count(rd);
    let samples = u64::from(rd.sample_desc.count).max(1);
    let linear = is_linear_texture_layout(rd.layout);
    let pitch_align = u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut total = 0u64;
    for mip in 0..mip_count {
        let (w, h, d) = if mip >= 64 {
            (1, 1, 1)
        } else {
            (
                (base_w >> mip).max(1),
                (base_h >> mip).max(1),
                if is_3d { (base_d >> mip).max(1) } else { 1 },
            )
        };
        let blocks_w = w.div_ceil(block_dim);
        let blocks_h = h.div_ceil(block_dim);
        let raw_row_bytes = blocks_w.checked_mul(block_bytes)?;
        let row_pitch = if linear {
            raw_row_bytes.checked_next_multiple_of(pitch_align)?
        } else {
            raw_row_bytes
        };
        let mip_bytes = row_pitch
            .checked_mul(blocks_h)?
            .checked_mul(d)?
            .checked_mul(samples)?;
        total = total.checked_add(mip_bytes)?;
    }
    total.checked_mul(array)
}

fn resource_alloc_info_for_desc(
    host: &dyn HostGpu,
    origin: DeviceOrigin,
    rd: &D3D12_RESOURCE_DESC,
) -> Option<(u64, u64)> {
    const D3D12_SMALL_ALIGNMENT: u64 = 0x1000;
    const D3D12_DEFAULT_ALIGNMENT: u64 = MemoryHeapDesc::DEFAULT_ALIGNMENT;
    const D3D12_DEFAULT_MSAA_ALIGNMENT: u64 = 0x40_0000;

    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if rd.width == 0 {
            return None;
        }
        if origin == DeviceOrigin::Xbox {
            let align = normalize_pow2_align(rd.alignment.max(D3D12_DEFAULT_ALIGNMENT))?;
            let size = align_up_checked(rd.width, align)?;
            return Some((size, align));
        }
        let host_req = d3d12_resource_desc_to_gantry(rd, MemoryClass::Device, 0)
            .ok()
            .and_then(|g| match g {
                GantryResourceDesc::Buffer(buf_desc) => {
                    host.buffer_memory_requirements(&buf_desc).ok()
                }
                GantryResourceDesc::Texture(_, _) => None,
            });
        let (raw_size, host_align) = match host_req {
            Some(req) => (req.size.max(rd.width), req.alignment),
            None => (rd.width, 0),
        };
        let align =
            normalize_pow2_align(host_align.max(rd.alignment).max(D3D12_DEFAULT_ALIGNMENT))?;
        let size = align_up_checked(raw_size, align)?;
        return Some((size, align));
    }

    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) || rd.width == 0
    {
        return None;
    }

    let is_msaa = rd.sample_desc.count > 1;
    if origin == DeviceOrigin::Xbox {
        let raw_size = estimate_texture_size(rd)?;
        let want_small = rd.alignment == D3D12_SMALL_ALIGNMENT
            && !is_msaa
            && raw_size <= D3D12_DEFAULT_ALIGNMENT;
        let align = if want_small {
            D3D12_SMALL_ALIGNMENT
        } else {
            let base_default = if is_msaa && rd.alignment >= D3D12_DEFAULT_MSAA_ALIGNMENT {
                D3D12_DEFAULT_MSAA_ALIGNMENT
            } else {
                D3D12_DEFAULT_ALIGNMENT
            };
            normalize_pow2_align(rd.alignment.max(base_default))?
        };
        let size = align_up_checked(raw_size.max(1), align)?;
        return Some((size, align));
    }

    let mut gantry_rd = *rd;
    if gantry_rd.mip_levels == 0 {
        gantry_rd.mip_levels = expanded_mip_count(rd).min(u64::from(u16::MAX)) as u16;
    }
    let host_req = d3d12_resource_desc_to_gantry(&gantry_rd, MemoryClass::Device, 0)
        .ok()
        .and_then(|g| match g {
            GantryResourceDesc::Texture(tex_desc, _) => {
                host.texture_memory_requirements(&tex_desc).ok()
            }
            GantryResourceDesc::Buffer(_) => None,
        });

    let est_size = estimate_texture_size(rd);
    let (raw_size, host_align) = match host_req {
        Some(req) if req.size > 0 => (
            est_size.map_or(req.size, |s| req.size.max(s)),
            req.alignment,
        ),
        _ => (est_size?, 0),
    };

    let want_small =
        rd.alignment == D3D12_SMALL_ALIGNMENT && !is_msaa && raw_size <= D3D12_DEFAULT_ALIGNMENT;
    let align = if want_small && host_align <= D3D12_SMALL_ALIGNMENT {
        D3D12_SMALL_ALIGNMENT
    } else {
        let base_default = if is_msaa && rd.alignment >= D3D12_DEFAULT_MSAA_ALIGNMENT {
            D3D12_DEFAULT_MSAA_ALIGNMENT
        } else {
            D3D12_DEFAULT_ALIGNMENT
        };
        normalize_pow2_align(host_align.max(rd.alignment).max(base_default))?
    };
    let size = align_up_checked(raw_size.max(1), align)?;
    Some((size, align))
}

nyxia_guest_fn! {
/// Xbox-origin discovery slot 108 (`GetResourceAllocationInfo1`) with dual-convention `sret`
/// support returning the output pointer in `rax`.
///
/// Accepts both MSVC member form (`arg1 = this`, `arg2 = result`) and guest sret-first form
/// (`arg1 = result`, `arg2 = this`) via [`device_registry::resolve_sret_call`]. Uses
/// architectural D3D12 placement sizing on `DeviceOrigin::Xbox` (4 KiB small / 64 KiB default /
/// 4 MiB MSAA) with a deterministic mip/block-size calculation rather than desktop Vulkan host
/// memory requirements, so fixed-budget console aliasing pools are not inflated by driver padding.
pub(crate) unsafe extern "win64" fn dev_xbox_get_resource_allocation_info1(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    p_resource_descs: *const D3D12_RESOURCE_DESC,
    p_resource_allocation_info1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let info1_present = !p_resource_allocation_info1.is_null();
    let call = device_registry::resolve_sret_call(arg1, arg2);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        trace_xbox_get_resource_allocation_info1(
            call.this,
            num_resource_descs,
            u64::MAX,
            0,
            info1_present,
        );
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    let write_fail = |size: u64, align: u64| {
        // SAFETY: `result` was verified non-null, non-device, and properly aligned above.
        unsafe {
            *result = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: size,
                alignment: align,
            };
        }
        trace_xbox_get_resource_allocation_info1(
            call.this,
            num_resource_descs,
            size,
            align,
            info1_present,
        );
        result
    };
    if !call.this_is_device {
        return write_fail(u64::MAX, 0);
    }
    let Some(dev) = (unsafe { ID3D12Device::from_raw(call.this) }) else {
        return write_fail(u64::MAX, 0);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return write_fail(u64::MAX, 0);
    }
    if num_resource_descs == 0 {
        return write_fail(0, 0);
    }
    if p_resource_descs.is_null() {
        return write_fail(u64::MAX, 0);
    }
    if info1_present
        && (p_resource_allocation_info1 as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO1>()
            != 0
    {
        return write_fail(u64::MAX, 0);
    }
    let count = num_resource_descs as usize;
    let desc_bytes = count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_DESC>());
    let info1_bytes = if info1_present {
        count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_ALLOCATION_INFO1>())
    } else {
        Some(0)
    };
    let (Some(db), Some(ib)) = (desc_bytes, info1_bytes) else {
        return write_fail(u64::MAX, 0);
    };
    if db > isize::MAX as usize || ib > isize::MAX as usize {
        return write_fail(u64::MAX, 0);
    }

    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for i in 0..count {
        // SAFETY: `p_resource_descs` is non-null, `count * size_of::<D3D12_RESOURCE_DESC>()`
        // fits in `isize`, and the caller supplies `num_resource_descs` readable descriptors.
        let rd = unsafe { std::ptr::read_unaligned(p_resource_descs.add(i)) };
        let Some((size, align)) =
            resource_alloc_info_for_desc(dev.state.host.as_ref(), dev.state.device_origin, &rd)
        else {
            return write_fail(u64::MAX, 0);
        };
        let Some(aligned_offset) = align_up_checked(total_size, align) else {
            return write_fail(u64::MAX, 0);
        };
        let Some(next_total) = aligned_offset.checked_add(size) else {
            return write_fail(u64::MAX, 0);
        };
        if info1_present {
            // SAFETY: `p_resource_allocation_info1` is non-null, aligned, and within `isize`
            // bounds for `num_resource_descs` writable entries.
            unsafe {
                std::ptr::write(
                    p_resource_allocation_info1.add(i),
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: aligned_offset,
                        alignment: align,
                        size_in_bytes: size,
                    },
                );
            }
        }
        total_size = next_total;
        max_align = max_align.max(align);
    }
    // SAFETY: `result` was verified non-null, non-device, and properly aligned above.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: total_size,
            alignment: max_align,
        };
    }
    trace_xbox_get_resource_allocation_info1(
        call.this,
        num_resource_descs,
        total_size,
        max_align,
        info1_present,
    );
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn dev_get_copyable_footprints(
    this: *mut c_void,
    resource_desc: *const D3D12_RESOURCE_DESC,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    num_rows: *mut u32,
    row_size_in_bytes: *mut u64,
    total_bytes: *mut u64,
) {
    trace_device_slot(38, "GetCopyableFootprints", this);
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

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    trace_device_slot(3, "GetPrivateData", this);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    trace_device_slot(4, "SetPrivateData", this);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    trace_device_slot(5, "SetPrivateDataInterface", this);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(this: *mut c_void, _name: *const u16) -> HRESULT {
    trace_device_slot(6, "SetName", this);
    S_OK
}
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use gantry_host_api::HostGpu;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{DescriptorCopy, DescriptorHeapDesc, DescriptorRange};
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::error::{GpuError, GpuResult};
    use gantry_host_api::handle::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
        HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
    };
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

    use super::*;
    use crate::heap::ID3D12DescriptorHeap;
    use crate::placement::PlacementBacking;
    use crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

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

            fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
                self.inner.buffer_address(buffer)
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

            fn destroy_root_signature(&self, signature: RootSignatureId) {
                self.inner.destroy_root_signature(signature);
            }

            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }

            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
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

            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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

            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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

    struct ProxyHost {
        inner: MockHost,
        features: Features,
        created_heaps: Mutex<Vec<DescriptorHeapDesc>>,
        destroyed_heaps: Mutex<Vec<DescriptorHeapId>>,
        fail_create_heap: Mutex<Option<GpuError>>,
        fail_create_root_signature: Mutex<Option<GpuError>>,
    }

    impl ProxyHost {
        fn new() -> Self {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.max_descriptor_heap_size = 1 << 24;
            Self {
                inner,
                features,
                created_heaps: Mutex::new(Vec::new()),
                destroyed_heaps: Mutex::new(Vec::new()),
                fail_create_heap: Mutex::new(None),
                fail_create_root_signature: Mutex::new(None),
            }
        }

        fn set_fail_create_heap(&self, error: Option<GpuError>) {
            *self.fail_create_heap.lock().unwrap() = error;
        }

        fn set_fail_create_root_signature(&self, error: Option<GpuError>) {
            *self.fail_create_root_signature.lock().unwrap() = error;
        }

        fn created_heaps(&self) -> Vec<DescriptorHeapDesc> {
            self.created_heaps.lock().unwrap().clone()
        }

        fn destroyed_heaps(&self) -> Vec<DescriptorHeapId> {
            self.destroyed_heaps.lock().unwrap().clone()
        }
    }

    impl HostGpu for ProxyHost {
        forward_hostgpu_rest!();

        fn features(&self) -> &Features {
            &self.features
        }

        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            if let Some(error) = *self.fail_create_root_signature.lock().unwrap() {
                return Err(error);
            }
            self.inner.create_root_signature(desc)
        }

        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }

        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }

        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }

        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }

        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }

        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }

        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            crate::heap::record_test_alloc_event("host-create");
            self.created_heaps.lock().unwrap().push(*desc);
            if let Some(error) = *self.fail_create_heap.lock().unwrap() {
                return Err(error);
            }
            self.inner.create_descriptor_heap(desc)
        }

        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            crate::heap::record_test_alloc_event("host-destroy");
            self.destroyed_heaps.lock().unwrap().push(heap);
            self.inner.destroy_descriptor_heap(heap);
        }

        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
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

        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
    }

    fn make_test_device(host: &Arc<ProxyHost>) -> ComPtr<ID3D12Device> {
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        create_device(host_dyn)
    }

    fn valid_desc(count: u32) -> D3D12_DESCRIPTOR_HEAP_DESC {
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        }
    }

    fn heap_cpu_handle(heap: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: `heap` is a live `ID3D12DescriptorHeap` COM pointer.
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
    }

    fn release_heap(heap: *mut c_void) -> u32 {
        // SAFETY: `heap` is a live `ID3D12DescriptorHeap` COM pointer.
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        unsafe { ((*obj.vtbl).unknown.release)(heap) }
    }

    fn create_injected_real<R, V>(
        dev: &ComPtr<ID3D12Device>,
        desc: &D3D12_DESCRIPTOR_HEAP_DESC,
        riid: Option<&GUID>,
        read_extension: R,
        validate_range: V,
    ) -> (HRESULT, *mut c_void, Option<GUID>, &'static str)
    where
        R: FnOnce(*const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<DescriptorPlacementExtension>,
        V: FnOnce(usize, usize) -> bool,
    {
        let mut out: *mut c_void = std::ptr::null_mut();
        let mut desc_out = None;
        let mut riid_out = None;
        let (hr, label) = create_descriptor_heap_inner_with_probe(
            dev.as_void_ptr(),
            desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
            riid.map_or(std::ptr::null(), |guid| guid as *const GUID),
            &mut out,
            &mut desc_out,
            &mut riid_out,
            read_extension,
            validate_range,
        );
        (hr, out, riid_out, label)
    }

    #[test]
    fn validate_descriptor_heap_desc_boundaries() {
        let at_cap = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        assert_eq!(validate_descriptor_heap_desc(&at_cap), S_OK);
        for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                num_descriptors: count,
                ..at_cap
            };
            assert_eq!(validate_descriptor_heap_desc(&desc), E_OUTOFMEMORY);
        }
        let zero = D3D12_DESCRIPTOR_HEAP_DESC {
            num_descriptors: 0,
            ..at_cap
        };
        assert_eq!(validate_descriptor_heap_desc(&zero), E_INVALIDARG);
    }

    #[test]
    fn injected_absent_and_ignored_extension_shapes_create_unplaced_heap() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let base = 0x2000_0400u64;
        let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
        let extensions = [
            None,
            Some(DescriptorPlacementExtension {
                address: 0,
                size: 0,
            }),
            Some(DescriptorPlacementExtension {
                address: base,
                size: 0,
            }),
            Some(DescriptorPlacementExtension {
                address: 0,
                size: required,
            }),
            Some(DescriptorPlacementExtension {
                address: base,
                size: required - 32,
            }),
            Some(DescriptorPlacementExtension {
                address: base,
                size: required + 32,
            }),
        ];
        for ext in extensions {
            let probe_calls = Cell::new(0);
            let validator_calls = Cell::new(0);
            crate::heap::take_test_alloc_events();
            let (hr, out, _, label) = create_injected_real(
                &dev,
                &valid_desc(4),
                None,
                |_| {
                    probe_calls.set(probe_calls.get() + 1);
                    ext
                },
                |_, _| {
                    validator_calls.set(validator_calls.get() + 1);
                    true
                },
            );
            assert_eq!(hr, S_OK, "ext={ext:?}");
            assert!(!out.is_null());
            assert_eq!(label, "host-cbv-srv-uav");
            assert_eq!(probe_calls.get(), 1);
            assert_eq!(validator_calls.get(), 0);
            assert_eq!(
                crate::heap::take_test_alloc_events(),
                vec!["host-create", "storage-alloc", "mirror-alloc"]
            );
            let cpu = heap_cpu_handle(out);
            assert_ne!(cpu.ptr, 0);
            assert_ne!(cpu.ptr as u64, base);
            let resolved = dev
                .state
                .descriptors
                .resolve_cpu_handle(cpu)
                .expect("unplaced base resolves");
            assert!(!resolved.entry.is_placed());
            assert_eq!(resolved.entry.cpu_base(), cpu.ptr);
            assert_eq!(
                resolved.entry.cpu_range(),
                Some((cpu.ptr, required as usize))
            );
            assert_eq!(release_heap(out), 0);
        }
        assert_eq!(host.created_heaps().len(), 6);
        assert_eq!(host.destroyed_heaps().len(), 6);
    }

    #[test]
    fn injected_valid_placement_uses_guest_base_host_first_and_no_slot_storage() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let address = 0x2000_0400u64;
        let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
        let probe_calls = Cell::new(0);
        let seen = Cell::new((0usize, 0usize));
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &valid_desc(4),
            None,
            |_| {
                probe_calls.set(probe_calls.get() + 1);
                Some(DescriptorPlacementExtension {
                    address,
                    size: required,
                })
            },
            |addr, len| {
                seen.set((addr, len));
                true
            },
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        assert_eq!(label, "placed-cbv-srv-uav");
        assert_eq!(probe_calls.get(), 1);
        assert_eq!(seen.get(), (address as usize, required as usize));
        assert_eq!(
            crate::heap::take_test_alloc_events(),
            vec!["host-create", "mirror-alloc"]
        );
        let created = host.created_heaps();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
        assert_eq!(created[0].count, 4);
        assert!(created[0].shader_visible);
        assert!(host.destroyed_heaps().is_empty());

        let cpu = heap_cpu_handle(out);
        assert_eq!(cpu.ptr as u64, address);
        let resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cpu)
            .expect("placement base resolves");
        assert_eq!(resolved.slot, 0);
        assert!(resolved.entry.is_placed());
        assert_eq!(resolved.entry.cpu_base() as u64, address);
        assert_eq!(
            resolved.entry.cpu_range(),
            Some((address as usize, required as usize))
        );
        assert_eq!(resolved.entry.slots.read().unwrap().len(), 4);
        assert!(resolved.entry.host_heap.is_some());
        assert_eq!(release_heap(out), 0);
        assert_eq!(host.destroyed_heaps().len(), 1);
        assert!(dev.state.descriptors.resolve_cpu_handle(cpu).is_none());
    }

    #[test]
    fn injected_placed_labels_for_all_heap_types_and_sampler_host_kind() {
        let cases = [
            (
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                1u64,
                "placed-cbv-srv-uav",
                true,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                2u64,
                "placed-sampler",
                true,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                3u64,
                "placed-cpu-only",
                false,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                4u64,
                "placed-cpu-only",
                false,
            ),
        ];
        for (ty, flags, offset, expected_label, expects_host) in cases {
            let host = Arc::new(ProxyHost::new());
            let dev = make_test_device(&host);
            let address = 0x2100_0000u64 + offset * 0x1000;
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty,
                num_descriptors: 2,
                flags,
                node_mask: 0,
            };
            crate::heap::take_test_alloc_events();
            let (hr, out, _, label) = create_injected_real(
                &dev,
                &desc,
                None,
                |_| Some(DescriptorPlacementExtension { address, size: 64 }),
                |_, _| true,
            );
            assert_eq!(hr, S_OK, "ty={ty}");
            assert_eq!(label, expected_label);
            if expects_host {
                assert_eq!(
                    crate::heap::take_test_alloc_events(),
                    vec!["host-create", "mirror-alloc"]
                );
                assert_eq!(host.created_heaps().len(), 1);
                if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
                    assert_eq!(host.created_heaps()[0].kind, DescriptorKind::Sampler);
                }
            } else {
                assert_eq!(crate::heap::take_test_alloc_events(), vec!["mirror-alloc"]);
                assert!(host.created_heaps().is_empty());
            }
            let cpu = heap_cpu_handle(out);
            assert_eq!(cpu.ptr as u64, address);
            let resolved = dev
                .state
                .descriptors
                .resolve_cpu_handle(cpu)
                .expect("placed base resolves");
            assert!(resolved.entry.is_placed());
            assert_eq!(release_heap(out), 0);
            assert!(host.destroyed_heaps().len() <= 1);
        }
    }

    #[test]
    fn injected_invalid_placement_rejections_precede_host_and_allocation() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let desc = valid_desc(4);
        let required = 4 * DESCRIPTOR_HANDLE_INCREMENT as u64;
        let address = 0x2000_0400u64;

        // Misaligned address: validator not called, no host/alloc.
        let validator_calls = Cell::new(0);
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| {
                Some(DescriptorPlacementExtension {
                    address: address + 16,
                    size: required,
                })
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(label, "none");
        assert_eq!(validator_calls.get(), 0);
        assert!(host.created_heaps().is_empty());
        assert!(crate::heap::take_test_alloc_events().is_empty());

        // Overflow / out-of-range address: validator not called.
        let validator_calls = Cell::new(0);
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| {
                Some(DescriptorPlacementExtension {
                    address: u64::MAX - 31,
                    size: required,
                })
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(label, "none");
        assert_eq!(validator_calls.get(), 0);
        assert!(host.created_heaps().is_empty());
        assert!(crate::heap::take_test_alloc_events().is_empty());

        // Range validator false: called once with exact range, no host/alloc/registry entry.
        let validator_calls = Cell::new(0);
        let seen = Cell::new((0usize, 0usize));
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| {
                Some(DescriptorPlacementExtension {
                    address,
                    size: required,
                })
            },
            |addr, len| {
                validator_calls.set(validator_calls.get() + 1);
                seen.set((addr, len));
                false
            },
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(label, "none");
        assert_eq!(validator_calls.get(), 1);
        assert_eq!(seen.get(), (address as usize, required as usize));
        assert!(host.created_heaps().is_empty());
        assert!(crate::heap::take_test_alloc_events().is_empty());
        assert!(
            dev.state
                .descriptors
                .cpu_range_available(address as usize, required as usize)
        );
        assert!(
            dev.state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: address as usize
                })
                .is_none()
        );
    }

    #[test]
    fn injected_invalid_descriptor_and_capability_paths_never_probe_or_allocate() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let invalid = [
            (
                D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 0,
                    flags: 1,
                    node_mask: 0,
                },
                E_INVALIDARG,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1,
                    flags: 1,
                    node_mask: 0,
                },
                E_OUTOFMEMORY,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 4,
                    flags: 0x2,
                    node_mask: 0,
                },
                E_INVALIDARG,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: 99,
                    num_descriptors: 4,
                    flags: 0,
                    node_mask: 0,
                },
                E_INVALIDARG,
            ),
            (
                D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 4,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                E_INVALIDARG,
            ),
        ];
        for (desc, expected) in invalid {
            let probe_calls = Cell::new(0);
            let validator_calls = Cell::new(0);
            let (hr, out, _, label) = create_injected_real(
                &dev,
                &desc,
                None,
                |_| {
                    probe_calls.set(probe_calls.get() + 1);
                    Some(DescriptorPlacementExtension {
                        address: 0x2000_0400,
                        size: 128,
                    })
                },
                |_, _| {
                    validator_calls.set(validator_calls.get() + 1);
                    true
                },
            );
            assert_eq!(hr, expected);
            assert!(out.is_null());
            assert_eq!(label, "none");
            assert_eq!(probe_calls.get(), 0);
            assert_eq!(validator_calls.get(), 0);

            // Capability path (ppvHeap == NULL) also never probes or allocates.
            let mut desc_out = None;
            let mut riid_out = None;
            let bogus_riid = crate::com::IID_ID3D12DESCRIPTOR_HEAP;
            let (hr, label) = create_descriptor_heap_inner_with_probe(
                dev.as_void_ptr(),
                &desc as *const _,
                &bogus_riid as *const GUID,
                std::ptr::null_mut(),
                &mut desc_out,
                &mut riid_out,
                |_| {
                    probe_calls.set(probe_calls.get() + 1);
                    None
                },
                |_, _| {
                    validator_calls.set(validator_calls.get() + 1);
                    true
                },
            );
            assert_eq!(hr, expected);
            assert_eq!(label, "none");
            assert_eq!(probe_calls.get(), 0);
            assert_eq!(validator_calls.get(), 0);
            assert!(desc_out.is_some());
            assert!(riid_out.is_none());
        }
        assert!(host.created_heaps().is_empty());
        assert!(crate::heap::take_test_alloc_events().is_empty());

        // Valid capability probe with a valid-looking extension never probes, reads riid,
        // creates a host heap, allocates storage, or registers a placement.
        let desc = valid_desc(4);
        let probe_calls = Cell::new(0);
        let validator_calls = Cell::new(0);
        let mut desc_out = None;
        let mut riid_out = None;
        let bogus_riid = crate::com::IID_ID3D12DESCRIPTOR_HEAP;
        let (hr, label) = create_descriptor_heap_inner_with_probe(
            dev.as_void_ptr(),
            &desc as *const _,
            &bogus_riid as *const GUID,
            std::ptr::null_mut(),
            &mut desc_out,
            &mut riid_out,
            |_| {
                probe_calls.set(probe_calls.get() + 1);
                Some(DescriptorPlacementExtension {
                    address: 0x2000_0400,
                    size: 128,
                })
            },
            |_, _| {
                validator_calls.set(validator_calls.get() + 1);
                true
            },
        );
        assert_eq!(hr, S_FALSE);
        assert_eq!(label, "none");
        assert_eq!(desc_out, Some(desc));
        assert!(riid_out.is_none());
        assert_eq!(probe_calls.get(), 0);
        assert_eq!(validator_calls.get(), 0);
        assert!(host.created_heaps().is_empty());
        assert!(crate::heap::take_test_alloc_events().is_empty());
        assert!(
            dev.state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x2000_0400 })
                .is_none()
        );
    }

    #[test]
    fn injected_host_failure_maps_and_skips_local_allocation() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let desc = valid_desc(4);
        let address = 0x2000_0400u64;
        for (error, expected) in [
            (GpuError::OutOfMemory, E_OUTOFMEMORY),
            (GpuError::Unsupported("synthetic host failure"), E_FAIL),
        ] {
            host.set_fail_create_heap(Some(error));
            crate::heap::take_test_alloc_events();
            let (hr, out, _, label) = create_injected_real(
                &dev,
                &desc,
                None,
                |_| Some(DescriptorPlacementExtension { address, size: 128 }),
                |_, _| true,
            );
            assert_eq!(hr, expected);
            assert!(out.is_null());
            assert_eq!(label, "none");
            // Host creation was attempted before any local allocation; nothing was leaked.
            assert_eq!(crate::heap::take_test_alloc_events(), vec!["host-create"]);
            assert!(host.destroyed_heaps().is_empty());
            assert!(
                dev.state
                    .descriptors
                    .cpu_range_available(address as usize, 128)
            );
        }
        host.set_fail_create_heap(None);
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| Some(DescriptorPlacementExtension { address, size: 128 }),
            |_, _| true,
        );
        assert_eq!(hr, S_OK);
        assert_eq!(label, "placed-cbv-srv-uav");
        assert_eq!(
            crate::heap::take_test_alloc_events(),
            vec!["host-create", "mirror-alloc"]
        );
        assert_eq!(heap_cpu_handle(out).ptr as u64, address);
        assert_eq!(release_heap(out), 0);
        assert_eq!(host.destroyed_heaps().len(), 1);
    }

    #[test]
    fn injected_registry_id_exhaustion_and_overlap_cleanup_destroy_host_once() {
        let host = Arc::new(ProxyHost::new());
        let dev = make_test_device(&host);
        let desc = valid_desc(4);
        let address = 0x2000_0400u64;

        // ID exhaustion after host creation destroys the host heap exactly once and maps to
        // E_OUTOFMEMORY without leaving a registry entry.
        dev.state.descriptors.set_next_id_for_test(u32::MAX);
        crate::heap::take_test_alloc_events();
        let (hr, out, _, label) = create_injected_real(
            &dev,
            &desc,
            None,
            |_| Some(DescriptorPlacementExtension { address, size: 128 }),
            |_, _| true,
        );
        assert_eq!(hr, E_OUTOFMEMORY);
        assert!(out.is_null());
        assert_eq!(label, "none");
        assert_eq!(host.created_heaps().len(), 1);
        assert_eq!(host.destroyed_heaps().len(), 1);
        assert_eq!(
            crate::heap::take_test_alloc_events(),
            vec!["host-create", "mirror-alloc", "host-destroy"]
        );
        assert!(
            dev.state
                .descriptors
                .cpu_range_available(address as usize, 128)
        );
        dev.state.descriptors.set_next_id_for_test(1);

        // Authoritative overlap conflict after host creation (modeling a race winner) destroys
        // the loser's host heap once, drops the pending entry, and leaves the live entry intact.
        let registry = Arc::new(DescriptorRegistry::new());
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let first_host_id = host
            .inner
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                4,
            ))
            .expect("first host heap");
        let first_backing = HeapCpuBacking::Placed(PlacementBacking {
            address: address as usize,
            byte_len: 128,
        });
        let first = new_descriptor_heap(
            Arc::clone(&dyn_host),
            Arc::clone(&registry),
            desc,
            Some(first_host_id),
            first_backing,
            try_alloc_descriptor_heap_mirror(4).expect("first mirror"),
        )
        .expect("first placed heap registers");
        assert!(registry.get(1).is_some());

        let loser_host_id = host
            .inner
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                4,
            ))
            .expect("loser host heap");
        let loser_mirror = try_alloc_descriptor_heap_mirror(4).expect("loser mirror");
        crate::heap::take_test_alloc_events();
        let loser_result = new_descriptor_heap(
            Arc::clone(&dyn_host),
            Arc::clone(&registry),
            desc,
            Some(loser_host_id),
            HeapCpuBacking::Placed(PlacementBacking {
                address: address as usize,
                byte_len: 128,
            }),
            loser_mirror,
        );
        assert!(matches!(
            loser_result,
            Err(RegistryInsertError::RangeConflict)
        ));
        assert_eq!(crate::heap::take_test_alloc_events(), vec!["host-destroy"]);
        let destroyed = host.destroyed_heaps();
        assert_eq!(destroyed.len(), 2);
        assert_eq!(*destroyed.last().unwrap(), loser_host_id);
        assert!(registry.get(1).is_some());
        let resolved = registry
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: address as usize,
            })
            .expect("winner still resolves");
        assert_eq!(resolved.heap_id, 1);
        drop(first);
        assert_eq!(host.destroyed_heaps().len(), 3);
        assert_eq!(*host.destroyed_heaps().last().unwrap(), first_host_id);
        assert!(registry.get(1).is_none());
        assert!(
            registry
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: address as usize
                })
                .is_none()
        );
    }

    #[test]
    fn gpu_execution_milestones_record_all_call_sites_end_to_end() {
        use std::sync::atomic::AtomicBool;

        use crate::com::{IID_ID3D12PIPELINE_STATE, IID_IDXGI_SWAP_CHAIN3};
        use crate::dxgi::{
            DXGI_SWAP_CHAIN_DESC1, FrameSink, IDXGISwapChain3, create_dxgi_factory4,
        };
        use crate::queue::new_command_queue;
        use crate::root_sig::new_root_signature;
        use crate::shader::SPIRV_MAGIC;
        use crate::types::{
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
            D3D12_INDEX_BUFFER_VIEW, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_SHADER_BYTECODE,
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_UINT, DXGI_SAMPLE_DESC,
        };

        struct MilestoneHost {
            inner: MockHost,
            fail_submit: AtomicBool,
        }

        impl HostGpu for MilestoneHost {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, root: RootSignatureId) {
                self.inner.destroy_root_signature(root);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
                if self.fail_submit.load(Ordering::Acquire) {
                    return Err(GpuError::DeviceLost);
                }
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        let host = Arc::new(MilestoneHost {
            inner: MockHost::new(),
            fail_submit: AtomicBool::new(false),
        });
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device(Arc::clone(&dyn_host));
        let rs_id = dyn_host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("root sig");
        let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

        let spirv_words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut spirv_bytes = Vec::with_capacity(20);
        for w in spirv_words {
            spirv_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let bad_shader = [0xFFu8; 2];

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let before = snapshot_gpu_execution_milestones();

        // 1. Compute PSO: 1 success, 1 malformed failure.
        let cs_ok = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs.as_ptr() as *mut c_void,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut cs_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_compute_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &cs_ok,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut cs_out,
                )
            },
            S_OK
        );
        assert!(!cs_out.is_null());

        let cs_bad = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: bad_shader.as_ptr() as *const c_void,
                byte_length: bad_shader.len(),
            },
            ..cs_ok
        };
        let mut bad_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_compute_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &cs_bad,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut bad_out,
                )
            },
            E_FAIL
        );

        // 2. Graphics PSO: 1 success, 1 malformed VS failure, 1 malformed PS failure.
        let mut gfx_ok: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        gfx_ok.root_signature = rs.as_ptr() as *mut c_void;
        gfx_ok.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
            byte_length: spirv_bytes.len(),
        };
        gfx_ok.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
            byte_length: spirv_bytes.len(),
        };
        gfx_ok.num_render_targets = 1;
        gfx_ok.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        gfx_ok.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        gfx_ok.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        };
        let mut gfx_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &gfx_ok,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut gfx_out,
                )
            },
            S_OK
        );
        assert!(!gfx_out.is_null());

        let mut gfx_bad_vs = gfx_ok;
        gfx_bad_vs.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: bad_shader.as_ptr() as *const c_void,
            byte_length: bad_shader.len(),
        };
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &gfx_bad_vs,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut bad_out,
                )
            },
            E_FAIL
        );

        let mut gfx_bad_ps = gfx_ok;
        gfx_bad_ps.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: bad_shader.as_ptr() as *const c_void,
            byte_length: bad_shader.len(),
        };
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &gfx_bad_ps,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut bad_out,
                )
            },
            E_FAIL
        );

        // Create 2x2 RGBA8 render target texture (reused for RTV binding and present_resource tests).
        let tex_desc = TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                render_target: true,
                ..TextureUsage::default()
            },
        );
        let tex_id = dyn_host.create_texture(&tex_desc).expect("present texture");
        let default_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                2,
                2,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            default_props,
            0,
            MemoryClass::Device,
            0,
            &dev.state.upload_tracker,
        );
        let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 0,
        };
        let (rtv_storage, rtv_mirror) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
        let rtv_heap = new_descriptor_heap(
            Arc::clone(&dyn_host),
            Arc::clone(&dev.state.descriptors),
            rtv_heap_desc,
            None,
            HeapCpuBacking::Owned(rtv_storage),
            rtv_mirror,
        )
        .expect("rtv heap");
        let rtv_handle = unsafe {
            ((*(*rtv_heap.as_ptr()).vtbl).get_cpu_handle)(rtv_heap.as_ptr() as *mut c_void)
        };
        unsafe {
            dev_create_render_target_view(
                dev.as_ptr() as *mut c_void,
                res.as_ptr() as *mut c_void,
                std::ptr::null(),
                rtv_handle,
            );
        }
        let idx_buf = dyn_host
            .create_buffer(&BufferDesc::new(
                16,
                BufferUsage {
                    index: true,
                    ..BufferUsage::default()
                },
            ))
            .expect("index buffer");
        let idx_addr = 0x1000_0000u64;
        dev.state.buffer_addrs.insert(idx_addr, 16, idx_buf);
        let ibv = D3D12_INDEX_BUFFER_VIEW {
            buffer_location: idx_addr,
            size_in_bytes: 16,
            format: DXGI_FORMAT_R16_UINT,
        };

        // 3. Command list DrawInstanced, DrawIndexedInstanced, Dispatch + ExecuteCommandLists (ok & fail).
        let cl = new_command_list(
            Arc::clone(&dyn_host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("cmdlist");
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let queue = new_command_queue(
            Arc::clone(&dyn_host),
            Arc::clone(&dev.state.upload_tracker),
            queue_desc,
        );
        unsafe {
            let vtbl = &*(*cl.as_ptr()).vtbl;
            let raw_cl = cl.as_ptr() as *mut c_void;
            (vtbl.om_set_render_targets)(raw_cl, 1, &rtv_handle, 0, std::ptr::null());
            (vtbl.ia_set_primitive_topology)(raw_cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            (vtbl.ia_set_index_buffer)(raw_cl, &ibv);
            (vtbl.set_pipeline_state)(raw_cl, gfx_out);
            (vtbl.draw_instanced)(raw_cl, 3, 1, 0, 0);
            (vtbl.draw_indexed_instanced)(raw_cl, 3, 1, 0, 0, 0);
            (vtbl.set_pipeline_state)(raw_cl, cs_out);
            (vtbl.dispatch)(raw_cl, 1, 1, 1);
            assert_eq!((vtbl.close)(raw_cl), S_OK);

            let q_vtbl = &*(*queue.as_ptr()).vtbl;
            let raw_q = queue.as_ptr() as *mut c_void;
            let list_ptrs = [raw_cl];
            (q_vtbl.execute_command_lists)(raw_q, 1, list_ptrs.as_ptr());

            // Second submission fails on host queue -> command_list_submissions increments,
            // completed_gpu_submissions does NOT.
            let allocator = new_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT);
            assert_eq!(
                (vtbl.reset)(
                    raw_cl,
                    allocator.as_ptr() as *mut c_void,
                    std::ptr::null_mut()
                ),
                S_OK
            );
            (vtbl.set_pipeline_state)(raw_cl, cs_out);
            (vtbl.dispatch)(raw_cl, 2, 1, 1);
            assert_eq!((vtbl.close)(raw_cl), S_OK);
            host.fail_submit.store(true, Ordering::Release);
            (q_vtbl.execute_command_lists)(raw_q, 1, list_ptrs.as_ptr());
            host.fail_submit.store(false, Ordering::Release);

            let cs_obj = ID3D12PipelineState::from_raw(cs_out).unwrap();
            ((*cs_obj.vtbl).unknown.release)(cs_out);
            let gfx_obj = ID3D12PipelineState::from_raw(gfx_out).unwrap();
            ((*gfx_obj.vtbl).unknown.release)(gfx_out);
        }

        // 4. CommandQueueState::present_resource (headless ok, published ok, invalid err).
        let buf = dyn_host
            .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
            .expect("invalid buf");
        let invalid_res = new_resource(
            Arc::clone(&dyn_host),
            ResourceHandle::Buffer(buf),
            D3D12_RESOURCE_DESC::buffer(64, 0),
            default_props,
            0,
            MemoryClass::Readback,
            0,
            &dev.state.upload_tracker,
        );
        // Headless branch (no FrameSink attached).
        assert_eq!(queue.state.present_resource(&res), S_OK);
        // Invalid resource must NOT increment counter.
        assert_ne!(queue.state.present_resource(&invalid_res), S_OK);
        // Published branch (FrameSink attached).
        let sink = Arc::new(FrameSink::new());
        queue.state.set_frame_sink(Some(Arc::clone(&sink)));
        assert_eq!(queue.state.present_resource(&res), S_OK);
        assert_eq!(sink.frame_count(), 1);

        // 5. IDXGISwapChain3::Present increments presented_frames.
        let sc_sink = Arc::new(FrameSink::new());
        let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sc_sink), 0);
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: 2,
            height: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            buffer_usage: 0,
            buffer_count: 2,
            scaling: 0,
            swap_effect: 0,
            alpha_mode: 0,
            flags: 0,
        };
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            let f_vtbl = &*(*factory.as_ptr()).vtbl;
            assert_eq!(
                (f_vtbl.create_swap_chain_for_hwnd)(
                    factory.as_ptr() as *mut c_void,
                    queue.as_ptr() as *mut c_void,
                    std::ptr::null_mut(),
                    &sc_desc,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &mut sc_ptr,
                ),
                S_OK
            );
            assert!(!sc_ptr.is_null());
            let sc_obj = IDXGISwapChain3::from_raw(sc_ptr).unwrap();
            let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                ((*sc_obj.vtbl).unknown.query_interface)(
                    sc_ptr,
                    &IID_IDXGI_SWAP_CHAIN3,
                    &mut sc3_ptr,
                ),
                S_OK
            );
            assert!(!sc3_ptr.is_null());
            let sc3_obj = IDXGISwapChain3::from_raw(sc3_ptr).unwrap();
            assert_eq!(((*sc3_obj.vtbl).present)(sc3_ptr, 0, 0), S_OK);
            ((*sc3_obj.vtbl).unknown.release)(sc3_ptr);
            ((*sc_obj.vtbl).unknown.release)(sc_ptr);
        }
        assert_eq!(sc_sink.frame_count(), 1);

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.successful_compute_psos, 1);
        assert_eq!(delta.successful_graphics_psos, 1);
        assert_eq!(delta.draw_calls, 2);
        assert_eq!(delta.compute_dispatches, 2);
        assert_eq!(delta.command_list_submissions, 2);
        assert_eq!(delta.completed_gpu_submissions, 1);
        assert_eq!(delta.presented_frames, 3);
    }

    #[test]
    fn graphics_pso_post_compile_validation_failures_build_diag_events_and_return_invalidarg() {
        use crate::trace::format_pso_diag_trace;

        // 1. Verify the diagnostic payloads emitted for all 3 post-compile validation failures.
        for (idx, error_label) in [
            "unsupported_vertex_format",
            "unsupported_rtv_format",
            "unsupported_dsv_format",
        ]
        .into_iter()
        .enumerate()
        {
            let ordinal = 10 + idx as u64;
            let [vs_event, ps_event] = graphics_pso_validation_failure_events(
                ordinal,
                15,
                true,
                27,
                false,
                error_label,
                4,
            );
            assert_eq!(
                vs_event,
                PsoDiagEvent {
                    ordinal,
                    stage: PsoTraceStage::Vertex,
                    duration_us: 15,
                    cache_hit: true,
                    category: PsoFailureCategory::Ok,
                    error: "none",
                    ok_count: 4,
                }
            );
            assert_eq!(
                ps_event,
                PsoDiagEvent {
                    ordinal,
                    stage: PsoTraceStage::Pixel,
                    duration_us: 27,
                    cache_hit: false,
                    category: PsoFailureCategory::InvalidDescriptor,
                    error: error_label,
                    ok_count: 4,
                }
            );
            assert_eq!(
                format_pso_diag_trace(ps_event),
                format!(
                    "[nyxia-d3d12] pso ordinal={ordinal} stage=pixel duration_us=27 cache=miss category=invalid_descriptor error={error_label} ok_count=4"
                )
            );
        }

        // 2. Verify all 3 post-compile E_INVALIDARG paths in dev_create_graphics_pipeline_state
        //    leave successful_graphics_psos unchanged.
        use crate::com::IID_ID3D12PIPELINE_STATE;
        use crate::types::{
            D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_SHADER_BYTECODE,
        };

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let before = snapshot_gpu_execution_milestones();
        let dyn_host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device(Arc::clone(&dyn_host));
        let rs_id = dyn_host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());
        let spirv_words: [u32; 5] = [crate::shader::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let mut base_desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        base_desc.root_signature = rs.as_ptr() as *mut c_void;
        base_desc.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
            byte_length: spirv_bytes.len(),
        };
        base_desc.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
            byte_length: spirv_bytes.len(),
        };
        base_desc.num_render_targets = 1;
        base_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        base_desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        base_desc.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        };

        let mut out: *mut c_void = std::ptr::null_mut();
        const UNSUPPORTED_DXGI_FORMAT: u32 = u32::MAX;

        // Invalid vertex element format.
        let bad_elem = D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: UNSUPPORTED_DXGI_FORMAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        };
        let mut bad_vs_fmt = base_desc;
        bad_vs_fmt.input_layout = D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: &bad_elem,
            num_elements: 1,
        };
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &bad_vs_fmt,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Invalid RTV format.
        let mut bad_rtv_fmt = base_desc;
        bad_rtv_fmt.rtv_formats[0] = UNSUPPORTED_DXGI_FORMAT;
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &bad_rtv_fmt,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Invalid DSV format.
        let mut bad_dsv_fmt = base_desc;
        bad_dsv_fmt.dsv_format = UNSUPPORTED_DXGI_FORMAT;
        assert_eq!(
            unsafe {
                dev_create_graphics_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &bad_dsv_fmt,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.successful_graphics_psos, 0);
        assert_eq!(delta.successful_compute_psos, 0);
    }

    pub(crate) static GPU_MILESTONE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn frame_pipeline_token_skips_zero_on_wrap() {
        let counter = AtomicU64::new(u64::MAX);
        assert_eq!(allocate_frame_pipeline_token(&counter), 1);
        assert_eq!(allocate_frame_pipeline_token(&counter), 2);
    }

    #[test]
    fn compute_uma_auto_import_window_boundaries() {
        const MIB: u64 = 1024 * 1024;
        const KIB: u64 = 1024;
        const BASE: u64 = 0x0000_0600_0000_0000;

        // Normal aligned region <= 4 GiB (including 64 MiB and 2 GiB arenas) returns one single slab.
        assert_eq!(
            compute_uma_auto_import_window(BASE + 128, 256, BASE, 8 * KIB, 4 * KIB),
            Some((BASE, 8 * KIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE + 128, 256, BASE, 16 * MIB, 4 * KIB),
            Some((BASE, 16 * MIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE + 12 * MIB + 0x1234, 256, BASE, 64 * MIB, 4 * KIB),
            Some((BASE, 64 * MIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + 12 * MIB + 0x1234,
                256,
                BASE,
                2048 * MIB,
                4 * KIB
            ),
            Some((BASE, 2048 * MIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE + 2048 * MIB - 512, 256, BASE, 2048 * MIB, 4 * KIB),
            Some((BASE, 2048 * MIB))
        );

        // Large 8 GiB coalesced arena anchors to coarse 4 GiB grid relative to region_base_up.
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + 12 * MIB + 0x1234,
                256,
                BASE,
                8192 * MIB,
                4 * KIB
            ),
            Some((BASE, 4096 * MIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + 4096 * MIB + 12 * MIB + 0x1234,
                256,
                BASE,
                8192 * MIB,
                4 * KIB
            ),
            Some((BASE + 4096 * MIB, 4096 * MIB))
        );

        // View straddling the coarse 4 GiB grid boundary falls back to 64 KiB-aligned start.
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + 4096 * MIB - 4 * KIB,
                16 * KIB,
                BASE,
                8192 * MIB,
                4 * KIB
            ),
            Some((BASE + 4096 * MIB - 64 * KIB, 4096 * MIB))
        );

        // View near the end of a 5 GiB arena stays on the 4 GiB grid and clamps to region_end_down.
        assert_eq!(
            compute_uma_auto_import_window(BASE + 5120 * MIB - 512, 256, BASE, 5120 * MIB, 4 * KIB),
            Some((BASE + 4096 * MIB, 1024 * MIB))
        );

        // View explicitly larger than 4 GiB falls back to 64 KiB start and covers the full span.
        assert_eq!(
            compute_uma_auto_import_window(BASE + 4 * KIB, 5120 * MIB, BASE, 8192 * MIB, 4 * KIB),
            Some((BASE, 5120 * MIB + 4 * KIB))
        );

        // Unaligned region base and end are trimmed inward to `align`; VA outside returns None.
        let unaligned_base = BASE + 16;
        let unaligned_size = 4 * 4 * KIB;
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + 2 * 4 * KIB,
                256,
                unaligned_base,
                unaligned_size,
                4 * KIB
            ),
            Some((BASE + 4 * KIB, 3 * 4 * KIB))
        );
        assert_eq!(
            compute_uma_auto_import_window(
                unaligned_base,
                256,
                unaligned_base,
                unaligned_size,
                4 * KIB
            ),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(
                BASE + unaligned_size,
                256,
                unaligned_base,
                unaligned_size,
                4 * KIB
            ),
            None
        );

        // Non-power-of-two import alignment keeps both start and size exact multiples of `align`.
        let npo2_align = 24 * KIB;
        let npo2_base = 0x0000_0700_0000_0000 + 3 * npo2_align;
        let (ws, wz) = compute_uma_auto_import_window(
            npo2_base + 500 * KIB,
            1024,
            npo2_base,
            32 * MIB,
            npo2_align,
        )
        .expect("non-pow2 window");
        assert_eq!(ws % npo2_align, 0);
        assert_eq!(wz % npo2_align, 0);
        assert!(ws <= npo2_base + 500 * KIB);
        assert!(npo2_base + 500 * KIB + 1024 <= ws + wz);
        assert!(wz <= MAX_UMA_AUTO_IMPORT_WINDOW);

        // Region smaller than `align` has no aligned interior.
        assert_eq!(
            compute_uma_auto_import_window(BASE + 4 * KIB, 64, BASE + 4 * KIB, 4 * KIB, 64 * KIB),
            None
        );

        // Zero/out-of-range/overflow guards.
        assert_eq!(
            compute_uma_auto_import_window(0, 64, BASE, 64 * KIB, 4 * KIB),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE, 64, 0, 64 * KIB, 4 * KIB),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE, 64, BASE, 0, 4 * KIB),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE, 64, BASE, 64 * KIB, 0),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE - 1, 64, BASE, 64 * KIB, 4 * KIB),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(BASE + 64 * KIB, 64, BASE, 64 * KIB, 4 * KIB),
            None
        );
        assert_eq!(
            compute_uma_auto_import_window(u64::MAX - 0x800, 64, u64::MAX - 0xFFF, 0x2000, 4 * KIB),
            None
        );
        // Exact 2^64 end overflows `u64` and is rejected cleanly.
        assert_eq!(
            compute_uma_auto_import_window(
                u64::MAX - 0x000F_FFFF,
                64,
                u64::MAX - 0x00FF_FFFF,
                0x0100_0000,
                4 * KIB
            ),
            None
        );
        let high_base = u64::MAX - 0x0100_0000; // ends at u64::MAX (inclusive)
        let (hws, hwz) = compute_uma_auto_import_window(
            high_base + 0x00F0_0000,
            64,
            high_base,
            0x0100_0000,
            4 * KIB,
        )
        .expect("high address clamping without overflow");
        assert_eq!(hws % (4 * KIB), 0);
        assert_eq!(hwz % (4 * KIB), 0);
        assert!(hws.checked_add(hwz).is_some());
    }

    #[test]
    fn resolve_or_auto_import_xbox_host_address_reports_granular_miss_reasons() {
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};

        struct DummyPin;
        impl GuestMemoryPin for DummyPin {}
        struct TestPinner(bool);
        impl GuestMemoryPinner for TestPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.0
                    .then(|| Box::new(DummyPin) as Box<dyn GuestMemoryPin>)
            }
        }
        struct AlignHost {
            inner: MockHost,
            align: Option<u64>,
            fail_import: bool,
        }
        impl HostGpu for AlignHost {
            forward_hostgpu_rest!();
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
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
            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                start: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, start, descriptors)
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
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
            fn host_memory_import_alignment(&self) -> Option<u64> {
                self.align
            }
            unsafe fn import_host_buffer(
                &self,
                desc: &BufferDesc,
                host_ptr: usize,
            ) -> GpuResult<BufferId> {
                if self.fail_import {
                    return Err(GpuError::OutOfMemory);
                }
                // SAFETY: forwarded to `MockHost`.
                unsafe { self.inner.import_host_buffer(desc, host_ptr) }
            }
        }

        const BASE: u64 = 0x0000_0620_0000_0000;
        const PAGE: usize = 4096;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READWRITE: u32 = 0x04;
        const UNCOMMITTED_VA: u64 = BASE + 0x10_0000;
        const UNREADABLE_VA: u64 = BASE + 0x20_0000;
        const SMALL_UNALIGNED_VA: u64 = BASE + 0x30_0010;
        const MISSING_VA: u64 = BASE + 0x40_0000;

        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(|addr: usize| {
            let va = addr as u64;
            if (BASE..BASE + 8192).contains(&va) {
                Some(GuestVirtualAllocation {
                    allocation_base: BASE as usize,
                    allocation_size: 8192,
                    region_base: BASE as usize,
                    region_size: 8192,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
            } else if va == UNCOMMITTED_VA {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: PAGE,
                    region_base: addr,
                    region_size: PAGE,
                    committed: false,
                    protection: PAGE_READWRITE,
                })
            } else if va == UNREADABLE_VA {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: PAGE,
                    region_base: addr,
                    region_size: PAGE,
                    committed: true,
                    protection: PAGE_NOACCESS,
                })
            } else if va == SMALL_UNALIGNED_VA {
                Some(GuestVirtualAllocation {
                    allocation_base: addr,
                    allocation_size: 128,
                    region_base: addr,
                    region_size: 128,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
            } else {
                None
            }
        });

        let make_state = |host: Arc<dyn HostGpu>,
                          query: Option<crate::exports::VirtualAllocationQueryCallback>,
                          pinner: Option<Arc<dyn GuestMemoryPinner>>| {
            let buffer_addrs = Arc::new(BufferAddressRegistry::default());
            let active_host_imports =
                Arc::new(crate::resource::ActiveHostImportRegistry::default());
            let uma_importer = Arc::new(
                UmaAutoImporter::new(
                    Arc::clone(&host),
                    Arc::clone(&buffer_addrs),
                    query.clone(),
                    pinner.clone(),
                    true,
                )
                .with_active_host_imports(Arc::clone(&active_host_imports)),
            );
            DeviceState {
                host,
                shader_cache: Arc::new(ShaderCache::new()),
                descriptors: Arc::new(DescriptorRegistry::default()),
                upload_tracker: Arc::new(UploadTracker::default()),
                buffer_addrs,
                texture_addrs: Arc::new(TextureAddressRegistry::default()),
                dual_depth_uav_textures: Arc::new(RwLock::new(HashMap::new())),
                xbox_inline_textures: Mutex::new(HashMap::new()),
                xbox_inline_texture_views: Mutex::new(Vec::new()),
                event_signaler: None,
                virtual_allocation_query: query,
                resource_allocator: None,
                memory_pinner: pinner,
                device_origin: DeviceOrigin::Xbox,
                xbox_frame_interval_us: AtomicU32::new(0),
                xbox_frame_latency: AtomicU32::new(0),
                xbox_frame_event_count: AtomicU32::new(0),
                frame_pipeline_token: AtomicU64::new(0),
                xbox_virtual_mappings: Mutex::new(Vec::new()),
                uma_importer,
                active_host_imports,
                com_this: AtomicUsize::new(0),
            }
        };

        let host_ok: Arc<dyn HostGpu> = Arc::new(AlignHost {
            inner: MockHost::new(),
            align: Some(PAGE as u64),
            fail_import: false,
        });
        let st_no_query = make_state(Arc::clone(&host_ok), None, None);
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_query, 0, 256),
            Err("zero_va")
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_query, BASE, 256),
            Err("no_query")
        );

        let st_no_pinner = make_state(Arc::clone(&host_ok), Some(Arc::clone(&query)), None);
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_pinner, MISSING_VA, 256),
            Err("unmapped_va")
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_pinner, UNCOMMITTED_VA, 256),
            Err("uncommitted")
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_pinner, UNREADABLE_VA, 256),
            Err("unreadable")
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_pinner, BASE, 256),
            Err("no_pinner")
        );

        let host_no_align: Arc<dyn HostGpu> = Arc::new(AlignHost {
            inner: MockHost::new(),
            align: None,
            fail_import: false,
        });
        let st_no_align = make_state(
            host_no_align,
            Some(Arc::clone(&query)),
            Some(Arc::new(TestPinner(true))),
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_no_align, BASE, 256),
            Err("no_import_align")
        );

        let st_unaligned = make_state(
            Arc::clone(&host_ok),
            Some(Arc::clone(&query)),
            Some(Arc::new(TestPinner(true))),
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_unaligned, SMALL_UNALIGNED_VA, 64),
            Err("unaligned")
        );

        let st_pin_fail = make_state(
            Arc::clone(&host_ok),
            Some(Arc::clone(&query)),
            Some(Arc::new(TestPinner(false))),
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_pin_fail, BASE, 256),
            Err("pin_failed")
        );

        let host_fail_import: Arc<dyn HostGpu> = Arc::new(AlignHost {
            inner: MockHost::new(),
            align: Some(PAGE as u64),
            fail_import: true,
        });
        let st_import_fail = make_state(
            host_fail_import,
            Some(query),
            Some(Arc::new(TestPinner(true))),
        );
        assert_eq!(
            resolve_or_auto_import_xbox_host_address(&st_import_fail, BASE, 256),
            Err("import_failed")
        );
    }

    #[test]
    fn compute_pso_propagates_wave64_required_subgroup_size_and_none_for_lane_local() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use gantry_host_api::pipeline::ComputePipelineDesc;
        use std::io::Write;
        use std::sync::Mutex;

        use crate::com::IID_ID3D12PIPELINE_STATE;
        use crate::root_sig::new_root_signature;
        use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE};

        struct SubgroupRecordingHost {
            inner: MockHost,
            recorded: Mutex<Vec<Option<u32>>>,
        }

        impl HostGpu for SubgroupRecordingHost {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, root: RootSignatureId) {
                self.inner.destroy_root_signature(root);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
            }
            fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(pipeline);
            }
            fn create_compute_pipeline(
                &self,
                desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.recorded
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(desc.subgroup_size);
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        let build_compute_dxbc = |isa: &[u32]| -> Vec<u8> {
            let code_off = 0x140usize;
            let code_size = isa.len() * 4;
            let code_end = code_off + code_size;
            let mut fssm = vec![0u8; code_end];
            let body_len = (fssm.len() - 16) as u32;
            fssm[0..4].copy_from_slice(b"FSSM");
            fssm[4..8].copy_from_slice(&0x101u32.to_le_bytes());
            fssm[8..12].copy_from_slice(&body_len.to_le_bytes());
            fssm[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
            fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
            fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
            fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
            fssm[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            fssm[0x138..0x13C].copy_from_slice(&0x008Au32.to_le_bytes());
            fssm[0x13C..0x140].copy_from_slice(&64u32.to_le_bytes());
            for (i, &w) in isa.iter().enumerate() {
                let off = code_off + i * 4;
                fssm[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&fssm).expect("zlib write");
            let compressed = enc.finish().expect("zlib finish");
            let mut xbch = Vec::with_capacity(0x18 + compressed.len());
            xbch.extend_from_slice(b"XBCH");
            xbch.extend_from_slice(&3u32.to_le_bytes());
            xbch.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            xbch.extend_from_slice(&0u32.to_le_bytes());
            xbch.extend_from_slice(&(fssm.len() as u32).to_le_bytes());
            xbch.extend_from_slice(&0u32.to_le_bytes());
            xbch.extend_from_slice(&compressed);

            let mut dxil = Vec::new();
            dxil.extend_from_slice(&0x0005_0060u32.to_le_bytes());
            let total_dwords = (24 + 4 + xbch.len()).div_ceil(4) as u32;
            dxil.extend_from_slice(&total_dwords.to_le_bytes());
            dxil.extend_from_slice(b"DXIL");
            dxil.extend_from_slice(&0x0000_0100u32.to_le_bytes());
            dxil.extend_from_slice(&16u32.to_le_bytes());
            dxil.extend_from_slice(&((4 + xbch.len()) as u32).to_le_bytes());
            dxil.extend_from_slice(b"NOBC");
            dxil.extend_from_slice(&xbch);

            let chunk_off = 32usize + 4;
            let total_len = chunk_off + 8 + dxil.len();
            let mut dxbc = Vec::with_capacity(total_len);
            dxbc.extend_from_slice(b"DXBC");
            dxbc.extend_from_slice(&[0u8; 16]);
            dxbc.extend_from_slice(&1u32.to_le_bytes());
            dxbc.extend_from_slice(&(total_len as u32).to_le_bytes());
            dxbc.extend_from_slice(&1u32.to_le_bytes());
            dxbc.extend_from_slice(&(chunk_off as u32).to_le_bytes());
            dxbc.extend_from_slice(b"DXIL");
            dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
            dxbc.extend_from_slice(&dxil);
            dxbc
        };

        let host = Arc::new(SubgroupRecordingHost {
            inner: MockHost::new(),
            recorded: Mutex::new(Vec::new()),
        });
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device(Arc::clone(&dyn_host));
        let rs_id = dyn_host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("root sig");
        let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

        // Wave64 compute shader with wave-wide SCC branch (requires subgroup size 64).
        let w64_dxbc = build_compute_dxbc(&[
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
            0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
            0xBF85_0001, // s_cbranch_scc1 +1
            0x7E04_0281, // v_mov_b32 v2, 1
            0xBEFE_0400, // s_mov_b64 exec, s[0:1]
            0xBF81_0000, // s_endpgm
        ]);
        // Lane-local compute shader (no Wave64 mask ops).
        let lane_local_dxbc = build_compute_dxbc(&[
            0x7E04_0281, // v_mov_b32 v2, 1
            0xBF81_0000, // s_endpgm
        ]);

        let create = |bytes: &[u8]| -> HRESULT {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs.as_ptr() as *mut c_void,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: bytes.as_ptr() as *const c_void,
                    byte_length: bytes.len(),
                },
                node_mask: 0,
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                flags: 0,
            };
            let mut out: *mut c_void = std::ptr::null_mut();
            unsafe {
                dev_create_compute_pipeline_state(
                    dev.as_ptr() as *mut c_void,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            }
        };

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        assert_eq!(create(&w64_dxbc), S_OK, "w64 PSO create miss");
        assert_eq!(create(&w64_dxbc), S_OK, "w64 PSO create cache hit");
        assert_eq!(create(&lane_local_dxbc), S_OK, "lane-local PSO create");

        let recorded = host.recorded.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(recorded.as_slice(), &[Some(64), Some(64), None]);
    }

    #[test]
    fn parse_and_check_host_spirv_word_budget() {
        assert_eq!(
            parse_max_host_spirv_words(None),
            DEFAULT_MAX_HOST_SPIRV_WORDS
        );
        assert_eq!(parse_max_host_spirv_words(Some("500000")), 500_000);
        assert_eq!(parse_max_host_spirv_words(Some(" 0 ")), 0);
        assert_eq!(
            parse_max_host_spirv_words(Some("invalid")),
            DEFAULT_MAX_HOST_SPIRV_WORDS
        );
        assert_eq!(
            parse_max_host_spirv_words(Some("-1")),
            DEFAULT_MAX_HOST_SPIRV_WORDS
        );

        assert!(!exceeds_host_spirv_word_budget(16, 16));
        assert!(exceeds_host_spirv_word_budget(17, 16));
        assert!(!exceeds_host_spirv_word_budget(usize::MAX, 0));
    }

    #[test]
    fn compute_and_graphics_psos_enforce_spirv_word_budget() {
        use std::sync::atomic::AtomicUsize;

        use crate::types::{
            D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_SHADER_BYTECODE,
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };

        struct CountingPipelineHost {
            inner: MockHost,
            compute_calls: AtomicUsize,
            graphics_calls: AtomicUsize,
        }

        impl CountingPipelineHost {
            fn new() -> Self {
                Self {
                    inner: MockHost::new(),
                    compute_calls: AtomicUsize::new(0),
                    graphics_calls: AtomicUsize::new(0),
                }
            }
        }

        impl HostGpu for CountingPipelineHost {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, root: RootSignatureId) {
                self.inner.destroy_root_signature(root);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.graphics_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.create_graphics_pipeline(desc)
            }
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.graphics_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.create_graphics_pipeline_ex(desc)
            }
            fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(pipeline);
            }
            fn create_compute_pipeline(
                &self,
                desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.compute_calls.fetch_add(1, Ordering::Relaxed);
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host = Arc::new(CountingPipelineHost::new());
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device(Arc::clone(&dyn_host));
        let dev_ref = unsafe { &*dev.as_ptr() };
        let rs_id = dyn_host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());
        let rs_meta = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };

        let make_spirv_bytes = |word_count: usize| -> Vec<u8> {
            let mut words = vec![0u32; word_count];
            words[0] = crate::shader::SPIRV_MAGIC;
            words[1] = 0x0001_0600;
            words[3] = 1;
            words.into_iter().flat_map(|w| w.to_le_bytes()).collect()
        };

        let small_bytes = make_spirv_bytes(5);
        let large_bytes = make_spirv_bytes(8);

        // Compute PSO: limit = N - 1 rejects with 0 host calls; limit = N and 0 succeed.
        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs.as_ptr() as *mut c_void,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: large_bytes.as_ptr() as *const c_void,
                byte_length: large_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        assert!(matches!(
            unsafe {
                create_compute_pipeline_state_object_with_budget(
                    dev_ref, &cs_desc, rs_id, &rs_meta, 7,
                )
            },
            Err(E_FAIL)
        ));
        assert_eq!(host.compute_calls.load(Ordering::Relaxed), 0);
        // Oversized CS caches only its word count (negative budget entry).
        assert_eq!(dev_ref.state.shader_cache.len(), 1);

        assert!(
            unsafe {
                create_compute_pipeline_state_object_with_budget(
                    dev_ref, &cs_desc, rs_id, &rs_meta, 8,
                )
            }
            .is_ok()
        );
        assert_eq!(host.compute_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dev_ref.state.shader_cache.len(), 1);

        assert!(
            unsafe {
                create_compute_pipeline_state_object_with_budget(
                    dev_ref, &cs_desc, rs_id, &rs_meta, 0,
                )
            }
            .is_ok()
        );
        assert_eq!(host.compute_calls.load(Ordering::Relaxed), 2);
        assert_eq!(dev_ref.state.shader_cache.len(), 1);

        // Graphics PSO: oversized VS and oversized PS each fail closed with 0 host calls.
        let mut gfx_base: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        gfx_base.root_signature = rs.as_ptr() as *mut c_void;
        gfx_base.num_render_targets = 1;
        gfx_base.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        gfx_base.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        gfx_base.sample_desc = DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        };

        let mut gfx_big_vs = gfx_base;
        gfx_big_vs.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: large_bytes.as_ptr() as *const c_void,
            byte_length: large_bytes.len(),
        };
        gfx_big_vs.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: small_bytes.as_ptr() as *const c_void,
            byte_length: small_bytes.len(),
        };
        assert!(matches!(
            unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_vs, 7) },
            Err(E_FAIL)
        ));
        assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 0);
        // Oversized VS caches only its word count (negative budget entry).
        assert_eq!(dev_ref.state.shader_cache.len(), 2);

        let mut gfx_big_ps = gfx_base;
        gfx_big_ps.vs = D3D12_SHADER_BYTECODE {
            shader_bytecode: small_bytes.as_ptr() as *const c_void,
            byte_length: small_bytes.len(),
        };
        gfx_big_ps.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: large_bytes.as_ptr() as *const c_void,
            byte_length: large_bytes.len(),
        };
        assert!(matches!(
            unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 7) },
            Err(E_FAIL)
        ));
        assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 0);
        // In-budget VS (+1) and oversized PS budget entry (+1).
        assert_eq!(dev_ref.state.shader_cache.len(), 4);

        assert!(
            unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 8) }
                .is_ok()
        );
        assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dev_ref.state.shader_cache.len(), 4);

        assert!(
            unsafe { create_graphics_pipeline_state_object_with_budget(dev_ref, &gfx_big_ps, 0) }
                .is_ok()
        );
        assert_eq!(host.graphics_calls.load(Ordering::Relaxed), 2);
        assert_eq!(dev_ref.state.shader_cache.len(), 4);
    }

    #[test]
    fn sanitize_d3d12_depth_state_matches_depth_format_aspects() {
        use gantry_host_api::descriptor::CompareOp;
        use gantry_host_api::pipeline::{StencilFaceState, StencilState};

        let stencil = StencilState::new(StencilFaceState::default());
        let full = DepthState {
            test: true,
            write: true,
            compare: CompareOp::LessEqual,
            stencil: Some(stencil),
            depth_bounds_test: false,
        };

        let none_sanitized = sanitize_d3d12_depth_state(full, None);
        assert!(!none_sanitized.test);
        assert!(!none_sanitized.write);
        assert_eq!(none_sanitized.stencil, None);
        assert_eq!(none_sanitized.compare, CompareOp::LessEqual);

        for fmt in [Format::D32Float, Format::D16Unorm] {
            let sanitized = sanitize_d3d12_depth_state(full, Some(fmt));
            assert!(sanitized.test, "{fmt:?}");
            assert!(sanitized.write, "{fmt:?}");
            assert_eq!(sanitized.stencil, None, "{fmt:?}");
            assert_eq!(sanitized.compare, CompareOp::LessEqual, "{fmt:?}");
        }

        for fmt in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
            let sanitized = sanitize_d3d12_depth_state(full, Some(fmt));
            assert!(sanitized.test, "{fmt:?}");
            assert!(sanitized.write, "{fmt:?}");
            assert_eq!(sanitized.stencil, Some(stencil), "{fmt:?}");
            assert_eq!(sanitized.compare, CompareOp::LessEqual, "{fmt:?}");
        }
    }

    #[test]
    fn graphics_pso_sanitizes_stencil_and_forwards_subgroup_sizes() {
        use gantry_host_api::pipeline::PrimitiveTopology;

        use crate::com::IID_ID3D12PIPELINE_STATE;
        use crate::pipeline::PipelineKind;
        use crate::root_sig::new_root_signature;
        use crate::shader::{NyxsExport, NyxsExportTarget, NyxsShaderPackage};
        use crate::types::{D3D12_DEPTH_STENCILOP_DESC, D3D12_SHADER_BYTECODE};

        #[derive(Debug, Clone)]
        struct RecordedGraphicsCall {
            is_ex: bool,
            topology: PrimitiveTopology,
            depth_format: Option<Format>,
            depth: DepthState,
            vertex_subgroup_size: Option<u32>,
            fragment_subgroup_size: Option<u32>,
        }

        struct GraphicsRecordingHost {
            inner: MockHost,
            calls: Mutex<Vec<RecordedGraphicsCall>>,
        }

        impl GraphicsRecordingHost {
            fn new() -> Self {
                Self {
                    inner: MockHost::new(),
                    calls: Mutex::new(Vec::new()),
                }
            }

            fn take_calls(&self) -> Vec<RecordedGraphicsCall> {
                std::mem::take(&mut *self.calls.lock().unwrap())
            }
        }

        impl HostGpu for GraphicsRecordingHost {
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
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, root: RootSignatureId) {
                self.inner.destroy_root_signature(root);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.calls.lock().unwrap().push(RecordedGraphicsCall {
                    is_ex: false,
                    topology: desc.topology,
                    depth_format: desc.depth_format,
                    depth: desc.depth,
                    vertex_subgroup_size: None,
                    fragment_subgroup_size: None,
                });
                self.inner.create_graphics_pipeline(desc)
            }
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.calls.lock().unwrap().push(RecordedGraphicsCall {
                    is_ex: true,
                    topology: desc.base.topology,
                    depth_format: desc.base.depth_format,
                    depth: desc.base.depth,
                    vertex_subgroup_size: desc.vertex_subgroup_size,
                    fragment_subgroup_size: desc.fragment_subgroup_size,
                });
                self.inner.create_graphics_pipeline(&desc.base)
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissors)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host = Arc::new(GraphicsRecordingHost::new());
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device(Arc::clone(&dyn_host));
        let rs_id = dyn_host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let rs = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

        let minimal_spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();

        let make_pso = |vs: &[u8],
                        ps: &[u8],
                        dsv_format: DXGI_FORMAT,
                        depth_enable: i32,
                        depth_write_mask: u32,
                        stencil_enable: i32|
         -> (HRESULT, Option<ComPtr<ID3D12PipelineState>>) {
            let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
            desc.root_signature = rs.as_ptr() as *mut c_void;
            desc.vs = D3D12_SHADER_BYTECODE {
                shader_bytecode: vs.as_ptr() as *const c_void,
                byte_length: vs.len(),
            };
            desc.ps = D3D12_SHADER_BYTECODE {
                shader_bytecode: ps.as_ptr() as *const c_void,
                byte_length: ps.len(),
            };
            desc.num_render_targets = 1;
            desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.dsv_format = dsv_format;
            desc.depth_stencil_state = D3D12_DEPTH_STENCIL_DESC {
                depth_enable,
                depth_write_mask,
                depth_func: 2, // LESS
                stencil_enable,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_face: D3D12_DEPTH_STENCILOP_DESC {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: 1,
                    stencil_func: 8, // ALWAYS
                },
                back_face: D3D12_DEPTH_STENCILOP_DESC {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: 1,
                    stencil_func: 8, // ALWAYS
                },
            };
            desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.sample_desc = DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            };
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                ((*dev.vtbl).create_graphics_pipeline_state)(
                    dev.as_void_ptr(),
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            let pso = (!out.is_null())
                .then(|| unsafe { ComPtr::from_raw_owned(out as *mut ID3D12PipelineState) });
            (hr, pso)
        };

        // 1. Stencil enabled with depth-only D32_FLOAT -> S_OK, stencil stripped.
        let (hr, _) = make_pso(
            &minimal_spirv,
            &minimal_spirv,
            DXGI_FORMAT_D32_FLOAT,
            1,
            1,
            1,
        );
        assert_eq!(hr, S_OK);
        let calls = host.take_calls();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].is_ex);
        assert_eq!(calls[0].depth_format, Some(Format::D32Float));
        assert!(calls[0].depth.test);
        assert!(calls[0].depth.write);
        assert_eq!(calls[0].depth.stencil, None);

        // 2. Depth + stencil enabled with DXGI_FORMAT_UNKNOWN -> S_OK, all cleared.
        let (hr, _) = make_pso(&minimal_spirv, &minimal_spirv, DXGI_FORMAT_UNKNOWN, 1, 1, 1);
        assert_eq!(hr, S_OK);
        let calls = host.take_calls();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].is_ex);
        assert_eq!(calls[0].depth_format, None);
        assert!(!calls[0].depth.test);
        assert!(!calls[0].depth.write);
        assert_eq!(calls[0].depth.stencil, None);

        // 3. Stencil enabled with D24_UNORM_S8_UINT -> S_OK, stencil preserved.
        let (hr, _) = make_pso(
            &minimal_spirv,
            &minimal_spirv,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            1,
            1,
            1,
        );
        assert_eq!(hr, S_OK);
        let calls = host.take_calls();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].is_ex);
        assert_eq!(calls[0].depth_format, Some(Format::D24UnormS8Uint));
        assert!(calls[0].depth.test);
        assert!(calls[0].depth.write);
        assert!(calls[0].depth.stencil.is_some());

        // 3b. Stencil enabled with Xbox-extended D16_UNORM_S8_UINT (118) -> S_OK, backed by
        //     D32FloatS8Uint, stencil preserved.
        let (hr, _) = make_pso(
            &minimal_spirv,
            &minimal_spirv,
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            1,
            1,
            1,
        );
        assert_eq!(hr, S_OK);
        let calls = host.take_calls();
        assert_eq!(calls.len(), 1);
        assert!(!calls[0].is_ex);
        assert_eq!(calls[0].depth_format, Some(Format::D32FloatS8Uint));
        assert!(calls[0].depth.test);
        assert!(calls[0].depth.write);
        assert!(calls[0].depth.stencil.is_some());

        // 4. Wave64 NYXS VS/PS shaders propagate subgroup size through initial creation
        //    AND lazy per-topology variant creation in GraphicsPipelineTemplate::get_or_create.
        let wave64_words: [u32; 7] = [
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
            0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
            0xBF85_0001, // s_cbranch_scc1 +1
            0x7E04_0281, // v_mov_b32 v2, 1
            0xBEFE_0400, // s_mov_b64 exec, s[0:1]
            0xBF81_0000, // s_endpgm
        ];
        let wave64_code: Vec<u8> = wave64_words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let vs_nyxs = NyxsShaderPackage {
            stage: ShaderStage::Vertex,
            workgroup: [1, 1, 1],
            code: wave64_code.clone(),
            inputs: Vec::new(),
            exports: vec![NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Position(0),
                vgprs: [0, 0, 0, 0],
                done: true,
                compressed: false,
            }],
            root_shapes: Vec::new(),
            sgpr_bindings: Vec::new(),
            initialized_sgprs: None,
            lds_dwords: 0,
            wave64: true,
            has_static_samplers: false,
        }
        .encode();
        let ps_nyxs = NyxsShaderPackage {
            stage: ShaderStage::Fragment,
            workgroup: [1, 1, 1],
            code: wave64_code,
            inputs: Vec::new(),
            exports: vec![NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Color(0),
                vgprs: [0, 0, 0, 0],
                done: true,
                compressed: false,
            }],
            root_shapes: Vec::new(),
            sgpr_bindings: Vec::new(),
            initialized_sgprs: None,
            lds_dwords: 0,
            wave64: true,
            has_static_samplers: false,
        }
        .encode();

        let (hr, pso) = make_pso(&vs_nyxs, &ps_nyxs, DXGI_FORMAT_UNKNOWN, 0, 0, 0);
        assert_eq!(hr, S_OK);
        let calls = host.take_calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].is_ex);
        assert_eq!(calls[0].topology, PrimitiveTopology::TriangleList);
        assert_eq!(calls[0].vertex_subgroup_size, Some(64));
        assert_eq!(calls[0].fragment_subgroup_size, Some(64));

        let pso = pso.expect("pso object");
        let PipelineKind::Graphics(tmpl) = &pso.state.kind else {
            panic!("expected graphics pipeline");
        };
        assert_eq!(tmpl.vertex_subgroup_size, Some(64));
        assert_eq!(tmpl.fragment_subgroup_size, Some(64));
        tmpl.get_or_create(dyn_host.as_ref(), PrimitiveTopology::TriangleStrip)
            .expect("lazy strip variant");
        let lazy_calls = host.take_calls();
        assert_eq!(lazy_calls.len(), 1);
        assert!(lazy_calls[0].is_ex);
        assert_eq!(lazy_calls[0].topology, PrimitiveTopology::TriangleStrip);
        assert_eq!(lazy_calls[0].vertex_subgroup_size, Some(64));
        assert_eq!(lazy_calls[0].fragment_subgroup_size, Some(64));
    }

    #[test]
    fn create_root_signature_failure_branches_return_expected_hresults() {
        use crate::com::{E_NOINTERFACE, IID_ID3D12ROOT_SIGNATURE, IID_ID3DBLOB};
        use crate::root_sig::RootParamMeta;

        let proxy = Arc::new(ProxyHost::new());
        let host: Arc<dyn HostGpu> = proxy.clone();
        let dev = create_device(host);
        let create_rs = unsafe { (*dev.vtbl).create_root_signature };

        // 1. Null out-pointer -> E_POINTER.
        let hr_ptr = unsafe {
            create_rs(
                dev.as_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                0,
                &IID_ID3D12ROOT_SIGNATURE,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr_ptr, E_POINTER);

        // 2. Null/empty blob -> E_INVALIDARG (stage="arg").
        let mut out: *mut c_void = std::ptr::dangling_mut();
        let hr_empty = unsafe {
            create_rs(
                dev.as_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                0,
                &IID_ID3D12ROOT_SIGNATURE,
                &mut out,
            )
        };
        assert_eq!(hr_empty, E_INVALIDARG);
        assert!(out.is_null());

        // 3. Invalid NYRS blob -> E_INVALIDARG (stage="decode").
        let bad = *b"BAD!";
        let mut out: *mut c_void = std::ptr::dangling_mut();
        let hr_decode = unsafe {
            create_rs(
                dev.as_ptr() as *mut c_void,
                0,
                bad.as_ptr() as *const c_void,
                bad.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut out,
            )
        };
        assert_eq!(hr_decode, E_INVALIDARG);
        assert!(out.is_null());

        // 4. Overlapping root CBV registers -> host rejection -> E_FAIL (stage="host").
        proxy.set_fail_create_root_signature(Some(GpuError::InvalidArgument(
            "overlapping root parameter registers",
        )));
        let overlapping = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut out: *mut c_void = std::ptr::dangling_mut();
        let hr_host = unsafe {
            create_rs(
                dev.as_ptr() as *mut c_void,
                0,
                overlapping.as_ptr() as *const c_void,
                overlapping.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut out,
            )
        };
        assert_eq!(hr_host, E_FAIL);
        assert!(out.is_null());
        proxy.set_fail_create_root_signature(None);

        // 5. Unsupported RIID on valid NYRS -> E_NOINTERFACE (stage="com").
        let valid = NyrsRootSignature::default().encode();
        let mut out: *mut c_void = std::ptr::dangling_mut();
        let hr_com = unsafe {
            create_rs(
                dev.as_ptr() as *mut c_void,
                0,
                valid.as_ptr() as *const c_void,
                valid.len(),
                &IID_ID3DBLOB,
                &mut out,
            )
        };
        assert_eq!(hr_com, E_NOINTERFACE);
        assert!(out.is_null());
    }

    #[test]
    fn create_resource_failure_diagnostics_capture_all_entry_points() {
        use crate::com::IID_ID3D12RESOURCE;
        use crate::trace::{
            ResourceHeapDiag, ResourceInitialSpecDiag, format_create_resource_failure,
            with_captured_create_resource_failures,
        };
        use crate::types::{
            D3D12_RESOURCE_DESC1, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        struct ResourceDiagHost {
            inner: MockHost,
            features: Features,
            fail_buffer: Mutex<Option<GpuError>>,
            fail_placed_texture: Mutex<Option<GpuError>>,
        }

        impl ResourceDiagHost {
            fn new(placed_resources: bool, sparse_resources: bool) -> Self {
                let inner = MockHost::new();
                let mut features = *inner.features();
                features.placed_resources = placed_resources;
                features.sparse_resources = sparse_resources;
                Self {
                    inner,
                    features,
                    fail_buffer: Mutex::new(None),
                    fail_placed_texture: Mutex::new(None),
                }
            }
        }

        impl HostGpu for ResourceDiagHost {
            forward_hostgpu_rest!();

            fn features(&self) -> &Features {
                &self.features
            }

            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                if let Some(err) = *self.fail_buffer.lock().unwrap() {
                    return Err(err);
                }
                self.inner.create_buffer(desc)
            }

            fn destroy_buffer(&self, buffer: BufferId) {
                self.inner.destroy_buffer(buffer);
            }

            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }

            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }

            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &TextureDesc,
            ) -> GpuResult<TextureId> {
                if let Some(err) = *self.fail_placed_texture.lock().unwrap() {
                    return Err(err);
                }
                self.inner.create_placed_texture(heap, offset, desc)
            }

            fn buffer_memory_requirements(
                &self,
                _desc: &BufferDesc,
            ) -> GpuResult<gantry_host_api::resource::MemoryRequirements> {
                Ok(gantry_host_api::resource::MemoryRequirements {
                    size: 4096,
                    alignment: 65_536,
                })
            }

            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }

            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }

            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }

            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }

            fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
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

            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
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

            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first_slot: u32,
                descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first_slot, descriptors)
            }

            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }

            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }

            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
        }

        let buf_desc = D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 1);
        let tex_desc1 = D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut tex_desc1_feedback = tex_desc1;
        tex_desc1_feedback.sampler_feedback_mip_region.width = 1;
        let buf_desc1 = D3D12_RESOURCE_DESC1::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let win_host = Arc::new(ResourceDiagHost::new(true, false));
        let win_dev = create_device(win_host.clone());
        let win_this = win_dev.as_ptr() as *mut c_void;

        // Create a synthetic heap for placed-resource tests.
        let heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 256 * 1024,
            properties: hp,
            alignment: 65_536,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let heap_com = new_memory_heap(
            win_host.clone(),
            HeapId::new(1, 0),
            heap_desc,
            MemoryClass::Device,
        );
        let heap_ptr = heap_com.as_ptr() as *mut c_void;

        let (_, win_diags) = with_captured_create_resource_failures(|| {
            let mut out: *mut c_void = std::ptr::null_mut();

            // Stubs: slots 30, 53, 55.
            assert_eq!(
                unsafe { ((*win_dev.vtbl).create_reserved_resource)(win_this, 0, 0, 0) },
                E_NOTIMPL
            );
            assert_eq!(
                unsafe { ((*win_dev.vtbl).create_committed_resource1)(win_this, 0, 0, 0) },
                E_NOTIMPL
            );
            assert_eq!(
                unsafe { ((*win_dev.vtbl).create_reserved_resource1)(win_this, 0, 0, 0) },
                E_NOTIMPL
            );

            // Slot 27: CreateCommittedResource host buffer failure (preserves E_FAIL).
            *win_host.fail_buffer.lock().unwrap() = Some(GpuError::OutOfMemory);
            let hr27 = unsafe {
                ((*win_dev.vtbl).create_committed_resource)(
                    win_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            assert_eq!(hr27, E_FAIL);
            *win_host.fail_buffer.lock().unwrap() = None;

            // Slot 29: CreatePlacedResource host placed texture failure.
            *win_host.fail_placed_texture.lock().unwrap() =
                Some(GpuError::Unsupported("no placed tex"));
            let hr29 = unsafe {
                ((*win_dev.vtbl).create_placed_resource)(
                    win_this,
                    heap_ptr,
                    0,
                    &tex_desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            assert_eq!(hr29, E_NOTIMPL);
            *win_host.fail_placed_texture.lock().unwrap() = None;

            // Slot 69: CreateCommittedResource2 invalid_desc1 (non-zero feedback region).
            let hr69 = unsafe {
                ((*win_dev.vtbl).create_committed_resource2)(
                    win_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc1_feedback,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            assert_eq!(hr69, E_NOTIMPL);

            // Slot 70: CreatePlacedResource1 probe with out-of-bounds offset.
            let hr70 = unsafe {
                ((*win_dev.vtbl).create_placed_resource1)(
                    win_this,
                    heap_ptr,
                    heap_desc.size_in_bytes,
                    &buf_desc1,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(hr70, E_INVALIDARG);

            // Slot 76: CreateCommittedResource3 castable formats notimpl.
            let cast_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
            let hr76 = unsafe {
                ((*win_dev.vtbl).create_committed_resource3)(
                    win_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc1,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    1,
                    &cast_fmt,
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            assert_eq!(hr76, E_NOTIMPL);

            // Slot 77: CreatePlacedResource2 invalid barrier layout for buffer.
            let hr77 = unsafe {
                ((*win_dev.vtbl).create_placed_resource2)(
                    win_this,
                    heap_ptr,
                    0,
                    &buf_desc1,
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            assert_eq!(hr77, E_INVALIDARG);

            // Slot 78: CreateReservedResource2 sparse not supported.
            let reserved_tex = D3D12_RESOURCE_DESC {
                layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..tex_desc
            };
            let hr78 = unsafe {
                ((*win_dev.vtbl).create_reserved_resource2)(
                    win_this,
                    &reserved_tex as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    0,
                    0,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                )
            };
            assert_eq!(hr78, E_NOTIMPL);
        });

        drop(heap_com);

        assert_eq!(win_diags.len(), 10);
        assert_eq!(
            (win_diags[0].method, win_diags[0].slot, win_diags[0].stage),
            ("CreateReservedResource", 30, "stub_notimpl")
        );
        assert_eq!(
            (win_diags[1].method, win_diags[1].slot, win_diags[1].stage),
            ("CreateCommittedResource1", 53, "stub_notimpl")
        );
        assert_eq!(
            (win_diags[2].method, win_diags[2].slot, win_diags[2].stage),
            ("CreateReservedResource1", 55, "stub_notimpl")
        );
        assert_eq!(win_diags[3].slot, 27);
        assert_eq!(win_diags[3].stage, "host_create_buffer_failed");
        assert_eq!(win_diags[3].hr, E_FAIL);
        assert_eq!(win_diags[3].host_error, Some(GpuError::OutOfMemory));
        assert_eq!(win_diags[3].footprint_bytes, Some(65_536));
        assert_eq!(win_diags[3].memory_class, Some(MemoryClass::Device));

        assert_eq!(win_diags[4].slot, 29);
        assert_eq!(win_diags[4].stage, "host_create_placed_texture_failed");
        assert_eq!(
            win_diags[4].host_error,
            Some(GpuError::Unsupported("no placed tex"))
        );
        assert!(matches!(
            win_diags[4].heap,
            Some(ResourceHeapDiag::Placed { .. })
        ));

        assert_eq!(win_diags[5].slot, 69);
        assert_eq!(win_diags[5].stage, "invalid_desc1");
        assert!(win_diags[5].desc.is_some());

        assert_eq!(win_diags[6].slot, 70);
        assert_eq!(win_diags[6].stage, "heap_offset_invalid");
        assert!(win_diags[6].footprint_bytes.is_some());
        assert!(win_diags[6].alloc_align.is_some());

        assert_eq!(win_diags[7].slot, 76);
        assert_eq!(win_diags[7].stage, "castable_formats_notimpl");
        assert_eq!(win_diags[7].castable_formats, 1);

        assert_eq!(win_diags[8].slot, 77);
        assert_eq!(win_diags[8].stage, "invalid_barrier_layout");
        assert_eq!(
            win_diags[8].initial,
            Some(ResourceInitialSpecDiag::Layout(1))
        );

        assert_eq!(win_diags[9].slot, 78);
        assert_eq!(win_diags[9].stage, "sparse_not_supported");

        // Xbox slots 127 & 133.
        let xbox_host = Arc::new(ResourceDiagHost::new(true, true));
        let xbox_dev = create_device_with_callbacks_and_origin(
            xbox_host.clone(),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let xbox_this = xbox_dev.as_ptr() as *mut c_void;
        let sentinel_location: usize = 0x1234_5678_9abc_0000;

        let (_, xbox_diags) = with_captured_create_resource_failures(|| {
            let mut out: *mut c_void = std::ptr::null_mut();

            // Slot 127: host_create_buffer_failed with DeviceLost.
            *xbox_host.fail_buffer.lock().unwrap() = Some(GpuError::DeviceLost);
            let hr127 = unsafe {
                dev_xbox_create_committed_resource3(
                    xbox_this,
                    &hp as *const D3D12_HEAP_PROPERTIES as usize,
                    D3D12_HEAP_FLAG_NONE as usize,
                    &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    0,
                    0,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                )
            };
            assert_eq!(hr127, E_FAIL);

            // Slot 133: null ResourceLocation -> null_arg, locationPresent=false.
            let hr133_null = unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0,
                    &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr133_null, E_INVALIDARG);

            // Slot 133: host_create_buffer_failed with DeviceLost; raw location must never appear.
            let hr133_host = unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    sentinel_location,
                    &buf_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr133_host, E_FAIL);
        });

        assert_eq!(xbox_diags.len(), 3);
        assert_eq!(xbox_diags[0].slot, 127);
        assert_eq!(xbox_diags[0].stage, "host_create_buffer_failed");
        assert_eq!(xbox_diags[0].host_error, Some(GpuError::DeviceLost));

        assert_eq!(xbox_diags[1].slot, 133);
        assert_eq!(xbox_diags[1].stage, "null_arg");
        assert_eq!(
            xbox_diags[1].heap,
            Some(ResourceHeapDiag::XboxPlacedX {
                memory_class: MemoryClass::Device,
                location_present: false,
            })
        );

        assert_eq!(xbox_diags[2].slot, 133);
        assert_eq!(xbox_diags[2].stage, "host_create_buffer_failed");
        assert_eq!(xbox_diags[2].host_error, Some(GpuError::DeviceLost));
        assert_eq!(
            xbox_diags[2].heap,
            Some(ResourceHeapDiag::XboxPlacedX {
                memory_class: MemoryClass::Device,
                location_present: true,
            })
        );
        let formatted_x = format_create_resource_failure(&xbox_diags[2]);
        assert!(
            formatted_x.contains("locationPresent=true"),
            "{formatted_x}"
        );
        assert!(!formatted_x.contains("12345678"), "{formatted_x}");
        assert!(!formatted_x.contains("9abc"), "{formatted_x}");
    }

    #[test]
    fn depth_uav_view_and_sync_trace_end_to_end() {
        use crate::cmdlist::ID3D12GraphicsCommandList;
        use crate::com::{
            IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP,
            IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
        };
        use crate::heap::ID3D12DescriptorHeap;
        use crate::trace::{
            format_depth_uav_sync_op, format_depth_uav_view, with_captured_depth_uav_sync_ops,
            with_captured_depth_uav_views,
        };
        use crate::types::{
            D3D12_CLEAR_FLAG_DEPTH, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_LOCATION,
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R32_TYPELESS,
        };

        let host = Arc::new(MockHost::new());
        let dev = create_device(host.clone());
        let dev_this = dev.as_ptr() as *mut c_void;

        // Create CBV_SRV_UAV (shader-visible) and DSV descriptor heaps.
        let mut srv_heap_ptr: *mut c_void = std::ptr::null_mut();
        let srv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_this,
                    &srv_heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut srv_heap_ptr,
                )
            },
            S_OK
        );
        let srv_heap = unsafe { ID3D12DescriptorHeap::from_raw(srv_heap_ptr) }.unwrap();
        let srv_cpu0 = unsafe { ((*srv_heap.vtbl).get_cpu_handle)(srv_heap_ptr) };
        let srv_gpu0 = unsafe { ((*srv_heap.vtbl).get_gpu_handle)(srv_heap_ptr) };
        let srv_inc = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_this,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        } as usize;

        let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
        let dsv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_this,
                    &dsv_heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut dsv_heap_ptr,
                )
            },
            S_OK
        );
        let dsv_heap = unsafe { ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
        let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };

        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let mut r16_uav_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R16_TYPELESS,
            128,
            64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        r16_uav_desc.mip_levels = 2;
        let mut r16_res_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &r16_uav_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut r16_res_ptr,
                )
            },
            S_OK
        );

        let r32_ds_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32_TYPELESS,
            256,
            128,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let mut r32_res_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &r32_ds_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut r32_res_ptr,
                )
            },
            S_OK
        );

        let color_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let mut color_res_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &color_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut color_res_ptr,
                )
            },
            S_OK
        );

        // Xbox device + descriptor heap for slots 70/71.
        let xbox_host = Arc::new(MockHost::new());
        let xbox_dev = create_device_with_callbacks_and_origin(
            xbox_host.clone(),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let xbox_this = xbox_dev.as_ptr() as *mut c_void;
        let mut x_heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_descriptor_heap)(
                    xbox_this,
                    &srv_heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut x_heap_ptr,
                )
            },
            S_OK
        );
        let x_heap = unsafe { ID3D12DescriptorHeap::from_raw(x_heap_ptr) }.unwrap();
        let x_cpu0 = unsafe { ((*x_heap.vtbl).get_cpu_handle)(x_heap_ptr) };

        let srv_r16_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R16_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 2,
            structure_byte_stride: 0,
        };
        let srv_color_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 1,
            structure_byte_stride: 0,
        };
        let uav_r16_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R16_FLOAT,
            view_dimension: 4,
            first_element_or_mip: 1,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        let dsv_r32_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_D32_FLOAT,
            view_dimension: 3,
            flags: 0,
            mip_slice: 0,
            ..Default::default()
        };
        let srv_x_r32 = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            gpu_virtual_address: 0x1000_0000,
            ..Default::default()
        };
        let uav_x_r16 = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R16_FLOAT,
            view_dimension: 4,
            gpu_virtual_address: 0x2000_0000,
            ..Default::default()
        };

        let (_, views) = with_captured_depth_uav_views(|| {
            // Slot 18: typeless R16 texture -> recorded.
            unsafe {
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_this,
                    r16_res_ptr,
                    &srv_r16_desc,
                    srv_cpu0,
                );
            }
            // Slot 18: color control texture -> NOT recorded.
            unsafe {
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_this,
                    color_res_ptr,
                    &srv_color_desc,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc,
                    },
                );
            }
            // Slot 19: typeless R16 texture -> recorded.
            unsafe {
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_this,
                    r16_res_ptr,
                    std::ptr::null_mut(),
                    &uav_r16_desc,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 2,
                    },
                );
            }
            // Slot 21: typeless R32 texture -> recorded.
            unsafe {
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev_this,
                    r32_res_ptr,
                    &dsv_r32_desc,
                    dsv_cpu0,
                );
            }
            // Slot 21 on typeless R16 UAV texture (for ClearDepthStencilView sync trace).
            let dsv_inc = unsafe {
                ((*dev.vtbl).get_descriptor_handle_increment_size)(
                    dev_this,
                    D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                )
            } as usize;
            let dsv_r16_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                format: DXGI_FORMAT_R16_FLOAT,
                view_dimension: 3,
                flags: 0,
                mip_slice: 0,
                ..Default::default()
            };
            unsafe {
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev_this,
                    r16_res_ptr,
                    &dsv_r16_desc,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc,
                    },
                );
            }
            // Slot 70: Xbox typeless R32 texture -> recorded.
            let hr70 = unsafe {
                dev_xbox_create_shader_resource_view_x(
                    xbox_this,
                    &r32_ds_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x_r32 as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    x_cpu0.ptr as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(hr70, S_OK);
            // Slot 71: Xbox typeless R16 texture -> recorded.
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    xbox_this,
                    &r16_uav_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_x_r16 as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: x_cpu0.ptr + srv_inc,
                    },
                );
            }
            // Slot 18 incompatible view format exit -> records exact host error reason.
            let srv_r16_mismatch = D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: DXGI_FORMAT_R16_UNORM,
                ..srv_r16_desc
            };
            unsafe {
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_this,
                    r16_res_ptr,
                    &srv_r16_mismatch,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 3,
                    },
                );
            }
            // Slot 70 failure exit: null VA -> recorded with null_written.
            let mut srv_x_null = srv_x_r32;
            srv_x_null.gpu_virtual_address = 0;
            let _ = unsafe {
                dev_xbox_create_shader_resource_view_x(
                    xbox_this,
                    &r32_ds_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x_null as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    (x_cpu0.ptr + srv_inc * 2) as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            };
        });

        assert_eq!(views.len(), 8, "captured views: {views:?}");
        for v in &views {
            let line = format_depth_uav_view(v);
            assert!(!line.contains("0x"), "{line}");
            assert!(!line.contains("this="), "{line}");
            assert!(!line.contains("dest="), "{line}");
            assert!(!line.contains("va="), "{line}");
        }

        // Slot 18
        assert_eq!(views[0].slot, 18);
        assert_eq!(views[0].method, "CreateShaderResourceView");
        assert_eq!(views[0].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
        assert_eq!(
            views[0].res_flags,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        );
        assert_eq!(
            (
                views[0].res_width,
                views[0].res_height,
                views[0].res_depth_or_array,
                views[0].res_mips
            ),
            (128, 64, 1, 2)
        );
        assert_eq!(views[0].view_dim, D3D12_SRV_DIMENSION_TEXTURE2D);
        assert_eq!(views[0].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
        assert_eq!(views[0].resolved_fmt, "R16Float");
        assert_eq!(views[0].base_mip, 0);
        assert_eq!(views[0].mip_count, 2);
        assert_eq!(views[0].base_layer, 0);
        assert_eq!(views[0].layer_count, 1);
        assert_eq!(views[0].status, "ok");

        // Slot 19
        assert_eq!(views[1].slot, 19);
        assert_eq!(views[1].method, "CreateUnorderedAccessView");
        assert_eq!(views[1].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
        assert_eq!(views[1].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
        assert_eq!(views[1].resolved_fmt, "R16Float");
        assert_eq!(views[1].base_mip, 1);
        assert_eq!(views[1].mip_count, 1);
        assert_eq!(views[1].status, "ok");

        // Slot 21 (R32_TYPELESS DS)
        assert_eq!(views[2].slot, 21);
        assert_eq!(views[2].method, "CreateDepthStencilView");
        assert_eq!(views[2].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(views[2].res_flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        assert_eq!(views[2].view_dim, 3);
        assert_eq!(views[2].view_dxgi_fmt, DXGI_FORMAT_D32_FLOAT);
        assert_eq!(views[2].resolved_fmt, "D32Float");
        assert_eq!(views[2].status, "ok");

        // Slot 21 (R16_TYPELESS UAV)
        assert_eq!(views[3].slot, 21);
        assert_eq!(views[3].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
        assert_eq!(
            views[3].res_flags,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        );
        assert_eq!(views[3].status, "ok");

        // Slot 70
        assert_eq!(views[4].slot, 70);
        assert_eq!(views[4].method, "XboxCreateShaderResourceViewX");
        assert_eq!(views[4].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(views[4].view_dxgi_fmt, DXGI_FORMAT_R32_FLOAT);
        assert_eq!(views[4].resolved_fmt, "R32Float");
        assert_eq!(views[4].status, "ok");

        // Slot 71
        assert_eq!(views[5].slot, 71);
        assert_eq!(views[5].method, "XboxCreateUnorderedAccessViewX");
        assert_eq!(views[5].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
        assert_eq!(views[5].view_dxgi_fmt, DXGI_FORMAT_R16_FLOAT);
        assert_eq!(views[5].resolved_fmt, "R16Float");
        assert_eq!(views[5].status, "ok");

        // Slot 18 incompatible view format exit
        assert_eq!(views[6].slot, 18);
        assert_eq!(views[6].view_dxgi_fmt, DXGI_FORMAT_R16_UNORM);
        assert_eq!(views[6].resolved_fmt, "R16Unorm");
        assert_eq!(
            views[6].status,
            "view format is incompatible with the texture"
        );

        // Slot 70 null VA exit
        assert_eq!(views[7].slot, 70);
        assert_eq!(views[7].status, "null_written");

        // Now verify depth_uav_sync capture on command list operations.
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_allocator)(
                    dev_this,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        let mut list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_list)(
                    dev_this,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut list_ptr,
                )
            },
            S_OK
        );
        let list = unsafe { ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
        let barriers = [
            D3D12_RESOURCE_BARRIER::transition(
                r16_res_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::uav(r16_res_ptr),
            // Pure-depth R32_TYPELESS | ALLOW_DEPTH_STENCIL: depth->SRV transition recorded;
            // UAV barrier excluded (no ALLOW_UNORDERED_ACCESS).
            D3D12_RESOURCE_BARRIER::transition(
                r32_res_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            D3D12_RESOURCE_BARRIER::uav(r32_res_ptr),
            // Control barriers on color texture -> NOT recorded.
            D3D12_RESOURCE_BARRIER::transition(
                color_res_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            D3D12_RESOURCE_BARRIER::uav(color_res_ptr),
        ];
        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_cpu0.ptr + srv_inc * 2,
        };
        let uav_gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: srv_gpu0.ptr + (srv_inc * 2) as u64,
        };
        let clear_uint = [0u32; 4];
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r16_res_ptr, 0);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(color_res_ptr, 0);

        let dsv_inc = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_this,
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            )
        } as usize;
        let dsv_r16_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: dsv_cpu0.ptr + dsv_inc,
        };
        let (_, sync_ops) = with_captured_depth_uav_sync_ops(|| unsafe {
            ((*list.vtbl).resource_barrier)(list_ptr, barriers.len() as u32, barriers.as_ptr());
            ((*list.vtbl).clear_depth_stencil_view)(
                list_ptr,
                dsv_r16_cpu,
                D3D12_CLEAR_FLAG_DEPTH,
                1.0,
                0,
                0,
                std::ptr::null(),
            );
            // Pure-depth R32_TYPELESS | ALLOW_DEPTH_STENCIL DSV clear -> recorded.
            ((*list.vtbl).clear_depth_stencil_view)(
                list_ptr,
                dsv_cpu0,
                D3D12_CLEAR_FLAG_DEPTH,
                1.0,
                0,
                0,
                std::ptr::null(),
            );
            ((*list.vtbl).clear_unordered_access_view_uint)(
                list_ptr,
                uav_gpu,
                uav_cpu,
                r16_res_ptr,
                &clear_uint,
                0,
                std::ptr::null(),
            );
            ((*list.vtbl).copy_texture_region)(
                list_ptr,
                &dst_loc,
                0,
                0,
                0,
                &src_loc,
                std::ptr::null(),
            );
            ((*list.vtbl).copy_resource)(list_ptr, color_res_ptr, r16_res_ptr);
        });

        assert_eq!(sync_ops.len(), 8, "captured sync ops: {sync_ops:?}");
        for s in &sync_ops {
            let line = format_depth_uav_sync_op(s);
            assert!(!line.contains("0x"), "{line}");
        }
        assert_eq!(sync_ops[0].op, "ResourceBarrierTransition");
        assert_eq!(sync_ops[0].sync_dir, "depth_to_uav");
        assert_eq!(sync_ops[1].op, "ResourceBarrierUav");
        assert_eq!(sync_ops[1].sync_dir, "uav_barrier");
        assert_eq!(sync_ops[2].op, "ResourceBarrierTransition");
        assert_eq!(sync_ops[2].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(
            sync_ops[2].res_flags,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        );
        assert_eq!(sync_ops[2].sync_dir, "depth_to_srv");
        assert_eq!(sync_ops[3].op, "ClearDepthStencilView");
        assert_eq!(sync_ops[3].res_dxgi_fmt, DXGI_FORMAT_R16_TYPELESS);
        assert_eq!(sync_ops[3].sync_dir, "clear_dsv");
        assert_eq!(sync_ops[4].op, "ClearDepthStencilView");
        assert_eq!(sync_ops[4].res_dxgi_fmt, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(
            sync_ops[4].res_flags,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        );
        assert_eq!(sync_ops[4].sync_dir, "clear_dsv");
        assert_eq!(sync_ops[5].op, "ClearUnorderedAccessViewUint");
        assert_eq!(sync_ops[5].sync_dir, "clear_uav");
        assert_eq!(sync_ops[6].op, "CopyTextureRegion");
        assert_eq!(sync_ops[6].sync_dir, "copy_src");
        assert_eq!(sync_ops[7].op, "CopyResource");
        assert_eq!(sync_ops[7].sync_dir, "copy_src");

        // Release COM objects through each object's own IUnknown vtable.
        let release_com = |ptr: *mut c_void| unsafe {
            let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        };
        release_com(list_ptr);
        release_com(alloc_ptr);
        release_com(color_res_ptr);
        release_com(r32_res_ptr);
        release_com(r16_res_ptr);
        release_com(dsv_heap_ptr);
        release_com(srv_heap_ptr);
        release_com(x_heap_ptr);
    }

    #[test]
    fn xbox_slot133_dual_depth_uav_lifecycle_views_and_coherence() {
        use std::sync::Mutex as StdMutex;

        use gantry_host_api::command::{Barrier, BarrierTarget, ClearColor, TextureCopy};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::resource::{
            SubresourceRange, TextureAspect, TextureDesc as GTextureDesc,
        };
        use gantry_host_api::{CommandListId, TextureViewId};

        use crate::com::E_NOTIMPL;
        use crate::resource::DirtyState;
        use crate::trace::{with_captured_depth_uav_sync_ops, with_captured_depth_uav_views};
        use crate::types::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_LOCATION,
            DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UNORM,
        };

        #[derive(Default)]
        struct RecordedOps {
            created_textures: Vec<(TextureId, GTextureDesc)>,
            destroyed_textures: Vec<TextureId>,
            created_views: Vec<(TextureViewId, TextureViewDesc)>,
            barriers: Vec<Barrier>,
            copies: Vec<TextureCopy>,
            clear_colors: Vec<(TextureId, SubresourceRange, ClearColor)>,
            clear_depths: Vec<TextureViewId>,
        }

        struct DualCopyRecordingHost {
            inner: MockHost,
            features: Features,
            ops: StdMutex<RecordedOps>,
        }

        impl DualCopyRecordingHost {
            fn new() -> Arc<Self> {
                let inner = MockHost::new();
                let mut features = *inner.features();
                features.placed_resources = true;
                features.transfer_clears_and_resolve = true;
                Arc::new(Self {
                    inner,
                    features,
                    ops: StdMutex::new(RecordedOps::default()),
                })
            }

            fn ops(&self) -> std::sync::MutexGuard<'_, RecordedOps> {
                self.ops.lock().unwrap_or_else(|p| p.into_inner())
            }
        }

        impl HostGpu for DualCopyRecordingHost {
            fn adapter_info(&self) -> &AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                &self.features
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
            fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                let id = self.inner.create_texture(desc)?;
                self.ops().created_textures.push((id, *desc));
                Ok(id)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.ops().destroyed_textures.push(texture);
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                let id = self.inner.create_texture_view(desc)?;
                self.ops().created_views.push((id, *desc));
                Ok(id)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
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
                self.inner.barriers(list, barriers)?;
                self.ops().barriers.extend_from_slice(barriers);
                Ok(())
            }
            fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                let src_desc = self.inner.texture_desc(copy.src.texture)?;
                let dst_desc = self.inner.texture_desc(copy.dst.texture)?;
                let is_depth_color = matches!(
                    (src_desc.format, dst_desc.format),
                    (
                        Format::D16Unorm,
                        Format::R16Unorm | Format::R16Uint | Format::R16Float
                    ) | (
                        Format::R16Unorm | Format::R16Uint | Format::R16Float,
                        Format::D16Unorm
                    ) | (
                        Format::D32Float,
                        Format::R32Float | Format::R32Uint | Format::R32Sint
                    ) | (
                        Format::R32Float | Format::R32Uint | Format::R32Sint,
                        Format::D32Float
                    )
                ) && matches!(
                    (copy.src.subresource.aspect, copy.dst.subresource.aspect),
                    (TextureAspect::Depth, TextureAspect::Color)
                        | (TextureAspect::Color, TextureAspect::Depth)
                );
                if is_depth_color {
                    assert_eq!(src_desc.sample_count, 1);
                    assert_eq!(dst_desc.sample_count, 1);
                    assert!(src_desc.usage.copy_source);
                    assert!(dst_desc.usage.copy_dest);
                    self.ops().copies.push(*copy);
                    Ok(())
                } else {
                    self.inner.copy_texture(list, copy)?;
                    self.ops().copies.push(*copy);
                    Ok(())
                }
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
            fn clear_color_texture(
                &self,
                _list: CommandListId,
                texture: TextureId,
                subresource: SubresourceRange,
                color: ClearColor,
            ) -> GpuResult<()> {
                let desc = self.inner.texture_desc(texture)?;
                assert!(!desc.format.is_depth());
                assert_eq!(subresource.aspect, TextureAspect::Color);
                self.ops().clear_colors.push((texture, subresource, color));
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
                self.inner.clear_depth_stencil(list, view, depth, stencil)?;
                self.ops().clear_depths.push(view);
                Ok(())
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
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
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
        }

        use crate::com::{
            IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP,
            IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
        };
        let host = DualCopyRecordingHost::new();
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let pc_dev = create_device(Arc::clone(&host_dyn));
        let xbox_dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host_dyn),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let pc_this = pc_dev.as_void_ptr();
        let xbox_this = xbox_dev.as_void_ptr();

        let make_desc = |fmt: DXGI_FORMAT, layers: u16, mips: u16, samples: u32, flags: u32| {
            D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: 768,
                height: 768,
                depth_or_array_size: layers,
                mip_levels: mips,
                format: fmt,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: samples,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                flags,
            }
        };
        let dual_flags =
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let r16_dual_desc = make_desc(DXGI_FORMAT_R16_TYPELESS, 6, 1, 1, dual_flags);
        let r32_dual_desc = make_desc(DXGI_FORMAT_R32_TYPELESS, 6, 2, 1, dual_flags);
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        // 1. Strict PC D3D12 validation preserved across public slots.
        let mut out: *mut c_void = std::ptr::null_mut();
        let pc_committed_hr = unsafe {
            ((*pc_dev.vtbl).create_committed_resource)(
                pc_this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &r16_dual_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(pc_committed_hr, E_INVALIDARG);
        assert!(out.is_null());

        let pc_reserved_hr = unsafe { ((*pc_dev.vtbl).create_reserved_resource)(pc_this, 0, 0, 0) };
        assert_eq!(pc_reserved_hr, E_NOTIMPL);
        assert!(out.is_null());

        let pc_reserved2_hr = unsafe {
            dev_create_reserved_resource2(
                pc_this,
                &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                0,
                0,
                0,
                &IID_ID3D12RESOURCE as *const GUID as usize,
                &mut out as *mut *mut c_void as usize,
            )
        };
        assert_eq!(pc_reserved2_hr, E_INVALIDARG);
        assert!(out.is_null());

        let heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 16 * 1024 * 1024,
            properties: hp,
            alignment: 65536,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let pc_heap = new_memory_heap(
            host_dyn.clone(),
            HeapId::new(1, 0),
            heap_desc,
            MemoryClass::Device,
        );
        let pc_heap_ptr = pc_heap.as_void_ptr();
        let pc_placed_hr = unsafe {
            ((*pc_dev.vtbl).create_placed_resource)(
                pc_this,
                pc_heap_ptr,
                0,
                &r16_dual_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        };
        assert_eq!(pc_placed_hr, E_INVALIDARG);
        assert!(out.is_null());

        // 2. Slot 133 accepts combined depth-stencil + UAV while PC paths reject them,
        //    and still rejects ALLOW_RENDER_TARGET, non-1D/2D, and MSAA + UAV.
        for (fmt, expected_fmt) in [
            (DXGI_FORMAT_R24G8_TYPELESS, Format::D24UnormS8Uint),
            (DXGI_FORMAT_D24_UNORM_S8_UINT, Format::D24UnormS8Uint),
            (DXGI_FORMAT_R32G8X24_TYPELESS, Format::D32FloatS8Uint),
            (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Format::D32FloatS8Uint),
            (DXGI_FORMAT_D16_UNORM_S8_UINT, Format::D32FloatS8Uint),
            (DXGI_FORMAT_D16_UNORM, Format::D16Unorm),
            (DXGI_FORMAT_D32_FLOAT, Format::D32Float),
        ] {
            let desc = make_desc(fmt, 1, 1, 1, dual_flags);
            assert!(matches!(
                xbox_slot133_dual_depth_uav_desc(&desc, ResourceState::Undefined),
                Some(Ok(GantryResourceDesc::Texture(_, actual))) if actual == expected_fmt
            ));
            let mut pc_out: *mut c_void = std::ptr::null_mut();
            let pc_hr = unsafe {
                ((*pc_dev.vtbl).create_committed_resource)(
                    pc_this,
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut pc_out,
                )
            };
            assert_eq!(pc_hr, E_INVALIDARG, "PC committed fmt {fmt} must fail");
            assert!(pc_out.is_null());
            let pc_placed = unsafe {
                ((*pc_dev.vtbl).create_placed_resource)(
                    pc_this,
                    pc_heap_ptr,
                    0,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut pc_out,
                )
            };
            assert_eq!(pc_placed, E_INVALIDARG, "PC placed fmt {fmt} must fail");
            assert!(pc_out.is_null());
        }
        let rt_bad = make_desc(
            DXGI_FORMAT_R32G8X24_TYPELESS,
            1,
            1,
            1,
            dual_flags | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        assert!(matches!(
            xbox_slot133_dual_depth_uav_desc(&rt_bad, ResourceState::Undefined),
            Some(Err(E_INVALIDARG))
        ));
        let dim3d_bad = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            ..make_desc(DXGI_FORMAT_R32G8X24_TYPELESS, 1, 1, 1, dual_flags)
        };
        assert!(matches!(
            xbox_slot133_dual_depth_uav_desc(&dim3d_bad, ResourceState::Undefined),
            Some(Err(E_INVALIDARG))
        ));
        let msaa_bad = make_desc(DXGI_FORMAT_R16_TYPELESS, 1, 1, 4, dual_flags);
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0x4000_0000,
                    &msaa_bad as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_NOTIMPL
        );

        // 3. Slot 133 accepts 768x768x6 R16_TYPELESS + DS|UAV and preserves GetDesc verbatim.
        let mut r16_res_ptr: *mut c_void = std::ptr::null_mut();
        let va1 = 0x5000_0000u64;
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    va1 as usize,
                    &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r16_res_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r16_res = unsafe { ID3D12Resource::from_raw(r16_res_ptr) }.unwrap();
        let mut got_desc = D3D12_RESOURCE_DESC::default();
        unsafe {
            ((*r16_res.vtbl).get_desc)(
                r16_res_ptr,
                &mut got_desc as *mut D3D12_RESOURCE_DESC as *mut c_void,
            );
        }
        assert_eq!(got_desc, r16_dual_desc);
        let dual_r16 = r16_res.state.inner.dual_depth_uav.clone().unwrap();
        assert_eq!(dual_r16.depth_format, Format::D16Unorm);
        assert!(
            dual_r16.storage_for_aspect(TextureAspect::Depth).is_none(),
            "companion must be lazy"
        );
        let primary_desc = host.texture_desc(dual_r16.depth_id).unwrap();
        assert!(primary_desc.usage.depth_stencil);
        assert!(primary_desc.usage.sampled);
        assert!(primary_desc.usage.copy_source);
        assert!(primary_desc.usage.copy_dest);
        assert!(!primary_desc.usage.unordered_access);

        // LIFO aliasing: register a second dual resource (R32_TYPELESS) at the same VA.
        let mut r32_res_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    va1 as usize,
                    &r32_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut r32_res_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let r32_res = unsafe { ID3D12Resource::from_raw(r32_res_ptr) }.unwrap();
        let dual_r32 = r32_res.state.inner.dual_depth_uav.clone().unwrap();
        assert_eq!(
            xbox_dev
                .state
                .texture_addrs
                .resolve(va1)
                .unwrap()
                .texture_id,
            dual_r32.depth_id
        );

        // Create descriptor heaps (DSV + shader-visible CBV/SRV/UAV).
        let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*pc_dev.vtbl).create_descriptor_heap)(
                    xbox_this,
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                        num_descriptors: 4,
                        flags: 0,
                        node_mask: 0,
                    },
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut dsv_heap_ptr,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                ((*pc_dev.vtbl).create_descriptor_heap)(
                    xbox_this,
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 16,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut srv_heap_ptr,
                )
            },
            S_OK
        );
        let dsv_heap =
            unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
        let srv_heap =
            unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(srv_heap_ptr) }.unwrap();
        let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };
        let srv_cpu0 = unsafe { ((*srv_heap.vtbl).get_cpu_handle)(srv_heap_ptr) };
        let srv_gpu0 = unsafe { ((*srv_heap.vtbl).get_gpu_handle)(srv_heap_ptr) };
        let srv_inc = unsafe {
            ((*pc_dev.vtbl).get_descriptor_handle_increment_size)(
                xbox_this,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        } as usize;

        // Create an Xbox command list and verify Barrier(-> UAV) before companion exists is safe.
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        let mut list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*pc_dev.vtbl).create_command_allocator)(
                    xbox_this,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                ((*pc_dev.vtbl).create_command_list)(
                    xbox_this,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut list_ptr,
                )
            },
            S_OK
        );
        let list =
            unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
        let b_uav_before_companion = D3D12_RESOURCE_BARRIER::transition(
            r16_res_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        unsafe {
            ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_before_companion);
        }
        assert!(
            host.ops().barriers.is_empty(),
            "barrier to UAV without companion must not emit invalid barrier on depth_id"
        );

        // 4. Views: DSV (array slice 2..3), UAV unknown (rejected), UAV R16_UNORM (locks companion),
        //    UAV R16_UINT (rejected), depth SRV (Cube), color SRV (R16_UNORM), slot 70/71 routed.
        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_D16_UNORM,
            view_dimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
            flags: 0,
            mip_slice: 0,
            first_array_slice: 2,
            array_size: 1,
        };
        let uav_unknown = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 5,
            first_element_or_mip: 2u64 << 32,
            num_elements_or_plane: 1,
            structure_byte_stride: 0,
        };
        let uav_r16_unorm = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R16_UNORM,
            view_dimension: 5,
            first_element_or_mip: 2u64 << 32,
            num_elements_or_plane: 1,
            structure_byte_stride: 0,
        };
        let uav_r16_uint = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R16_UINT,
            view_dimension: 5,
            first_element_or_mip: 2u64 << 32,
            num_elements_or_plane: 1,
            structure_byte_stride: 0,
        };
        let srv_depth_cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_D16_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        let srv_color_array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R16_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 1,
            structure_byte_stride: 3,
        };
        let srv_x_r32_color = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 2u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 6,
            gpu_virtual_address: va1,
            ..Default::default()
        };
        let uav_x_r32_uint = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R32_UINT,
            view_dimension: 5,
            first_element_or_mip: 0,
            num_elements_or_plane: 6,
            gpu_virtual_address: va1,
            ..Default::default()
        };
        let uav_x_r32_float = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: 5,
            first_element_or_mip: 0,
            num_elements_or_plane: 6,
            gpu_virtual_address: va1,
            ..Default::default()
        };

        let (_, views) = with_captured_depth_uav_views(|| unsafe {
            ((*pc_dev.vtbl).create_depth_stencil_view)(xbox_this, r16_res_ptr, &dsv_desc, dsv_cpu0);
            ((*pc_dev.vtbl).create_unordered_access_view)(
                xbox_this,
                r16_res_ptr,
                std::ptr::null_mut(),
                &uav_unknown,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: srv_cpu0.ptr },
            );
            ((*pc_dev.vtbl).create_unordered_access_view)(
                xbox_this,
                r16_res_ptr,
                std::ptr::null_mut(),
                &uav_r16_unorm,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc,
                },
            );
            ((*pc_dev.vtbl).create_unordered_access_view)(
                xbox_this,
                r16_res_ptr,
                std::ptr::null_mut(),
                &uav_r16_uint,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 2,
                },
            );
            ((*pc_dev.vtbl).create_shader_resource_view)(
                xbox_this,
                r16_res_ptr,
                &srv_depth_cube,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 3,
                },
            );
            ((*pc_dev.vtbl).create_shader_resource_view)(
                xbox_this,
                r16_res_ptr,
                &srv_color_array,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 4,
                },
            );
            // Slot 70/71 routed through placed VA (resolves LIFO top = r32_res!).
            let _ = dev_xbox_create_shader_resource_view_x(
                xbox_this,
                &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &srv_x_r32_color as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                (srv_cpu0.ptr + srv_inc * 5) as *const D3D12_RESOURCE_DESC1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            dev_xbox_create_unordered_access_view_x(
                xbox_this,
                &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_x_r32_uint as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 6,
                },
            );
            dev_xbox_create_unordered_access_view_x(
                xbox_this,
                &r32_dual_desc as *const D3D12_RESOURCE_DESC as *mut c_void,
                &uav_x_r32_float as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc * 7,
                },
            );
        });

        assert_eq!(views[0].status, "ok");
        assert_eq!(views[0].backing, Some("depth"));
        assert_eq!((views[0].base_layer, views[0].layer_count), (2, 1));
        assert_eq!(views[1].status, "unknown_uav_format");
        assert_eq!(views[2].status, "ok");
        assert_eq!(views[2].backing, Some("storage"));
        assert_eq!(views[3].status, "storage_format_conflict");
        assert_eq!(views[4].status, "ok");
        assert_eq!(views[4].backing, Some("depth"));
        assert_eq!((views[4].base_layer, views[4].layer_count), (0, 6));
        assert_eq!(views[5].status, "ok");
        assert_eq!(views[5].backing, Some("storage"));
        assert_eq!((views[5].base_layer, views[5].layer_count), (1, 3));
        assert_eq!(views[6].status, "ok");
        assert_eq!(views[6].backing, Some("storage"));
        assert_eq!(views[7].status, "storage_format_conflict");
        assert_eq!(views[8].status, "ok");
        assert_eq!(views[8].backing, Some("storage"));

        let (r16_storage_id, r16_storage_fmt) =
            dual_r16.storage_for_aspect(TextureAspect::Depth).unwrap();
        assert_eq!(r16_storage_fmt, Format::R16Unorm);
        assert!(dual_r16.has_depth_srv.load(Ordering::Acquire));
        assert!(dual_r16.has_storage_srv_for_aspect(TextureAspect::Depth));
        let (r32_storage_id, r32_storage_fmt) =
            dual_r32.storage_for_aspect(TextureAspect::Depth).unwrap();
        assert_eq!(r32_storage_fmt, Format::R32Float);

        // Verify slot 2 did NOT silently overwrite slot 2's descriptor (still Empty).
        {
            let slots = srv_heap.state.entry.slots.read().unwrap();
            assert!(matches!(slots[2], CpuDescriptorSlot::Empty));
        }

        // 5. Coherence round-trip on slice 2: ClearDSV -> Barrier(UAV) -> ClearUAV -> Barrier(DSV)
        //    -> Barrier(SRV) -> Barrier(UAV) + UAV barrier.
        host.ops().barriers.clear();
        host.ops().copies.clear();
        let clear_val = [0.5f32, 0.0, 0.0, 0.0];
        let b_to_uav = D3D12_RESOURCE_BARRIER::transition(
            r16_res_ptr,
            2,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let b_to_dsv = D3D12_RESOURCE_BARRIER::transition(
            r16_res_ptr,
            2,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        let b_to_srv = D3D12_RESOURCE_BARRIER::transition(
            r16_res_ptr,
            2,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        let b_uav_only = D3D12_RESOURCE_BARRIER::uav(r16_res_ptr);

        let xbox_vtbl = unsafe {
            &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl)
        };
        let (_, sync_ops) = with_captured_depth_uav_sync_ops(|| unsafe {
            (xbox_vtbl.clear_depth_stencil_view)(
                list_ptr,
                dsv_cpu0,
                1,
                1.0,
                0,
                0,
                std::ptr::null(),
            );
            (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_uav);
            (xbox_vtbl.clear_unordered_access_view_float)(
                list_ptr,
                crate::types::D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: srv_gpu0.ptr + srv_inc as u64,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_cpu0.ptr + srv_inc,
                },
                r16_res_ptr,
                &clear_val,
                0,
                std::ptr::null(),
            );
            (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_dsv);
            (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_to_srv);
            (xbox_vtbl.resource_barrier)(list_ptr, 1, &b_uav_only);
        });

        {
            let ops = host.ops();
            assert_eq!(
                ops.copies.len(),
                3,
                "expected d->s, s->d, d->s copies: {:?}",
                ops.copies
            );
            assert_eq!(ops.copies[0].src.texture, dual_r16.depth_id);
            assert_eq!(ops.copies[0].dst.texture, r16_storage_id);
            assert_eq!(ops.copies[0].src.subresource.base_layer, 2);
            assert_eq!(ops.copies[1].src.texture, r16_storage_id);
            assert_eq!(ops.copies[1].dst.texture, dual_r16.depth_id);
            assert_eq!(ops.copies[1].src.subresource.base_layer, 2);
            assert_eq!(ops.copies[2].src.texture, dual_r16.depth_id);
            assert_eq!(ops.copies[2].dst.texture, r16_storage_id);
            assert_eq!(ops.copies[2].src.subresource.base_layer, 2);

            // ClearDSV targeted depth_id view, ClearUAV targeted storage_id (NOT depth_id).
            assert_eq!(ops.clear_depths.len(), 1);
            assert_eq!(ops.clear_colors.len(), 1);
            assert_eq!(ops.clear_colors[0].0, r16_storage_id);

            // UAV barrier targeted storage_id ONLY, never depth_id.
            let uav_barriers: Vec<_> = ops
                .barriers
                .iter()
                .filter(|b| {
                    matches!(b.target, BarrierTarget::Texture { .. })
                        && b.before == ResourceState::UnorderedAccess
                        && b.after == ResourceState::UnorderedAccess
                })
                .collect();
            assert!(!uav_barriers.is_empty());
            for b in uav_barriers {
                if let BarrierTarget::Texture { texture, .. } = b.target {
                    assert_eq!(texture, r16_storage_id);
                    assert_ne!(texture, dual_r16.depth_id);
                }
            }
        }
        assert!(sync_ops.iter().any(|s| s.sync_dir == "depth_to_storage"));
        assert!(sync_ops.iter().any(|s| s.sync_dir == "storage_to_depth"));
        assert_eq!(
            dual_r16.coherence.lock().unwrap()[2].depth_plane.dirty,
            DirtyState::Clean
        );
        // Untouched slice 0 remained Clean throughout.
        assert_eq!(
            dual_r16.coherence.lock().unwrap()[0].depth_plane.dirty,
            DirtyState::Clean
        );

        // 6. CopyTextureRegion decodes subresource index (mip 1, layer 3 -> index 1 + 3 * 2 = 7).
        host.ops().copies.clear();
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r32_res_ptr, 7);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(r32_res_ptr, 5);
        unsafe {
            (xbox_vtbl.copy_texture_region)(
                list_ptr,
                &dst_loc,
                0,
                0,
                0,
                &src_loc,
                std::ptr::null(),
            );
        }
        {
            let ops = host.ops();
            let copy = ops.copies.last().unwrap();
            assert_eq!(
                (
                    copy.src.subresource.base_mip,
                    copy.src.subresource.base_layer
                ),
                (1, 3)
            );
            assert_eq!(
                (
                    copy.dst.subresource.base_mip,
                    copy.dst.subresource.base_layer
                ),
                (1, 2)
            );
            assert_eq!((copy.extent.width, copy.extent.height), (384, 384));
        }

        // 7. Initial layout clamping: UNORDERED_ACCESS (3) and RENDER_TARGET (2) clamp the
        //    primary depth backing to Common, preserve GetDesc verbatim, keep DualDepthUavState
        //    tracked state in sync, and emit valid barriers (never before = UnorderedAccess).
        {
            use crate::types::{
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            };
            use gantry_host_api::command::BarrierTarget;

            let va_uav = 0x5100_0000u64;
            let mut r16_uav_init_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    dev_xbox_create_placed_resource_x(
                        xbox_this,
                        va_uav as usize,
                        &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                        0,
                        &IID_ID3D12RESOURCE as *const GUID as usize,
                        &mut r16_uav_init_ptr as *mut *mut c_void as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                S_OK
            );
            let r16_uav_res = unsafe { ID3D12Resource::from_raw(r16_uav_init_ptr) }.unwrap();
            let mut got_uav_desc = D3D12_RESOURCE_DESC::default();
            unsafe {
                ((*r16_uav_res.vtbl).get_desc)(
                    r16_uav_init_ptr,
                    &mut got_uav_desc as *mut D3D12_RESOURCE_DESC as *mut c_void,
                );
            }
            assert_eq!(got_uav_desc, r16_dual_desc);
            let dual_uav = r16_uav_res.state.inner.dual_depth_uav.clone().unwrap();
            let uav_primary = host.texture_desc(dual_uav.depth_id).unwrap();
            assert_eq!(uav_primary.format, Format::D16Unorm);
            assert_eq!(uav_primary.initial_state, ResourceState::Common);
            assert!(!uav_primary.usage.unordered_access);
            for sub in dual_uav.coherence.lock().unwrap().iter() {
                assert_eq!(sub.depth_plane.dirty, DirtyState::Clean);
                assert_eq!(sub.stencil_plane.dirty, DirtyState::Clean);
                assert_eq!(sub.depth_state, ResourceState::Common);
                assert_eq!(sub.depth_plane.storage_state, ResourceState::Common);
                assert_eq!(sub.stencil_plane.storage_state, ResourceState::Common);
            }

            // Barrier UNORDERED_ACCESS -> DEPTH_WRITE on depth_id must start from Common.
            host.ops().barriers.clear();
            let b_uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
                r16_uav_init_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            );
            unsafe {
                ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_to_dw);
            }
            {
                let barriers = &host.ops().barriers;
                assert_eq!(barriers.len(), 6);
                for b in barriers {
                    assert!(matches!(
                        b.target,
                        BarrierTarget::Texture { texture, .. } if texture == dual_uav.depth_id
                    ));
                    assert_eq!(b.before, ResourceState::Common);
                    assert_eq!(b.after, ResourceState::DepthStencilWrite);
                }
            }

            // Fresh R32_TYPELESS dual resource created in UNORDERED_ACCESS: transition directly
            // UNORDERED_ACCESS -> SHADER_RESOURCE must also start from Common.
            let va_uav_r32 = 0x5200_0000u64;
            let mut r32_uav_init_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    dev_xbox_create_placed_resource_x(
                        xbox_this,
                        va_uav_r32 as usize,
                        &r32_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as usize,
                        0,
                        &IID_ID3D12RESOURCE as *const GUID as usize,
                        &mut r32_uav_init_ptr as *mut *mut c_void as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                S_OK
            );
            let r32_uav_res = unsafe { ID3D12Resource::from_raw(r32_uav_init_ptr) }.unwrap();
            let dual_uav_r32 = r32_uav_res.state.inner.dual_depth_uav.clone().unwrap();
            assert_eq!(
                host.texture_desc(dual_uav_r32.depth_id)
                    .unwrap()
                    .initial_state,
                ResourceState::Common
            );
            host.ops().barriers.clear();
            let b_uav_to_sr = D3D12_RESOURCE_BARRIER::transition(
                r32_uav_init_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            unsafe {
                ((*list.vtbl).resource_barrier)(list_ptr, 1, &b_uav_to_sr);
            }
            {
                let barriers = &host.ops().barriers;
                assert_eq!(barriers.len(), 12);
                for b in barriers {
                    assert!(matches!(
                        b.target,
                        BarrierTarget::Texture { texture, .. } if texture == dual_uav_r32.depth_id
                    ));
                    assert_eq!(b.before, ResourceState::Common);
                    assert_eq!(b.after, ResourceState::ShaderResource);
                }
            }

            // Storage companion created lazily must start in Common.
            let (sid, _) = dual_uav.ensure_storage(&*host, Format::R16Unorm).unwrap();
            assert_eq!(
                host.texture_desc(sid).unwrap().initial_state,
                ResourceState::Common
            );

            // RENDER_TARGET layout is also clamped to Common; DEPTH_STENCIL_WRITE is preserved.
            let mut r16_rt_init_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    dev_xbox_create_placed_resource_x(
                        xbox_this,
                        0x5300_0000usize,
                        &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                        D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                        0,
                        &IID_ID3D12RESOURCE as *const GUID as usize,
                        &mut r16_rt_init_ptr as *mut *mut c_void as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                S_OK
            );
            let r16_rt_res = unsafe { ID3D12Resource::from_raw(r16_rt_init_ptr) }.unwrap();
            let dual_rt = r16_rt_res.state.inner.dual_depth_uav.clone().unwrap();
            assert_eq!(
                host.texture_desc(dual_rt.depth_id).unwrap().initial_state,
                ResourceState::Common
            );
            let mut r16_dw_init_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    dev_xbox_create_placed_resource_x(
                        xbox_this,
                        0x5400_0000usize,
                        &r16_dual_desc as *const D3D12_RESOURCE_DESC as usize,
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
                        0,
                        &IID_ID3D12RESOURCE as *const GUID as usize,
                        &mut r16_dw_init_ptr as *mut *mut c_void as usize,
                        0,
                        0,
                        0,
                        0,
                    )
                },
                S_OK
            );
            let r16_dw_res = unsafe { ID3D12Resource::from_raw(r16_dw_init_ptr) }.unwrap();
            let dual_dw = r16_dw_res.state.inner.dual_depth_uav.clone().unwrap();
            assert_eq!(
                host.texture_desc(dual_dw.depth_id).unwrap().initial_state,
                ResourceState::DepthStencilWrite
            );
            assert_eq!(
                dual_dw.coherence.lock().unwrap()[0].depth_state,
                ResourceState::DepthStencilWrite
            );

            let release_extra = |ptr: *mut c_void| unsafe {
                let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
                ((*vtbl).release)(ptr);
            };
            release_extra(r16_dw_init_ptr);
            release_extra(r16_rt_init_ptr);
            release_extra(r32_uav_init_ptr);
            release_extra(r16_uav_init_ptr);
        }

        // 8. Drop cleanup: releasing r32_res pops LIFO VA back to r16_res, removes registry entry,
        //    and destroys both storage companion and primary depth texture.
        let release_com = |ptr: *mut c_void| unsafe {
            let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        };
        release_com(r32_res_ptr);
        assert_eq!(
            xbox_dev
                .state
                .texture_addrs
                .resolve(va1)
                .unwrap()
                .texture_id,
            dual_r16.depth_id
        );
        assert!(
            !xbox_dev
                .state
                .dual_depth_uav_textures
                .read()
                .unwrap()
                .contains_key(&dual_r32.depth_id)
        );
        {
            let destroyed = &host.ops().destroyed_textures;
            assert!(destroyed.contains(&r32_storage_id));
            assert!(destroyed.contains(&dual_r32.depth_id));
        }

        release_com(r16_res_ptr);
        assert!(xbox_dev.state.texture_addrs.resolve(va1).is_none());
        assert!(
            xbox_dev
                .state
                .dual_depth_uav_textures
                .read()
                .unwrap()
                .is_empty()
        );
        {
            let destroyed = &host.ops().destroyed_textures;
            assert!(destroyed.contains(&r16_storage_id));
            assert!(destroyed.contains(&dual_r16.depth_id));
        }

        release_com(list_ptr);
        release_com(alloc_ptr);
        release_com(dsv_heap_ptr);
        release_com(srv_heap_ptr);
    }

    #[test]
    fn depth_stencil_plane_srv_aspect_selection_slot18_and_slot70() {
        use std::collections::HashMap as StdHashMap;
        use std::sync::Mutex as StdMutex;

        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, ClearColor, CommandListKind, DescriptorTable,
            DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc,
            RootConstants, RootDescriptor, SubmitDesc, TextureCopy, VertexBufferView,
        };
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
        };
        use gantry_host_api::resource::{SubresourceRange, TextureDesc as GTextureDesc};
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            CommandListId, ComputePipelineId, FenceId, GraphicsPipelineId, HeapId, SwapchainId,
        };

        use crate::com::IID_ID3D12RESOURCE;
        use crate::trace::with_captured_depth_uav_views;
        use crate::types::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COMMON,
            D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
            D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC,
        };

        struct SinglePlaneSrvHost {
            inner: MockHost,
            views: StdMutex<StdHashMap<TextureViewId, TextureViewDesc>>,
            written: StdMutex<Vec<(u32, TextureAspect, Format)>>,
        }

        impl SinglePlaneSrvHost {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    inner: MockHost::new(),
                    views: StdMutex::new(StdHashMap::new()),
                    written: StdMutex::new(Vec::new()),
                })
            }

            fn written(&self) -> Vec<(u32, TextureAspect, Format)> {
                self.written
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone()
            }

            fn clear_written(&self) {
                self.written
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clear();
            }
        }

        impl HostGpu for SinglePlaneSrvHost {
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
            fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                let id = self.inner.create_texture_view(desc)?;
                self.views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(id, *desc);
                Ok(id)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&view);
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
                // Mirror Gantry's write_image_slot contract: combined DepthStencil is rejected.
                for (i, desc) in descriptors.iter().enumerate() {
                    if let Descriptor::Texture(view_id) = desc {
                        let views = self.views.lock().unwrap_or_else(|p| p.into_inner());
                        let view_desc = views
                            .get(view_id)
                            .ok_or_else(|| GpuError::InvalidArgument("missing view".into()))?;
                        if view_desc.aspect == TextureAspect::DepthStencil {
                            return Err(GpuError::InvalidArgument(
                                "sampled image view cannot use combined DepthStencil aspect".into(),
                            ));
                        }
                        self.written
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .push((first + i as u32, view_desc.aspect, view_desc.format));
                    }
                }
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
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
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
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
            fn clear_color_texture(
                &self,
                list: CommandListId,
                texture: TextureId,
                subresource: SubresourceRange,
                color: ClearColor,
            ) -> GpuResult<()> {
                self.inner
                    .clear_color_texture(list, texture, subresource, color)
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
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
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
        }

        // Pure helper checks.
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, Format::D32FloatS8Uint),
            TextureAspect::Depth
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, Format::D32FloatS8Uint),
            TextureAspect::Stencil
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_UNKNOWN, Format::D32FloatS8Uint),
            TextureAspect::Depth
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, Format::D24UnormS8Uint),
            TextureAspect::Depth
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_X24_TYPELESS_G8_UINT, Format::D24UnormS8Uint),
            TextureAspect::Stencil
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_UNKNOWN, Format::D24UnormS8Uint),
            TextureAspect::Depth
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::D32FloatS8Uint),
            TextureAspect::Depth
        );
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::D32FloatS8Uint),
            TextureAspect::Stencil
        );
        assert_eq!(
            depth_stencil_plane_srv_format(
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                Format::D32FloatS8Uint
            ),
            Some(Format::D32FloatS8Uint)
        );
        assert_eq!(
            depth_stencil_plane_srv_format(
                DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                Format::D32FloatS8Uint
            ),
            Some(Format::D32FloatS8Uint)
        );
        assert_eq!(
            depth_stencil_plane_srv_format(
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                Format::D24UnormS8Uint
            ),
            None
        );
        assert_eq!(
            depth_stencil_plane_srv_format(
                DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                Format::D24UnormS8Uint
            ),
            None
        );

        let d16s8_tex_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 1024,
            height: 1024,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_D16_UNORM_S8_UINT,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };
        assert_eq!(
            dxgi_to_format(DXGI_FORMAT_D16_UNORM_S8_UINT),
            Some(Format::D32FloatS8Uint)
        );
        assert_eq!(
            dxgi_resource_to_format(
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ),
            Some(Format::D32FloatS8Uint)
        );
        for fmt in [
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
            DXGI_FORMAT_X16_TYPELESS_G8_UINT,
        ] {
            assert_eq!(dxgi_format_block_info(fmt), Some((1, 4)));
            assert_eq!(xbox_fallback_format_block_info(fmt), Some((1, 4)));
        }
        let (s1, s2) = format_support_for_dxgi(DXGI_FORMAT_D16_UNORM_S8_UINT);
        assert_ne!(s1 & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL, 0);
        assert_eq!(s2, 0);
        assert_eq!(
            format_support_for_dxgi(DXGI_FORMAT_D16_UNORM_S8_UINT),
            format_support_for_dxgi(DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
        );
        let d16s8_dual_desc = D3D12_RESOURCE_DESC {
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                | crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..d16s8_tex_desc
        };
        assert!(matches!(
            xbox_slot133_dual_depth_uav_desc(&d16s8_dual_desc, ResourceState::Undefined),
            Some(Ok(GantryResourceDesc::Texture(_, Format::D32FloatS8Uint)))
        ));
        assert_eq!(
            srv_aspect_for_format(DXGI_FORMAT_R32_FLOAT, Format::R32Float),
            TextureAspect::Color
        );

        let host = SinglePlaneSrvHost::new();
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device_with_callbacks_and_origin(
            dyn_host,
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let dev_ptr = dev.as_ptr() as *mut c_void;

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 32,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev_ptr,
                &heap_desc,
                &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let heap = unsafe { ID3D12DescriptorHeap::from_raw(heap_ptr) }.unwrap();
        let cpu0 = unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) };
        let inc = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_ptr,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        } as usize;

        let heap_props = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let make_tex_desc = |format: DXGI_FORMAT| D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };
        let make_srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };

        let r32g8_desc = make_tex_desc(DXGI_FORMAT_R32G8X24_TYPELESS);
        let r24g8_desc = make_tex_desc(DXGI_FORMAT_R24G8_TYPELESS);
        let mut r32g8_ptr: *mut c_void = std::ptr::null_mut();
        let mut r24g8_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &heap_props,
                    0,
                    &r32g8_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut r32g8_ptr,
                )
            },
            S_OK
        );
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_committed_resource)(
                    dev_ptr,
                    &heap_props,
                    0,
                    &r24g8_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut r24g8_ptr,
                )
            },
            S_OK
        );

        // Slot 18: R32G8X24_TYPELESS with 21 (Depth), 22 (Stencil), 0 (Depth default),
        // and R24G8_TYPELESS with 46 (Depth), 47 (Stencil), 0 (Depth default).
        let (_, slot18_views) = with_captured_depth_uav_views(|| unsafe {
            let slot18_cases = [
                (r32g8_ptr, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
                (r32g8_ptr, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
                (r32g8_ptr, DXGI_FORMAT_UNKNOWN),
                (r24g8_ptr, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
                (r24g8_ptr, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
                (r24g8_ptr, DXGI_FORMAT_UNKNOWN),
            ];
            for (slot, (res_ptr, view_fmt)) in slot18_cases.into_iter().enumerate() {
                let srv = make_srv_desc(view_fmt);
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_ptr,
                    &srv,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu0.ptr + inc * slot,
                    },
                );
            }
        });
        assert_eq!(slot18_views.len(), 6);
        for v in &slot18_views {
            assert_eq!(v.status, "ok", "unexpected slot 18 failure: {:?}", v);
        }
        assert_eq!(
            host.written(),
            vec![
                (0, TextureAspect::Depth, Format::D32FloatS8Uint),
                (1, TextureAspect::Stencil, Format::D32FloatS8Uint),
                (2, TextureAspect::Depth, Format::D32FloatS8Uint),
                (3, TextureAspect::Depth, Format::D24UnormS8Uint),
                (4, TextureAspect::Stencil, Format::D24UnormS8Uint),
                (5, TextureAspect::Depth, Format::D24UnormS8Uint),
            ]
        );

        // Slot 70 parity: CreateShaderResourceViewX for the same plane formats plus mismatched
        // plane rejection.
        host.clear_written();
        let make_srv_x = |guest_va: u64, format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            gpu_virtual_address: guest_va,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
            ..Default::default()
        };
        let va_r32g8 = 0x5000_0000u64;
        let va_r24g8 = 0x6000_0000u64;
        let (_, slot70_views) = with_captured_depth_uav_views(|| unsafe {
            let slot70_cases = [
                (
                    6,
                    &r32g8_desc,
                    va_r32g8,
                    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                ),
                (
                    7,
                    &r32g8_desc,
                    va_r32g8,
                    DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
                ),
                (8, &r32g8_desc, va_r32g8, DXGI_FORMAT_UNKNOWN),
                (9, &r24g8_desc, va_r24g8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
                (10, &r24g8_desc, va_r24g8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
                (11, &r24g8_desc, va_r24g8, DXGI_FORMAT_UNKNOWN),
                // Mismatched plane formats must be rejected with unsupported_format.
                (12, &r32g8_desc, va_r32g8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
                (
                    13,
                    &r24g8_desc,
                    va_r24g8,
                    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                ),
            ];
            for (slot, rd, va, view_fmt) in slot70_cases {
                let srv_x = make_srv_x(va, view_fmt);
                let hr = dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                assert_eq!(hr, S_OK);
            }
        });
        assert_eq!(slot70_views.len(), 8);
        for v in &slot70_views[..6] {
            assert_eq!(v.status, "ok", "unexpected slot 70 failure: {:?}", v);
        }
        assert_eq!(slot70_views[6].status, "unsupported_format");
        assert_eq!(slot70_views[7].status, "unsupported_format");
        assert_eq!(
            host.written(),
            vec![
                (6, TextureAspect::Depth, Format::D32FloatS8Uint),
                (7, TextureAspect::Stencil, Format::D32FloatS8Uint),
                (8, TextureAspect::Depth, Format::D32FloatS8Uint),
                (9, TextureAspect::Depth, Format::D24UnormS8Uint),
                (10, TextureAspect::Stencil, Format::D24UnormS8Uint),
                (11, TextureAspect::Depth, Format::D24UnormS8Uint),
            ]
        );

        // Non-dual D16Unorm / D32Float depth SRV aliasing: R16_UNORM (56), R32_FLOAT (41), and
        // UNKNOWN (0) must map to the depth backing format with TextureAspect::Depth in both
        // slot 18 and slot 70.
        use crate::types::DXGI_FORMAT_R16_UNORM;
        let r16_ds_desc = make_tex_desc(DXGI_FORMAT_R16_TYPELESS);
        let r32_ds_desc = make_tex_desc(DXGI_FORMAT_R32_TYPELESS);
        let mut r16_ds_ptr: *mut c_void = std::ptr::null_mut();
        let mut r32_ds_ptr: *mut c_void = std::ptr::null_mut();
        for (desc, out) in [
            (&r16_ds_desc, &mut r16_ds_ptr),
            (&r32_ds_desc, &mut r32_ds_ptr),
        ] {
            assert_eq!(
                unsafe {
                    ((*dev.vtbl).create_committed_resource)(
                        dev_ptr,
                        &heap_props,
                        0,
                        desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        out,
                    )
                },
                S_OK
            );
        }
        let r16_ds_res = unsafe { ID3D12Resource::from_raw(r16_ds_ptr) }.unwrap();
        let r32_ds_res = unsafe { ID3D12Resource::from_raw(r32_ds_ptr) }.unwrap();
        let (r16_ds_id, r16_ds_fmt) = match r16_ds_res.state.inner.handle {
            ResourceHandle::Texture { id, format } => (id, format),
            _ => panic!("expected texture"),
        };
        let (r32_ds_id, r32_ds_fmt) = match r32_ds_res.state.inner.handle {
            ResourceHandle::Texture { id, format } => (id, format),
            _ => panic!("expected texture"),
        };
        assert_eq!(r16_ds_fmt, Format::D16Unorm);
        assert_eq!(r32_ds_fmt, Format::D32Float);
        let va_r16_ds = 0x7000_0000u64;
        let va_r32_ds = 0x8000_0000u64;
        for (va, id, fmt) in [
            (va_r16_ds, r16_ds_id, r16_ds_fmt),
            (va_r32_ds, r32_ds_id, r32_ds_fmt),
        ] {
            dev.state.texture_addrs.insert(
                va,
                TextureVaEntry {
                    texture_id: id,
                    format: fmt,
                    dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    width: 64,
                    height: 64,
                    depth_or_array: 1,
                    mip_levels: 1,
                },
            );
        }

        host.clear_written();
        let (_, non_dual_s18) = with_captured_depth_uav_views(|| unsafe {
            for (slot, res_ptr, view_fmt) in [
                (16, r16_ds_ptr, DXGI_FORMAT_R16_UNORM),
                (17, r16_ds_ptr, DXGI_FORMAT_UNKNOWN),
                (18, r32_ds_ptr, DXGI_FORMAT_R32_FLOAT),
                (19, r32_ds_ptr, DXGI_FORMAT_UNKNOWN),
            ] {
                let srv = make_srv_desc(view_fmt);
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_ptr,
                    &srv,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: cpu0.ptr + inc * slot,
                    },
                );
            }
        });
        assert_eq!(non_dual_s18.len(), 4);
        for v in &non_dual_s18 {
            assert_eq!(
                v.status, "ok",
                "unexpected non-dual slot 18 failure: {:?}",
                v
            );
        }
        assert_eq!(
            host.written(),
            vec![
                (16, TextureAspect::Depth, Format::D16Unorm),
                (17, TextureAspect::Depth, Format::D16Unorm),
                (18, TextureAspect::Depth, Format::D32Float),
                (19, TextureAspect::Depth, Format::D32Float),
            ]
        );

        host.clear_written();
        let (_, non_dual_s70) = with_captured_depth_uav_views(|| unsafe {
            for (slot, rd, va, view_fmt) in [
                (20, &r16_ds_desc, va_r16_ds, DXGI_FORMAT_R16_UNORM),
                (21, &r16_ds_desc, va_r16_ds, DXGI_FORMAT_UNKNOWN),
                (22, &r32_ds_desc, va_r32_ds, DXGI_FORMAT_R32_FLOAT),
                (23, &r32_ds_desc, va_r32_ds, DXGI_FORMAT_UNKNOWN),
            ] {
                let srv_x = make_srv_x(va, view_fmt);
                let hr = dev_xbox_create_shader_resource_view_x(
                    dev_ptr,
                    rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                    (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                );
                assert_eq!(hr, S_OK);
            }
        });
        assert_eq!(non_dual_s70.len(), 4);
        for v in &non_dual_s70 {
            assert_eq!(
                v.status, "ok",
                "unexpected non-dual slot 70 failure: {:?}",
                v
            );
        }
        assert_eq!(
            host.written(),
            vec![
                (20, TextureAspect::Depth, Format::D16Unorm),
                (21, TextureAspect::Depth, Format::D16Unorm),
                (22, TextureAspect::Depth, Format::D32Float),
                (23, TextureAspect::Depth, Format::D32Float),
            ]
        );

        let release_com = |ptr: *mut c_void| unsafe {
            let vtbl = *(ptr as *const *const crate::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        };

        // Xbox-extended DXGI_FORMAT_D16_UNORM_S8_UINT (118): slot 25 / slot 108 allocation info,
        // slot 133 creation, DSV creation (118 and UNKNOWN), and slot 18 / slot 70 plane SRVs
        // (119 Depth, 120 Stencil, UNKNOWN Depth, 118 Depth, plus mismatch rejection on R24G8).
        {
            use crate::types::{
                D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_DEPTH_STENCIL_VIEW_DESC,
                D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_RESOURCE_ALLOCATION_INFO,
                D3D12_RESOURCE_ALLOCATION_INFO1,
            };

            // Slot 25 GetResourceAllocationInfo.
            let mut alloc_s25 = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let s25_ret = unsafe {
                ((*dev.vtbl).get_resource_allocation_info)(
                    dev_ptr,
                    &mut alloc_s25 as *mut D3D12_RESOURCE_ALLOCATION_INFO as *mut c_void,
                    0,
                    1,
                    &d16s8_tex_desc,
                )
            };
            assert!(!s25_ret.is_null());
            assert_ne!(alloc_s25.size_in_bytes, u64::MAX);
            assert_eq!(alloc_s25.size_in_bytes, 1024 * 1024 * 4);
            assert_eq!(alloc_s25.alignment, 65536);

            // Slot 108 Xbox GetResourceAllocationInfo1.
            let mut alloc_s108 = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let mut info1 = D3D12_RESOURCE_ALLOCATION_INFO1::default();
            let s108_ret = unsafe {
                dev_xbox_get_resource_allocation_info1(
                    dev_ptr,
                    &mut alloc_s108 as *mut D3D12_RESOURCE_ALLOCATION_INFO as *mut c_void,
                    0,
                    1,
                    &d16s8_tex_desc,
                    &mut info1,
                )
            };
            assert!(!s108_ret.is_null());
            assert_ne!(alloc_s108.size_in_bytes, u64::MAX);
            assert_eq!(alloc_s108.size_in_bytes, 1024 * 1024 * 4);
            assert_eq!(alloc_s108.alignment, 65536);
            assert_eq!(info1.size_in_bytes, 1024 * 1024 * 4);
            assert_eq!(info1.alignment, 65536);

            // Slot 133 XboxCreatePlacedResourceX.
            let mut d16s8_ptr: *mut c_void = std::ptr::null_mut();
            let va_d16s8 = 0x7000_0000usize;
            let hr = unsafe {
                dev_xbox_create_placed_resource_x(
                    dev_ptr,
                    va_d16s8,
                    &d16s8_tex_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut d16s8_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            assert!(!d16s8_ptr.is_null());
            let d16s8_res = unsafe { ID3D12Resource::from_raw(d16s8_ptr) }.unwrap();
            assert_eq!(
                d16s8_res.state.inner.desc.format,
                DXGI_FORMAT_D16_UNORM_S8_UINT
            );
            match d16s8_res.state.inner.handle {
                ResourceHandle::Texture { id, format } => {
                    assert_eq!(format, Format::D32FloatS8Uint);
                    assert_eq!(
                        host.inner.texture_desc(id).unwrap().format,
                        Format::D32FloatS8Uint
                    );
                }
                _ => panic!("expected texture resource"),
            }

            // DSV creation with 118 and UNKNOWN.
            let dsv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                node_mask: 0,
            };
            let mut dsv_heap_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    ((*dev.vtbl).create_descriptor_heap)(
                        dev_ptr,
                        &dsv_heap_desc,
                        &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                        &mut dsv_heap_ptr,
                    )
                },
                S_OK
            );
            let dsv_heap = unsafe { ID3D12DescriptorHeap::from_raw(dsv_heap_ptr) }.unwrap();
            let dsv_cpu0 = unsafe { ((*dsv_heap.vtbl).get_cpu_handle)(dsv_heap_ptr) };
            let dsv_inc = unsafe {
                ((*dev.vtbl).get_descriptor_handle_increment_size)(
                    dev_ptr,
                    D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                )
            } as usize;
            let (_, dsv_traces) = with_captured_depth_uav_views(|| unsafe {
                for (slot, fmt) in [
                    (0usize, DXGI_FORMAT_D16_UNORM_S8_UINT),
                    (1usize, DXGI_FORMAT_UNKNOWN),
                ] {
                    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        format: fmt,
                        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                        flags: 0,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 0,
                    };
                    ((*dev.vtbl).create_depth_stencil_view)(
                        dev_ptr,
                        d16s8_ptr,
                        &dsv_desc,
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: dsv_cpu0.ptr + dsv_inc * slot,
                        },
                    );
                }
            });
            assert_eq!(dsv_traces.len(), 2);
            for v in &dsv_traces {
                assert_eq!(v.status, "ok", "unexpected DSV failure: {:?}", v);
                assert_eq!(v.resolved_fmt, "D32FloatS8Uint");
            }
            for slot in 0..2 {
                let h = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dsv_cpu0.ptr + dsv_inc * slot,
                };
                let resolved =
                    resolve_descriptor_destination(&dev, h, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
                        .expect("dsv slot");
                let slots = resolved
                    .entry
                    .slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                match slots[resolved.slot as usize] {
                    CpuDescriptorSlot::Dsv { view, .. } => {
                        let views = host.views.lock().unwrap_or_else(|p| p.into_inner());
                        let vd = views.get(&view).expect("dsv view desc");
                        assert_eq!(vd.format, Format::D32FloatS8Uint);
                        assert_eq!(vd.aspect, TextureAspect::DepthStencil);
                    }
                    _ => panic!("expected Dsv slot"),
                }
            }

            // Slot 18 SRVs: 119 (Depth), 120 (Stencil), UNKNOWN (Depth).
            host.clear_written();
            let (_, d16s8_s18) = with_captured_depth_uav_views(|| unsafe {
                for (slot, fmt) in [
                    (24usize, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
                    (25usize, DXGI_FORMAT_X16_TYPELESS_G8_UINT),
                    (26usize, DXGI_FORMAT_UNKNOWN),
                ] {
                    let srv = make_srv_desc(fmt);
                    ((*dev.vtbl).create_shader_resource_view)(
                        dev_ptr,
                        d16s8_ptr,
                        &srv,
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: cpu0.ptr + inc * slot,
                        },
                    );
                }
            });
            assert_eq!(d16s8_s18.len(), 3);
            for v in &d16s8_s18 {
                assert_eq!(v.status, "ok", "unexpected d16s8 slot 18 failure: {:?}", v);
            }
            assert_eq!(
                host.written(),
                vec![
                    (24, TextureAspect::Depth, Format::D32FloatS8Uint),
                    (25, TextureAspect::Stencil, Format::D32FloatS8Uint),
                    (26, TextureAspect::Depth, Format::D32FloatS8Uint),
                ]
            );

            // Slot 70 SRVs: 119 (Depth), 120 (Stencil), UNKNOWN (Depth), 118 (Depth),
            // plus mismatched 119/120 on R24G8 rejected with unsupported_format.
            host.clear_written();
            let (_, d16s8_s70) = with_captured_depth_uav_views(|| unsafe {
                for (slot, rd, va, fmt) in [
                    (
                        27usize,
                        &d16s8_tex_desc,
                        va_d16s8 as u64,
                        DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                    ),
                    (
                        28usize,
                        &d16s8_tex_desc,
                        va_d16s8 as u64,
                        DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                    ),
                    (
                        29usize,
                        &d16s8_tex_desc,
                        va_d16s8 as u64,
                        DXGI_FORMAT_UNKNOWN,
                    ),
                    (
                        30usize,
                        &d16s8_tex_desc,
                        va_d16s8 as u64,
                        DXGI_FORMAT_D16_UNORM_S8_UINT,
                    ),
                    (
                        31usize,
                        &r24g8_desc,
                        va_r24g8,
                        DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                    ),
                ] {
                    let srv_x = make_srv_x(va, fmt);
                    let hr = dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        (cpu0.ptr + inc * slot) as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    );
                    assert_eq!(hr, S_OK);
                }
            });
            assert_eq!(d16s8_s70.len(), 5);
            for v in &d16s8_s70[..4] {
                assert_eq!(v.status, "ok", "unexpected d16s8 slot 70 failure: {:?}", v);
            }
            assert_eq!(d16s8_s70[4].status, "unsupported_format");
            assert_eq!(
                host.written(),
                vec![
                    (27, TextureAspect::Depth, Format::D32FloatS8Uint),
                    (28, TextureAspect::Stencil, Format::D32FloatS8Uint),
                    (29, TextureAspect::Depth, Format::D32FloatS8Uint),
                    (30, TextureAspect::Depth, Format::D32FloatS8Uint),
                ]
            );

            release_com(d16s8_ptr);
            release_com(dsv_heap_ptr);
        }

        release_com(r16_ds_ptr);
        release_com(r32_ds_ptr);
        release_com(r32g8_ptr);
        release_com(r24g8_ptr);
        release_com(heap_ptr);
    }

    #[test]
    fn dual_depth_stencil_uav_routing_staging_sync_and_drop() {
        use std::sync::Mutex as StdMutex;

        use crate::com::IID_ID3D12RESOURCE;
        use crate::resource::DirtyState;
        use crate::trace::with_captured_depth_uav_views;
        use crate::types::{
            D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_SINT,
        };
        use gantry_host_api::command::{
            Barrier, BarrierTarget, BufferCopy, BufferTextureCopy, ClearColor, CommandListKind,
            DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView,
            RenderPassDesc, RootConstants, RootDescriptor, SubmitDesc, TextureCopy,
            VertexBufferView,
        };
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
        };
        use gantry_host_api::resource::SubresourceRange;
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };

        #[derive(Clone, Debug)]
        enum HostOp {
            Barrier(Barrier),
            CopyTexToBuf(BufferTextureCopy),
            CopyBufToTex(BufferTextureCopy),
            CopyTex,
        }

        #[derive(Default)]
        struct Recorded {
            created_buffers: Vec<(BufferId, BufferDesc)>,
            destroyed_buffers: Vec<BufferId>,
            destroyed_textures: Vec<TextureId>,
            created_views: Vec<(TextureViewId, TextureViewDesc)>,
            clear_colors: Vec<(TextureId, ClearColor)>,
            clear_ds_planes: Vec<(TextureViewId, Option<f32>, Option<u8>)>,
            ops: Vec<HostOp>,
        }

        struct StagedSyncHost {
            inner: MockHost,
            features: Features,
            rec: StdMutex<Recorded>,
        }

        impl StagedSyncHost {
            fn new() -> Arc<Self> {
                let inner = MockHost::new();
                let mut features = *inner.features();
                features.placed_resources = true;
                features.transfer_clears_and_resolve = true;
                features.selective_depth_stencil_clears = true;
                Arc::new(Self {
                    inner,
                    features,
                    rec: StdMutex::new(Recorded::default()),
                })
            }

            fn rec(&self) -> std::sync::MutexGuard<'_, Recorded> {
                self.rec.lock().unwrap_or_else(|p| p.into_inner())
            }
        }

        impl HostGpu for StagedSyncHost {
            fn adapter_info(&self) -> &AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                &self.features
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                let id = self.inner.create_buffer(desc)?;
                self.rec().created_buffers.push((id, *desc));
                Ok(id)
            }
            fn destroy_buffer(&self, buffer: BufferId) {
                self.rec().destroyed_buffers.push(buffer);
                self.inner.destroy_buffer(buffer);
            }
            fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(buffer)
            }
            fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
                self.inner.buffer_address(buffer)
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
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.rec().destroyed_textures.push(texture);
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(
                &self,
                texture: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                let id = self.inner.create_texture_view(desc)?;
                self.rec().created_views.push((id, *desc));
                Ok(id)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
            fn create_graphics_pipeline_ex(
                &self,
                desc: &GraphicsPipelineDescEx<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline_ex(desc)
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
                self.inner.barriers(list, barriers)?;
                for b in barriers {
                    self.rec().ops.push(HostOp::Barrier(*b));
                }
                Ok(())
            }
            fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(list, copy)?;
                self.rec().ops.push(HostOp::CopyTex);
                Ok(())
            }
            fn copy_buffer_to_texture(
                &self,
                _list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                let src_desc = self.inner.buffer_desc(copy.buffer)?;
                let dst_desc = self.inner.texture_desc(copy.texture.texture)?;
                assert!(src_desc.usage.copy_source);
                assert!(dst_desc.usage.copy_dest);
                self.rec().ops.push(HostOp::CopyBufToTex(*copy));
                Ok(())
            }
            fn copy_texture_to_buffer(
                &self,
                _list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                let src_desc = self.inner.texture_desc(copy.texture.texture)?;
                let dst_desc = self.inner.buffer_desc(copy.buffer)?;
                assert!(src_desc.usage.copy_source);
                assert!(dst_desc.usage.copy_dest);
                self.rec().ops.push(HostOp::CopyTexToBuf(*copy));
                Ok(())
            }
            fn clear_color_texture(
                &self,
                _list: CommandListId,
                texture: TextureId,
                _subresource: SubresourceRange,
                color: ClearColor,
            ) -> GpuResult<()> {
                let _ = self.inner.texture_desc(texture)?;
                self.rec().clear_colors.push((texture, color));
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
            fn clear_depth_stencil_planes(
                &self,
                _list: CommandListId,
                view: TextureViewId,
                depth: Option<f32>,
                stencil: Option<u8>,
            ) -> GpuResult<()> {
                self.rec().clear_ds_planes.push((view, depth, stencil));
                Ok(())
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
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissor)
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
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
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
        }

        // 1. Storage sync aspect matrix.
        for (depth, storage, expected) in [
            (
                Format::D16Unorm,
                Format::R16Unorm,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D16Unorm,
                Format::R16Uint,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D16Unorm,
                Format::R16Float,
                Some(TextureAspect::Depth),
            ),
            (Format::D16Unorm, Format::R32Float, None),
            (
                Format::D32Float,
                Format::R32Float,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D32Float,
                Format::R32Uint,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D32Float,
                Format::R32Sint,
                Some(TextureAspect::Depth),
            ),
            (Format::D32Float, Format::R16Unorm, None),
            (
                Format::D32FloatS8Uint,
                Format::R32Float,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D32FloatS8Uint,
                Format::R32Uint,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D32FloatS8Uint,
                Format::R32Sint,
                Some(TextureAspect::Depth),
            ),
            (
                Format::D32FloatS8Uint,
                Format::R8Uint,
                Some(TextureAspect::Stencil),
            ),
            (
                Format::D32FloatS8Uint,
                Format::R8Unorm,
                Some(TextureAspect::Stencil),
            ),
            (
                Format::D32FloatS8Uint,
                Format::R8Sint,
                Some(TextureAspect::Stencil),
            ),
            (Format::D32FloatS8Uint, Format::R16Unorm, None),
            (
                Format::D24UnormS8Uint,
                Format::R32Uint,
                Some(TextureAspect::Depth),
            ),
            (Format::D24UnormS8Uint, Format::R32Float, None),
            (
                Format::D24UnormS8Uint,
                Format::R8Uint,
                Some(TextureAspect::Stencil),
            ),
            (
                Format::D24UnormS8Uint,
                Format::R8Unorm,
                Some(TextureAspect::Stencil),
            ),
            (
                Format::D24UnormS8Uint,
                Format::R8Sint,
                Some(TextureAspect::Stencil),
            ),
        ] {
            assert_eq!(
                DualDepthUavState::storage_sync_aspect(depth, storage),
                expected,
                "aspect({depth:?}, {storage:?})"
            );
            assert_eq!(
                DualDepthUavState::compatible_storage_format(depth, storage),
                expected.is_some()
            );
        }

        let host = StagedSyncHost::new();
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let dev = create_device_with_callbacks_and_origin(
            dyn_host,
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let dev_ptr = dev.as_ptr() as *mut c_void;
        let release_com = |p: *mut c_void| unsafe {
            let vtbl = *(p as *const *const IUnknownVtbl);
            ((*vtbl).release)(p);
        };

        let make_heap = |ty: u32,
                         count: u32,
                         flags: u32|
         -> (*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE, usize) {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty,
                num_descriptors: count,
                flags,
                node_mask: 0,
            };
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_ptr,
                    &desc,
                    &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                    &mut ptr,
                )
            };
            assert_eq!(hr, S_OK);
            let heap = unsafe { ID3D12DescriptorHeap::from_raw(ptr) }.unwrap();
            let cpu0 = unsafe { ((*heap.vtbl).get_cpu_handle)(ptr) };
            let inc =
                unsafe { ((*dev.vtbl).get_descriptor_handle_increment_size)(dev_ptr, ty) } as usize;
            (ptr, cpu0, inc)
        };
        let (srv_heap, srv_cpu0, srv_inc) = make_heap(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            32,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let (dsv_heap, dsv_cpu0, dsv_inc) = make_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 8, 0);

        let dual_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
            | crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let make_dual = |va: u64,
                         fmt: DXGI_FORMAT,
                         w: u64,
                         h: u32,
                         layers: u16,
                         mips: u16|
         -> (*mut c_void, D3D12_RESOURCE_DESC) {
            let rd = D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: w,
                height: h,
                depth_or_array_size: layers,
                mip_levels: mips,
                format: fmt,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                flags: dual_flags,
            };
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                dev_xbox_create_placed_resource_x(
                    dev_ptr,
                    va as usize,
                    &rd as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            (ptr, rd)
        };

        let make_srv_x = |va: u64, fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: fmt,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 1u64 << 32,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
            gpu_virtual_address: va,
            ..Default::default()
        };
        let make_uav_x = |va: u64, fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: fmt,
            view_dimension: 4,
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            gpu_virtual_address: va,
            ..Default::default()
        };

        // 2. DSV (slot 21) + depth/stencil SRVs (slots 18 & 70) route to depth_id with ZERO
        //    storage or staging allocation.
        let va_d32s8_depth = 0x6000_0000u64;
        let (res_d32s8_depth, rd_d32s8_depth) =
            make_dual(va_d32s8_depth, DXGI_FORMAT_R32G8X24_TYPELESS, 16, 16, 2, 2);
        let dual_d32s8_depth = unsafe { ID3D12Resource::from_raw(res_d32s8_depth) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let va_d16s8_stencil = 0x6100_0000u64;
        let (res_d16s8_stencil, rd_d16s8_stencil) =
            make_dual(va_d16s8_stencil, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
        let dual_d16s8_stencil = unsafe { ID3D12Resource::from_raw(res_d16s8_stencil) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let va_d24s8 = 0x6200_0000u64;
        let (res_d24s8, rd_d24s8) = make_dual(va_d24s8, DXGI_FORMAT_R24G8_TYPELESS, 8, 8, 1, 1);
        let dual_d24s8 = unsafe { ID3D12Resource::from_raw(res_d24s8) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();

        let (_, dsv_views) = with_captured_depth_uav_views(|| {
            for (slot, res_ptr, fmt) in [
                (0usize, res_d32s8_depth, DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
                (1usize, res_d16s8_stencil, DXGI_FORMAT_D16_UNORM_S8_UINT),
                (2usize, res_d24s8, DXGI_FORMAT_D24_UNORM_S8_UINT),
            ] {
                let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    format: fmt,
                    view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    flags: 0,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                };
                unsafe {
                    ((*dev.vtbl).create_depth_stencil_view)(
                        dev_ptr,
                        res_ptr,
                        &dsv,
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: dsv_cpu0.ptr + dsv_inc * slot,
                        },
                    );
                }
            }
        });
        assert_eq!(dsv_views.len(), 3);
        for v in &dsv_views {
            assert_eq!(v.status, "ok");
            assert_eq!(v.backing, Some("depth"));
        }

        host.rec().created_views.clear();
        let (_, srv_views) = with_captured_depth_uav_views(|| {
            for (slot, res_ptr, fmt) in [
                (0usize, res_d32s8_depth, DXGI_FORMAT_UNKNOWN),
                (
                    1usize,
                    res_d32s8_depth,
                    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                ),
                (2usize, res_d32s8_depth, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
                (3usize, res_d16s8_stencil, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
                (4usize, res_d16s8_stencil, DXGI_FORMAT_X16_TYPELESS_G8_UINT),
                (5usize, res_d24s8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
                (6usize, res_d24s8, DXGI_FORMAT_X24_TYPELESS_G8_UINT),
            ] {
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    format: fmt,
                    view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    shader_4_component_mapping: 0x1688,
                    first_element_or_mip: 1u64 << 32,
                    num_elements_or_mips: 0,
                    structure_byte_stride: 0,
                };
                unsafe {
                    ((*dev.vtbl).create_shader_resource_view)(
                        dev_ptr,
                        res_ptr,
                        &srv,
                        D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: srv_cpu0.ptr + srv_inc * slot,
                        },
                    );
                }
            }
            for (slot, rd, va, fmt) in [
                (7usize, &rd_d32s8_depth, va_d32s8_depth, DXGI_FORMAT_UNKNOWN),
                (
                    8usize,
                    &rd_d32s8_depth,
                    va_d32s8_depth,
                    DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                ),
                (
                    9usize,
                    &rd_d32s8_depth,
                    va_d32s8_depth,
                    DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
                ),
                (
                    10usize,
                    &rd_d16s8_stencil,
                    va_d16s8_stencil,
                    DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
                ),
                (
                    11usize,
                    &rd_d16s8_stencil,
                    va_d16s8_stencil,
                    DXGI_FORMAT_X16_TYPELESS_G8_UINT,
                ),
                (
                    12usize,
                    &rd_d24s8,
                    va_d24s8,
                    DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
                ),
                (
                    13usize,
                    &rd_d24s8,
                    va_d24s8,
                    DXGI_FORMAT_X24_TYPELESS_G8_UINT,
                ),
            ] {
                let srv_x = make_srv_x(va, fmt);
                let hr = unsafe {
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        rd as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        (srv_cpu0.ptr + srv_inc * slot) as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    )
                };
                assert_eq!(hr, S_OK);
            }
        });
        assert_eq!(srv_views.len(), 14);
        for v in &srv_views {
            assert_eq!(v.status, "ok");
            assert_eq!(v.backing, Some("depth"));
        }
        assert!(!dual_d32s8_depth.has_any_storage());
        assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());
        assert!(!dual_d16s8_stencil.has_any_storage());
        assert!(dual_d16s8_stencil.staging_buffer.lock().unwrap().is_none());
        assert!(!dual_d24s8.has_any_storage());
        assert!(dual_d24s8.staging_buffer.lock().unwrap().is_none());
        let expected_aspects = [
            TextureAspect::Depth,
            TextureAspect::Depth,
            TextureAspect::Stencil,
            TextureAspect::Depth,
            TextureAspect::Stencil,
            TextureAspect::Depth,
            TextureAspect::Stencil,
        ];
        {
            let created = &host.rec().created_views;
            assert_eq!(created.len(), 14);
            for (i, (_, vd)) in created.iter().enumerate() {
                assert_eq!(vd.aspect, expected_aspects[i % 7], "srv view {i}");
            }
        }

        // 3. UAV routing on slots 19 & 71 (alias mapping + UNKNOWN before/after lock).
        let (_, uav_views) = with_captured_depth_uav_views(|| {
            let uav_unknown = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };
            unsafe {
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d32s8_depth,
                    std::ptr::null_mut(),
                    &uav_unknown,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 14,
                    },
                );
            }
            let uav_unknown_x = make_uav_x(va_d32s8_depth, DXGI_FORMAT_UNKNOWN);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_unknown_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 15,
                    },
                );
            }
            // Slot 19: R32_FLOAT_X8X24_TYPELESS -> R32Float on D32FloatS8Uint.
            let uav_d32_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };
            unsafe {
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d32s8_depth,
                    std::ptr::null_mut(),
                    &uav_d32_alias,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 16,
                    },
                );
            }
            // Slot 71: UNKNOWN after lock resolves to R32Float.
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_unknown_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 17,
                    },
                );
            }
            // Slot 71: X16_TYPELESS_G8_UINT -> R8Uint on D32FloatS8Uint.
            let uav_d16s8_stencil_alias =
                make_uav_x(va_d16s8_stencil, DXGI_FORMAT_X16_TYPELESS_G8_UINT);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d16s8_stencil as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_d16s8_stencil_alias as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X
                        as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 18,
                    },
                );
            }
            // Slot 19: X24_TYPELESS_G8_UINT -> R8Uint on D24UnormS8Uint.
            let uav_d24_stencil_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_X24_TYPELESS_G8_UINT,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };
            unsafe {
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d24s8,
                    std::ptr::null_mut(),
                    &uav_d24_stencil_alias,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 19,
                    },
                );
            }
            // Slot 71: different plane (depth R32_UINT alongside stencil R8_UINT) on D24UnormS8Uint succeeds!
            let uav_d24_depth_coexist = make_uav_x(va_d24s8, DXGI_FORMAT_R32_UINT);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d24s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_d24_depth_coexist as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X
                        as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 20,
                    },
                );
            }
            // Slot 71: SAME-plane conflict on locked D32FloatS8Uint depth plane (R32Uint vs R32Float) fails.
            let uav_depth_conflict = make_uav_x(va_d32s8_depth, DXGI_FORMAT_R32_UINT);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d32s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_depth_conflict as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 23,
                    },
                );
            }
            // Slot 71: SAME-plane conflict on locked D24UnormS8Uint stencil plane (R8Sint vs R8Uint) fails.
            let uav_stencil_conflict = make_uav_x(va_d24s8, crate::types::DXGI_FORMAT_R8_SINT);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d24s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_stencil_conflict as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X
                        as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 24,
                    },
                );
            }
        });
        assert_eq!(uav_views.len(), 9);
        assert_eq!(uav_views[0].status, "unknown_uav_format");
        assert_eq!(uav_views[1].status, "unknown_uav_format");
        assert_eq!(uav_views[2].status, "ok");
        assert_eq!(uav_views[2].resolved_fmt, "R32Float");
        assert_eq!(uav_views[3].status, "ok");
        assert_eq!(uav_views[3].resolved_fmt, "R32Float");
        assert_eq!(uav_views[4].status, "ok");
        assert_eq!(uav_views[4].resolved_fmt, "R8Uint");
        assert_eq!(uav_views[5].status, "ok");
        assert_eq!(uav_views[5].resolved_fmt, "R8Uint");
        assert_eq!(uav_views[6].status, "ok");
        assert_eq!(uav_views[6].resolved_fmt, "R32Uint");
        assert_eq!(uav_views[7].status, "storage_format_conflict");
        assert_eq!(uav_views[8].status, "storage_format_conflict");
        assert_eq!(
            resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_R16_UNORM_X8_TYPELESS),
            Ok(Format::R32Float)
        );
        assert_eq!(
            resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
            Ok(Format::R8Uint)
        );
        assert_eq!(
            resolve_dual_uav_storage_format(&dual_d32s8_depth, DXGI_FORMAT_R32_SINT),
            Ok(Format::R32Sint)
        );
        assert_eq!(
            resolve_dual_uav_storage_format(&dual_d16s8_stencil, DXGI_FORMAT_R8_UINT),
            Ok(Format::R8Uint)
        );
        assert_eq!(
            resolve_dual_uav_storage_format(&dual_d24s8, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
            Ok(Format::R32Uint)
        );
        // Slot 19 & slot 71: R24_UNORM_X8_TYPELESS -> R32Uint on D24UnormS8Uint.
        let va_d24s8_depth = 0x6300_0000u64;
        let (res_d24s8_depth, rd_d24s8_depth) =
            make_dual(va_d24s8_depth, DXGI_FORMAT_D24_UNORM_S8_UINT, 8, 8, 1, 1);
        let dual_d24s8_depth = unsafe { ID3D12Resource::from_raw(res_d24s8_depth) }
            .unwrap()
            .state
            .inner
            .dual_depth_uav
            .clone()
            .unwrap();
        let (_, d24_depth_uavs) = with_captured_depth_uav_views(|| {
            let uav_d24_depth_alias = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };
            unsafe {
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d24s8_depth,
                    std::ptr::null_mut(),
                    &uav_d24_depth_alias,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 21,
                    },
                );
            }
            let uav_d24_depth_alias_x =
                make_uav_x(va_d24s8_depth, DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
            unsafe {
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d24s8_depth as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_d24_depth_alias_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X
                        as *mut c_void,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu0.ptr + srv_inc * 22,
                    },
                );
            }
        });
        assert_eq!(d24_depth_uavs.len(), 2);
        assert_eq!(d24_depth_uavs[0].status, "ok");
        assert_eq!(d24_depth_uavs[0].resolved_fmt, "R32Uint");
        assert_eq!(d24_depth_uavs[1].status, "ok");
        assert_eq!(d24_depth_uavs[1].resolved_fmt, "R32Uint");
        assert_eq!(
            dual_d24s8_depth
                .storage_for_aspect(TextureAspect::Depth)
                .map(|(_, f)| f),
            Some(Format::R32Uint)
        );
        assert!(dual_d24s8_depth.staging_buffer.lock().unwrap().is_none());
        release_com(res_d24s8_depth);
        // Staging buffer stays unallocated until first dirty sync.
        assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());
        assert!(dual_d16s8_stencil.staging_buffer.lock().unwrap().is_none());
        assert!(dual_d24s8.staging_buffer.lock().unwrap().is_none());

        let (d32s8_storage_id, _) = dual_d32s8_depth
            .storage_for_aspect(TextureAspect::Depth)
            .unwrap();
        let (d16s8_storage_id, _) = dual_d16s8_stencil
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        let (d24s8_storage_id, _) = dual_d24s8
            .storage_for_aspect(TextureAspect::Stencil)
            .unwrap();
        let (d24s8_depth_storage_id, _) =
            dual_d24s8.storage_for_aspect(TextureAspect::Depth).unwrap();
        assert_ne!(d24s8_storage_id, d24s8_depth_storage_id);

        // 4. Bidirectional staging-buffer sync + replay + drop cleanup.
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_allocator)(
                    dev_ptr,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        let mut list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_command_list)(
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut list_ptr,
                )
            },
            S_OK
        );
        let list =
            unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();

        // Clean transition must NOT allocate staging buffer.
        let clean_b = D3D12_RESOURCE_BARRIER::transition(
            res_d32s8_depth,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &clean_b) };
        assert!(dual_d32s8_depth.staging_buffer.lock().unwrap().is_none());

        // Depth-dirty -> storage (D32FloatS8Uint, Depth aspect, 16x16x4 = 1024 bytes).
        host.rec().ops.clear();
        host.rec().created_buffers.clear();
        {
            let mut coh = dual_d32s8_depth.coherence.lock().unwrap();
            coh[0].depth_plane.dirty = DirtyState::DepthDirty;
            coh[0].depth_state = ResourceState::DepthStencilWrite;
            coh[0].depth_plane.storage_state = ResourceState::Common;
        }
        let dw_to_uav = D3D12_RESOURCE_BARRIER::transition(
            res_d32s8_depth,
            0,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &dw_to_uav) };
        let staging_depth_id = dual_d32s8_depth.staging_buffer.lock().unwrap().unwrap();
        {
            let rec = host.rec();
            assert_eq!(rec.created_buffers.len(), 1);
            assert_eq!(rec.created_buffers[0].0, staging_depth_id);
            assert_eq!(rec.created_buffers[0].1.size, 16 * 16 * 4);
            assert_eq!(rec.created_buffers[0].1.memory, MemoryClass::Device);
            assert!(rec.created_buffers[0].1.usage.copy_source);
            assert!(rec.created_buffers[0].1.usage.copy_dest);
            assert_eq!(
                rec.created_buffers[0].1.initial_state,
                ResourceState::Common
            );
            assert!(!rec.ops.iter().any(|op| matches!(op, HostOp::CopyTex)));
            // Verify texture pre-barrier uses DepthStencil on depth_id and Color on storage_id.
            assert!(matches!(
                rec.ops[0],
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Texture { texture, subresource },
                    before: ResourceState::DepthStencilWrite,
                    after: ResourceState::CopySource,
                }) if texture == dual_d32s8_depth.depth_id && subresource.aspect == TextureAspect::DepthStencil
            ));
            assert!(matches!(
                rec.ops[1],
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Texture { texture, subresource },
                    before: ResourceState::Common,
                    after: ResourceState::CopyDest,
                }) if texture == d32s8_storage_id && subresource.aspect == TextureAspect::Color
            ));
            // Verify staging buffer sequence: Common->CopyDest, CopyTexToBuf, CopyDest->CopySource, CopyBufToTex, CopySource->Common.
            assert!(matches!(
                rec.ops[2],
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Buffer(buffer),
                    before: ResourceState::Common,
                    after: ResourceState::CopyDest,
                }) if buffer == staging_depth_id
            ));
            assert!(matches!(
                rec.ops[3],
                HostOp::CopyTexToBuf(c) if c.buffer == staging_depth_id
                    && c.texture.texture == dual_d32s8_depth.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Depth
                    && c.row_pitch == 16 * 4
                    && c.slice_pitch == 16 * 16 * 4
            ));
            assert!(matches!(
                rec.ops[4],
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Buffer(buffer),
                    before: ResourceState::CopyDest,
                    after: ResourceState::CopySource,
                }) if buffer == staging_depth_id
            ));
            assert!(matches!(
                rec.ops[5],
                HostOp::CopyBufToTex(c) if c.buffer == staging_depth_id
                    && c.texture.texture == d32s8_storage_id
                    && c.texture.subresource.aspect == TextureAspect::Color
                    && c.row_pitch == 16 * 4
                    && c.slice_pitch == 16 * 16 * 4
            ));
            assert!(matches!(
                rec.ops[6],
                HostOp::Barrier(Barrier {
                    target: BarrierTarget::Buffer(buffer),
                    before: ResourceState::CopySource,
                    after: ResourceState::Common,
                }) if buffer == staging_depth_id
            ));
        }

        // Storage-dirty -> depth (D16_UNORM_S8_UINT, Stencil aspect, staging sized for max plane = 8x8x4 = 256 bytes).
        host.rec().ops.clear();
        host.rec().created_buffers.clear();
        {
            let mut coh = dual_d16s8_stencil.coherence.lock().unwrap();
            coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
            coh[0].depth_state = ResourceState::Common;
            coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
        }
        let uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
            res_d16s8_stencil,
            0,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &uav_to_dw) };
        let staging_stencil_id = dual_d16s8_stencil.staging_buffer.lock().unwrap().unwrap();
        {
            let rec = host.rec();
            assert_eq!(rec.created_buffers.len(), 1);
            assert_eq!(rec.created_buffers[0].1.size, 8 * 8 * 4);
            assert!(matches!(
                rec.ops[3],
                HostOp::CopyTexToBuf(c) if c.buffer == staging_stencil_id
                    && c.texture.texture == d16s8_storage_id
                    && c.texture.subresource.aspect == TextureAspect::Color
                    && c.row_pitch == 8
                    && c.slice_pitch == 64
            ));
            assert!(matches!(
                rec.ops[5],
                HostOp::CopyBufToTex(c) if c.buffer == staging_stencil_id
                    && c.texture.texture == dual_d16s8_stencil.depth_id
                    && c.texture.subresource.aspect == TextureAspect::Stencil
                    && c.row_pitch == 8
                    && c.slice_pitch == 64
            ));
        }

        // Verify command-list replay reproduces both staging copy sequences
        // (CopyTextureToBuffer + CopyBufferToTexture + staging buffer barriers).
        assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
        host.rec().ops.clear();
        let replayed = list
            .state
            .materialize_replay_segments()
            .expect("replay staged dual sync");
        assert!(!replayed.is_empty());
        {
            let rec = host.rec();
            let replay_to_buf = rec
                .ops
                .iter()
                .filter(|op| matches!(op, HostOp::CopyTexToBuf(_)))
                .count();
            let replay_to_tex = rec
                .ops
                .iter()
                .filter(|op| matches!(op, HostOp::CopyBufToTex(_)))
                .count();
            assert_eq!(replay_to_buf, 2);
            assert_eq!(replay_to_tex, 2);
        }
        for cmd_id in replayed {
            host.destroy_command_list(cmd_id);
        }

        // Drop destroys depth_id, storage_id, and staging_buffer.
        release_com(res_d32s8_depth);
        release_com(res_d16s8_stencil);
        release_com(res_d24s8);
        {
            let rec = host.rec();
            assert!(rec.destroyed_textures.contains(&dual_d32s8_depth.depth_id));
            assert!(rec.destroyed_textures.contains(&d32s8_storage_id));
            assert!(rec.destroyed_buffers.contains(&staging_depth_id));
            assert!(
                rec.destroyed_textures
                    .contains(&dual_d16s8_stencil.depth_id)
            );
            assert!(rec.destroyed_textures.contains(&d16s8_storage_id));
            assert!(rec.destroyed_buffers.contains(&staging_stencil_id));
            assert!(rec.destroyed_textures.contains(&dual_d24s8.depth_id));
            assert!(rec.destroyed_textures.contains(&d24s8_storage_id));
            assert!(rec.destroyed_textures.contains(&d24s8_depth_storage_id));
        }

        // 5. Lossless R16_UNORM / R16_UNORM_X8_TYPELESS -> R32Float promotion on D16_UNORM_S8_UINT.
        {
            use crate::types::{
                DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_SINT,
                DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16_UNORM,
            };

            assert_eq!(
                srv_aspect_for_format(DXGI_FORMAT_R16_UNORM, Format::R32Float),
                TextureAspect::Color
            );
            assert_eq!(
                srv_aspect_for_format(DXGI_FORMAT_R16_UNORM_X8_TYPELESS, Format::R32Float),
                TextureAspect::Color
            );

            let (promo_heap, cpu0, inc) = make_heap(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                32,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            );
            let make_promo_dual = |va: u64, fmt: DXGI_FORMAT| make_dual(va, fmt, 8, 8, 1, 1);
            let make_srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: fmt,
                view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 1u64 << 32,
                num_elements_or_mips: 0,
                structure_byte_stride: 0,
            };
            let make_uav = |fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: fmt,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };

            let va_d16s8_uav_first = 0x6400_0000u64;
            let (res_uav_first, rd_uav_first) =
                make_promo_dual(va_d16s8_uav_first, DXGI_FORMAT_D16_UNORM_S8_UINT);
            let dual_uav_first = unsafe { ID3D12Resource::from_raw(res_uav_first) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();
            assert_eq!(
                dual_uav_first.guest_dxgi_format,
                DXGI_FORMAT_D16_UNORM_S8_UINT
            );

            let va_d16s8_srv_first = 0x6500_0000u64;
            let (res_srv_first, rd_srv_first) =
                make_promo_dual(va_d16s8_srv_first, DXGI_FORMAT_D16_UNORM_S8_UINT);
            let dual_srv_first = unsafe { ID3D12Resource::from_raw(res_srv_first) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            let va_d32s8 = 0x6600_0000u64;
            let (res_d32s8, rd_d32s8) = make_promo_dual(va_d32s8, DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
            let dual_d32s8 = unsafe { ID3D12Resource::from_raw(res_d32s8) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            let va_d16 = 0x6700_0000u64;
            let (res_d16, rd_d16) = make_promo_dual(va_d16, DXGI_FORMAT_R16_TYPELESS);
            let dual_d16 = unsafe { ID3D12Resource::from_raw(res_d16) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            host.rec().created_views.clear();
            let (_, views) = with_captured_depth_uav_views(|| unsafe {
                let slot_handle = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu0.ptr + inc * slot,
                };
                // 0..=5: UAV-first D16_UNORM_S8_UINT shares one R32Float storage companion across
                // slots 19/71 UAV(56), UAV(119), and slots 18/70 color-SRV(56).
                let uav_r16 = make_uav(DXGI_FORMAT_R16_UNORM);
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_uav_first,
                    std::ptr::null_mut(),
                    &uav_r16,
                    slot_handle(0),
                );
                let uav_r16_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM);
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_r16_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    slot_handle(1),
                );
                let uav_119 = make_uav(DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_uav_first,
                    std::ptr::null_mut(),
                    &uav_119,
                    slot_handle(2),
                );
                let uav_119_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_119_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    slot_handle(3),
                );
                let srv_r16 = make_srv(DXGI_FORMAT_R16_UNORM);
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_uav_first,
                    &srv_r16,
                    slot_handle(4),
                );
                let srv_r16_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_r16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(5).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );
                // 6..=7: Depth-plane SRV(119) on slots 18 & 70 still views depth_id (Depth aspect).
                let srv_119 = make_srv(DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_uav_first,
                    &srv_119,
                    slot_handle(6),
                );
                let srv_119_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UNORM_X8_TYPELESS);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_119_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(7).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );

                // 8..=10: SRV-first D16_UNORM_S8_UINT locks R32Float via slot 70 SRV(56), then
                // slots 19 & 71 UAV(56) reuse it with zero conflict.
                let srv_first_x = make_srv_x(va_d16s8_srv_first, DXGI_FORMAT_R16_UNORM);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_srv_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_first_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(8).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_srv_first,
                    std::ptr::null_mut(),
                    &uav_r16,
                    slot_handle(9),
                );
                let srv_first_uav_x = make_uav_x(va_d16s8_srv_first, DXGI_FORMAT_R16_UNORM);
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_srv_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &srv_first_uav_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    slot_handle(10),
                );

                // 11..=14: Non-regression rejects R16_UINT/R16_SINT/R16_FLOAT on D16_UNORM_S8_UINT.
                let uav_uint = make_uav(DXGI_FORMAT_R16_UINT);
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_uav_first,
                    std::ptr::null_mut(),
                    &uav_uint,
                    slot_handle(11),
                );
                let uav_sint_x = make_uav_x(va_d16s8_uav_first, DXGI_FORMAT_R16_SINT);
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_sint_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    slot_handle(12),
                );
                let uav_float = make_uav(DXGI_FORMAT_R16_FLOAT);
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_uav_first,
                    std::ptr::null_mut(),
                    &uav_float,
                    slot_handle(13),
                );
                let srv_uint_x = make_srv_x(va_d16s8_uav_first, DXGI_FORMAT_R16_UINT);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_uav_first as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_uint_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(14).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );

                // 15..=18: Non-regression rejects R16_UNORM on D32_FLOAT_S8X24_UINT across all 4 slots.
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d32s8,
                    std::ptr::null_mut(),
                    &uav_r16,
                    slot_handle(15),
                );
                let uav_d32_r16_x = make_uav_x(va_d32s8, DXGI_FORMAT_R16_UNORM);
                dev_xbox_create_unordered_access_view_x(
                    dev_ptr,
                    &rd_d32s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                    &uav_d32_r16_x as *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X as *mut c_void,
                    slot_handle(16),
                );
                ((*dev.vtbl).create_shader_resource_view)(
                    dev_ptr,
                    res_d32s8,
                    &srv_r16,
                    slot_handle(17),
                );
                let srv_d32_r16_x = make_srv_x(va_d32s8, DXGI_FORMAT_R16_UNORM);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_d32s8 as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_d32_r16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(18).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );

                // 19..=20: Non-regression keeps R16_TYPELESS (D16Unorm) on Format::R16Unorm directly.
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d16,
                    std::ptr::null_mut(),
                    &uav_r16,
                    slot_handle(19),
                );
                let srv_d16_x = make_srv_x(va_d16, DXGI_FORMAT_R16_UNORM);
                assert_eq!(
                    dev_xbox_create_shader_resource_view_x(
                        dev_ptr,
                        &rd_d16 as *const D3D12_RESOURCE_DESC as *mut c_void,
                        &srv_d16_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X as u64,
                        slot_handle(20).ptr as *const D3D12_RESOURCE_DESC1,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    ),
                    S_OK
                );
            });

            assert_eq!(views.len(), 21);
            for (i, v) in views[0..=5].iter().enumerate() {
                assert_eq!(v.status, "ok", "view {i}");
                assert_eq!(v.backing, Some("storage"), "view {i}");
                assert_eq!(v.resolved_fmt, "R32Float", "view {i}");
            }
            for (i, v) in views[6..=7].iter().enumerate() {
                assert_eq!(v.status, "ok", "view {}", i + 6);
                assert_eq!(v.backing, Some("depth"), "view {}", i + 6);
            }
            for (i, v) in views[8..=10].iter().enumerate() {
                assert_eq!(v.status, "ok", "view {}", i + 8);
                assert_eq!(v.backing, Some("storage"), "view {}", i + 8);
                assert_eq!(v.resolved_fmt, "R32Float", "view {}", i + 8);
            }
            assert_eq!(views[11].status, "incompatible_storage_format");
            assert_eq!(views[12].status, "incompatible_storage_format");
            assert_eq!(views[13].status, "incompatible_storage_format");
            assert_eq!(views[14].status, "incompatible_view_format");
            assert_eq!(views[15].status, "incompatible_storage_format");
            assert_eq!(views[16].status, "incompatible_storage_format");
            assert_eq!(views[17].status, "incompatible_view_format");
            assert_eq!(views[18].status, "incompatible_view_format");
            for (i, v) in views[19..=20].iter().enumerate() {
                assert_eq!(v.status, "ok", "view {}", i + 19);
                assert_eq!(v.backing, Some("storage"), "view {}", i + 19);
                assert_eq!(v.resolved_fmt, "R16Unorm", "view {}", i + 19);
            }

            let (uav_first_sid, uav_first_fmt) = dual_uav_first
                .storage_for_aspect(TextureAspect::Depth)
                .unwrap();
            assert_eq!(uav_first_fmt, Format::R32Float);
            assert!(dual_uav_first.has_storage_srv_for_aspect(TextureAspect::Depth));
            assert!(dual_uav_first.has_depth_srv.load(Ordering::Acquire));
            assert_eq!(
                dual_srv_first
                    .storage_for_aspect(TextureAspect::Depth)
                    .map(|(_, f)| f),
                Some(Format::R32Float)
            );
            assert!(!dual_d32s8.has_any_storage());
            assert_eq!(
                dual_d16
                    .storage_for_aspect(TextureAspect::Depth)
                    .map(|(_, f)| f),
                Some(Format::R16Unorm)
            );

            {
                let created = &host.rec().created_views;
                assert_eq!(created.len(), 13);
                for (_, vd) in &created[0..=5] {
                    assert_eq!(vd.texture, uav_first_sid);
                    assert_eq!(vd.format, Format::R32Float);
                    assert_eq!(vd.aspect, TextureAspect::Color);
                }
                for (_, vd) in &created[6..=7] {
                    assert_eq!(vd.texture, dual_uav_first.depth_id);
                    assert_eq!(vd.format, Format::D32FloatS8Uint);
                    assert_eq!(vd.aspect, TextureAspect::Depth);
                }
                for (_, vd) in &created[8..=10] {
                    assert_eq!(vd.format, Format::R32Float);
                    assert_eq!(vd.aspect, TextureAspect::Color);
                }
                for (_, vd) in &created[11..=12] {
                    assert_eq!(vd.format, Format::R16Unorm);
                    assert_eq!(vd.aspect, TextureAspect::Color);
                }
            }

            // DSV -> UAV and UAV -> DSV barrier sync via StagedSubresourceCopy (f32 Depth <-> Color).
            let mut promo_list_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    ((*dev.vtbl).create_command_list)(
                        dev_ptr,
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        alloc_ptr,
                        std::ptr::null_mut(),
                        &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                        &mut promo_list_ptr,
                    )
                },
                S_OK
            );
            let promo_list =
                unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(promo_list_ptr) }
                    .unwrap();

            host.rec().ops.clear();
            {
                let mut coh = dual_uav_first.coherence.lock().unwrap();
                coh[0].depth_plane.dirty = DirtyState::DepthDirty;
                coh[0].depth_state = ResourceState::DepthStencilWrite;
                coh[0].depth_plane.storage_state = ResourceState::Common;
            }
            let dw_to_uav = D3D12_RESOURCE_BARRIER::transition(
                res_uav_first,
                0,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            unsafe { ((*promo_list.vtbl).resource_barrier)(promo_list_ptr, 1, &dw_to_uav) };
            let staging_id = dual_uav_first.staging_buffer.lock().unwrap().unwrap();
            {
                let rec = host.rec();
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.buffer == staging_id
                        && c.texture.texture == dual_uav_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Depth
                        && c.row_pitch == 8 * 4
                        && c.slice_pitch == 8 * 8 * 4
                )));
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.buffer == staging_id
                        && c.texture.texture == uav_first_sid
                        && c.texture.subresource.aspect == TextureAspect::Color
                        && c.row_pitch == 8 * 4
                        && c.slice_pitch == 8 * 8 * 4
                )));
            }

            host.rec().ops.clear();
            {
                let mut coh = dual_uav_first.coherence.lock().unwrap();
                coh[0].depth_plane.dirty = DirtyState::StorageDirty;
                coh[0].depth_state = ResourceState::DepthStencilWrite;
                coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
            }
            let uav_to_dw = D3D12_RESOURCE_BARRIER::transition(
                res_uav_first,
                0,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            );
            unsafe { ((*promo_list.vtbl).resource_barrier)(promo_list_ptr, 1, &uav_to_dw) };
            {
                let rec = host.rec();
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::Barrier(Barrier {
                        target: BarrierTarget::Buffer(buffer),
                        before: ResourceState::CopyDest,
                        after: ResourceState::CopySource,
                    }) if *buffer == staging_id
                )));
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.buffer == staging_id
                        && c.texture.texture == uav_first_sid
                        && c.texture.subresource.aspect == TextureAspect::Color
                        && c.row_pitch == 8 * 4
                        && c.slice_pitch == 8 * 8 * 4
                )));
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.buffer == staging_id
                        && c.texture.texture == dual_uav_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Depth
                        && c.row_pitch == 8 * 4
                        && c.slice_pitch == 8 * 8 * 4
                )));
            }

            assert_eq!(unsafe { ((*promo_list.vtbl).close)(promo_list_ptr) }, S_OK);
            release_com(res_d16);
            release_com(res_d32s8);
            release_com(res_srv_first);
            release_com(res_uav_first);
            release_com(promo_list_ptr);
            release_com(promo_heap);
        }

        // 6. Dual-plane coexistence, independent coherence, ClearUAV routing, selective ClearDSV,
        //    and stencil-first -> depth-second staging buffer sizing (#468).
        {
            use crate::types::{
                D3D12_GPU_DESCRIPTOR_HANDLE, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_SINT,
                DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R32_FLOAT,
            };

            let (plane_heap, plane_cpu0, _plane_inc) = make_heap(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                32,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            );
            let plane_heap_obj =
                unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(plane_heap) }.unwrap();
            let plane_gpu0 = unsafe { ((*plane_heap_obj.vtbl).get_gpu_handle)(plane_heap) };
            let cpu_slot = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: plane_cpu0.ptr + srv_inc * idx,
            };
            let gpu_slot = |idx: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: plane_gpu0.ptr + (srv_inc * idx) as u64,
            };

            // (a) D16_UNORM_S8_UINT: stencil-first (R8_UINT) then depth (R16_UNORM -> R32Float).
            let (res_s_first, _rd_s_first) =
                make_dual(0x8000_0000, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
            let dual_s_first = unsafe { ID3D12Resource::from_raw(res_s_first) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            // (b) D16_UNORM_S8_UINT: depth-first (R16_UNORM -> R32Float) then stencil (R8_UINT).
            let (res_d_first, _rd_d_first) =
                make_dual(0x8100_0000, DXGI_FORMAT_D16_UNORM_S8_UINT, 8, 8, 1, 1);
            let dual_d_first = unsafe { ID3D12Resource::from_raw(res_d_first) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            // (c) D32_FLOAT_S8X24_UINT (20) with depth (R32_FLOAT) + stencil (R8_UINT).
            let (res_d32s8_both, _rd_d32s8_both) =
                make_dual(0x8200_0000, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 8, 8, 1, 1);
            let dual_d32s8_both = unsafe { ID3D12Resource::from_raw(res_d32s8_both) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            // (d) R32G8X24_TYPELESS (19) with depth (R32_FLOAT) + stencil (R8_UINT).
            let (res_r32g8_both, _rd_r32g8_both) =
                make_dual(0x8300_0000, DXGI_FORMAT_R32G8X24_TYPELESS, 8, 8, 1, 1);
            let dual_r32g8_both = unsafe { ID3D12Resource::from_raw(res_r32g8_both) }
                .unwrap()
                .state
                .inner
                .dual_depth_uav
                .clone()
                .unwrap();

            let uav_2d = |fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: fmt,
                view_dimension: 4,
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            };

            let (_, dual_views) = with_captured_depth_uav_views(|| unsafe {
                // D16S8 order A: stencil (slot 0), then depth (slot 1).
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_s_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R8_UINT),
                    cpu_slot(0),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_s_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R16_UNORM),
                    cpu_slot(1),
                );
                // Same-plane conflicts on D16S8 order A (slots 2, 3) + UNKNOWN ambiguous (slot 4).
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_s_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R32_UINT),
                    cpu_slot(2),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_s_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R8_SINT),
                    cpu_slot(3),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_s_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_UNKNOWN),
                    cpu_slot(4),
                );

                // D16S8 order B: depth (slot 5), then stencil (slot 6).
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R16_UNORM),
                    cpu_slot(5),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d_first,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R8_UINT),
                    cpu_slot(6),
                );

                // D32_FLOAT_S8X24_UINT: depth (slot 7) + stencil (slot 8).
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d32s8_both,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R32_FLOAT),
                    cpu_slot(7),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_d32s8_both,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R8_UINT),
                    cpu_slot(8),
                );

                // R32G8X24_TYPELESS: stencil (slot 9) + depth (slot 10).
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_r32g8_both,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R8_UINT),
                    cpu_slot(9),
                );
                ((*dev.vtbl).create_unordered_access_view)(
                    dev_ptr,
                    res_r32g8_both,
                    std::ptr::null_mut(),
                    &uav_2d(DXGI_FORMAT_R32_FLOAT),
                    cpu_slot(10),
                );
            });

            assert_eq!(dual_views.len(), 11);
            assert_eq!(dual_views[0].status, "ok");
            assert_eq!(dual_views[0].resolved_fmt, "R8Uint");
            assert_eq!(dual_views[1].status, "ok");
            assert_eq!(dual_views[1].resolved_fmt, "R32Float");
            assert_eq!(dual_views[2].status, "storage_format_conflict");
            assert_eq!(dual_views[3].status, "storage_format_conflict");
            assert_eq!(dual_views[4].status, "unknown_uav_format");
            assert_eq!(dual_views[5].status, "ok");
            assert_eq!(dual_views[5].resolved_fmt, "R32Float");
            assert_eq!(dual_views[6].status, "ok");
            assert_eq!(dual_views[6].resolved_fmt, "R8Uint");
            assert_eq!(dual_views[7].status, "ok");
            assert_eq!(dual_views[7].resolved_fmt, "R32Float");
            assert_eq!(dual_views[8].status, "ok");
            assert_eq!(dual_views[8].resolved_fmt, "R8Uint");
            assert_eq!(dual_views[9].status, "ok");
            assert_eq!(dual_views[9].resolved_fmt, "R8Uint");
            assert_eq!(dual_views[10].status, "ok");
            assert_eq!(dual_views[10].resolved_fmt, "R32Float");

            let (sf_depth_id, sf_depth_fmt) = dual_s_first
                .storage_for_aspect(TextureAspect::Depth)
                .unwrap();
            let (sf_stencil_id, sf_stencil_fmt) = dual_s_first
                .storage_for_aspect(TextureAspect::Stencil)
                .unwrap();
            assert_eq!(sf_depth_fmt, Format::R32Float);
            assert_eq!(sf_stencil_fmt, Format::R8Uint);
            assert_ne!(sf_depth_id, sf_stencil_id);

            let (df_depth_id, _) = dual_d_first
                .storage_for_aspect(TextureAspect::Depth)
                .unwrap();
            let (df_stencil_id, _) = dual_d_first
                .storage_for_aspect(TextureAspect::Stencil)
                .unwrap();
            assert_ne!(df_depth_id, df_stencil_id);

            let (d32_depth_id, d32_depth_fmt) = dual_d32s8_both
                .storage_for_aspect(TextureAspect::Depth)
                .unwrap();
            let (d32_stencil_id, d32_stencil_fmt) = dual_d32s8_both
                .storage_for_aspect(TextureAspect::Stencil)
                .unwrap();
            assert_eq!(d32_depth_fmt, Format::R32Float);
            assert_eq!(d32_stencil_fmt, Format::R8Uint);
            assert_ne!(d32_depth_id, d32_stencil_id);

            let (r32g8_depth_id, r32g8_depth_fmt) = dual_r32g8_both
                .storage_for_aspect(TextureAspect::Depth)
                .unwrap();
            let (r32g8_stencil_id, r32g8_stencil_fmt) = dual_r32g8_both
                .storage_for_aspect(TextureAspect::Stencil)
                .unwrap();
            assert_eq!(r32g8_depth_fmt, Format::R32Float);
            assert_eq!(r32g8_stencil_fmt, Format::R8Uint);
            assert_ne!(r32g8_depth_id, r32g8_stencil_id);

            let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                format: DXGI_FORMAT_D16_UNORM_S8_UINT,
                view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                flags: 0,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            };
            unsafe {
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev_ptr,
                    res_s_first,
                    &dsv_desc,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc * 3,
                    },
                );
            }

            let mut plane_list_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    ((*dev.vtbl).create_command_list)(
                        dev_ptr,
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        alloc_ptr,
                        std::ptr::null_mut(),
                        &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                        &mut plane_list_ptr,
                    )
                },
                S_OK
            );
            let plane_list =
                unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(plane_list_ptr) }
                    .unwrap();

            let xbox_plane_vtbl = unsafe {
                &*(plane_list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                    as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl)
            };

            // ClearUAVUint on stencil slot (0) targets ONLY stencil_storage & marks ONLY stencil_plane StorageDirty.
            host.rec().ops.clear();
            host.rec().created_buffers.clear();
            host.rec().clear_colors.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_state = ResourceState::DepthStencilWrite;
                coh[0].depth_plane.dirty = DirtyState::Clean;
                coh[0].stencil_plane.dirty = DirtyState::DepthDirty;
                coh[0].stencil_plane.storage_state = ResourceState::Common;
            }
            let clear_u = [7u32, 0, 0, 0];
            unsafe {
                (xbox_plane_vtbl.clear_unordered_access_view_uint)(
                    plane_list_ptr,
                    gpu_slot(0),
                    cpu_slot(0),
                    res_s_first,
                    &clear_u,
                    0,
                    std::ptr::null(),
                );
            }
            // Stencil-first sync MUST allocate a single staging buffer sized for max plane (4 B/px = 256 bytes).
            let plane_staging_id = dual_s_first.staging_buffer.lock().unwrap().unwrap();
            {
                let rec = host.rec();
                assert_eq!(rec.created_buffers.len(), 1);
                assert_eq!(rec.created_buffers[0].0, plane_staging_id);
                assert_eq!(rec.created_buffers[0].1.size, 8 * 8 * 4);
                assert_eq!(rec.clear_colors.len(), 1);
                assert_eq!(rec.clear_colors[0].0, sf_stencil_id);
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.buffer == plane_staging_id
                        && c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Stencil
                )));
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::Clean);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
            }

            // ClearUAVFloat on depth slot (1) targets ONLY depth_storage, reuses the SAME staging buffer
            // with 4 B/px depth copy pitches, and preserves stencil_plane StorageDirty!
            host.rec().ops.clear();
            host.rec().created_buffers.clear();
            host.rec().clear_colors.clear();
            {
                let mut coh = dual_s_first.coherence.lock().unwrap();
                coh[0].depth_plane.dirty = DirtyState::DepthDirty;
                coh[0].depth_plane.storage_state = ResourceState::Common;
            }
            let clear_f = [0.25f32, 0.0, 0.0, 0.0];
            unsafe {
                (xbox_plane_vtbl.clear_unordered_access_view_float)(
                    plane_list_ptr,
                    gpu_slot(1),
                    cpu_slot(1),
                    res_s_first,
                    &clear_f,
                    0,
                    std::ptr::null(),
                );
            }
            {
                let rec = host.rec();
                assert!(
                    rec.created_buffers.is_empty(),
                    "must reuse max-plane staging buffer"
                );
                assert_eq!(rec.clear_colors.len(), 1);
                assert_eq!(rec.clear_colors[0].0, sf_depth_id);
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.buffer == plane_staging_id
                        && c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Depth
                        && c.row_pitch == 8 * 4
                        && c.slice_pitch == 8 * 8 * 4
                )));
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::StorageDirty);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
            }

            // Selective ClearDepthStencilView (DEPTH only) syncs back ONLY depth plane and leaves
            // stencil_plane StorageDirty intact.
            host.rec().ops.clear();
            host.rec().clear_ds_planes.clear();
            unsafe {
                (xbox_plane_vtbl.clear_depth_stencil_view)(
                    plane_list_ptr,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc * 3,
                    },
                    1, // D3D12_CLEAR_FLAG_DEPTH
                    0.5,
                    0,
                    0,
                    std::ptr::null(),
                );
            }
            {
                let rec = host.rec();
                assert_eq!(rec.clear_ds_planes.len(), 1);
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Depth
                )));
                assert!(!rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Stencil
                )));
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
            }

            // Selective ClearDepthStencilView (STENCIL only) syncs back ONLY stencil plane and leaves
            // depth_plane DepthDirty intact.
            host.rec().ops.clear();
            unsafe {
                (xbox_plane_vtbl.clear_depth_stencil_view)(
                    plane_list_ptr,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: dsv_cpu0.ptr + dsv_inc * 3,
                    },
                    2, // D3D12_CLEAR_FLAG_STENCIL
                    0.0,
                    9,
                    0,
                    std::ptr::null(),
                );
            }
            {
                let rec = host.rec();
                assert!(rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Stencil
                )));
                assert!(!rec.ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyBufToTex(c) if c.texture.texture == dual_s_first.depth_id
                        && c.texture.subresource.aspect == TextureAspect::Depth
                )));
            }
            {
                let coh = dual_s_first.coherence.lock().unwrap();
                assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
                assert_eq!(coh[0].stencil_plane.dirty, DirtyState::DepthDirty);
            }

            // Regression (#471 P1): CopyDest pre-sync + per-plane CopyTextureRegion destination
            // marking must preserve untouched plane's pending StorageDirty sync in both directions.
            {
                use crate::types::{
                    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_BUFFER,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
                    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                };

                let upload_props = D3D12_HEAP_PROPERTIES {
                    ty: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                };
                let upload_desc = D3D12_RESOURCE_DESC {
                    dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    alignment: 0,
                    width: 4096,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: DXGI_FORMAT_UNKNOWN,
                    sample_desc: DXGI_SAMPLE_DESC {
                        count: 1,
                        quality: 0,
                    },
                    layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    flags: 0,
                };
                let mut upload_buf: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    unsafe {
                        ((*dev.vtbl).create_committed_resource)(
                            dev_ptr,
                            &upload_props,
                            0,
                            &upload_desc,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            std::ptr::null(),
                            &crate::com::IID_ID3D12RESOURCE,
                            &mut upload_buf,
                        )
                    },
                    S_OK
                );
                let src_loc_depth = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
                    upload_buf,
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        offset: 0,
                        format: DXGI_FORMAT_R32_FLOAT,
                        width: 8,
                        height: 8,
                        depth: 1,
                        row_pitch: 256,
                    },
                );
                let src_loc_stencil = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
                    upload_buf,
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        offset: 0,
                        format: DXGI_FORMAT_R8_UINT,
                        width: 8,
                        height: 8,
                        depth: 1,
                        row_pitch: 256,
                    },
                );
                let dst_loc_depth = D3D12_TEXTURE_COPY_LOCATION::subresource(res_s_first, 0);
                let dst_loc_stencil = D3D12_TEXTURE_COPY_LOCATION::subresource(res_s_first, 1);
                let to_copy_dest = D3D12_RESOURCE_BARRIER::transition(
                    res_s_first,
                    0,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let back_to_uav = D3D12_RESOURCE_BARRIER::transition(
                    res_s_first,
                    0,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );

                // (1) Stencil StorageDirty + CopyDest barrier + depth-plane CopyTextureRegion -> UAV.
                host.rec().ops.clear();
                {
                    let mut coh = dual_s_first.coherence.lock().unwrap();
                    coh[0].depth_state = ResourceState::DepthStencilWrite;
                    coh[0].depth_plane.dirty = DirtyState::Clean;
                    coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
                    coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
                    coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
                }
                unsafe {
                    (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &to_copy_dest);
                    (xbox_plane_vtbl.copy_texture_region)(
                        plane_list_ptr,
                        &dst_loc_depth,
                        0,
                        0,
                        0,
                        &src_loc_depth,
                        std::ptr::null(),
                    );
                    (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &back_to_uav);
                }
                {
                    let rec = host.rec();
                    let stencil_pull_idx = rec
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                HostOp::CopyBufToTex(c)
                                    if c.buffer == plane_staging_id
                                        && c.texture.texture == dual_s_first.depth_id
                                        && c.texture.subresource.aspect == TextureAspect::Stencil
                            )
                        })
                        .expect("CopyDest must pre-sync pending stencil StorageDirty -> depth_id");
                    let depth_copy_idx = rec
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                HostOp::CopyBufToTex(c)
                                    if c.buffer != plane_staging_id
                                        && c.texture.texture == dual_s_first.depth_id
                                        && c.texture.subresource.aspect == TextureAspect::Depth
                            )
                        })
                        .expect("expected depth-plane buffer->texture CopyTextureRegion");
                    assert!(
                        stencil_pull_idx < depth_copy_idx,
                        "stencil pre-sync must precede depth copy"
                    );
                    assert!(rec.ops[depth_copy_idx + 1..].iter().any(|op| matches!(
                        op,
                        HostOp::CopyBufToTex(c)
                            if c.buffer == plane_staging_id
                                && c.texture.texture == sf_stencil_id
                                && c.texture.subresource.aspect == TextureAspect::Color
                    )));
                    assert!(rec.ops[depth_copy_idx + 1..].iter().any(|op| matches!(
                        op,
                        HostOp::CopyBufToTex(c)
                            if c.buffer == plane_staging_id
                                && c.texture.texture == sf_depth_id
                                && c.texture.subresource.aspect == TextureAspect::Color
                    )));
                }

                // (2) Symmetric: depth StorageDirty + CopyDest barrier + stencil-plane CopyTextureRegion -> UAV.
                host.rec().ops.clear();
                {
                    let mut coh = dual_s_first.coherence.lock().unwrap();
                    coh[0].depth_state = ResourceState::DepthStencilWrite;
                    coh[0].depth_plane.dirty = DirtyState::StorageDirty;
                    coh[0].depth_plane.storage_state = ResourceState::UnorderedAccess;
                    coh[0].stencil_plane.dirty = DirtyState::Clean;
                    coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
                }
                unsafe {
                    (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &to_copy_dest);
                    (xbox_plane_vtbl.copy_texture_region)(
                        plane_list_ptr,
                        &dst_loc_stencil,
                        0,
                        0,
                        0,
                        &src_loc_stencil,
                        std::ptr::null(),
                    );
                    (xbox_plane_vtbl.resource_barrier)(plane_list_ptr, 1, &back_to_uav);
                }
                {
                    let rec = host.rec();
                    let depth_pull_idx = rec
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                HostOp::CopyBufToTex(c)
                                    if c.buffer == plane_staging_id
                                        && c.texture.texture == dual_s_first.depth_id
                                        && c.texture.subresource.aspect == TextureAspect::Depth
                            )
                        })
                        .expect("CopyDest must pre-sync pending depth StorageDirty -> depth_id");
                    let stencil_copy_idx = rec
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                HostOp::CopyBufToTex(c)
                                    if c.buffer != plane_staging_id
                                        && c.texture.texture == dual_s_first.depth_id
                                        && c.texture.subresource.aspect == TextureAspect::Stencil
                            )
                        })
                        .expect("expected stencil-plane buffer->texture CopyTextureRegion");
                    assert!(
                        depth_pull_idx < stencil_copy_idx,
                        "depth pre-sync must precede stencil copy"
                    );
                    assert!(rec.ops[stencil_copy_idx + 1..].iter().any(|op| matches!(
                        op,
                        HostOp::CopyBufToTex(c)
                            if c.buffer == plane_staging_id
                                && c.texture.texture == sf_depth_id
                                && c.texture.subresource.aspect == TextureAspect::Color
                    )));
                    assert!(rec.ops[stencil_copy_idx + 1..].iter().any(|op| matches!(
                        op,
                        HostOp::CopyBufToTex(c)
                            if c.buffer == plane_staging_id
                                && c.texture.texture == sf_stencil_id
                                && c.texture.subresource.aspect == TextureAspect::Color
                    )));
                }

                // (3) Without intervening CopyDest barrier, single-plane CopyTextureRegion marks ONLY
                //     the copied plane DepthDirty and leaves the untouched plane's StorageDirty intact.
                host.rec().ops.clear();
                {
                    let mut coh = dual_s_first.coherence.lock().unwrap();
                    coh[0].depth_state = ResourceState::CopyDest;
                    coh[0].depth_plane.dirty = DirtyState::Clean;
                    coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
                }
                unsafe {
                    (xbox_plane_vtbl.copy_texture_region)(
                        plane_list_ptr,
                        &dst_loc_depth,
                        0,
                        0,
                        0,
                        &src_loc_depth,
                        std::ptr::null(),
                    );
                }
                {
                    let coh = dual_s_first.coherence.lock().unwrap();
                    assert_eq!(coh[0].depth_plane.dirty, DirtyState::DepthDirty);
                    assert_eq!(coh[0].stencil_plane.dirty, DirtyState::StorageDirty);
                }
                assert!(!host.rec().ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.texture.texture == sf_stencil_id
                )));

                host.rec().ops.clear();
                {
                    let mut coh = dual_s_first.coherence.lock().unwrap();
                    coh[0].depth_state = ResourceState::CopyDest;
                    coh[0].depth_plane.dirty = DirtyState::StorageDirty;
                    coh[0].stencil_plane.dirty = DirtyState::Clean;
                }
                unsafe {
                    (xbox_plane_vtbl.copy_texture_region)(
                        plane_list_ptr,
                        &dst_loc_stencil,
                        0,
                        0,
                        0,
                        &src_loc_stencil,
                        std::ptr::null(),
                    );
                }
                {
                    let coh = dual_s_first.coherence.lock().unwrap();
                    assert_eq!(coh[0].depth_plane.dirty, DirtyState::StorageDirty);
                    assert_eq!(coh[0].stencil_plane.dirty, DirtyState::DepthDirty);
                }
                assert!(!host.rec().ops.iter().any(|op| matches!(
                    op,
                    HostOp::CopyTexToBuf(c) if c.texture.texture == sf_depth_id
                )));

                // (4) CopyResource destination pre-syncs pending stencil StorageDirty before copying.
                host.rec().ops.clear();
                {
                    let mut coh = dual_s_first.coherence.lock().unwrap();
                    coh[0].depth_state = ResourceState::Common;
                    coh[0].depth_plane.dirty = DirtyState::Clean;
                    coh[0].stencil_plane.dirty = DirtyState::StorageDirty;
                    coh[0].stencil_plane.storage_state = ResourceState::UnorderedAccess;
                }
                unsafe {
                    (xbox_plane_vtbl.copy_resource)(plane_list_ptr, res_s_first, res_d_first);
                }
                {
                    let rec = host.rec();
                    let stencil_pull_idx = rec
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                HostOp::CopyBufToTex(c)
                                    if c.buffer == plane_staging_id
                                        && c.texture.texture == dual_s_first.depth_id
                                        && c.texture.subresource.aspect == TextureAspect::Stencil
                            )
                        })
                        .expect("CopyResource dst must pre-sync pending stencil StorageDirty");
                    let copy_idx = rec
                        .ops
                        .iter()
                        .position(|op| matches!(op, HostOp::CopyTex))
                        .expect("expected CopyResource CopyTex");
                    assert!(
                        stencil_pull_idx < copy_idx,
                        "dst stencil pre-sync must precede CopyResource CopyTex"
                    );
                }

                release_com(upload_buf);
            }

            assert_eq!(unsafe { ((*plane_list.vtbl).close)(plane_list_ptr) }, S_OK);
            release_com(plane_list_ptr);
            release_com(res_s_first);
            release_com(res_d_first);
            release_com(res_d32s8_both);
            release_com(res_r32g8_both);
            release_com(plane_heap);

            let rec = host.rec();
            assert!(rec.destroyed_textures.contains(&dual_s_first.depth_id));
            assert!(rec.destroyed_textures.contains(&sf_depth_id));
            assert!(rec.destroyed_textures.contains(&sf_stencil_id));
            assert!(rec.destroyed_buffers.contains(&plane_staging_id));
            assert!(rec.destroyed_textures.contains(&df_depth_id));
            assert!(rec.destroyed_textures.contains(&df_stencil_id));
        }

        release_com(list_ptr);
        release_com(alloc_ptr);
        release_com(dsv_heap);
        release_com(srv_heap);
    }

    #[test]
    fn b4g4r4a4_and_b8g8r8x8_resource_views_alloc_and_pso() {
        use crate::com::{IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE};
        use crate::types::{
            D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_DESCRIPTOR_HEAP_DESC,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_ALLOCATION_INFO,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC,
        };

        let _milestone_guard = GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host = Arc::new(ProxyHost::new());
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let xbox_dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host_dyn),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let xbox_this = xbox_dev.as_void_ptr();

        let release_com = |ptr: *mut c_void| {
            if !ptr.is_null() {
                unsafe {
                    let vtbl = *(ptr as *const *const IUnknownVtbl);
                    ((*vtbl).release)(ptr);
                }
            }
        };

        // 1. GetResourceAllocationInfo uses 2 B/texel for DXGI_FORMAT_B4G4R4A4_UNORM (2560x1440).
        let b4444_rt_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 2560,
            height: 1440,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let mut alloc_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let info_ptr = unsafe {
            ((*xbox_dev.vtbl).get_resource_allocation_info)(
                xbox_this,
                &mut alloc_info as *mut _ as *mut c_void,
                0,
                1,
                &b4444_rt_desc,
            )
        };
        assert!(!info_ptr.is_null());
        let expected_2b_aligned = (2560u64 * 1440 * 2).next_multiple_of(65536);
        assert_eq!(alloc_info.size_in_bytes, expected_2b_aligned);
        assert_eq!(alloc_info.alignment, 65536);

        // 2. GetCopyableFootprints preserves DXGI_FORMAT_B4G4R4A4_UNORM and 2 B/texel row size.
        let mut fp_desc = b4444_rt_desc;
        fp_desc.width = 4;
        fp_desc.height = 2;
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut num_rows = 0u32;
        let mut row_size = 0u64;
        let mut total_bytes = 0u64;
        unsafe {
            ((*xbox_dev.vtbl).get_copyable_footprints)(
                xbox_this,
                &fp_desc,
                0,
                1,
                0,
                &mut fp,
                &mut num_rows,
                &mut row_size,
                &mut total_bytes,
            );
        }
        assert_eq!(fp.format, DXGI_FORMAT_B4G4R4A4_UNORM);
        assert_eq!(fp.row_pitch, 256);
        assert_eq!(num_rows, 2);
        assert_eq!(row_size, 8);
        assert_eq!(total_bytes, 256 + 8);

        // 3. Slot 133 accepts 2560x1440 B4G4R4A4_UNORM ALLOW_RENDER_TARGET and preserves GetDesc.
        let mut b4444_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0x6000_0000,
                    &b4444_rt_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut b4444_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let b4444_res = unsafe { ID3D12Resource::from_raw(b4444_ptr) }.unwrap();
        assert_eq!(
            b4444_res.state.inner.desc.format,
            DXGI_FORMAT_B4G4R4A4_UNORM
        );
        assert!(matches!(
            b4444_res.state.inner.handle,
            ResourceHandle::Texture {
                format: Format::B8G8R8A8Unorm,
                ..
            }
        ));

        // 4. Format support queries report expected color RT support for 115, 88, and 93.
        for fmt in [
            DXGI_FORMAT_B4G4R4A4_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
        ] {
            let (s1, _) = format_support_for_dxgi(fmt);
            assert_ne!(s1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET, 0);
        }

        // 5. RTV, SRV, UAV creation and graphics PSO creation succeed for 115, 88, and 93.
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        let rtv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 4,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_descriptor_heap)(
                    xbox_this,
                    &rtv_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut rtv_heap,
                )
            },
            S_OK
        );
        let mut srv_heap: *mut c_void = std::ptr::null_mut();
        let srv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_descriptor_heap)(
                    xbox_this,
                    &srv_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut srv_heap,
                )
            },
            S_OK
        );
        let rtv_heap_obj = unsafe { ID3D12DescriptorHeap::from_raw(rtv_heap) }.unwrap();
        let rtv_cpu = unsafe { ((*rtv_heap_obj.vtbl).get_cpu_handle)(rtv_heap) };
        let srv_heap_obj = unsafe { ID3D12DescriptorHeap::from_raw(srv_heap) }.unwrap();
        let srv_cpu = unsafe { ((*srv_heap_obj.vtbl).get_cpu_handle)(srv_heap) };

        let rtv_view = D3D12_RENDER_TARGET_VIEW_DESC {
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            view_dimension: 4, // TEXTURE2D
            mip_slice: 0,
            plane_slice: 0,
        };
        unsafe {
            ((*xbox_dev.vtbl).create_render_target_view)(xbox_this, b4444_ptr, &rtv_view, rtv_cpu);
        }
        assert!(matches!(
            rtv_heap_obj.state.entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Rtv {
                format: Format::B8G8R8A8Unorm,
                width: 2560,
                height: 1440,
                ..
            }
        ));
        let srv_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 1,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*xbox_dev.vtbl).create_shader_resource_view)(
                xbox_this, b4444_ptr, &srv_view, srv_cpu,
            );
        }
        assert!(matches!(
            srv_heap_obj.state.entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Texture(_))
        ));

        // Verify UAV creation with B4G4R4A4_UNORM resource.
        let b4444_uav_desc = D3D12_RESOURCE_DESC {
            width: 16,
            height: 16,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..b4444_rt_desc
        };
        let mut b4444_uav_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    0x6100_0000,
                    &b4444_uav_desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_RENDER_TARGET as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut b4444_uav_ptr as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        let uav_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_B4G4R4A4_UNORM,
            view_dimension: 4, // TEXTURE2D
            first_element_or_mip: 0,
            num_elements_or_plane: 0,
            structure_byte_stride: 0,
        };
        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_cpu.ptr + 32,
        };
        unsafe {
            ((*xbox_dev.vtbl).create_unordered_access_view)(
                xbox_this,
                b4444_uav_ptr,
                std::ptr::null_mut(),
                &uav_view,
                uav_cpu,
            );
        }
        assert!(matches!(
            srv_heap_obj.state.entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_))
        ));

        // Verify graphics PSO creation for all three formats.
        let rs_id = host_dyn
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let rs = new_root_signature(Arc::clone(&host_dyn), rs_id, Vec::new(), Vec::new());
        let minimal_spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        for fmt in [
            DXGI_FORMAT_B4G4R4A4_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM,
            DXGI_FORMAT_B8G8R8X8_UNORM_SRGB,
        ] {
            let mut pso_desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
            pso_desc.root_signature = rs.as_ptr() as *mut c_void;
            pso_desc.vs = D3D12_SHADER_BYTECODE {
                shader_bytecode: minimal_spirv.as_ptr() as *const c_void,
                byte_length: minimal_spirv.len(),
            };
            pso_desc.ps = D3D12_SHADER_BYTECODE {
                shader_bytecode: minimal_spirv.as_ptr() as *const c_void,
                byte_length: minimal_spirv.len(),
            };
            pso_desc.num_render_targets = 1;
            pso_desc.rtv_formats[0] = fmt;
            pso_desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            pso_desc.sample_desc = DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            };
            let mut pso_out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                ((*xbox_dev.vtbl).create_graphics_pipeline_state)(
                    xbox_this,
                    &pso_desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_out,
                )
            };
            assert_eq!(hr, S_OK, "graphics PSO failed for DXGI_FORMAT {fmt}");
            assert!(!pso_out.is_null());
            release_com(pso_out);
        }

        release_com(b4444_uav_ptr);
        release_com(b4444_ptr);
        release_com(rtv_heap);
        release_com(srv_heap);
    }

    #[test]
    fn xbox_placed_texture_alloc_info_initial_upload_map_unmap_and_barriers() {
        use crate::cmdlist::ID3D12GraphicsCommandList;
        use crate::com::{
            IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
            IUnknownVtbl,
        };
        use crate::types::{
            D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            D3D12_RESOURCE_BARRIER_UNION, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_TRANSITION_BARRIER,
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        };
        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
            DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
            RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{
            Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
        };
        use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{
            BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc as GTextureDesc,
            TextureViewDesc,
        };
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
            GraphicsPipelineId, HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
        };
        use std::sync::Mutex as StdMutex;

        unsafe fn release_com(ptr: *mut c_void) {
            let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
            let release = unsafe { (*vtbl).release };
            unsafe { release(ptr) };
        }

        #[derive(Default)]
        struct TexOps {
            barriers: Vec<Barrier>,
            b2t_copies: Vec<BufferTextureCopy>,
            wait_idle_calls: usize,
        }

        struct TexRecordingHost {
            inner: MockHost,
            ops: StdMutex<TexOps>,
        }

        impl TexRecordingHost {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    inner: MockHost::new(),
                    ops: StdMutex::new(TexOps::default()),
                })
            }

            fn ops(&self) -> std::sync::MutexGuard<'_, TexOps> {
                self.ops.lock().unwrap_or_else(|p| p.into_inner())
            }
        }

        impl HostGpu for TexRecordingHost {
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
            fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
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
                self.ops().barriers.extend_from_slice(barriers);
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
                self.ops().b2t_copies.push(*copy);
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
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(fence, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.ops().wait_idle_calls += 1;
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
            fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_reserved_buffer(desc)
            }
            fn create_reserved_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                self.inner.create_reserved_texture(desc)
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &GTextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        let host = TexRecordingHost::new();
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let pc_dev = create_device(Arc::clone(&host_dyn));

        // 1. Allocation info: linear layouts align row pitch to 256 per mip; non-linear stays tight.
        let linear_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 4,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut row_major_rd = linear_rd;
        row_major_rd.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        assert_eq!(estimate_texture_size(&linear_rd), Some(512 + 256));
        assert_eq!(estimate_texture_size(&row_major_rd), Some(512 + 256));

        let small_160x90 = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0x1000,
            width: 160,
            height: 90,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let (small_size, small_align) =
            resource_alloc_info_for_desc(host_dyn.as_ref(), DeviceOrigin::Xbox, &small_160x90)
                .unwrap();
        assert_eq!(small_align, 0x1000);
        assert_eq!(small_size, 15 * 0x1000); // 160*90*4 = 57600 -> 61440 (<= 64 KiB)

        // 2. Guest-backed Xbox device.
        let guest_zero = vec![0u8; 4096];
        let mut guest_nonzero = vec![0u8; 4096];
        guest_nonzero[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut guest_rt = vec![0u8; 4096];
        guest_rt[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        let ranges = vec![
            (guest_zero.as_ptr() as usize, guest_zero.len()),
            (guest_nonzero.as_ptr() as usize, guest_nonzero.len()),
            (guest_rt.as_ptr() as usize, guest_rt.len()),
        ];
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            ranges.iter().find_map(|&(base, len)| {
                (addr >= base && addr < base + len).then_some(
                    crate::exports::GuestVirtualAllocation {
                        allocation_base: base,
                        allocation_size: len,
                        region_base: base,
                        region_size: len,
                        committed: true,
                        protection: 0x04,
                    },
                )
            })
        });
        let xbox_dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host_dyn),
            None,
            Some(query),
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let xbox_this = xbox_dev.as_void_ptr();

        // GetResourceAllocationInfo1 matches 256-byte linear pitch sizing.
        let mut alloc_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut alloc_info1 = D3D12_RESOURCE_ALLOCATION_INFO1::default();
        let ret_ptr = unsafe {
            dev_xbox_get_resource_allocation_info1(
                xbox_this,
                (&mut alloc_info as *mut D3D12_RESOURCE_ALLOCATION_INFO).cast(),
                0,
                1,
                &linear_rd,
                &mut alloc_info1,
            )
        };
        assert_eq!(ret_ptr, std::ptr::addr_of_mut!(alloc_info));
        assert_eq!(alloc_info.alignment, 0x1_0000);
        assert_eq!(alloc_info.size_in_bytes, 0x1_0000);
        assert_eq!(alloc_info1.size_in_bytes, 0x1_0000);

        // Windows-origin default texture Map still returns E_INVALIDARG.
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let mut pc_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*pc_dev.vtbl).create_committed_resource)(
                    pc_dev.as_void_ptr(),
                    &hp,
                    D3D12_HEAP_FLAG_NONE,
                    &linear_rd,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut pc_tex,
                )
            },
            S_OK
        );
        let pc_res = unsafe { ID3D12Resource::from_raw(pc_tex) }.unwrap();
        let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*pc_res.vtbl).map)(pc_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            E_INVALIDARG
        );
        unsafe { release_com(pc_tex) };

        // Helper calling slot 133 with unused trailing ABI slots zeroed.
        let create_placed_x = |guest_ptr: *const u8,
                               desc: &D3D12_RESOURCE_DESC,
                               layout: D3D12_BARRIER_LAYOUT,
                               out: &mut *mut c_void|
         -> HRESULT {
            unsafe {
                dev_xbox_create_placed_resource_x(
                    xbox_this,
                    guest_ptr as usize,
                    desc as *const D3D12_RESOURCE_DESC as usize,
                    layout as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            }
        };

        // MSAA and depth-stencil Xbox placed textures reject Map with E_INVALIDARG.
        let mut msaa_rd = linear_rd;
        msaa_rd.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        msaa_rd.mip_levels = 1;
        msaa_rd.sample_desc.count = 4;
        let mut msaa_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed_x(
                guest_zero.as_ptr(),
                &msaa_rd,
                D3D12_BARRIER_LAYOUT_COMMON,
                &mut msaa_tex
            ),
            S_OK
        );
        let msaa_res = unsafe { ID3D12Resource::from_raw(msaa_tex) }.unwrap();
        assert_eq!(
            unsafe { ((*msaa_res.vtbl).map)(msaa_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            E_INVALIDARG
        );
        unsafe { release_com(msaa_tex) };

        let mut ds_rd = linear_rd;
        ds_rd.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        ds_rd.mip_levels = 1;
        ds_rd.format = DXGI_FORMAT_D32_FLOAT;
        ds_rd.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let mut ds_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed_x(
                guest_zero.as_ptr(),
                &ds_rd,
                D3D12_BARRIER_LAYOUT_COMMON,
                &mut ds_tex
            ),
            S_OK
        );
        let ds_res = unsafe { ID3D12Resource::from_raw(ds_tex) }.unwrap();
        assert_eq!(
            unsafe { ((*ds_res.vtbl).map)(ds_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            E_INVALIDARG
        );
        unsafe { release_com(ds_tex) };

        // Zero-initialized placed texture skips initial upload.
        host.ops().b2t_copies.clear();
        let mut zero_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed_x(
                guest_zero.as_ptr(),
                &linear_rd,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                &mut zero_tex
            ),
            S_OK
        );
        assert!(host.ops().b2t_copies.is_empty());
        unsafe { release_com(zero_tex) };

        // Render-target placed texture with non-zero bytes skips initial upload.
        let mut rt_rd = linear_rd;
        rt_rd.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed_x(
                guest_rt.as_ptr(),
                &rt_rd,
                D3D12_BARRIER_LAYOUT_COMMON,
                &mut rt_tex
            ),
            S_OK
        );
        assert!(host.ops().b2t_copies.is_empty());
        unsafe { release_com(rt_tex) };

        // Non-zero placed texture uploads initial texels automatically (Undefined -> CopyDest -> Common).
        host.ops().b2t_copies.clear();
        host.ops().barriers.clear();
        let mut live_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed_x(
                guest_nonzero.as_ptr(),
                &linear_rd,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                &mut live_tex
            ),
            S_OK
        );
        assert_eq!(host.ops().b2t_copies.len(), 2);
        assert_eq!(host.ops().barriers[0].before, ResourceState::Undefined);
        assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].after, ResourceState::Common);
        assert_eq!(host.ops().wait_idle_calls, 0);

        // Record a ResourceBarrier transition Common -> ShaderResource, then Reset WITHOUT
        // executing: tracked state MUST stay at Common.
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_command_allocator)(
                    xbox_this,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        let mut list_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_command_list)(
                    xbox_this,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut list_ptr,
                )
            },
            S_OK
        );
        let list = unsafe { ID3D12GraphicsCommandList::from_raw(list_ptr) }.unwrap();
        let barrier = D3D12_RESOURCE_BARRIER {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            u: D3D12_RESOURCE_BARRIER_UNION {
                transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource: live_tex,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COMMON,
                    state_after: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                },
            },
        };
        unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &barrier) };

        // Unmap before ExecuteCommandLists MUST still see Common (not unsubmitted ShaderResource).
        host.ops().b2t_copies.clear();
        host.ops().barriers.clear();
        let live_res = unsafe { ID3D12Resource::from_raw(live_tex) }.unwrap();
        assert_eq!(
            unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            S_OK
        );
        assert_eq!(mapped_ptr as usize, guest_nonzero.as_ptr() as usize);
        guest_nonzero[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
        assert_eq!(host.ops().b2t_copies.len(), 2);
        assert_eq!(host.ops().barriers[0].before, ResourceState::Common);
        assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].after, ResourceState::Common);

        // Close and Reset discards pending barrier transitions completely.
        assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
        assert_eq!(
            unsafe { ((*list.vtbl).reset)(list_ptr, alloc_ptr, std::ptr::null_mut()) },
            S_OK
        );
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let queue_desc = crate::types::D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            unsafe {
                ((*xbox_dev.vtbl).create_command_queue)(
                    xbox_this,
                    &queue_desc,
                    &crate::com::IID_ID3D12COMMAND_QUEUE,
                    &mut queue_ptr,
                )
            },
            S_OK
        );
        let queue = unsafe { crate::queue::ID3D12CommandQueue::from_raw(queue_ptr) }.unwrap();

        // Execute empty reset list: state must STILL be Common.
        assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
        let lists = [list_ptr];
        unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };
        host.ops().b2t_copies.clear();
        host.ops().barriers.clear();
        assert_eq!(
            unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            S_OK
        );
        unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
        assert_eq!(host.ops().barriers[0].before, ResourceState::Common);
        assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].after, ResourceState::Common);

        // Now record Common -> ShaderResource, Close, and ExecuteCommandLists: subsequent
        // Unmap MUST transition ShaderResource -> CopyDest -> ShaderResource.
        assert_eq!(
            unsafe { ((*list.vtbl).reset)(list_ptr, alloc_ptr, std::ptr::null_mut()) },
            S_OK
        );
        unsafe { ((*list.vtbl).resource_barrier)(list_ptr, 1, &barrier) };
        assert_eq!(unsafe { ((*list.vtbl).close)(list_ptr) }, S_OK);
        unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };

        host.ops().b2t_copies.clear();
        host.ops().barriers.clear();
        assert_eq!(
            unsafe { ((*live_res.vtbl).map)(live_tex, 0, std::ptr::null(), &mut mapped_ptr) },
            S_OK
        );
        guest_nonzero[0..4].copy_from_slice(&[0x05, 0x06, 0x07, 0x08]);
        unsafe { ((*live_res.vtbl).unmap)(live_tex, 0, std::ptr::null()) };
        assert_eq!(host.ops().b2t_copies.len(), 2);
        assert_eq!(host.ops().barriers[0].before, ResourceState::ShaderResource);
        assert_eq!(host.ops().barriers[0].after, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].before, ResourceState::CopyDest);
        assert_eq!(host.ops().barriers[2].after, ResourceState::ShaderResource);
        assert_eq!(host.ops().wait_idle_calls, 0);

        unsafe {
            release_com(queue_ptr);
            release_com(list_ptr);
            release_com(alloc_ptr);
            release_com(live_tex);
        }
        assert_eq!(host.ops().wait_idle_calls, 0);
    }

    #[test]
    fn placed_buffer_page_rounded_import_size_handles_alignment_and_overflow() {
        const ALIGN: u64 = 4096;
        // Exact multiple stays unchanged.
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 8192, Some(ALIGN)),
            Some(8192)
        );
        // Non-multiple widths round up to the enclosing alignment boundary.
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 460_800, Some(ALIGN)),
            Some(462_848)
        );
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 233_280, Some(ALIGN)),
            Some(233_472)
        );
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 16, Some(ALIGN)),
            Some(4096)
        );
        // Missing/zero alignment, zero base, zero size, or unaligned base return None.
        assert_eq!(compute_placed_buffer_import_size(0x10_0000, 16, None), None);
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 16, Some(0)),
            None
        );
        assert_eq!(compute_placed_buffer_import_size(0, 16, Some(ALIGN)), None);
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, 0, Some(ALIGN)),
            None
        );
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0010, 16, Some(ALIGN)),
            None
        );
        // Overflow in `next_multiple_of` or `resource_location + import_size` returns None.
        assert_eq!(
            compute_placed_buffer_import_size(0x10_0000, u64::MAX - 10, Some(ALIGN)),
            None
        );
        assert_eq!(
            compute_placed_buffer_import_size(u64::MAX & !(ALIGN - 1), 16, Some(ALIGN)),
            None
        );
    }

    #[test]
    fn xbox_create_placed_resource_x_imports_non_aligned_width_zero_copy_and_falls_back() {
        use crate::com::IID_ID3D12RESOURCE;
        use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
        use crate::resource::UploadFlushOutcome;
        use std::alloc::{Layout, alloc_zeroed, dealloc};

        const ALIGN: usize = 4096;
        const LARGE_WIDTH: usize = 460_800;
        const LARGE_ROUNDED: usize = 462_848;
        const SMALL_WIDTH: usize = 16;
        const PAGE_READWRITE: u32 = 0x04;

        struct EventPin {
            events: Arc<Mutex<Vec<&'static str>>>,
        }
        impl GuestMemoryPin for EventPin {}
        impl Drop for EventPin {
            fn drop(&mut self) {
                self.events.lock().unwrap().push("pin_dropped");
            }
        }

        struct RecordingPinner {
            allow: Arc<std::sync::atomic::AtomicBool>,
            pin_calls: Arc<Mutex<Vec<(usize, usize)>>>,
            events: Arc<Mutex<Vec<&'static str>>>,
        }
        impl GuestMemoryPinner for RecordingPinner {
            fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pin_calls.lock().unwrap().push((addr, size));
                self.allow.load(Ordering::Acquire).then(|| {
                    Box::new(EventPin {
                        events: Arc::clone(&self.events),
                    }) as Box<dyn GuestMemoryPin>
                })
            }
        }

        struct PlacedImportTestHost {
            inner: MockHost,
            align: u64,
            import_calls: Arc<Mutex<Vec<(u64, usize)>>>,
            create_calls: Arc<Mutex<Vec<u64>>>,
            written_descriptors: Arc<Mutex<Vec<(u32, Descriptor)>>>,
            events: Arc<Mutex<Vec<&'static str>>>,
        }
        impl HostGpu for PlacedImportTestHost {
            forward_hostgpu_rest!();
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn features(&self) -> &Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.create_calls.lock().unwrap().push(desc.size);
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, buffer: BufferId) {
                self.events.lock().unwrap().push("destroy_buffer");
                self.inner.destroy_buffer(buffer);
            }
            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                start: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                let mut written = self.written_descriptors.lock().unwrap();
                for (i, d) in descriptors.iter().enumerate() {
                    written.push((start + i as u32, d.clone()));
                }
                self.inner.write_descriptors(heap, start, descriptors)
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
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
            fn host_memory_import_alignment(&self) -> Option<u64> {
                Some(self.align)
            }
            unsafe fn import_host_buffer(
                &self,
                desc: &BufferDesc,
                host_ptr: usize,
            ) -> GpuResult<BufferId> {
                self.import_calls
                    .lock()
                    .unwrap()
                    .push((desc.size, host_ptr));
                // MockHost does not override `import_host_buffer`; allocate a mock buffer handle
                // directly on `self.inner` without touching `self.create_calls`.
                self.inner.create_buffer(desc)
            }
        }

        let layout = Layout::from_size_align(LARGE_ROUNDED + ALIGN, ALIGN).unwrap();
        // SAFETY: non-zero page-aligned layout; freed at the end of this test after all COM
        // resources have been released.
        let backing = unsafe { alloc_zeroed(layout) };
        assert!(!backing.is_null());
        let base_addr = backing as usize;
        let committed_len = Arc::new(std::sync::atomic::AtomicUsize::new(LARGE_ROUNDED));
        let query_len = Arc::clone(&committed_len);
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            let len = query_len.load(Ordering::Acquire);
            (addr >= base_addr && addr < base_addr + len).then_some(GuestVirtualAllocation {
                allocation_base: base_addr,
                allocation_size: len,
                region_base: base_addr,
                region_size: len,
                committed: true,
                protection: PAGE_READWRITE,
            })
        });

        let allow_pin = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let pin_calls = Arc::new(Mutex::new(Vec::new()));
        let import_calls = Arc::new(Mutex::new(Vec::new()));
        let create_calls = Arc::new(Mutex::new(Vec::new()));
        let written_descriptors = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let host = Arc::new(PlacedImportTestHost {
            inner: MockHost::new(),
            align: ALIGN as u64,
            import_calls: Arc::clone(&import_calls),
            create_calls: Arc::clone(&create_calls),
            written_descriptors: Arc::clone(&written_descriptors),
            events: Arc::clone(&events),
        });
        let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RecordingPinner {
            allow: Arc::clone(&allow_pin),
            pin_calls: Arc::clone(&pin_calls),
            events: Arc::clone(&events),
        });
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            Some(query),
            None,
            Some(pinner),
            None,
            DeviceOrigin::Xbox,
        );
        let dev_ptr = dev.as_void_ptr();
        let make_buf_desc = |width: u64| D3D12_RESOURCE_DESC {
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
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let create_placed = |addr: u64, width: u64| -> *mut c_void {
            let desc = make_buf_desc(width);
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                dev_xbox_create_placed_resource_x(
                    dev_ptr,
                    addr as usize,
                    &desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            assert!(!out.is_null());
            out
        };
        let release_com = |ptr: *mut c_void| unsafe {
            let vtbl = *(ptr as *const *const IUnknownVtbl);
            ((*vtbl).release)(ptr);
        };

        // 1. Page-aligned 460_800 B buffer aliases the shared UmaAutoImporter slab (rounded size
        //    462_848 B) while preserving logical GetDesc().Width, GPU VA, and zero-copy Map.
        let large_ptr = create_placed(base_addr as u64, LARGE_WIDTH as u64);
        assert_eq!(
            *import_calls.lock().unwrap(),
            vec![(LARGE_ROUNDED as u64, base_addr)]
        );
        assert_eq!(*pin_calls.lock().unwrap(), vec![(base_addr, LARGE_ROUNDED)]);
        assert!(create_calls.lock().unwrap().is_empty());
        let large_res = unsafe { ID3D12Resource::from_raw(large_ptr) }.unwrap();
        assert_eq!(large_res.state.inner.desc.width, LARGE_WIDTH as u64);
        assert_eq!(large_res.state.inner.gpu_address, base_addr as u64);
        assert_eq!(large_res.state.inner.host_buffer_offset(), 0);
        assert_eq!(
            large_res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::default()
        );
        let (slab_id, offset, remaining) = dev
            .state
            .buffer_addrs
            .resolve_covering(base_addr as u64, LARGE_WIDTH as u64)
            .expect("registered slab span");
        assert_eq!(offset, 0);
        assert_eq!(remaining, LARGE_ROUNDED as u64);
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*large_res.vtbl).map)(large_ptr, 0, std::ptr::null(), &mut mapped) },
            S_OK
        );
        assert_eq!(mapped as usize, base_addr);
        unsafe { ((*large_res.vtbl).unmap)(large_ptr, 0, std::ptr::null()) };
        // Dropping an aliased resource does NOT destroy the shared slab.
        release_com(large_ptr);
        assert!(events.lock().unwrap().is_empty());

        // 2. Page-aligned 16 B buffer AND sub-page-aligned 208 B buffer at base + 0x980 reuse the
        //    same shared slab without issuing another import_host_buffer.
        let small_ptr = create_placed(base_addr as u64, SMALL_WIDTH as u64);
        let unaligned_ptr = create_placed(base_addr as u64 + 0x980, 208);
        assert_eq!(import_calls.lock().unwrap().len(), 1);
        assert!(create_calls.lock().unwrap().is_empty());
        let small_res = unsafe { ID3D12Resource::from_raw(small_ptr) }.unwrap();
        let unaligned_res = unsafe { ID3D12Resource::from_raw(unaligned_ptr) }.unwrap();
        assert_eq!(small_res.state.inner.desc.width, SMALL_WIDTH as u64);
        assert_eq!(small_res.state.inner.host_buffer_offset(), 0);
        assert_eq!(unaligned_res.state.inner.desc.width, 208);
        assert_eq!(
            unaligned_res.state.inner.gpu_address,
            base_addr as u64 + 0x980
        );
        assert_eq!(unaligned_res.state.inner.host_buffer_offset(), 0x980);
        assert_eq!(
            unaligned_res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::default()
        );
        let (alias_id, alias_off, alias_rem) = dev
            .state
            .buffer_addrs
            .resolve_covering(base_addr as u64 + 0x980, 208)
            .expect("aliased covering offset");
        assert_eq!(alias_id, slab_id);
        assert_eq!(alias_off, 0x980);
        assert!(alias_rem >= 208);
        let mut mapped_unaligned: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*unaligned_res.vtbl).map)(
                    unaligned_ptr,
                    0,
                    std::ptr::null(),
                    &mut mapped_unaligned,
                )
            },
            S_OK
        );
        assert_eq!(mapped_unaligned as usize, base_addr + 0x980);
        unsafe { ((*unaligned_res.vtbl).unmap)(unaligned_ptr, 0, std::ptr::null()) };

        // SRV and UAV created from the aliased resource carry `slab_bda + 0x980`.
        let mut heap_desc = crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
            ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_ptr,
                    &mut heap_desc as *const _ as *const _,
                    &crate::com::IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap_ptr,
                )
            },
            S_OK
        );
        let heap = unsafe { crate::heap::ID3D12DescriptorHeap::from_raw(heap_ptr) }.unwrap();
        let cpu_start = heap.state.entry.cpu_base();
        let stride = unsafe {
            ((*dev.vtbl).get_descriptor_handle_increment_size)(
                dev_ptr,
                crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        } as usize;
        let srv_desc = crate::types::D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: crate::types::D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 52,
            structure_byte_stride: 4,
        };
        let uav_desc = crate::types::D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: crate::types::D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 0,
            num_elements_or_plane: 52,
            structure_byte_stride: 4,
        };
        written_descriptors.lock().unwrap().clear();
        unsafe {
            ((*dev.vtbl).create_shader_resource_view)(
                dev_ptr,
                unaligned_ptr,
                &srv_desc,
                crate::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start },
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev_ptr,
                unaligned_ptr,
                std::ptr::null_mut(),
                &uav_desc,
                crate::types::D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu_start + stride,
                },
            );
        }
        let slab_bda = host.buffer_address(slab_id).expect("slab bda");
        let captured = written_descriptors.lock().unwrap().clone();
        let written_srv = captured
            .iter()
            .find(|(slot, _)| *slot == 0)
            .map(|(_, d)| d.clone())
            .expect("srv");
        let written_uav = captured
            .iter()
            .find(|(slot, _)| *slot == 1)
            .map(|(_, d)| d.clone())
            .expect("uav");
        match written_srv {
            Descriptor::Buffer(bv) => assert_eq!(bv.address, slab_bda + 0x980),
            other => panic!("expected buffer SRV, got {other:?}"),
        }
        match written_uav {
            Descriptor::Buffer(bv) => assert_eq!(bv.address, slab_bda + 0x980),
            other => panic!("expected buffer UAV, got {other:?}"),
        }
        release_com(heap_ptr);
        release_com(small_ptr);
        release_com(unaligned_ptr);
        // Shared slab stays alive until `dev` (and its `uma_importer`) drop.
        assert!(events.lock().unwrap().is_empty());
        drop(dev);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["destroy_buffer", "pin_dropped"]
        );

        // Helper to build a fresh Xbox test device backed by `backing`.
        let make_xbox_dev = || {
            let q_len = Arc::clone(&committed_len);
            let q: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
                let len = q_len.load(Ordering::Acquire);
                (addr >= base_addr && addr < base_addr + len).then_some(GuestVirtualAllocation {
                    allocation_base: base_addr,
                    allocation_size: len,
                    region_base: base_addr,
                    region_size: len,
                    committed: true,
                    protection: PAGE_READWRITE,
                })
            });
            let p: Arc<dyn GuestMemoryPinner> = Arc::new(RecordingPinner {
                allow: Arc::clone(&allow_pin),
                pin_calls: Arc::clone(&pin_calls),
                events: Arc::clone(&events),
            });
            create_device_with_callbacks_and_origin(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                None,
                Some(q),
                None,
                Some(p),
                None,
                DeviceOrigin::Xbox,
            )
        };
        let create_placed_on = |dev_p: *mut c_void, addr: u64, width: u64| -> *mut c_void {
            let desc = make_buf_desc(width);
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                dev_xbox_create_placed_resource_x(
                    dev_p,
                    addr as usize,
                    &desc as *const D3D12_RESOURCE_DESC as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    &IID_ID3D12RESOURCE as *const GUID as usize,
                    &mut out as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                )
            };
            assert_eq!(hr, S_OK);
            assert!(!out.is_null());
            out
        };

        // 3. When pin_readable rejects the range, fall back cleanly to GuestVaSync.
        let dev_pin = make_xbox_dev();
        import_calls.lock().unwrap().clear();
        pin_calls.lock().unwrap().clear();
        create_calls.lock().unwrap().clear();
        allow_pin.store(false, Ordering::Release);
        let pin_fail_ptr =
            create_placed_on(dev_pin.as_void_ptr(), base_addr as u64, LARGE_WIDTH as u64);
        assert!(import_calls.lock().unwrap().is_empty());
        assert_eq!(*create_calls.lock().unwrap(), vec![LARGE_WIDTH as u64]);
        let pin_fail_res = unsafe { ID3D12Resource::from_raw(pin_fail_ptr) }.unwrap();
        assert_eq!(
            pin_fail_res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome {
                buffers: 0,
                shadow_bytes: 0,
                guest_va_sync_bytes: 0,
                skipped_clean: 1,
            }
        );
        release_com(pin_fail_ptr);
        drop(dev_pin);

        // 4. When only the logical width is committed (rounded tail uncommitted), skip pinning and
        //    fall back cleanly to GuestVaSync.
        let dev_tail = make_xbox_dev();
        import_calls.lock().unwrap().clear();
        pin_calls.lock().unwrap().clear();
        create_calls.lock().unwrap().clear();
        allow_pin.store(true, Ordering::Release);
        committed_len.store(SMALL_WIDTH, Ordering::Release);
        let tail_uncommitted_ptr =
            create_placed_on(dev_tail.as_void_ptr(), base_addr as u64, SMALL_WIDTH as u64);
        assert!(import_calls.lock().unwrap().is_empty());
        assert!(pin_calls.lock().unwrap().is_empty());
        assert_eq!(*create_calls.lock().unwrap(), vec![SMALL_WIDTH as u64]);
        release_com(tail_uncommitted_ptr);
        drop(dev_tail);

        // 5. Placed buffer at base + adjacent raw-VA UmaAutoImporter bind share the same slab with
        //    zero import_overlap.
        committed_len.store(LARGE_ROUNDED, Ordering::Release);
        let dev_share = make_xbox_dev();
        import_calls.lock().unwrap().clear();
        pin_calls.lock().unwrap().clear();
        create_calls.lock().unwrap().clear();
        let share_res = create_placed_on(
            dev_share.as_void_ptr(),
            base_addr as u64,
            SMALL_WIDTH as u64,
        );
        assert_eq!(
            *import_calls.lock().unwrap(),
            vec![(LARGE_ROUNDED as u64, base_addr)]
        );
        assert!(
            dev_share
                .state
                .uma_importer
                .resolve_or_auto_import_buffer(base_addr as u64 + 16, 128)
                .is_ok()
        );
        assert_eq!(import_calls.lock().unwrap().len(), 1);
        release_com(share_res);
        drop(dev_share);

        // 6. Standalone reservation at [base, base + ALIGN) (simulating an oversized standalone
        //    placed import) clamps subsequent adjacent UmaAutoImporter SRV/CBV binds in the same
        //    OS allocation so they succeed with zero import_overlap.
        let dev_clamp = make_xbox_dev();
        import_calls.lock().unwrap().clear();
        pin_calls.lock().unwrap().clear();
        create_calls.lock().unwrap().clear();
        let _standalone_guard = dev_clamp
            .state
            .active_host_imports
            .try_reserve(base_addr, ALIGN)
            .expect("standalone guard");
        let (cbv_bda, cbv_rem) = dev_clamp
            .state
            .uma_importer
            .resolve_or_auto_import_host_address((base_addr + ALIGN + 64) as u64, 256)
            .expect("clamped CBV bind succeeds without import_overlap");
        assert!(cbv_bda != 0);
        assert_eq!(cbv_rem, (LARGE_ROUNDED - ALIGN - 64) as u64);
        assert_eq!(
            *import_calls.lock().unwrap(),
            vec![((LARGE_ROUNDED - ALIGN) as u64, base_addr + ALIGN)]
        );
        // Dropping the standalone guard allows another non-overlapping import on [base, base + ALIGN).
        drop(_standalone_guard);
        drop(dev_clamp);

        // 7. Pre-existing UmaAutoImporter slab + subsequent CreatePlacedResourceX aliases the
        //    existing slab with zero extra import_host_buffer and zero GuestVaSync fallback.
        let dev2 = make_xbox_dev();
        import_calls.lock().unwrap().clear();
        pin_calls.lock().unwrap().clear();
        create_calls.lock().unwrap().clear();
        assert!(
            dev2.state
                .uma_importer
                .resolve_or_auto_import_buffer(base_addr as u64 + 128, 64)
                .is_ok()
        );
        let uma_import_count = import_calls.lock().unwrap().len();
        assert_eq!(uma_import_count, 1);
        let aliased_ptr =
            create_placed_on(dev2.as_void_ptr(), base_addr as u64, SMALL_WIDTH as u64);
        assert_eq!(import_calls.lock().unwrap().len(), uma_import_count);
        assert!(create_calls.lock().unwrap().is_empty());
        let aliased_res = unsafe { ID3D12Resource::from_raw(aliased_ptr) }.unwrap();
        assert_eq!(
            aliased_res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::default()
        );
        release_com(aliased_ptr);
        drop(dev2);
        // SAFETY: all COM objects and host imports referencing `backing` have been dropped.
        unsafe { dealloc(backing, layout) };
    }

    #[test]
    fn xbox_inline_srv_x_uploads_dirty_refreshes_and_cleans_up_on_drop() {
        use std::sync::{Arc, Mutex};

        use crate::com::IID_ID3D12DESCRIPTOR_HEAP;
        use gantry_host_api::command::{
            Barrier as GBarrier, BufferCopy, BufferFill, BufferTextureCopy, CommandListKind,
            DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView,
            RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy,
            VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{
            Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
        };
        use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{
            BufferDesc, MemoryHeapDesc, TextureDesc as GTextureDesc, TextureViewDesc,
        };
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress,
            GpuResult, GraphicsPipelineId, HeapId, HostGpu, MappedRange, RootSignatureId,
            SwapchainId, TextureId, TextureViewId,
        };

        #[derive(Default)]
        struct InlineTexOps {
            created_textures: Vec<GTextureDesc>,
            destroyed_textures: Vec<TextureId>,
            created_views: Vec<TextureViewId>,
            destroyed_views: Vec<TextureViewId>,
            created_buffers: Vec<BufferId>,
            destroyed_buffers: Vec<BufferId>,
            created_fences: Vec<FenceId>,
            destroyed_fences: Vec<FenceId>,
            b2t_copies: Vec<(u32, Vec<u8>)>, // (base_mip, first row bytes)
            wait_idle_calls: u32,
        }

        struct InlineTexHost {
            inner: MockHost,
            ops: Arc<Mutex<InlineTexOps>>,
        }

        impl InlineTexHost {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    inner: MockHost::new(),
                    ops: Arc::new(Mutex::new(InlineTexOps::default())),
                })
            }
        }

        impl HostGpu for InlineTexHost {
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
                let id = self.inner.create_buffer(desc)?;
                self.ops.lock().unwrap().created_buffers.push(id);
                Ok(id)
            }
            fn destroy_buffer(&self, buffer: BufferId) {
                self.ops.lock().unwrap().destroyed_buffers.push(buffer);
                self.inner.destroy_buffer(buffer);
            }
            fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(buffer)
            }
            fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
                self.inner.buffer_address(buffer)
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
            fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                self.ops.lock().unwrap().created_textures.push(desc.clone());
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.ops.lock().unwrap().destroyed_textures.push(texture);
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                let id = self.inner.create_texture_view(desc)?;
                self.ops.lock().unwrap().created_views.push(id);
                Ok(id)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.ops.lock().unwrap().destroyed_views.push(view);
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                start: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, start, descriptors)
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, sig: RootSignatureId) {
                self.inner.destroy_root_signature(sig);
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
            fn barriers(&self, list: CommandListId, barriers: &[GBarrier]) -> GpuResult<()> {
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
                let row_bytes = (copy.extent.width * 4) as usize;
                let mut bytes = vec![0u8; row_bytes];
                if let Ok(mut mapped) =
                    self.inner
                        .map_buffer(copy.buffer, copy.buffer_offset, row_bytes as u64)
                {
                    let _ = mapped.read(0, &mut bytes);
                    self.inner.unmap_buffer(mapped);
                }
                self.ops
                    .lock()
                    .unwrap()
                    .b2t_copies
                    .push((copy.texture.subresource.base_mip, bytes));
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
                self.inner.fill_buffer(list, fill)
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
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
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
                self.ops.lock().unwrap().created_fences.push(id);
                Ok(id)
            }
            fn destroy_fence(&self, fence: FenceId) {
                self.ops.lock().unwrap().destroyed_fences.push(fence);
                self.inner.destroy_fence(fence);
            }
            fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(fence)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(fence, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.ops.lock().unwrap().wait_idle_calls += 1;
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
            fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_reserved_buffer(desc)
            }
            fn create_reserved_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
                self.inner.create_reserved_texture(desc)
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
            fn create_placed_texture(
                &self,
                heap: HeapId,
                offset: u64,
                desc: &GTextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_placed_texture(heap, offset, desc)
            }
        }

        // 2x1 RGBA8 with 2 mips (mip 0 = 8 bytes at offset 0, mip 1 = 4 bytes at offset 8).
        let mut guest_nonzero = vec![0u8; 4096];
        guest_nonzero[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        guest_nonzero[8..12].copy_from_slice(&[9, 10, 11, 12]);
        let mut guest_zero = vec![0u8; 4096];
        let ranges = vec![
            (guest_nonzero.as_ptr() as usize, guest_nonzero.len()),
            (guest_zero.as_ptr() as usize, guest_zero.len()),
        ];
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            ranges.iter().find_map(|&(base, len)| {
                (addr >= base && addr < base + len).then_some(
                    crate::exports::GuestVirtualAllocation {
                        allocation_base: base,
                        allocation_size: len,
                        region_base: base,
                        region_size: len,
                        committed: true,
                        protection: 0x04,
                    },
                )
            })
        });

        let host = InlineTexHost::new();
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let dev = create_device_with_callbacks_and_origin(
            host_dyn,
            None,
            Some(query),
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                dev_create_descriptor_heap(
                    dev.as_void_ptr(),
                    &heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap_ptr,
                )
            },
            S_OK
        );
        let dest = unsafe {
            let heap = crate::heap::ID3D12DescriptorHeap::from_raw(heap_ptr).unwrap();
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.state.entry.cpu_base(),
            }
        };

        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 2,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let srv_nonzero = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            first_element_or_mip: 0,
            num_elements_or_mips: 2,
            gpu_virtual_address: guest_nonzero.as_ptr() as u64,
            ..Default::default()
        };

        // 1. Initial creation uploads both mips with exact guest bytes and sets copy_dest = true.
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "",
            inline_meta: None,
        };
        let hr = unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                &rd,
                &srv_nonzero,
                dest,
                &mut trace,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(trace.status, "written");
        assert_eq!(
            trace.inline_meta,
            Some(XboxCreateSrvXInlineMeta {
                inline: true,
                layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                uploaded: 12,
            })
        );
        {
            let ops = host.ops.lock().unwrap();
            assert_eq!(ops.created_textures.len(), 1);
            assert!(ops.created_textures[0].usage.copy_dest);
            assert_eq!(
                ops.b2t_copies,
                vec![(0, vec![1, 2, 3, 4, 5, 6, 7, 8]), (1, vec![9, 10, 11, 12]),]
            );
        }

        // 2. Clean cache hit skips GPU upload entirely.
        host.ops.lock().unwrap().b2t_copies.clear();
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "",
            inline_meta: None,
        };
        assert_eq!(
            unsafe {
                xbox_create_shader_resource_view_x_inner(
                    dev.as_void_ptr(),
                    &rd,
                    &srv_nonzero,
                    dest,
                    &mut trace,
                )
            },
            S_OK
        );
        assert_eq!(trace.inline_meta.unwrap().uploaded, 0);
        assert!(host.ops.lock().unwrap().b2t_copies.is_empty());

        // 3. Mutating only mip 1 re-uploads only mip 1 with updated bytes.
        guest_nonzero[8..12].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "",
            inline_meta: None,
        };
        assert_eq!(
            unsafe {
                xbox_create_shader_resource_view_x_inner(
                    dev.as_void_ptr(),
                    &rd,
                    &srv_nonzero,
                    dest,
                    &mut trace,
                )
            },
            S_OK
        );
        assert_eq!(trace.inline_meta.unwrap().uploaded, 4);
        assert_eq!(
            host.ops.lock().unwrap().b2t_copies,
            vec![(1, vec![0xAA, 0xBB, 0xCC, 0xDD])]
        );

        // 4. All-zero initial inline texture skips initial upload and uploads once mutated.
        host.ops.lock().unwrap().b2t_copies.clear();
        let srv_zero = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            gpu_virtual_address: guest_zero.as_ptr() as u64,
            ..srv_nonzero
        };
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "",
            inline_meta: None,
        };
        assert_eq!(
            unsafe {
                xbox_create_shader_resource_view_x_inner(
                    dev.as_void_ptr(),
                    &rd,
                    &srv_zero,
                    dest,
                    &mut trace,
                )
            },
            S_OK
        );
        assert_eq!(trace.inline_meta.unwrap().uploaded, 0);
        assert!(host.ops.lock().unwrap().b2t_copies.is_empty());

        guest_zero[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let mut trace = XboxCreateSrvXTrace {
            desc: None,
            status: "",
            inline_meta: None,
        };
        assert_eq!(
            unsafe {
                xbox_create_shader_resource_view_x_inner(
                    dev.as_void_ptr(),
                    &rd,
                    &srv_zero,
                    dest,
                    &mut trace,
                )
            },
            S_OK
        );
        assert_eq!(trace.inline_meta.unwrap().uploaded, 8);
        assert_eq!(
            host.ops.lock().unwrap().b2t_copies,
            vec![(0, vec![0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0])]
        );

        // 5. DeviceState::drop waits idle and cleans up views, staging buffers, fences, and textures.
        unsafe {
            let vtbl = *(heap_ptr as *const *const IUnknownVtbl);
            ((*vtbl).release)(heap_ptr);
        }
        drop(dev);
        let ops = host.ops.lock().unwrap();
        assert!(ops.wait_idle_calls >= 1);
        assert_eq!(ops.destroyed_textures.len(), ops.created_textures.len());
        assert_eq!(ops.destroyed_views.len(), ops.created_views.len());
        assert_eq!(ops.destroyed_buffers.len(), ops.created_buffers.len());
        assert_eq!(ops.destroyed_fences.len(), ops.created_fences.len());
        assert!(!ops.created_fences.is_empty());
        assert!(!ops.created_buffers.is_empty());
    }

    #[test]
    fn parse_pipeline_state_stream_records_reject_reasons() {
        let append_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let align_stream = |buf: &mut Vec<u8>, align: usize| {
            while !buf.len().is_multiple_of(align) {
                buf.push(0);
            }
        };

        // Unknown subobject 23.
        let mut unk23 = Vec::new();
        append_u32(&mut unk23, 23);
        align_stream(&mut unk23, 8);
        let mut t = CreatePipelineStateTrace::default();
        assert_eq!(
            unsafe {
                parse_pipeline_state_stream(
                    unk23.as_ptr(),
                    unk23.len(),
                    DeviceOrigin::Windows,
                    &mut t,
                )
            }
            .err(),
            Some(E_INVALIDARG)
        );
        assert_eq!(t.reject_reason, Some("unknown_subobject"));
        assert_eq!(t.reject_subobj, Some(23));

        // Unsupported DEPTH_STENCIL1 with depth_bounds_test_enable != 0.
        let mut ds1 = D3D12_DEPTH_STENCIL_DESC1::default();
        ds1.depth_bounds_test_enable = 1;
        let mut bounds_stream = Vec::new();
        append_u32(
            &mut bounds_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
        );
        align_stream(&mut bounds_stream, 4);
        let ds1_bytes = unsafe {
            std::slice::from_raw_parts(
                (&ds1 as *const D3D12_DEPTH_STENCIL_DESC1).cast::<u8>(),
                size_of::<D3D12_DEPTH_STENCIL_DESC1>(),
            )
        };
        bounds_stream.extend_from_slice(ds1_bytes);
        align_stream(&mut bounds_stream, STREAM_ALIGN);
        let mut t = CreatePipelineStateTrace::default();
        let parsed = unsafe {
            parse_pipeline_state_stream(
                bounds_stream.as_ptr(),
                bounds_stream.len(),
                DeviceOrigin::Windows,
                &mut t,
            )
        }
        .expect("parses with saw_unsupported");
        assert!(parsed.saw_unsupported);
        assert!(t.ds1_bounds);
        assert_eq!(t.reject_reason, Some("unsupported_depth_bounds"));
        assert_eq!(
            t.reject_subobj,
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1)
        );

        // Unsupported IB_STRIP_CUT_VALUE.
        let mut ib_stream = Vec::new();
        append_u32(
            &mut ib_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
        );
        align_stream(&mut ib_stream, 4);
        append_u32(&mut ib_stream, 2);
        align_stream(&mut ib_stream, STREAM_ALIGN);
        let mut t = CreatePipelineStateTrace::default();
        let parsed = unsafe {
            parse_pipeline_state_stream(
                ib_stream.as_ptr(),
                ib_stream.len(),
                DeviceOrigin::Windows,
                &mut t,
            )
        }
        .expect("parses with saw_unsupported");
        assert!(parsed.saw_unsupported);
        assert_eq!(t.ib_cut, 2);
        assert_eq!(t.reject_reason, Some("unsupported_ib_strip_cut"));
        assert_eq!(
            t.reject_subobj,
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE)
        );

        // Duplicate subobject.
        let mut dup_stream = Vec::new();
        append_u32(
            &mut dup_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
        );
        append_u32(&mut dup_stream, 1);
        append_u32(
            &mut dup_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
        );
        append_u32(&mut dup_stream, 1);
        let mut t = CreatePipelineStateTrace::default();
        assert_eq!(
            unsafe {
                parse_pipeline_state_stream(
                    dup_stream.as_ptr(),
                    dup_stream.len(),
                    DeviceOrigin::Windows,
                    &mut t,
                )
            }
            .err(),
            Some(E_INVALIDARG)
        );
        assert_eq!(t.reject_reason, Some("duplicate_subobject"));
        assert_eq!(
            t.reject_subobj,
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK)
        );

        // Patch topology and render target count tracking.
        let mut patch_rt_stream = Vec::new();
        append_u32(
            &mut patch_rt_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        );
        let rt = D3D12_RT_FORMAT_ARRAY {
            rt_formats: [DXGI_FORMAT_R8G8B8A8_UNORM; 8],
            num_render_targets: 2,
        };
        let rt_bytes = unsafe {
            std::slice::from_raw_parts(
                (&rt as *const D3D12_RT_FORMAT_ARRAY).cast::<u8>(),
                size_of::<D3D12_RT_FORMAT_ARRAY>(),
            )
        };
        patch_rt_stream.extend_from_slice(rt_bytes);
        align_stream(&mut patch_rt_stream, STREAM_ALIGN);
        append_u32(
            &mut patch_rt_stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        );
        append_u32(&mut patch_rt_stream, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH);
        let mut t = CreatePipelineStateTrace::default();
        let parsed = unsafe {
            parse_pipeline_state_stream(
                patch_rt_stream.as_ptr(),
                patch_rt_stream.len(),
                DeviceOrigin::Windows,
                &mut t,
            )
        }
        .expect("parses with saw_unsupported");
        assert!(parsed.saw_unsupported);
        assert_eq!(t.rts_count, 2);
        assert_eq!(t.reject_reason, Some("unsupported_patch_topology"));
        assert_eq!(
            t.reject_subobj,
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
        );
        assert_eq!(t.rejected_topo, Some(D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH));

        // Console primitive topology types (0, 19, 32): accepted on Xbox, rejected on Windows.
        for topo in [
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD,
        ] {
            let mut stream = Vec::new();
            append_u32(
                &mut stream,
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            );
            append_u32(&mut stream, topo);
            let mut tx = CreatePipelineStateTrace::default();
            let parsed = unsafe {
                parse_pipeline_state_stream(
                    stream.as_ptr(),
                    stream.len(),
                    DeviceOrigin::Xbox,
                    &mut tx,
                )
            }
            .expect("Xbox must accept console primitive topology type");
            assert!(!parsed.saw_unsupported);
            assert_eq!(parsed.primitive_topology, Some(topo));
            assert_eq!(
                d3d12_topology_type_to_gantry(topo),
                gantry_host_api::pipeline::PrimitiveTopology::TriangleList
            );
            assert_eq!(tx.rejected_topo, None);

            let mut tw = CreatePipelineStateTrace::default();
            assert_eq!(
                unsafe {
                    parse_pipeline_state_stream(
                        stream.as_ptr(),
                        stream.len(),
                        DeviceOrigin::Windows,
                        &mut tw,
                    )
                }
                .err(),
                Some(E_INVALIDARG),
                "Windows must reject console topology {topo}"
            );
            assert_eq!(tw.reject_reason, Some("invalid_desc"));
            assert_eq!(
                tw.reject_subobj,
                Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
            );
            assert_eq!(tw.rejected_topo, Some(topo));
        }

        // Unknown topology values remain rejected on both Xbox and Windows with rejected_topo set.
        for bad_topo in [5u32, 18, 33, 999] {
            let mut stream = Vec::new();
            append_u32(
                &mut stream,
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            );
            append_u32(&mut stream, bad_topo);
            for origin in [DeviceOrigin::Xbox, DeviceOrigin::Windows] {
                let mut t = CreatePipelineStateTrace::default();
                assert_eq!(
                    unsafe {
                        parse_pipeline_state_stream(stream.as_ptr(), stream.len(), origin, &mut t)
                    }
                    .err(),
                    Some(E_INVALIDARG)
                );
                assert_eq!(t.reject_reason, Some("invalid_desc"));
                assert_eq!(
                    t.reject_subobj,
                    Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY)
                );
                assert_eq!(t.rejected_topo, Some(bad_topo));
            }
        }

        // If an earlier unsupported subobject already set reject_reason, later PATCH does not overwrite rejected_topo.
        let mut earlier_then_patch = ib_stream.clone();
        append_u32(
            &mut earlier_then_patch,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        );
        append_u32(&mut earlier_then_patch, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH);
        let mut t = CreatePipelineStateTrace::default();
        let parsed = unsafe {
            parse_pipeline_state_stream(
                earlier_then_patch.as_ptr(),
                earlier_then_patch.len(),
                DeviceOrigin::Xbox,
                &mut t,
            )
        }
        .expect("parses with saw_unsupported");
        assert!(parsed.saw_unsupported);
        assert_eq!(t.reject_reason, Some("unsupported_ib_strip_cut"));
        assert_eq!(t.rejected_topo, None);
    }

    struct MirrorTestHost {
        inner: MockHost,
        writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
        copies: Mutex<Vec<Vec<DescriptorCopy>>>,
        flushes: Mutex<Vec<DescriptorRange>>,
    }

    impl MirrorTestHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                writes: Mutex::new(Vec::new()),
                copies: Mutex::new(Vec::new()),
                flushes: Mutex::new(Vec::new()),
            }
        }

        fn last_write(&self, heap: DescriptorHeapId, slot: u32) -> Option<Descriptor> {
            let writes = self.writes.lock().unwrap();
            for (h, first, descs) in writes.iter().rev() {
                if *h == heap {
                    let end = first.saturating_add(descs.len() as u32);
                    if slot >= *first && slot < end {
                        return Some(descs[(slot - *first) as usize]);
                    }
                }
            }
            None
        }

        fn write_count(&self, heap: DescriptorHeapId, slot: u32) -> usize {
            let writes = self.writes.lock().unwrap();
            writes
                .iter()
                .filter(|(h, first, descs)| {
                    *h == heap && slot >= *first && slot < first.saturating_add(descs.len() as u32)
                })
                .count()
        }

        fn copy_count(&self) -> usize {
            self.copies.lock().unwrap().len()
        }
    }

    impl HostGpu for MirrorTestHost {
        forward_hostgpu_rest!();

        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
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
            self.inner.write_descriptors(heap, first, descriptors)?;
            self.writes
                .lock()
                .unwrap()
                .push((heap, first, descriptors.to_vec()));
            Ok(())
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)?;
            self.copies.lock().unwrap().push(copies.to_vec());
            Ok(())
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.flushes.lock().unwrap().push(range);
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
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
        fn set_scissors(&self, list: CommandListId, scissor: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissor)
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
    }

    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    struct AlignedDescSlot([u64; 4]);

    struct StaticPin;
    impl crate::exports::GuestMemoryPin for StaticPin {}

    struct RangePinner {
        base: usize,
        len: usize,
        writable: bool,
    }
    impl GuestMemoryPinner for RangePinner {
        fn pin_readable(
            &self,
            addr: usize,
            size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            let end = addr.checked_add(size)?;
            let my_end = self.base.checked_add(self.len)?;
            (addr >= self.base && end <= my_end)
                .then(|| Box::new(StaticPin) as Box<dyn crate::exports::GuestMemoryPin>)
        }
        fn pin_writable(
            &self,
            addr: usize,
            size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            if !self.writable {
                return None;
            }
            self.pin_readable(addr, size)
        }
    }

    fn make_placed_heap(
        dev: &ComPtr<ID3D12Device>,
        ty: u32,
        num_descriptors: u32,
        flags: u32,
        backing_addr: usize,
    ) -> ComPtr<crate::heap::ID3D12DescriptorHeap> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty,
            num_descriptors,
            flags,
            node_mask: 0,
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        let mut desc_out = None;
        let mut riid_out = None;
        let (hr, _) = create_descriptor_heap_inner_with_probe(
            dev.as_void_ptr(),
            &desc,
            std::ptr::null(),
            &mut out,
            &mut desc_out,
            &mut riid_out,
            |_| {
                Some(DescriptorPlacementExtension {
                    address: backing_addr as u64,
                    size: u64::from(num_descriptors) * DESCRIPTOR_HANDLE_INCREMENT as u64,
                })
            },
            |_, _| true,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        unsafe { ComPtr::from_raw_owned(out.cast::<crate::heap::ID3D12DescriptorHeap>()) }
    }

    fn make_owned_heap(
        dev: &ComPtr<ID3D12Device>,
        ty: u32,
        num_descriptors: u32,
        flags: u32,
    ) -> ComPtr<crate::heap::ID3D12DescriptorHeap> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty,
            num_descriptors,
            flags,
            node_mask: 0,
        };
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            dev_create_descriptor_heap(dev.as_void_ptr(), &desc, std::ptr::null(), &mut out)
        };
        assert_eq!(hr, S_OK);
        unsafe { ComPtr::from_raw_owned(out.cast::<crate::heap::ID3D12DescriptorHeap>()) }
    }

    fn write_test_cbv(dev: &ComPtr<ID3D12Device>, host_addr: u64, size: u32, dest_ptr: usize) {
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: host_addr,
            size_in_bytes: size,
        };
        unsafe {
            dev_create_constant_buffer_view(
                dev.as_void_ptr(),
                &desc,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dest_ptr },
            );
        }
    }

    #[test]
    fn xbox_vs_windows_copy_descriptors_shader_visible_source() {
        for origin in [DeviceOrigin::Windows, DeviceOrigin::Xbox] {
            let host = Arc::new(MirrorTestHost::new());
            let dev = create_device_with_callbacks_and_origin(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                None,
                None,
                None,
                None,
                None,
                origin,
            );
            let sv_src = make_owned_heap(
                &dev,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                8,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            );
            let sv_dst = make_owned_heap(
                &dev,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                8,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            );
            let buf_id = host
                .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
                .unwrap();
            let buf_addr = host.buffer_address(buf_id).unwrap();
            dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
            write_test_cbv(&dev, buf_addr, 256, sv_src.state.entry.cpu_base());

            // Cross-heap SHADER_VISIBLE -> SHADER_VISIBLE CopyDescriptorsSimple.
            unsafe {
                dev_copy_descriptors_simple(
                    dev.as_void_ptr(),
                    1,
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: sv_dst.state.entry.cpu_base(),
                    },
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: sv_src.state.entry.cpu_base(),
                    },
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            // Same-heap CopyDescriptors from slot 0 to slot 3.
            let dst_handles = [D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: sv_src.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT,
            }];
            let src_handles = [D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: sv_src.state.entry.cpu_base(),
            }];
            let sizes = [1u32];
            unsafe {
                dev_copy_descriptors(
                    dev.as_void_ptr(),
                    1,
                    dst_handles.as_ptr().cast(),
                    sizes.as_ptr(),
                    1,
                    src_handles.as_ptr().cast(),
                    sizes.as_ptr(),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            let expected_slot =
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(buf_addr, 256)));
            if origin == DeviceOrigin::Windows {
                assert_eq!(host.copy_count(), 0);
                assert_eq!(
                    sv_dst.state.entry.slots.read().unwrap()[0],
                    CpuDescriptorSlot::Empty
                );
                assert_eq!(
                    sv_src.state.entry.slots.read().unwrap()[3],
                    CpuDescriptorSlot::Empty
                );
            } else {
                assert_eq!(host.copy_count(), 2);
                assert_eq!(sv_dst.state.entry.slots.read().unwrap()[0], expected_slot);
                assert_eq!(sv_src.state.entry.slots.read().unwrap()[3], expected_slot);
                let src_tok = unsafe { *(sv_src.state.entry.cpu_base() as *const [u64; 4]) };
                let dst_tok = unsafe { *(sv_dst.state.entry.cpu_base() as *const [u64; 4]) };
                let same_tok = unsafe {
                    *((sv_src.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT)
                        as *const [u64; 4])
                };
                assert_eq!(src_tok[0], crate::heap::XBOX_DESC_TOKEN_MAGIC);
                assert_eq!(dst_tok, src_tok);
                assert_eq!(same_tok, src_tok);
            }
            host.destroy_buffer(buf_id);
        }
    }

    #[test]
    fn xbox_direct_memcpy_table_bindless_uav_and_clear() {
        let host = Arc::new(MirrorTestHost::new());
        let mut backing = vec![AlignedDescSlot([0u64; 4]); 16];
        let base = backing.as_mut_ptr() as usize;
        let byte_len = backing.len() * size_of::<AlignedDescSlot>();
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            (addr >= base && addr < base + byte_len).then_some(
                crate::exports::GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: byte_len,
                    region_base: base,
                    region_size: byte_len,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                },
            )
        });
        let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RangePinner {
            base,
            len: byte_len,
            writable: true,
        });
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            Some(query),
            None,
            Some(pinner),
            None,
            DeviceOrigin::Xbox,
        );
        let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, 0);
        let sampler_heap = make_owned_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let placed = make_placed_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            16,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            base,
        );
        let placed_host_heap = placed.state.entry.host_heap.unwrap();

        let buf_id = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .unwrap();
        let buf_addr = host.buffer_address(buf_id).unwrap();
        dev.state.buffer_addrs.insert(buf_addr, 512, buf_id);
        let cbv_desc = Descriptor::Buffer(BufferView::raw(buf_addr, 256));
        write_test_cbv(&dev, buf_addr, 256, staging.state.entry.cpu_base());

        // Create a 2D array UAV with non-zero mip/layer metadata on staging slot 1.
        let tex_id = host
            .create_texture(&TextureDesc {
                width: 8,
                height: 8,
                depth: 1,
                array_layers: 4,
                mip_levels: 3,
                format: Format::R8G8B8A8Unorm,
                sample_count: 1,
                usage: gantry_host_api::resource::TextureUsage {
                    sampled: true,
                    unordered_access: true,
                    ..Default::default()
                },
                dimension: gantry_host_api::resource::TextureDimension::D2,
                memory: MemoryClass::Device,
                initial_state: gantry_host_api::resource::ResourceState::UnorderedAccess,
            })
            .unwrap();
        let tex_res = new_resource(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                width: 8,
                height: 8,
                depth_or_array_size: 4,
                mip_levels: 3,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &dev.state.upload_tracker,
        );
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 5, // Texture2DArray
            first_element_or_mip: 1u64 | (2u64 << 32),
            num_elements_or_plane: 2,
            structure_byte_stride: 0,
        };
        unsafe {
            dev_create_unordered_access_view(
                dev.as_void_ptr(),
                tex_res.as_void_ptr(),
                std::ptr::null_mut(),
                &uav_desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT,
                },
            );
        }
        let expected_uav_sub = Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 2,
            layer_count: 2,
        });
        assert_eq!(staging.state.entry.get_uav_subresource(1), expected_uav_sub);
        let expected_uav_slot = staging.state.entry.slots.read().unwrap()[1];

        // Create a sampler token on the sampler heap (wrong heap type for CBV/SRV/UAV).
        let samp = D3D12_SAMPLER_DESC::default();
        unsafe {
            dev_create_sampler(
                dev.as_void_ptr(),
                &samp,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: sampler_heap.state.entry.cpu_base(),
                },
            );
        }
        // Persistent CBV created directly in placed slot 4.
        write_test_cbv(&dev, buf_addr, 128, base + 4 * DESCRIPTOR_HANDLE_INCREMENT);
        let persistent_cbv = Descriptor::Buffer(BufferView::raw(buf_addr, 128));

        // Direct CPU memcpy of tokens BEFORE SetGraphicsRootDescriptorTable (slots 2 and 3).
        let tok0 = unsafe { *(staging.state.entry.cpu_base() as *const [u64; 4]) };
        let tok1 = unsafe {
            *((staging.state.entry.cpu_base() + DESCRIPTOR_HANDLE_INCREMENT) as *const [u64; 4])
        };
        let samp_tok = unsafe { *(sampler_heap.state.entry.cpu_base() as *const [u64; 4]) };
        backing[2].0 = tok0;
        backing[3].0 = tok1;

        // Build a root signature with 1 table covering 4 SRV/UAV slots (2..6) and record it.
        let root_sig = new_root_signature(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            host.create_root_signature(&RootSignatureDesc::new(&[]))
                .unwrap(),
            vec![crate::root_sig::RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![gantry_host_api::pipeline::TableRange::new(
                    DescriptorKind::ShaderResourceView,
                    4,
                )],
            }],
            Vec::new(),
        );
        let cmd = crate::cmdlist::new_xbox_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.upload_tracker),
            Arc::clone(&dev.state.descriptors),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
        );
        unsafe {
            let xvtbl = &*(cmd.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
            (xvtbl.set_graphics_root_signature)(cmd.as_void_ptr(), root_sig.as_void_ptr());
            (xvtbl.set_graphics_root_descriptor_table)(
                cmd.as_void_ptr(),
                0,
                crate::heap::encode_gpu_handle(placed.state.heap_id, 2),
            );
        }
        // Case A: mirrored immediately by record_root_table!
        assert_eq!(host.last_write(placed_host_heap, 2), Some(cbv_desc));
        assert_eq!(
            CpuDescriptorSlot::Shader(host.last_write(placed_host_heap, 3).unwrap()),
            expected_uav_slot
        );
        assert_eq!(placed.state.entry.get_uav_subresource(3), expected_uav_sub);

        // Case B: direct CPU memcpy AFTER SetGraphicsRootDescriptorTable (slot 5 inside table,
        // slot 10 bindless outside table), plus corrupted checksum (slot 11) and wrong heap type
        // (slot 12).
        backing[5].0 = tok0;
        backing[10].0 = backing[4].0;
        backing[11].0 = [tok0[0], tok0[1], tok0[2] ^ 0xFF, 0];
        backing[12].0 = samp_tok;
        let writes_before_11 = host.write_count(placed_host_heap, 11);
        let writes_before_12 = host.write_count(placed_host_heap, 12);
        unsafe {
            assert_eq!(((*cmd.vtbl).close)(cmd.as_void_ptr()), S_OK);
            let list_arr = [cmd.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
        }
        assert_eq!(host.last_write(placed_host_heap, 5), Some(cbv_desc));
        assert_eq!(host.last_write(placed_host_heap, 10), Some(persistent_cbv));
        assert_eq!(host.write_count(placed_host_heap, 11), writes_before_11);
        assert_eq!(host.write_count(placed_host_heap, 12), writes_before_12);

        // Zeroing slot 10 clears it to a null BufferView on next submit.
        backing[10].0 = [0; 4];
        unsafe {
            let list_arr = [cmd.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, list_arr.as_ptr());
        }
        assert_eq!(
            host.last_write(placed_host_heap, 10),
            Some(Descriptor::Buffer(BufferView::raw(0, 0)))
        );
        host.destroy_buffer(buf_id);
        drop(tex_res);
    }

    #[test]
    fn xbox_chained_create_memcpy_copy_descriptors_coherent() {
        let host = Arc::new(MirrorTestHost::new());
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let stage_a = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
        let stage_b = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, 0);
        let sv_dst = make_owned_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        let buf_id = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .unwrap();
        let buf_addr = host.buffer_address(buf_id).unwrap();
        dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
        write_test_cbv(&dev, buf_addr, 256, stage_a.state.entry.cpu_base());

        // Raw CPU memcpy between non-shader-visible staging heaps A -> B.
        unsafe {
            std::ptr::copy_nonoverlapping(
                stage_a.state.entry.cpu_base() as *const u8,
                stage_b.state.entry.cpu_base() as *mut u8,
                DESCRIPTOR_HANDLE_INCREMENT,
            );
            dev_copy_descriptors_simple(
                dev.as_void_ptr(),
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: sv_dst.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: stage_b.state.entry.cpu_base(),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let expected = Descriptor::Buffer(BufferView::raw(buf_addr, 256));
        assert_eq!(
            sv_dst.state.entry.slots.read().unwrap()[2],
            CpuDescriptorSlot::Shader(expected)
        );
        let dst_tok = unsafe {
            *((sv_dst.state.entry.cpu_base() + 2 * DESCRIPTOR_HANDLE_INCREMENT) as *const [u64; 4])
        };
        assert_eq!(dst_tok[0], crate::heap::XBOX_DESC_TOKEN_MAGIC);

        // Zeroing stage_b slot 0 clears its stale Shader mirror before the next CopyDescriptors*.
        unsafe {
            std::ptr::write_bytes(
                stage_b.state.entry.cpu_base() as *mut u8,
                0,
                DESCRIPTOR_HANDLE_INCREMENT,
            );
            dev_copy_descriptors_simple(
                dev.as_void_ptr(),
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: sv_dst.state.entry.cpu_base() + 3 * DESCRIPTOR_HANDLE_INCREMENT,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: stage_b.state.entry.cpu_base(),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let null_cbv = Descriptor::Buffer(BufferView::raw(0, 0));
        assert_eq!(
            sv_dst.state.entry.slots.read().unwrap()[3],
            CpuDescriptorSlot::Shader(null_cbv)
        );
        host.destroy_buffer(buf_id);
    }

    #[test]
    fn xbox_placed_uncommitted_and_readonly_ranges_skip_without_fault() {
        let host = Arc::new(MirrorTestHost::new());
        let bogus_addr = 0xDEAD_0000usize;
        let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: addr & !0xFFF,
                allocation_size: 0x1000,
                region_base: addr & !0xFFF,
                region_size: 0x1000,
                committed: false,
                protection: 0x01, // PAGE_NOACCESS
            })
        });
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            None,
            Some(query),
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let placed = make_placed_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            bogus_addr,
        );
        let buf_id = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .unwrap();
        let buf_addr = host.buffer_address(buf_id).unwrap();
        dev.state.buffer_addrs.insert(buf_addr, 256, buf_id);
        write_test_cbv(&dev, buf_addr, 256, bogus_addr);
        dev.state
            .descriptors
            .sync_heap_range(&*dev.state.host, &placed.state.entry, 0, 4, "table");
        dev.state
            .descriptors
            .sync_all_shader_visible_heaps(&*dev.state.host);

        // Read-only pinner rejects token writes without faulting.
        let mut ro_backing = vec![AlignedDescSlot([0u64; 4]); 2];
        let ro_base = ro_backing.as_mut_ptr() as usize;
        let ro_pinner: Arc<dyn GuestMemoryPinner> = Arc::new(RangePinner {
            base: ro_base,
            len: ro_backing.len() * size_of::<AlignedDescSlot>(),
            writable: false,
        });
        dev.state
            .descriptors
            .set_memory_hooks(None, Some(ro_pinner));
        let ro_placed = make_placed_heap(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ro_base,
        );
        let tok = dev
            .state
            .descriptors
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(BufferView::raw(buf_addr, 64)),
                None,
            )
            .unwrap();
        assert!(
            !dev.state
                .descriptors
                .write_xbox_slot_token(&ro_placed.state.entry, 0, tok)
        );
        assert_eq!(ro_backing[0].0, [0; 4]);

        // Query callback must NOT run under `last_synced` (same-thread re-entrant lock check).
        let placed_entry_for_cb = Arc::clone(&placed.state.entry);
        let reentrant_query: crate::exports::VirtualAllocationQueryCallback =
            Arc::new(move |addr| {
                placed_entry_for_cb.set_last_synced_word(0, 0);
                Some(crate::exports::GuestVirtualAllocation {
                    allocation_base: addr & !0xFFF,
                    allocation_size: 0x1000,
                    region_base: addr & !0xFFF,
                    region_size: 0x1000,
                    committed: false,
                    protection: 0x01,
                })
            });
        dev.state
            .descriptors
            .set_memory_hooks(Some(reentrant_query), None);
        dev.state
            .descriptors
            .sync_heap_range(&*dev.state.host, &placed.state.entry, 0, 4, "table");
        host.destroy_buffer(buf_id);
    }
}
