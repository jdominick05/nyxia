//! `ID3D12Device` COM vtable layout, `device_vtbl!` macro, static tables, and `ID3D12Object` stubs.

use crate::com::{E_NOTIMPL, GUID, HRESULT, IUnknownVtbl, S_OK, unknown_vtbl};
use crate::device_stubs::{
    dev_add_to_state_object, dev_check_driver_matching_identifier, dev_create_command_queue1,
    dev_create_committed_resource1, dev_create_lifetime_tracker, dev_create_meta_command,
    dev_create_pipeline_library, dev_create_protected_resource_session,
    dev_create_protected_resource_session1, dev_create_reserved_resource,
    dev_create_reserved_resource1, dev_create_sampler_feedback_unordered_access_view,
    dev_create_shared_handle, dev_create_state_object, dev_enqueue_make_resident,
    dev_enumerate_meta_command_parameters, dev_enumerate_meta_commands, dev_evict,
    dev_get_adapter_luid, dev_get_custom_heap_properties, dev_get_device_removed_reason,
    dev_get_raytracing_acceleration_structure_prebuild_info, dev_get_resource_tiling,
    dev_make_resident, dev_open_existing_heap_from_file_mapping, dev_open_shared_handle,
    dev_open_shared_handle_by_name, dev_remove_device, dev_set_background_processing_mode,
    dev_set_event_on_multiple_fence_completion, dev_set_residency_priority,
    dev_set_stable_power_state, dev_shader_cache_control,
};
use crate::dxgi::LUID;
use crate::trace::trace_device_slot;
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_FEATURE, D3D12_FENCE_FLAGS,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_DESC, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE, D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_QUERY_HEAP_DESC, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_STATES, D3D12_SAMPLER_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT,
};
use std::ffi::c_void;

use super::descriptors::{
    dev_copy_descriptors, dev_copy_descriptors_simple, dev_create_constant_buffer_view,
    dev_create_depth_stencil_view, dev_create_descriptor_heap, dev_create_render_target_view,
    dev_create_sampler, dev_create_sampler2, dev_create_shader_resource_view,
    dev_create_unordered_access_view, dev_get_descriptor_handle_increment_size,
};
use super::pipelines::{
    dev_create_compute_pipeline_state, dev_create_graphics_pipeline_state,
    dev_create_pipeline_state, dev_create_root_signature,
};
use super::resources::{
    dev_create_committed_resource, dev_create_committed_resource2, dev_create_committed_resource3,
    dev_create_heap, dev_create_heap1, dev_create_placed_resource, dev_create_placed_resource1,
    dev_create_placed_resource2, dev_create_reserved_resource2,
    dev_open_existing_heap_from_address,
};
use super::sync::{
    dev_create_command_allocator, dev_create_command_list, dev_create_command_list1,
    dev_create_command_queue, dev_create_command_signature, dev_create_fence,
    dev_create_query_heap, dev_create_shader_cache_session, dev_get_copyable_footprints,
    dev_get_copyable_footprints1, dev_get_resource_allocation_info,
    dev_get_resource_allocation_info1, dev_get_resource_allocation_info2,
};
use super::xbox_slots::{
    dev_xbox_committed_resource_slot76, dev_xbox_create_command_list_x,
    dev_xbox_create_command_queue_x, dev_xbox_create_compute_pipeline_state_x,
    dev_xbox_create_sampler_x, dev_xbox_create_shader_resource_view_x,
    dev_xbox_create_unordered_access_view_x, dev_xbox_map_virtual_memory_x,
    dev_xbox_schedule_frame_event_x, dev_xbox_set_frame_interval_x,
};
use super::{DeviceState, dev_check_feature_support, dev_get_node_count};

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
    /// `ID3D12Device4::CreateCommandList1` (slot 51).
    pub create_command_list1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            D3D12_COMMAND_LIST_TYPE,
            u32,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    ),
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
    /// `ID3D12Device4::GetResourceAllocationInfo1` (slot 56, dual-convention sret).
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
    /// `ID3D12Device8::GetResourceAllocationInfo2` (slot 68, dual-convention sret).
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
    /// `ID3D12Device8::GetCopyableFootprints1` (slot 72).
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
    /// Slot 76: Windows-origin `ID3D12Device10::CreateCommittedResource3` /
    /// Xbox-origin committed creation in either of two shapes. Argument 8 is pointer-sized
    /// because it is a pointer in the short shape and a `UINT` count in the long one.
    pub create_committed_resource3: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_FLAGS,
            *const D3D12_RESOURCE_DESC1,
            D3D12_BARRIER_LAYOUT,
            *const c_void,
            *mut c_void,
            usize,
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

macro_rules! device_vtbl {
    ($slot48:ident, $slot61:ident, $slot62:ident, $slot70:ident, $slot71:ident, $slot73:ident, $slot74:ident, $slot76:ident, $slot78:ident, $slot79:ident, $discovery:expr) => {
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
            create_committed_resource3: $slot76,
            create_placed_resource2: dev_create_placed_resource2,
            create_reserved_resource2: $slot78,
            create_sampler2: $slot79,
            xbox_discovery: $discovery,
        }
    };
}

pub(super) static DEVICE_VTBL: ID3D12DeviceVtbl = device_vtbl!(
    dev_open_existing_heap_from_address,
    dev_create_meta_command,
    dev_create_state_object,
    dev_create_placed_resource1,
    dev_create_sampler_feedback_unordered_access_view,
    dev_create_shader_cache_session,
    dev_shader_cache_control,
    dev_create_committed_resource3,
    dev_create_reserved_resource2,
    dev_create_sampler2,
    crate::xbox_device::discovery_vtbl()
);

pub(super) static XBOX_DEVICE_VTBL: ID3D12DeviceVtbl = device_vtbl!(
    dev_xbox_create_command_queue_x,
    dev_xbox_create_sampler_x,
    dev_xbox_create_compute_pipeline_state_x,
    dev_xbox_create_shader_resource_view_x,
    dev_xbox_create_unordered_access_view_x,
    dev_xbox_create_command_list_x,
    dev_xbox_map_virtual_memory_x,
    dev_xbox_committed_resource_slot76,
    dev_xbox_set_frame_interval_x,
    dev_xbox_schedule_frame_event_x,
    crate::xbox_device::discovery_vtbl_xbox()
);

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
