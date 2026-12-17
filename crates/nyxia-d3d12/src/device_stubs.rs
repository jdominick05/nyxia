//! New public `ID3D12Device`..`ID3D12Device11` vtable stubs (slots 23..=79).
//!
//! Every function here is a clean-room, argument-safe refusal or minimal value stub for a public
//! Windows SDK `um/d3d12.h` method that was absent from the compressed 29-slot table. No function
//! reads through an unvalidated pointer argument; each emits a first-hit slot trace on entry.
//! Struct-returning slots accept both calling conventions through the live-device registry: guest
//! sret-first (`arg1 = result`, `arg2 = this`) and MSVC instance-member order (`arg1 = this`,
//! `arg2 = result`). They write only through a non-null, aligned, non-device `result` pointer and
//! return that pointer in `rax`, and never dereference `this`.

use std::ffi::c_void;
use std::mem::align_of;

use crate::com::{E_NOTIMPL, HRESULT, S_OK};
use crate::device_registry::resolve_sret_call;
use crate::dxgi::LUID;
use crate::trace::trace_device_slot;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_DESC,
};

macro_rules! hresult_notimpl_stub {
    ($name:ident, $slot:expr, $method:literal) => {
        /// Traced `E_NOTIMPL` COM stub that never dereferences its arguments.
        pub(crate) unsafe extern "win64" fn $name(
            this: *mut c_void,
            _arg1: usize,
            _arg2: usize,
            _arg3: usize,
        ) -> HRESULT {
            trace_device_slot($slot, $method, this);
            E_NOTIMPL
        }
    };
}

pub(crate) unsafe extern "win64" fn dev_copy_descriptors(
    this: *mut c_void,
    _num_dest_ranges: u32,
    _dest_range_starts: *const c_void,
    _dest_range_sizes: *const u32,
    _num_src_ranges: u32,
    _src_range_starts: *const c_void,
    _src_range_sizes: *const u32,
    _heaps_type: u32,
) {
    trace_device_slot(23, "CopyDescriptors", this);
}

pub(crate) unsafe extern "win64" fn dev_copy_descriptors_simple(
    this: *mut c_void,
    _num_descriptors: u32,
    _dest_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    _src_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    _heaps_type: u32,
) {
    trace_device_slot(24, "CopyDescriptorsSimple", this);
}

/// `ID3D12Device::GetCustomHeapProperties` (slot 26): map UPLOAD/READBACK through, default others.
///
/// Dual-convention sret: `arg1` is either the registered device `this` with `result` in `arg2`
/// (MSVC member order), or the guest sret buffer with `this` in `arg2`; `r8d = node_mask`,
/// `r9d = heap_type`. `this` is never dereferenced; the aggregate is written only through a
/// non-null, aligned, non-device `result`, which is also returned in `rax`.
pub(crate) unsafe extern "win64" fn dev_get_custom_heap_properties(
    arg1: *mut c_void,
    arg2: *mut c_void,
    node_mask: u32,
    heap_type: D3D12_HEAP_TYPE,
) -> *mut D3D12_HEAP_PROPERTIES {
    let call = resolve_sret_call(arg1, arg2);
    trace_device_slot(26, "GetCustomHeapProperties", call.this);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_HEAP_PROPERTIES>() != 0
    {
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_HEAP_PROPERTIES;
    let ty = match heap_type {
        D3D12_HEAP_TYPE_UPLOAD => D3D12_HEAP_TYPE_UPLOAD,
        D3D12_HEAP_TYPE_READBACK => D3D12_HEAP_TYPE_READBACK,
        _ => D3D12_HEAP_TYPE_DEFAULT,
    };
    // SAFETY: `result` was resolved as non-device, checked non-null and aligned, and is
    // caller-provided writable out storage.
    unsafe {
        *result = D3D12_HEAP_PROPERTIES {
            ty,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: node_mask,
            visible_node_mask: node_mask,
        };
    }
    result
}

hresult_notimpl_stub!(dev_create_reserved_resource, 30, "CreateReservedResource");
hresult_notimpl_stub!(dev_create_shared_handle, 31, "CreateSharedHandle");
hresult_notimpl_stub!(dev_open_shared_handle, 32, "OpenSharedHandle");
hresult_notimpl_stub!(dev_open_shared_handle_by_name, 33, "OpenSharedHandleByName");
hresult_notimpl_stub!(dev_make_resident, 34, "MakeResident");
hresult_notimpl_stub!(dev_evict, 35, "Evict");

/// `ID3D12Device::GetDeviceRemovedReason` (slot 37): the synthetic device is never removed.
pub(crate) unsafe extern "win64" fn dev_get_device_removed_reason(this: *mut c_void) -> HRESULT {
    trace_device_slot(37, "GetDeviceRemovedReason", this);
    S_OK
}

hresult_notimpl_stub!(dev_create_query_heap, 39, "CreateQueryHeap");
hresult_notimpl_stub!(dev_set_stable_power_state, 40, "SetStablePowerState");
hresult_notimpl_stub!(dev_create_command_signature, 41, "CreateCommandSignature");

pub(crate) unsafe extern "win64" fn dev_get_resource_tiling(
    this: *mut c_void,
    _resource: *mut c_void,
    _num_tiles_for_entire_resource: *mut u32,
    _packed_mip_desc: *mut c_void,
    _standard_tile_shape: *mut c_void,
    _num_subresource_tilings: *mut u32,
    _first_subresource_tiling: u32,
    _subresource_tilings: *mut c_void,
) {
    trace_device_slot(42, "GetResourceTiling", this);
}

/// `ID3D12Device::GetAdapterLuid` (slot 43): Windows branch writes a zero `LUID` when non-null.
pub(crate) unsafe extern "win64" fn dev_get_adapter_luid(
    this: *mut c_void,
    ret_val: *mut LUID,
) -> *mut LUID {
    trace_device_slot(43, "GetAdapterLuid", this);
    if ret_val.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `ret_val` was checked non-null and is caller-provided writable memory.
    unsafe { *ret_val = LUID::default() };
    ret_val
}

hresult_notimpl_stub!(dev_create_pipeline_library, 44, "CreatePipelineLibrary");
hresult_notimpl_stub!(
    dev_set_event_on_multiple_fence_completion,
    45,
    "SetEventOnMultipleFenceCompletion"
);
hresult_notimpl_stub!(dev_set_residency_priority, 46, "SetResidencyPriority");
hresult_notimpl_stub!(dev_create_pipeline_state, 47, "CreatePipelineState");
hresult_notimpl_stub!(
    dev_open_existing_heap_from_address,
    48,
    "OpenExistingHeapFromAddress"
);
hresult_notimpl_stub!(
    dev_open_existing_heap_from_file_mapping,
    49,
    "OpenExistingHeapFromFileMapping"
);
hresult_notimpl_stub!(dev_enqueue_make_resident, 50, "EnqueueMakeResident");
hresult_notimpl_stub!(dev_create_command_list1, 51, "CreateCommandList1");
hresult_notimpl_stub!(
    dev_create_protected_resource_session,
    52,
    "CreateProtectedResourceSession"
);
hresult_notimpl_stub!(
    dev_create_committed_resource1,
    53,
    "CreateCommittedResource1"
);
hresult_notimpl_stub!(dev_create_heap1, 54, "CreateHeap1");
hresult_notimpl_stub!(dev_create_reserved_resource1, 55, "CreateReservedResource1");

/// `ID3D12Device4::GetResourceAllocationInfo1` (slot 56): invalid-desc sentinel, no out writes.
///
/// Dual-convention sret: `arg1` is either the registered device `this` with `result` in `arg2`
/// (MSVC member order), or the guest sret buffer with `this` in `arg2`; `r8d = visible_mask`,
/// `r9d = num_resource_descs`, then stack `resource_descs` and `resource_allocation_info1`.
/// `this`, `resource_descs`, and `resource_allocation_info1` are never read or written; the
/// sentinel goes only through a non-null, aligned, non-device `result`, also returned in `rax`.
pub(crate) unsafe extern "win64" fn dev_get_resource_allocation_info1(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    _num_resource_descs: u32,
    _resource_descs: *const D3D12_RESOURCE_DESC,
    _resource_allocation_info1: *mut c_void,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let call = resolve_sret_call(arg1, arg2);
    trace_device_slot(56, "GetResourceAllocationInfo1", call.this);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    // SAFETY: `result` was resolved as non-device, checked non-null and aligned, and is
    // caller-provided writable out storage.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: u64::MAX,
            alignment: 0,
        };
    }
    result
}

hresult_notimpl_stub!(dev_create_lifetime_tracker, 57, "CreateLifetimeTracker");

pub(crate) unsafe extern "win64" fn dev_remove_device(this: *mut c_void) {
    trace_device_slot(58, "RemoveDevice", this);
}

hresult_notimpl_stub!(dev_enumerate_meta_commands, 59, "EnumerateMetaCommands");
hresult_notimpl_stub!(
    dev_enumerate_meta_command_parameters,
    60,
    "EnumerateMetaCommandParameters"
);
hresult_notimpl_stub!(dev_create_meta_command, 61, "CreateMetaCommand");
hresult_notimpl_stub!(dev_create_state_object, 62, "CreateStateObject");

pub(crate) unsafe extern "win64" fn dev_get_raytracing_acceleration_structure_prebuild_info(
    this: *mut c_void,
    _desc: *const c_void,
    _info: *mut c_void,
) {
    trace_device_slot(63, "GetRaytracingAccelerationStructurePrebuildInfo", this);
}

/// `ID3D12Device5::CheckDriverMatchingIdentifier` (slot 64): unsupported type status (`1`).
pub(crate) unsafe extern "win64" fn dev_check_driver_matching_identifier(
    this: *mut c_void,
    _serialized_version: u32,
    _identifier_to_check: *const c_void,
) -> i32 {
    trace_device_slot(64, "CheckDriverMatchingIdentifier", this);
    1
}

hresult_notimpl_stub!(
    dev_set_background_processing_mode,
    65,
    "SetBackgroundProcessingMode"
);
hresult_notimpl_stub!(dev_add_to_state_object, 66, "AddToStateObject");
hresult_notimpl_stub!(
    dev_create_protected_resource_session1,
    67,
    "CreateProtectedResourceSession1"
);

/// `ID3D12Device8::GetResourceAllocationInfo2` (slot 68): invalid-desc sentinel, no out writes.
///
/// Dual-convention sret: `arg1` is either the registered device `this` with `result` in `arg2`
/// (MSVC member order), or the guest sret buffer with `this` in `arg2`; `r8d = visible_mask`,
/// `r9d = num_resource_descs`, then stack `resource_descs` and `resource_allocation_info1`.
/// `this`, `resource_descs`, and `resource_allocation_info1` are never read or written; the
/// sentinel goes only through a non-null, aligned, non-device `result`, also returned in `rax`.
pub(crate) unsafe extern "win64" fn dev_get_resource_allocation_info2(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    _num_resource_descs: u32,
    _resource_descs: *const c_void,
    _resource_allocation_info1: *mut c_void,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let call = resolve_sret_call(arg1, arg2);
    trace_device_slot(68, "GetResourceAllocationInfo2", call.this);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    // SAFETY: `result` was resolved as non-device, checked non-null and aligned, and is
    // caller-provided writable out storage.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: u64::MAX,
            alignment: 0,
        };
    }
    result
}

hresult_notimpl_stub!(
    dev_create_committed_resource2,
    69,
    "CreateCommittedResource2"
);
hresult_notimpl_stub!(dev_create_placed_resource1, 70, "CreatePlacedResource1");

pub(crate) unsafe extern "win64" fn dev_create_sampler_feedback_unordered_access_view(
    this: *mut c_void,
    _targeted_resource: *mut c_void,
    _feedback_resource: *mut c_void,
    _dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(71, "CreateSamplerFeedbackUnorderedAccessView", this);
}

pub(crate) unsafe extern "win64" fn dev_get_copyable_footprints1(
    this: *mut c_void,
    _resource_desc: *const c_void,
    _first_subresource: u32,
    _num_subresources: u32,
    _base_offset: u64,
    _layouts: *mut c_void,
    _num_rows: *mut u32,
    _row_size_in_bytes: *mut u64,
    _total_bytes: *mut u64,
) {
    trace_device_slot(72, "GetCopyableFootprints1", this);
}

hresult_notimpl_stub!(
    dev_create_shader_cache_session,
    73,
    "CreateShaderCacheSession"
);
hresult_notimpl_stub!(dev_shader_cache_control, 74, "ShaderCacheControl");
hresult_notimpl_stub!(dev_create_command_queue1, 75, "CreateCommandQueue1");
hresult_notimpl_stub!(
    dev_create_committed_resource3,
    76,
    "CreateCommittedResource3"
);
hresult_notimpl_stub!(dev_create_placed_resource2, 77, "CreatePlacedResource2");
hresult_notimpl_stub!(dev_create_reserved_resource2, 78, "CreateReservedResource2");

pub(crate) unsafe extern "win64" fn dev_create_sampler2(
    this: *mut c_void,
    _desc: *const c_void,
    _dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(79, "CreateSampler2", this);
}
