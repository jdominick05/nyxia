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
use std::mem::{align_of, size_of};

use crate::com::{E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::device::is_active_device;
use crate::device_registry::resolve_sret_call;
use crate::dxgi::LUID;
use crate::trace::{CreateResourceFailureDiag, trace_create_resource_failure, trace_device_slot};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_DESC,
};

macro_rules! hresult_notimpl_stub {
    ($name:ident, $slot:expr, $method:literal) => {
        nyxia_guest_fn! {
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
        }
    };
}

macro_rules! create_resource_notimpl_stub {
    ($name:ident, $slot:expr, $method:literal) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` resource-creation stub that never dereferences its arguments.
        pub(crate) unsafe extern "win64" fn $name(
            this: *mut c_void,
            _arg1: usize,
            _arg2: usize,
            _arg3: usize,
        ) -> HRESULT {
            trace_device_slot($slot, $method, this);
            let diag = CreateResourceFailureDiag::new($method, $slot, "stub_notimpl", E_NOTIMPL);
            trace_create_resource_failure(&diag);
            E_NOTIMPL
        }
        }
    };
}

nyxia_guest_fn! {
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
}

create_resource_notimpl_stub!(dev_create_reserved_resource, 30, "CreateReservedResource");
hresult_notimpl_stub!(dev_create_shared_handle, 31, "CreateSharedHandle");
hresult_notimpl_stub!(dev_open_shared_handle, 32, "OpenSharedHandle");
hresult_notimpl_stub!(dev_open_shared_handle_by_name, 33, "OpenSharedHandleByName");
/// Maximum object pointers inspected in a single `MakeResident` / `Evict` batch.
///
/// Rejects oversized counts (such as `u32::MAX`) before reading `pp_objects`.
const MAX_RESIDENCY_BATCH: u32 = 65_536;

/// Validate a `MakeResident` / `Evict` batch call without dereferencing any object entry.
///
/// Gantry manages GPU residency internally, so after validating `this`, the bounded count, the
/// pointer-array layout, and that every element is non-null, both methods succeed with `S_OK`.
unsafe fn validate_residency_batch(
    slot: u32,
    method: &'static str,
    this: *mut c_void,
    num_objects: u32,
    pp_objects: *const *mut c_void,
) -> HRESULT {
    trace_device_slot(slot, method, this);
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    if num_objects == 0 {
        return S_OK;
    }
    if num_objects > MAX_RESIDENCY_BATCH {
        return E_INVALIDARG;
    }
    if pp_objects.is_null() {
        return E_INVALIDARG;
    }
    if !(pp_objects as usize).is_multiple_of(align_of::<*mut c_void>()) {
        return E_INVALIDARG;
    }
    let Some(bytes) = (num_objects as usize).checked_mul(size_of::<*mut c_void>()) else {
        return E_INVALIDARG;
    };
    if bytes > isize::MAX as usize {
        return E_INVALIDARG;
    }
    for i in 0..num_objects as usize {
        // SAFETY: `pp_objects` is non-null, pointer-aligned, and
        // `num_objects * size_of::<*mut c_void>()` fits within `isize::MAX`; caller guarantees
        // `num_objects` readable slots. Each element is only tested for null and never dereferenced.
        let entry = unsafe { pp_objects.add(i).read() };
        if entry.is_null() {
            return E_INVALIDARG;
        }
    }
    S_OK
}

nyxia_guest_fn! {
/// `ID3D12Device::MakeResident` (slot 34): validate the object batch and return `S_OK`.
pub(crate) unsafe extern "win64" fn dev_make_resident(
    this: *mut c_void,
    num_objects: u32,
    pp_objects: *const *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes Win64 `MakeResident` arguments; `validate_residency_batch` checks
    // `this` and `pp_objects` layout and never dereferences any element.
    unsafe { validate_residency_batch(34, "MakeResident", this, num_objects, pp_objects) }
}
}

nyxia_guest_fn! {
/// `ID3D12Device::Evict` (slot 35): validate the object batch and return `S_OK`.
pub(crate) unsafe extern "win64" fn dev_evict(
    this: *mut c_void,
    num_objects: u32,
    pp_objects: *const *mut c_void,
) -> HRESULT {
    // SAFETY: Caller passes Win64 `Evict` arguments; `validate_residency_batch` checks
    // `this` and `pp_objects` layout and never dereferences any element.
    unsafe { validate_residency_batch(35, "Evict", this, num_objects, pp_objects) }
}
}

nyxia_guest_fn! {
/// `ID3D12Device::GetDeviceRemovedReason` (slot 37): the synthetic device is never removed.
pub(crate) unsafe extern "win64" fn dev_get_device_removed_reason(this: *mut c_void) -> HRESULT {
    trace_device_slot(37, "GetDeviceRemovedReason", this);
    S_OK
}
}

hresult_notimpl_stub!(dev_set_stable_power_state, 40, "SetStablePowerState");

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

hresult_notimpl_stub!(dev_create_pipeline_library, 44, "CreatePipelineLibrary");
hresult_notimpl_stub!(
    dev_set_event_on_multiple_fence_completion,
    45,
    "SetEventOnMultipleFenceCompletion"
);
hresult_notimpl_stub!(dev_set_residency_priority, 46, "SetResidencyPriority");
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
create_resource_notimpl_stub!(
    dev_create_committed_resource1,
    53,
    "CreateCommittedResource1"
);
create_resource_notimpl_stub!(dev_create_reserved_resource1, 55, "CreateReservedResource1");

nyxia_guest_fn! {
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
}

hresult_notimpl_stub!(dev_create_lifetime_tracker, 57, "CreateLifetimeTracker");

nyxia_guest_fn! {
pub(crate) unsafe extern "win64" fn dev_remove_device(this: *mut c_void) {
    trace_device_slot(58, "RemoveDevice", this);
}
}

hresult_notimpl_stub!(dev_enumerate_meta_commands, 59, "EnumerateMetaCommands");
hresult_notimpl_stub!(
    dev_enumerate_meta_command_parameters,
    60,
    "EnumerateMetaCommandParameters"
);
hresult_notimpl_stub!(dev_create_meta_command, 61, "CreateMetaCommand");

nyxia_guest_fn! {
/// `ID3D12Device5::CreateStateObject` (slot 62, Windows origin): traced `E_NOTIMPL` stub.
///
/// ABI-widened to the 6-word slot signature so Windows and Xbox origins share one vtable field
/// type; arguments and trailing stack words are never dereferenced or written.
pub(crate) unsafe extern "win64" fn dev_create_state_object(
    this: *mut c_void,
    _arg1: usize,
    _arg2: usize,
    _arg3: usize,
    _arg4: usize,
    _arg5: usize,
) -> HRESULT {
    trace_device_slot(62, "CreateStateObject", this);
    E_NOTIMPL
}
}

nyxia_guest_fn! {
pub(crate) unsafe extern "win64" fn dev_get_raytracing_acceleration_structure_prebuild_info(
    this: *mut c_void,
    _desc: *const c_void,
    _info: *mut c_void,
) {
    trace_device_slot(63, "GetRaytracingAccelerationStructurePrebuildInfo", this);
}
}

nyxia_guest_fn! {
/// `ID3D12Device5::CheckDriverMatchingIdentifier` (slot 64): unsupported type status (`1`).
pub(crate) unsafe extern "win64" fn dev_check_driver_matching_identifier(
    this: *mut c_void,
    _serialized_version: u32,
    _identifier_to_check: *const c_void,
) -> i32 {
    trace_device_slot(64, "CheckDriverMatchingIdentifier", this);
    1
}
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

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
pub(crate) unsafe extern "win64" fn dev_create_sampler_feedback_unordered_access_view(
    this: *mut c_void,
    _targeted_resource: *mut c_void,
    _feedback_resource: *mut c_void,
    _dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(71, "CreateSamplerFeedbackUnorderedAccessView", this);
}
}

nyxia_guest_fn! {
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
}

hresult_notimpl_stub!(dev_shader_cache_control, 74, "ShaderCacheControl");
hresult_notimpl_stub!(dev_create_command_queue1, 75, "CreateCommandQueue1");
