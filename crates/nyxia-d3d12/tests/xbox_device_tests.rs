//! Clean-room synthetic tests for M8I: `D3D12XboxCreateDevice`, the `ID3D12Device`..`ID3D12Device11`
//! IIDs, the canonical 80-slot public device vtable, and the bounded Xbox discovery region.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::com::{
    ComImpl, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT, IID_ID3D12DEVICE,
    IID_ID3D12DEVICE1, IID_ID3D12DEVICE2, IID_ID3D12DEVICE3, IID_ID3D12DEVICE4, IID_ID3D12DEVICE5,
    IID_ID3D12DEVICE6, IID_ID3D12DEVICE7, IID_ID3D12DEVICE8, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10,
    IID_ID3D12DEVICE11, IID_ID3D12FENCE, IID_ID3D12OBJECT, IID_ID3D12RESOURCE, IID_IUNKNOWN,
    IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{DeviceState, ID3D12Device, ID3D12DeviceVtbl, is_active_device};
use nyxia_d3d12::dxgi::LUID;
use nyxia_d3d12::trace::{
    format_guid, format_hr, format_iid, format_iid_bytes, guid_from_bytes, guid_to_bytes, iid_name,
};
use nyxia_d3d12::types::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_FENCE_FLAG_NONE,
    D3D12_FENCE_FLAGS, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATES,
};
use nyxia_d3d12::xbox_device::{
    ID3D12DeviceXboxDiscoveryVtbl, XBOX_DEVICE_EXT_BASE_SLOT, XBOX_DEVICE_EXT_SLOT_COUNT,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, create_device, create_device_with_event_signaler,
    d3d12_create_device, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

fn le_bytes(guid: &GUID) -> [u8; 16] {
    let d1 = guid.data1.to_le_bytes();
    let d2 = guid.data2.to_le_bytes();
    let d3 = guid.data3.to_le_bytes();
    [
        d1[0],
        d1[1],
        d1[2],
        d1[3],
        d2[0],
        d2[1],
        d3[0],
        d3[1],
        guid.data4[0],
        guid.data4[1],
        guid.data4[2],
        guid.data4[3],
        guid.data4[4],
        guid.data4[5],
        guid.data4[6],
        guid.data4[7],
    ]
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Every public slot of `ID3D12DeviceVtbl` holds a non-zero `extern "win64"` fn pointer.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

type Slot25Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
);
type Slot26Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32) -> *mut D3D12_HEAP_PROPERTIES
);
type Slot56Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
        *mut c_void,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
);
type Slot68Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const c_void,
        *mut c_void,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
);

fn mut_ptr<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

#[repr(C, align(8))]
struct GuardedAllocInfo {
    value: D3D12_RESOURCE_ALLOCATION_INFO,
    trailing: [u8; 16],
}

#[repr(C, align(8))]
struct GuardedHeapProps {
    value: D3D12_HEAP_PROPERTIES,
    trailing: [u8; 16],
}

#[test]
fn iid_device1_through_device11_match_public_sdk_values() {
    assert_eq!(
        IID_ID3D12DEVICE,
        GUID::new(
            0x1898_19f1,
            0x1db6,
            0x4b57,
            [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE1,
        GUID::new(
            0x77ac_ce80,
            0x638e,
            0x4e65,
            [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE2,
        GUID::new(
            0x30ba_a41e,
            0xb15b,
            0x475c,
            [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE3,
        GUID::new(
            0x81da_dc15,
            0x2bad,
            0x4392,
            [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE4,
        GUID::new(
            0xe865_df17,
            0xa9ee,
            0x46f9,
            [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE5,
        GUID::new(
            0x8b4f_173b,
            0x2fea,
            0x4b80,
            [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE6,
        GUID::new(
            0xc70b_221b,
            0x40e4,
            0x4a17,
            [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE7,
        GUID::new(
            0x5c01_4b53,
            0x68a1,
            0x4b9b,
            [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE8,
        GUID::new(
            0x9218_e6bb,
            0xf944,
            0x4f7e,
            [0xa7, 0x5c, 0xb1, 0xb2, 0xc7, 0xb7, 0x01, 0xf3]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE9,
        GUID::new(
            0x4c80_e962,
            0xf032,
            0x4f60,
            [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE10,
        GUID::new(
            0x517f_8718,
            0xaa66,
            0x49f9,
            [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31]
        )
    );
    assert_eq!(
        IID_ID3D12DEVICE11,
        GUID::new(
            0x5405_c344,
            0xd457,
            0x444e,
            [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39]
        )
    );

    let expected_bytes = [
        0x44, 0xc3, 0x05, 0x54, 0x57, 0xd4, 0x4e, 0x44, 0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee,
        0x39,
    ];
    assert_eq!(le_bytes(&IID_ID3D12DEVICE11), expected_bytes);
    assert_eq!(guid_to_bytes(&IID_ID3D12DEVICE11), expected_bytes);
    assert_eq!(guid_from_bytes(expected_bytes), IID_ID3D12DEVICE11);
}

#[test]
fn device_state_iids_cover_supported_device_set() {
    let iids = <DeviceState as ComImpl>::IIDS;
    assert_eq!(iids.len(), 13);
    let expected = [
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
    for iid in expected {
        assert!(iids.contains(&iid), "missing device IID {iid:?}");
    }
    let bogus = GUID::new(0xffff_ffff, 0xffff, 0xffff, [0xff; 8]);
    assert!(!iids.contains(&bogus));
}

#[test]
fn device_query_interface_supports_all_device_iids() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dvt = unsafe { &*dev.vtbl };
    let supported = [
        IID_IUNKNOWN,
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
    assert_eq!(dev.ref_count(), 1);
    for iid in supported {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let hr = unsafe { (dvt.unknown.query_interface)(dev.as_void_ptr(), &iid, &mut out) };
        assert_eq!(hr, S_OK, "QueryInterface failed for {iid:?}");
        assert_eq!(out, dev.as_void_ptr());
        assert_eq!(dev.ref_count(), 2);
        let remaining = unsafe { (dvt.unknown.release)(out) };
        assert_eq!(remaining, 1);
        assert_eq!(dev.ref_count(), 1);
    }

    let unknown_guid = GUID::new(
        0x0123_4567,
        0x89ab,
        0xcdef,
        [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
    );
    let all_ff_guid = guid_from_bytes([0xFF; 16]);
    for bogus in [unknown_guid, all_ff_guid] {
        let mut out: *mut c_void = 0x1234usize as *mut c_void;
        let hr = unsafe { (dvt.unknown.query_interface)(dev.as_void_ptr(), &bogus, &mut out) };
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(dev.ref_count(), 1);
    }

    assert_eq!(
        unsafe {
            (dvt.unknown.query_interface)(
                dev.as_void_ptr(),
                &IID_ID3D12DEVICE11,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );
    assert_eq!(dev.ref_count(), 1);
    drop(dev);
}

#[test]
fn xbox_create_device_iid11_returns_s_ok_and_device() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let riid_bytes = le_bytes(&IID_ID3D12DEVICE11);
    assert_eq!(riid_bytes, guid_to_bytes(&IID_ID3D12DEVICE11));

    // Opaque adapter/params sentinels must never be dereferenced.
    let opaque_adapter = 0xDEAD_BEEFusize as *mut c_void;
    let opaque_params = 0xBADC_0FFEusize as *const c_void;
    let mut dev_ptr: *mut c_void = 0x1234usize as *mut c_void;
    let hr = unsafe {
        win64_d3d12_xbox_create_device(opaque_adapter, opaque_params, &riid_bytes, &mut dev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());

    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    assert_eq!(
        unsafe {
            (dvt.check_feature_support)(
                dev_ptr,
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
            )
        },
        S_OK
    );
    assert_eq!(opts.resource_binding_tier, 3);

    let mut qi_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.unknown.query_interface)(dev_ptr, &IID_ID3D12DEVICE11, &mut qi_ptr) },
        S_OK
    );
    assert_eq!(qi_ptr, dev_ptr);
    unsafe {
        assert_eq!((dvt.unknown.release)(qi_ptr), 1);
        assert_eq!((dvt.unknown.release)(dev_ptr), 0);
    }

    // A real params array is still treated as opaque input.
    let params_storage: [u64; 4] = [
        0x1122_3344_5566_7788,
        0x99aa_bbcc_ddee_ff00,
        0x0102_0304_0506_0708,
        0x1112_1314_1516_1718,
    ];
    let mut dev2_ptr: *mut c_void = std::ptr::null_mut();
    let hr2 = unsafe {
        win64_d3d12_xbox_create_device(
            std::ptr::null_mut(),
            params_storage.as_ptr().cast(),
            &riid_bytes,
            &mut dev2_ptr,
        )
    };
    assert_eq!(hr2, S_OK);
    assert!(!dev2_ptr.is_null());
    unsafe {
        assert_eq!(com_release(dev2_ptr), 0);
    }
}

#[test]
fn xbox_create_device_accepts_all_supported_iids() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let all = [
        IID_IUNKNOWN,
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
    for iid in all {
        let bytes = guid_to_bytes(&iid);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &bytes,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK, "create failed for {iid:?}");
        assert!(!dev_ptr.is_null());
        let vtbl = unsafe { *(dev_ptr as *const *const IUnknownVtbl) };
        let mut qi_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*vtbl).query_interface)(dev_ptr, &iid, &mut qi_ptr) },
            S_OK
        );
        assert_eq!(qi_ptr, dev_ptr);
        unsafe {
            assert_eq!(((*vtbl).release)(qi_ptr), 1);
            assert_eq!(((*vtbl).release)(dev_ptr), 0);
        }
    }
}

#[test]
fn xbox_create_device_rejects_unknown_and_null_args() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    // Null riid -> E_INVALIDARG, and non-null ppv_device is zeroed first.
    let mut dev_ptr: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                &mut dev_ptr,
            )
        },
        E_INVALIDARG
    );
    assert!(dev_ptr.is_null());

    // Unknown IID -> E_NOINTERFACE and null output.
    let bogus = [0xFFu8; 16];
    let mut dev_ptr: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &bogus,
                &mut dev_ptr,
            )
        },
        E_NOINTERFACE
    );
    assert!(dev_ptr.is_null());

    // Probe path (ppv_device == null): supported IIDs -> S_FALSE, unknown -> E_NOINTERFACE.
    for iid in [
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE,
        IID_ID3D12DEVICE1,
        IID_ID3D12DEVICE11,
    ] {
        let bytes = guid_to_bytes(&iid);
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &bytes,
                    std::ptr::null_mut(),
                )
            },
            S_FALSE
        );
    }
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &bogus,
                std::ptr::null_mut(),
            )
        },
        E_NOINTERFACE
    );
}

#[test]
fn d3d12_create_device_accepts_iid11() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { d3d12_create_device(&host, 0xB000, &IID_ID3D12DEVICE11, &mut dev_ptr) },
        S_OK
    );
    assert!(!dev_ptr.is_null());
    unsafe {
        assert_eq!(com_release(dev_ptr), 0);
    }

    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let mut dev2_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &IID_ID3D12DEVICE11,
                &mut dev2_ptr,
            )
        },
        S_OK
    );
    assert!(!dev2_ptr.is_null());
    unsafe {
        assert_eq!(com_release(dev2_ptr), 0);
    }
}

macro_rules! assert_slot_offset {
    ($slot:expr, $field:ident) => {
        assert_eq!(
            offset_of!(ID3D12DeviceVtbl, $field),
            $slot * 8,
            concat!(
                stringify!($field),
                " field must be at public slot ",
                stringify!($slot)
            )
        );
    };
}

#[test]
fn device_vtable_layout_matches_public_device11_prefix() {
    assert_eq!(size_of::<ID3D12DeviceVtbl>(), 1152);
    assert_eq!(align_of::<ID3D12DeviceVtbl>(), 8);
    assert_eq!(size_of::<ID3D12DeviceXboxDiscoveryVtbl>(), 512);
    assert_eq!(offset_of!(ID3D12DeviceVtbl, xbox_discovery), 640);
    assert_eq!(size_of::<D3D12_HEAP_PROPERTIES>(), 20);
    assert_eq!(size_of::<D3D12_RESOURCE_ALLOCATION_INFO>(), 16);

    assert_eq!(offset_of!(ID3D12DeviceVtbl, unknown), 0);
    assert_slot_offset!(3, get_private_data);
    assert_slot_offset!(4, set_private_data);
    assert_slot_offset!(5, set_private_data_interface);
    assert_slot_offset!(6, set_name);
    assert_slot_offset!(7, get_node_count);
    assert_slot_offset!(8, create_command_queue);
    assert_slot_offset!(9, create_command_allocator);
    assert_slot_offset!(10, create_graphics_pipeline_state);
    assert_slot_offset!(11, create_compute_pipeline_state);
    assert_slot_offset!(12, create_command_list);
    assert_slot_offset!(13, check_feature_support);
    assert_slot_offset!(14, create_descriptor_heap);
    assert_slot_offset!(15, get_descriptor_handle_increment_size);
    assert_slot_offset!(16, create_root_signature);
    assert_slot_offset!(17, create_constant_buffer_view);
    assert_slot_offset!(18, create_shader_resource_view);
    assert_slot_offset!(19, create_unordered_access_view);
    assert_slot_offset!(20, create_render_target_view);
    assert_slot_offset!(21, create_depth_stencil_view);
    assert_slot_offset!(22, create_sampler);
    assert_slot_offset!(23, copy_descriptors);
    assert_slot_offset!(24, copy_descriptors_simple);
    assert_slot_offset!(25, get_resource_allocation_info);
    assert_slot_offset!(26, get_custom_heap_properties);
    assert_slot_offset!(27, create_committed_resource);
    assert_slot_offset!(28, create_heap);
    assert_slot_offset!(29, create_placed_resource);
    assert_slot_offset!(30, create_reserved_resource);
    assert_slot_offset!(31, create_shared_handle);
    assert_slot_offset!(32, open_shared_handle);
    assert_slot_offset!(33, open_shared_handle_by_name);
    assert_slot_offset!(34, make_resident);
    assert_slot_offset!(35, evict);
    assert_slot_offset!(36, create_fence);
    assert_slot_offset!(37, get_device_removed_reason);
    assert_slot_offset!(38, get_copyable_footprints);
    assert_slot_offset!(39, create_query_heap);
    assert_slot_offset!(40, set_stable_power_state);
    assert_slot_offset!(41, create_command_signature);
    assert_slot_offset!(42, get_resource_tiling);
    assert_slot_offset!(43, get_adapter_luid);
    assert_slot_offset!(44, create_pipeline_library);
    assert_slot_offset!(45, set_event_on_multiple_fence_completion);
    assert_slot_offset!(46, set_residency_priority);
    assert_slot_offset!(47, create_pipeline_state);
    assert_slot_offset!(48, open_existing_heap_from_address);
    assert_slot_offset!(49, open_existing_heap_from_file_mapping);
    assert_slot_offset!(50, enqueue_make_resident);
    assert_slot_offset!(51, create_command_list1);
    assert_slot_offset!(52, create_protected_resource_session);
    assert_slot_offset!(53, create_committed_resource1);
    assert_slot_offset!(54, create_heap1);
    assert_slot_offset!(55, create_reserved_resource1);
    assert_slot_offset!(56, get_resource_allocation_info1);
    assert_slot_offset!(57, create_lifetime_tracker);
    assert_slot_offset!(58, remove_device);
    assert_slot_offset!(59, enumerate_meta_commands);
    assert_slot_offset!(60, enumerate_meta_command_parameters);
    assert_slot_offset!(61, create_meta_command);
    assert_slot_offset!(62, create_state_object);
    assert_slot_offset!(63, get_raytracing_acceleration_structure_prebuild_info);
    assert_slot_offset!(64, check_driver_matching_identifier);
    assert_slot_offset!(65, set_background_processing_mode);
    assert_slot_offset!(66, add_to_state_object);
    assert_slot_offset!(67, create_protected_resource_session1);
    assert_slot_offset!(68, get_resource_allocation_info2);
    assert_slot_offset!(69, create_committed_resource2);
    assert_slot_offset!(70, create_placed_resource1);
    assert_slot_offset!(71, create_sampler_feedback_unordered_access_view);
    assert_slot_offset!(72, get_copyable_footprints1);
    assert_slot_offset!(73, create_shader_cache_session);
    assert_slot_offset!(74, shader_cache_control);
    assert_slot_offset!(75, create_command_queue1);
    assert_slot_offset!(76, create_committed_resource3);
    assert_slot_offset!(77, create_placed_resource2);
    assert_slot_offset!(78, create_reserved_resource2);
    assert_slot_offset!(79, create_sampler2);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dvt = unsafe { &*dev.vtbl };
    let vtbl = unsafe { *(dev.as_void_ptr() as *const *const usize) };
    for slot in 0..144 {
        assert_ne!(unsafe { *vtbl.add(slot) }, 0, "slot {slot} is null");
    }
    assert_eq!(unsafe { *vtbl.add(3) }, dvt.get_private_data as usize);
    assert_eq!(
        unsafe { *vtbl.add(25) },
        dvt.get_resource_allocation_info as usize
    );
    assert_eq!(
        unsafe { *vtbl.add(26) },
        dvt.get_custom_heap_properties as usize
    );
    assert_eq!(
        unsafe { *vtbl.add(27) },
        dvt.create_committed_resource as usize
    );
    assert_eq!(unsafe { *vtbl.add(28) }, dvt.create_heap as usize);
    assert_eq!(
        unsafe { *vtbl.add(29) },
        dvt.create_placed_resource as usize
    );
    assert_eq!(
        unsafe { *vtbl.add(30) },
        dvt.create_reserved_resource as usize
    );
    assert_eq!(unsafe { *vtbl.add(36) }, dvt.create_fence as usize);
    assert_eq!(
        unsafe { *vtbl.add(38) },
        dvt.get_copyable_footprints as usize
    );
    assert_eq!(unsafe { *vtbl.add(13) }, dvt.check_feature_support as usize);
    assert_eq!(
        unsafe { *vtbl.add(73) },
        dvt.create_shader_cache_session as usize
    );
    assert_eq!(unsafe { *vtbl.add(75) }, dvt.create_command_queue1 as usize);
    assert_eq!(unsafe { *vtbl.add(79) }, dvt.create_sampler2 as usize);

    let public: HashSet<usize> = (0..80).map(|slot| unsafe { *vtbl.add(slot) }).collect();
    assert_eq!(public.len(), 80);
    let discovery: HashSet<usize> = dvt.xbox_discovery.slots.iter().map(|f| f.addr()).collect();
    assert_eq!(discovery.len(), 64);
    assert!(!discovery.contains(&0));
    assert!(discovery.is_disjoint(&public));
}

#[test]
fn device_vtable_raw_slot_dispatch() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let vtbl = unsafe { *(dp as *const *const usize) };

    // Slot 27: CreateCommittedResource with an upload-heap buffer.
    type CreateCommittedResourceFn = nyxia_guest_fn_ptr!(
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
    );
    let create_committed_resource = slot_fn!(vtbl, 27usize, CreateCommittedResourceFn);
    let heap_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
    let desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
    let mut res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_committed_resource(
                dp,
                &heap_props,
                0,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res_ptr,
            )
        },
        S_OK
    );
    assert!(!res_ptr.is_null());
    unsafe {
        assert_eq!(com_release(res_ptr), 0);
    }

    // Slot 25: GetResourceAllocationInfo accepts both MSVC this-first (dp, out) and guest
    // sret-first (out, dp) placement and matches the direct field call.
    let get_info = slot_fn!(vtbl, 25usize, Slot25Fn);
    let mut info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let info_ret = unsafe { get_info(dp, mut_ptr(&mut info), 1, 1, &desc) };
    assert_eq!(info_ret, &raw mut info);
    let mut sret_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let sret_ret = unsafe { get_info(mut_ptr(&mut sret_info), dp, 1, 1, &desc) };
    assert_eq!(sret_ret, &raw mut sret_info);
    assert_eq!(sret_info, info);
    let mut field_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let field_ret = unsafe {
        ((*dev.vtbl).get_resource_allocation_info)(
            dp,
            std::ptr::from_mut(&mut field_info).cast(),
            1,
            1,
            &desc,
        )
    };
    assert_eq!(field_ret, &raw mut field_info);
    assert_eq!(info, field_info);
    assert!(info.size_in_bytes >= 256);
    assert_ne!(info.size_in_bytes, u64::MAX);
    assert!(info.alignment >= 1);

    // Slot 36: CreateFence.
    type CreateFenceFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u64,
            D3D12_FENCE_FLAGS,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    let create_fence = slot_fn!(vtbl, 36usize, CreateFenceFn);
    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            create_fence(
                dp,
                7,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            )
        },
        S_OK
    );
    assert!(!fence_ptr.is_null());
    unsafe {
        assert_eq!(com_release(fence_ptr), 0);
    }

    // Slot 24: CopyDescriptorsSimple void no-op with null/sentinel args.
    type CopyDescriptorsSimpleFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, usize, usize, u32));
    let copy_simple = slot_fn!(vtbl, 24usize, CopyDescriptorsSimpleFn);
    unsafe {
        copy_simple(dp, 0xFFFF_FFFF, usize::MAX, usize::MAX, 0xFFFF_FFFF);
        copy_simple(std::ptr::null_mut(), 0, 0, 0, 0);
    }

    // Slot 79: CreateSampler2 invalid-argument safe void call (the invalid destination
    // handle is rejected before the sentinel descriptor pointer is read).
    type CreateSampler2Fn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void, usize));
    let create_sampler2 = slot_fn!(vtbl, 79usize, CreateSampler2Fn);
    unsafe {
        create_sampler2(dp, 0xDEAD_BEEFusize as *const c_void, usize::MAX);
        create_sampler2(std::ptr::null_mut(), std::ptr::null(), 0);
    }

    // All HRESULT E_NOTIMPL slots return E_NOTIMPL with sentinel and null args.
    type HrSlotFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT);
    let notimpl_slots = [
        30usize, 31, 32, 33, 40, 44, 45, 46, 49, 50, 52, 53, 55, 57, 59, 60, 61, 62, 65, 66, 67,
        74, 75,
    ];
    for slot in notimpl_slots {
        let f = slot_fn!(vtbl, slot, HrSlotFn);
        assert_eq!(
            unsafe { f(dp, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF) },
            E_NOTIMPL,
            "slot {slot} must return E_NOTIMPL"
        );
        assert_eq!(
            unsafe { f(std::ptr::null_mut(), 0, 0, 0) },
            E_NOTIMPL,
            "slot {slot} must not dereference null this"
        );
    }
    assert!(notimpl_slots.contains(&30));
    // Slots 39 (`CreateQueryHeap`) and 41 (`CreateCommandSignature`) have dedicated tests in
    // `cmdsig_queryheap_tests.rs`.
    assert!(!notimpl_slots.contains(&39));
    assert!(!notimpl_slots.contains(&41));
    // Slot 47 (`CreatePipelineState`) has dedicated tests in `pipeline_stream_tests.rs`.
    assert!(!notimpl_slots.contains(&47));
    // Slots 34, 35, 54, 69, 70, 76, 77 have dedicated tests in `public_d3d12_gaps_tests.rs`.
    for implemented_slot in [34usize, 35, 54, 69, 70, 76, 77] {
        assert!(!notimpl_slots.contains(&implemented_slot));
    }
    // Slot 51 (`CreateCommandList1`) is implemented and covered by `d3d12_legal_inputs`.
    assert!(!notimpl_slots.contains(&51));
    // Slot 73 (`CreateShaderCacheSession`) has dedicated tests in `shader_cache_tests.rs`.
    assert!(!notimpl_slots.contains(&73));
    // Slots 78/79 have dedicated origin-aware handler tests in `device_78_79_tests.rs`.
    assert!(!notimpl_slots.contains(&78));
    assert!(!notimpl_slots.contains(&79));
    assert!(notimpl_slots.contains(&75));
}

#[test]
fn new_public_stubs_dispatch_and_values() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let vtbl = unsafe { *(dp as *const *const usize) };

    // Slot 26: GetCustomHeapProperties mapping and node masks under both conventions:
    // MSVC (dp, out, r8d=node_mask, r9d=heap_type) and guest sret-first (out, dp, ...).
    let get_props = slot_fn!(vtbl, 26usize, Slot26Fn);
    let cases: [(u32, u32); 6] = [
        (0, D3D12_HEAP_TYPE_DEFAULT),
        (D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_DEFAULT),
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_UPLOAD),
        (D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_READBACK),
        (D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT),
        (0xFFFF_FFFF, D3D12_HEAP_TYPE_DEFAULT),
    ];
    for (input, expected) in cases {
        for (node_mask, sret_first) in [(0x5A, false), (0xA5, true)] {
            let mut props = D3D12_HEAP_PROPERTIES::default();
            let props_ret = unsafe {
                if sret_first {
                    get_props(mut_ptr(&mut props), dp, node_mask, input)
                } else {
                    get_props(dp, mut_ptr(&mut props), node_mask, input)
                }
            };
            assert_eq!(props_ret, &raw mut props);
            assert_eq!(props.ty, expected, "heap type {input} mapping");
            assert_eq!(props.cpu_page_property, 0);
            assert_eq!(props.memory_pool_preference, 0);
            assert_eq!(props.creation_node_mask, node_mask);
            assert_eq!(props.visible_node_mask, node_mask);
        }
    }
    assert!(unsafe { get_props(dp, std::ptr::null_mut(), 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());
    assert!(unsafe { get_props(std::ptr::null_mut(), dp, 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());

    // Slot 37: GetDeviceRemovedReason -> S_OK.
    type GetDeviceRemovedReasonFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT);
    let removed_reason = slot_fn!(vtbl, 37usize, GetDeviceRemovedReasonFn);
    assert_eq!(unsafe { removed_reason(dp) }, S_OK);
    assert_eq!(unsafe { removed_reason(std::ptr::null_mut()) }, S_OK);

    // Slot 43: GetAdapterLuid writes zero LUID and returns RetVal, or null for null RetVal.
    type GetAdapterLuidFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut LUID) -> *mut LUID);
    let get_luid = slot_fn!(vtbl, 43usize, GetAdapterLuidFn);
    let mut luid = LUID {
        low_part: 0x1234_5678,
        high_part: -1,
    };
    let ret = unsafe { get_luid(dp, &mut luid) };
    assert_eq!(ret, &raw mut luid);
    assert_eq!(luid, LUID::default());
    assert_eq!(
        unsafe { get_luid(dp, std::ptr::null_mut()) },
        std::ptr::null_mut()
    );

    // Slots 56 and 68: sentinel allocation info under both conventions without touching
    // pResourceAllocationInfo1.
    let sentinel_info = D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: u64::MAX,
        alignment: 0,
    };
    let f56 = slot_fn!(vtbl, 56usize, Slot56Fn);
    for sret_first in [false, true] {
        let mut sentinel1 = [0xA5u8; 64];
        let mut out56 = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: 7,
            alignment: 9,
        };
        let ret56 = unsafe {
            if sret_first {
                f56(
                    mut_ptr(&mut out56),
                    dp,
                    0,
                    1,
                    std::ptr::null(),
                    sentinel1.as_mut_ptr().cast(),
                )
            } else {
                f56(
                    dp,
                    mut_ptr(&mut out56),
                    0,
                    1,
                    std::ptr::null(),
                    sentinel1.as_mut_ptr().cast(),
                )
            }
        };
        assert_eq!(ret56, &raw mut out56);
        assert_eq!(out56, sentinel_info);
        assert!(sentinel1.iter().all(|&b| b == 0xA5));
    }
    assert!(
        unsafe {
            f56(
                dp,
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
        .is_null()
    );
    assert!(
        unsafe {
            f56(
                std::ptr::null_mut(),
                dp,
                0,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
        .is_null()
    );

    let f68 = slot_fn!(vtbl, 68usize, Slot68Fn);
    for sret_first in [false, true] {
        let mut sentinel2 = [0x5Au8; 64];
        let mut out68 = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: 11,
            alignment: 13,
        };
        let ret68 = unsafe {
            if sret_first {
                f68(
                    mut_ptr(&mut out68),
                    dp,
                    0,
                    1,
                    std::ptr::null(),
                    sentinel2.as_mut_ptr().cast(),
                )
            } else {
                f68(
                    dp,
                    mut_ptr(&mut out68),
                    0,
                    1,
                    std::ptr::null(),
                    sentinel2.as_mut_ptr().cast(),
                )
            }
        };
        assert_eq!(ret68, &raw mut out68);
        assert_eq!(out68, sentinel_info);
        assert!(sentinel2.iter().all(|&b| b == 0x5A));
    }
    assert!(
        unsafe {
            f68(
                dp,
                std::ptr::null_mut(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
        .is_null()
    );
    assert!(
        unsafe {
            f68(
                std::ptr::null_mut(),
                dp,
                0,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        }
        .is_null()
    );

    // Slot 64: CheckDriverMatchingIdentifier -> unsupported type (1).
    type CheckDriverMatchingIdentifierFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void) -> i32);
    let check_identifier = slot_fn!(vtbl, 64usize, CheckDriverMatchingIdentifierFn);
    assert_eq!(unsafe { check_identifier(dp, 0, std::ptr::null()) }, 1);
    assert_eq!(
        unsafe {
            check_identifier(
                std::ptr::null_mut(),
                0xFFFF_FFFF,
                0xDEAD_BEEFusize as *const c_void,
            )
        },
        1
    );

    // Slot 23: CopyDescriptors void no-op with sentinel args.
    type CopyDescriptorsFn = nyxia_guest_fn_ptr!(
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
    );
    let copy_descriptors = slot_fn!(vtbl, 23usize, CopyDescriptorsFn);
    unsafe {
        copy_descriptors(
            dp,
            u32::MAX,
            0x1111usize as *const c_void,
            0x2222usize as *const u32,
            u32::MAX,
            0x3333usize as *const c_void,
            0x4444usize as *const u32,
            u32::MAX,
        );
        copy_descriptors(
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
    }

    // Slot 42: GetResourceTiling void no-op, sentinel out-buffers unchanged.
    type GetResourceTilingFn = nyxia_guest_fn_ptr!(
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
    );
    let get_resource_tiling = slot_fn!(vtbl, 42usize, GetResourceTilingFn);
    let mut u32_out = [0x1111_2222u32; 4];
    let mut buf_out = [0x5Au8; 32];
    let buf_before = buf_out;
    unsafe {
        get_resource_tiling(
            dp,
            0xDEAD_BEEFusize as *mut c_void,
            u32_out.as_mut_ptr(),
            buf_out.as_mut_ptr().cast(),
            buf_out.as_mut_ptr().cast(),
            u32_out.as_mut_ptr().add(1),
            0xFFFF_FFFF,
            buf_out.as_mut_ptr().cast(),
        );
    }
    assert_eq!(u32_out, [0x1111_2222u32; 4]);
    assert_eq!(buf_out, buf_before);

    // Slot 58: RemoveDevice void no-op.
    type RemoveDeviceFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    let remove_device = slot_fn!(vtbl, 58usize, RemoveDeviceFn);
    unsafe {
        remove_device(dp);
        remove_device(std::ptr::null_mut());
    }

    // Slot 63: GetRaytracingAccelerationStructurePrebuildInfo void no-op, output untouched.
    type PrebuildInfoFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void));
    let prebuild_info = slot_fn!(vtbl, 63usize, PrebuildInfoFn);
    let mut info_out = [0xA5u8; 48];
    let info_before = info_out;
    unsafe {
        prebuild_info(
            dp,
            0xDEAD_BEEFusize as *const c_void,
            info_out.as_mut_ptr().cast(),
        );
        prebuild_info(std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut());
    }
    assert_eq!(info_out, info_before);

    // Slot 71: CreateSamplerFeedbackUnorderedAccessView void no-op.
    type SamplerFeedbackFn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, usize));
    let sampler_feedback = slot_fn!(vtbl, 71usize, SamplerFeedbackFn);
    unsafe {
        sampler_feedback(
            dp,
            0xDEAD_BEEFusize as *mut c_void,
            0xBADC_0FFEusize as *mut c_void,
            usize::MAX,
        );
        sampler_feedback(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        );
    }

    // Slot 72: GetCopyableFootprints1 ignores invalid/null `this` without touching outputs and
    // reports `u64::MAX` for a null descriptor on a live device.
    type GetCopyableFootprints1Fn = nyxia_guest_fn_ptr!(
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
    );
    let footprints1 = slot_fn!(vtbl, 72usize, GetCopyableFootprints1Fn);
    let mut layouts = [0xA5u8; 48];
    let layouts_before = layouts;
    let mut num_rows = 0xABCDu32;
    let mut row_size = 0x1122_3344_5566_7788u64;
    let mut total = 0x99AA_BBCC_DDEE_FF00u64;
    unsafe {
        footprints1(
            std::ptr::null_mut(),
            0xDEAD_BEEFusize as *const c_void,
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            u64::MAX,
            layouts.as_mut_ptr().cast(),
            &mut num_rows,
            &mut row_size,
            &mut total,
        );
    }
    assert_eq!(layouts, layouts_before);
    assert_eq!(num_rows, 0xABCD);
    assert_eq!(row_size, 0x1122_3344_5566_7788);
    assert_eq!(total, 0x99AA_BBCC_DDEE_FF00);
    unsafe {
        footprints1(
            dp,
            std::ptr::null(),
            0,
            1,
            0,
            layouts.as_mut_ptr().cast(),
            &mut num_rows,
            &mut row_size,
            &mut total,
        );
    }
    assert_eq!(layouts, layouts_before);
    assert_eq!(total, u64::MAX);
}

#[test]
fn xbox_discovery_region_is_safe_e_notimpl() {
    assert_eq!(XBOX_DEVICE_EXT_BASE_SLOT, 80);
    assert_eq!(XBOX_DEVICE_EXT_SLOT_COUNT, 64);
    assert_eq!(size_of::<ID3D12DeviceXboxDiscoveryVtbl>(), 512);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dvt = unsafe { &*dev.vtbl };
    let vtbl = unsafe { *(dev.as_void_ptr() as *const *const usize) };
    type XboxSlotFn = nyxia_guest_fn_ptr!(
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
            usize,
            usize,
        ) -> i32
    );
    let mut seen = HashSet::new();
    for i in 0..XBOX_DEVICE_EXT_SLOT_COUNT {
        let slot = XBOX_DEVICE_EXT_BASE_SLOT as usize + i;
        let raw = unsafe { *vtbl.add(slot) };
        assert_ne!(raw, 0, "discovery slot {slot} is null");
        assert_eq!(raw, dvt.xbox_discovery.slot_addr(i));
        assert!(
            seen.insert(raw),
            "discovery slot {slot} must be pairwise distinct"
        );
        let f = slot_fn!(vtbl, slot, XboxSlotFn);
        assert_eq!(
            unsafe {
                f(
                    0xDEAD_BEEFusize as *mut c_void,
                    usize::MAX,
                    usize::MAX - 1,
                    0x7FFF_FFFF_FFFF_FFFF,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            E_NOTIMPL
        );
        assert_eq!(
            unsafe { f(std::ptr::null_mut(), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
            E_NOTIMPL
        );
    }
    assert_eq!(seen.len(), 64);
}

#[test]
fn xbox_discovery_slot80_bound_only_on_xbox_origin() {
    use nyxia_d3d12::xbox_device::{XboxDeviceExtensionFn, discovery_vtbl, discovery_vtbl_xbox};

    assert_eq!(offset_of!(ID3D12DeviceVtbl, xbox_discovery), 0x280);
    let generic = discovery_vtbl();
    let xbox = discovery_vtbl_xbox();
    assert_ne!(xbox.slot_addr(0), generic.slot_addr(0));

    // Windows-origin keeps slot 80 bound to the generic E_NOTIMPL stub.
    let win_dev = create_device(Arc::new(MockHost::new()));
    let win_vtbl = unsafe { *(win_dev.as_void_ptr() as *const *const usize) };
    assert_eq!(unsafe { *win_vtbl.add(80) }, generic.slot_addr(0));
    let win_slot80 = slot_fn!(win_vtbl, 80usize, XboxDeviceExtensionFn);
    assert_eq!(
        unsafe { win_slot80(win_dev.as_void_ptr(), 1, 0, 0, 0, 0, 0, 0, 0, 0, 0) },
        E_NOTIMPL
    );
    drop(win_dev);

    // Xbox-origin binds slot 80 (offset 0x280) to WaitFrameEventX.
    let ctx = D3D12RuntimeContext::new(Arc::new(MockHost::new()), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let x_vtbl = unsafe { *(dev_ptr as *const *const usize) };
    assert_eq!(unsafe { *x_vtbl.add(80) }, xbox.slot_addr(0));
    let x_slot80 = slot_fn!(x_vtbl, 80usize, XboxDeviceExtensionFn);
    let mut token = 0u64;
    assert_eq!(
        unsafe {
            x_slot80(
                dev_ptr,
                1,
                0,
                0,
                0,
                std::ptr::from_mut(&mut token) as usize,
                0,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    assert_eq!(token, 1);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
}

#[test]
fn struct_returning_slots_dual_convention_and_preserve_device_header() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let vtbl = unsafe { *(dp as *const *const usize) };
    let header_before = unsafe { std::ptr::read_unaligned(dp as *const usize) };
    assert_eq!(header_before, dev.vtbl as usize);
    assert_eq!(dev.ref_count(), 1);
    assert!(is_active_device(dp));

    let dev_b = create_device(Arc::new(MockHost::new()));
    let dp_b = dev_b.as_void_ptr();
    assert_ne!(dp, dp_b);
    assert!(is_active_device(dp_b));
    let header_b_before = unsafe { std::ptr::read_unaligned(dp_b as *const usize) };
    assert_eq!(header_b_before, dev_b.vtbl as usize);
    assert_eq!(dev_b.ref_count(), 1);

    // AddRef/Release works before any struct-returning slot call.
    let iunknown = unsafe { *(dp as *const *const IUnknownVtbl) };
    unsafe {
        assert_eq!(((*iunknown).add_ref)(dp), 2);
        assert_eq!(((*iunknown).release)(dp), 1);
    }
    assert_eq!(dev.ref_count(), 1);

    let desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
    let invalid_desc = D3D12_RESOURCE_DESC::buffer(0, D3D12_RESOURCE_FLAG_NONE);
    let default_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let sentinel = D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: u64::MAX,
        alignment: 0,
    };
    let misaligned = 0xDEAD_BEEFusize as *mut c_void;
    let fake_this = 0xDEAD_BEEFusize as *mut c_void;
    let null_result: *mut c_void = std::ptr::null_mut();

    // Slot 25: both conventions, computed allocation info, invalid-desc sentinel, zero count /
    // null descs default, and trailing guard bytes outside the 16-byte aggregate untouched.
    let slot25 = slot_fn!(vtbl, 25usize, Slot25Fn);
    for sret_first in [false, true] {
        let mut out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 7,
                alignment: 9,
            },
            trailing: [0xCC; 16],
        };
        let ret = unsafe {
            if sret_first {
                slot25(mut_ptr(&mut out.value), dp, 1, 1, &desc)
            } else {
                slot25(dp, mut_ptr(&mut out.value), 1, 1, &desc)
            }
        };
        assert_eq!(ret, &raw mut out.value);
        assert!(out.value.size_in_bytes >= 256);
        assert_ne!(out.value.size_in_bytes, u64::MAX);
        assert!(out.value.alignment >= 1);
        assert_eq!(out.trailing, [0xCC; 16]);

        let mut err_out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 3,
                alignment: 4,
            },
            trailing: [0xDD; 16],
        };
        let ret = unsafe {
            if sret_first {
                slot25(mut_ptr(&mut err_out.value), dp, 1, 1, &invalid_desc)
            } else {
                slot25(dp, mut_ptr(&mut err_out.value), 1, 1, &invalid_desc)
            }
        };
        assert_eq!(ret, &raw mut err_out.value);
        assert_eq!(err_out.value, sentinel);
        assert_eq!(err_out.trailing, [0xDD; 16]);

        for (count, desc_ptr) in [
            (0u32, &desc as *const D3D12_RESOURCE_DESC),
            (1u32, std::ptr::null()),
        ] {
            let mut def_out = GuardedAllocInfo {
                value: D3D12_RESOURCE_ALLOCATION_INFO {
                    size_in_bytes: 5,
                    alignment: 6,
                },
                trailing: [0xEE; 16],
            };
            let ret = unsafe {
                if sret_first {
                    slot25(mut_ptr(&mut def_out.value), dp, 1, count, desc_ptr)
                } else {
                    slot25(dp, mut_ptr(&mut def_out.value), 1, count, desc_ptr)
                }
            };
            assert_eq!(ret, &raw mut def_out.value);
            assert_eq!(def_out.value, default_info);
            assert_eq!(def_out.trailing, [0xEE; 16]);
        }
    }

    // Slot 25: unregistered/null `this` in sret-first position writes the default aggregate to
    // `out` without ever dereferencing the fabricated `this`.
    for fake in [fake_this, std::ptr::null_mut()] {
        let mut out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 5,
                alignment: 6,
            },
            trailing: [0xAB; 16],
        };
        let ret = unsafe { slot25(mut_ptr(&mut out.value), fake, 1, 1, &desc) };
        assert_eq!(ret, &raw mut out.value);
        assert_eq!(out.value, default_info);
        assert_eq!(out.trailing, [0xAB; 16]);
    }

    // Slot 25: null result in either order and misaligned result -> null, no write.
    for (a1, a2) in [
        (dp, null_result),
        (null_result, dp),
        (dp, misaligned),
        (misaligned, dp),
    ] {
        assert!(unsafe { slot25(a1, a2, 1, 1, &desc) }.is_null());
    }

    // Slot 26: both conventions, all heap mapping cases, node mask passthrough, guard bytes,
    // null result both orders, and misaligned result.
    let slot26 = slot_fn!(vtbl, 26usize, Slot26Fn);
    let cases: [(u32, u32); 6] = [
        (0, D3D12_HEAP_TYPE_DEFAULT),
        (D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_DEFAULT),
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_UPLOAD),
        (D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_READBACK),
        (D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT),
        (0xFFFF_FFFF, D3D12_HEAP_TYPE_DEFAULT),
    ];
    for sret_first in [false, true] {
        for (input, expected) in cases {
            let node_mask = if sret_first { 0xA5 } else { 0x5A };
            let mut out = GuardedHeapProps {
                value: D3D12_HEAP_PROPERTIES::default(),
                trailing: [0xCD; 16],
            };
            let ret = unsafe {
                if sret_first {
                    slot26(mut_ptr(&mut out.value), dp, node_mask, input)
                } else {
                    slot26(dp, mut_ptr(&mut out.value), node_mask, input)
                }
            };
            assert_eq!(ret, &raw mut out.value);
            assert_eq!(out.value.ty, expected, "heap type {input} mapping");
            assert_eq!(out.value.cpu_page_property, 0);
            assert_eq!(out.value.memory_pool_preference, 0);
            assert_eq!(out.value.creation_node_mask, node_mask);
            assert_eq!(out.value.visible_node_mask, node_mask);
            assert_eq!(out.trailing, [0xCD; 16]);
        }
    }
    for (a1, a2) in [
        (dp, null_result),
        (null_result, dp),
        (dp, misaligned),
        (misaligned, dp),
    ] {
        assert!(unsafe { slot26(a1, a2, 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());
    }

    // Slots 56 and 68: both conventions write valid totals and per-resource entries for valid
    // descriptors, return the sentinel on null descriptors without touching pResourceAllocationInfo1,
    // and preserve trailing guard bytes.
    let slot56 = slot_fn!(vtbl, 56usize, Slot56Fn);
    for sret_first in [false, true] {
        let mut out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 1,
                alignment: 2,
            },
            trailing: [0xBC; 16],
        };
        let mut info1 = [0xA5u8; 64];
        let ret = unsafe {
            if sret_first {
                slot56(
                    mut_ptr(&mut out.value),
                    dp,
                    1,
                    1,
                    std::ptr::null(),
                    info1.as_mut_ptr().cast(),
                )
            } else {
                slot56(
                    dp,
                    mut_ptr(&mut out.value),
                    1,
                    1,
                    std::ptr::null(),
                    info1.as_mut_ptr().cast(),
                )
            }
        };
        assert_eq!(ret, &raw mut out.value);
        assert_eq!(out.value, sentinel);
        assert_eq!(out.trailing, [0xBC; 16]);
        assert!(info1.iter().all(|&b| b == 0xA5));

        let mut ok_out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO::default(),
            trailing: [0xBC; 16],
        };
        let ret_ok = unsafe {
            if sret_first {
                slot56(
                    mut_ptr(&mut ok_out.value),
                    dp,
                    1,
                    1,
                    &desc,
                    std::ptr::null_mut(),
                )
            } else {
                slot56(
                    dp,
                    mut_ptr(&mut ok_out.value),
                    1,
                    1,
                    &desc,
                    std::ptr::null_mut(),
                )
            }
        };
        assert_eq!(ret_ok, &raw mut ok_out.value);
        assert!(ok_out.value.size_in_bytes >= 256);
        assert_ne!(ok_out.value.size_in_bytes, u64::MAX);
        assert_eq!(ok_out.trailing, [0xBC; 16]);
    }
    for (a1, a2) in [
        (dp, null_result),
        (null_result, dp),
        (dp, misaligned),
        (misaligned, dp),
    ] {
        assert!(unsafe { slot56(a1, a2, 1, 1, &desc, std::ptr::null_mut()) }.is_null());
    }

    let slot68 = slot_fn!(vtbl, 68usize, Slot68Fn);
    for sret_first in [false, true] {
        let mut out = GuardedAllocInfo {
            value: D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: 3,
                alignment: 4,
            },
            trailing: [0xDE; 16],
        };
        let mut info1 = [0x5Au8; 64];
        let ret = unsafe {
            if sret_first {
                slot68(
                    mut_ptr(&mut out.value),
                    dp,
                    1,
                    1,
                    std::ptr::null(),
                    info1.as_mut_ptr().cast(),
                )
            } else {
                slot68(
                    dp,
                    mut_ptr(&mut out.value),
                    1,
                    1,
                    std::ptr::null(),
                    info1.as_mut_ptr().cast(),
                )
            }
        };
        assert_eq!(ret, &raw mut out.value);
        assert_eq!(out.value, sentinel);
        assert_eq!(out.trailing, [0xDE; 16]);
        assert!(info1.iter().all(|&b| b == 0x5A));
    }
    for (a1, a2) in [
        (dp, null_result),
        (null_result, dp),
        (dp, misaligned),
        (misaligned, dp),
    ] {
        assert!(unsafe { slot68(a1, a2, 1, 1, std::ptr::null(), std::ptr::null_mut()) }.is_null());
    }

    // Adversarial same-device and two-device calls refuse the write on all four slots.
    assert!(unsafe { slot25(dp, dp, 1, 1, &desc) }.is_null());
    assert!(unsafe { slot25(dp, dp_b, 1, 1, &desc) }.is_null());
    assert!(unsafe { slot25(dp_b, dp, 1, 1, &desc) }.is_null());
    assert!(unsafe { slot26(dp, dp, 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());
    assert!(unsafe { slot26(dp, dp_b, 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());
    assert!(unsafe { slot26(dp_b, dp, 0x5A, D3D12_HEAP_TYPE_UPLOAD) }.is_null());
    assert!(unsafe { slot56(dp, dp, 1, 1, &desc, std::ptr::null_mut()) }.is_null());
    assert!(unsafe { slot56(dp, dp_b, 1, 1, &desc, std::ptr::null_mut()) }.is_null());
    assert!(unsafe { slot56(dp_b, dp, 1, 1, &desc, std::ptr::null_mut()) }.is_null());
    assert!(unsafe { slot68(dp, dp, 1, 1, std::ptr::null(), std::ptr::null_mut()) }.is_null());
    assert!(unsafe { slot68(dp, dp_b, 1, 1, std::ptr::null(), std::ptr::null_mut()) }.is_null());
    assert!(unsafe { slot68(dp_b, dp, 1, 1, std::ptr::null(), std::ptr::null_mut()) }.is_null());

    // Device COM object headers (vtable pointer/refcount) are unchanged and still usable.
    let header_after = unsafe { std::ptr::read_unaligned(dp as *const usize) };
    assert_eq!(header_after, header_before);
    assert_eq!(header_after, dev.vtbl as usize);
    assert_eq!(dev.ref_count(), 1);
    let header_b_after = unsafe { std::ptr::read_unaligned(dp_b as *const usize) };
    assert_eq!(header_b_after, header_b_before);
    assert_eq!(header_b_after, dev_b.vtbl as usize);
    assert_eq!(dev_b.ref_count(), 1);
    unsafe {
        assert_eq!(((*iunknown).add_ref)(dp), 2);
        assert_eq!(dev.ref_count(), 2);
        assert_eq!(((*iunknown).release)(dp), 1);
        let iunknown_b = *(dp_b as *const *const IUnknownVtbl);
        assert_eq!(((*iunknown_b).add_ref)(dp_b), 2);
        assert_eq!(dev_b.ref_count(), 2);
        assert_eq!(((*iunknown_b).release)(dp_b), 1);
    }
    assert_eq!(dev.ref_count(), 1);
    assert_eq!(dev_b.ref_count(), 1);
    drop(dev);
    assert!(!is_active_device(dp));
    assert!(is_active_device(dp_b));
    drop(dev_b);
    assert!(!is_active_device(dp_b));
}

#[test]
fn device_registry_lifecycle_tracks_create_qi_release_and_drop() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    assert!(!is_active_device(std::ptr::null()));
    assert!(!is_active_device(0xDEAD_BEEFusize as *const c_void));
    assert!(!is_active_device(0x1234usize as *const c_void));

    // Owned `ComPtr` creation registers on construction and unregisters on drop.
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();
    assert!(is_active_device(dp));
    let dvt = unsafe { &*dev.vtbl };
    let supported = [
        IID_IUNKNOWN,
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
    for iid in supported {
        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { (dvt.unknown.query_interface)(dp, &iid, &mut out) },
            S_OK
        );
        assert_eq!(out, dp);
        assert!(is_active_device(dp));
        assert_eq!(dev.ref_count(), 2);
        assert_eq!(unsafe { (dvt.unknown.release)(out) }, 1);
        assert_eq!(dev.ref_count(), 1);
        assert!(is_active_device(dp));
    }
    let bogus = GUID::new(
        0x0123_4567,
        0x89ab,
        0xcdef,
        [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
    );
    let mut bad_out: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe { (dvt.unknown.query_interface)(dp, &bogus, &mut bad_out) },
        E_NOINTERFACE
    );
    assert!(bad_out.is_null());
    assert!(is_active_device(dp));
    assert_eq!(dev.ref_count(), 1);
    drop(dev);
    assert!(!is_active_device(dp));

    // Raw-owned device from `win64_d3d12_xbox_create_device`: active until final guest Release.
    let ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let riid_bytes = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut raw_ptr,
            )
        },
        S_OK
    );
    assert!(!raw_ptr.is_null());
    assert!(is_active_device(raw_ptr));
    let raw_vtbl = unsafe { *(raw_ptr as *const *const IUnknownVtbl) };
    let mut qi_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*raw_vtbl).query_interface)(raw_ptr, &IID_ID3D12DEVICE11, &mut qi_ptr) },
        S_OK
    );
    assert_eq!(qi_ptr, raw_ptr);
    assert!(is_active_device(raw_ptr));
    assert_eq!(unsafe { ((*raw_vtbl).release)(qi_ptr) }, 1);
    assert!(is_active_device(raw_ptr));
    assert_eq!(unsafe { com_release(raw_ptr) }, 0);
    assert!(!is_active_device(raw_ptr));

    // Raw-owned device from `create_device_with_event_signaler` via `into_raw`.
    let signaled = create_device_with_event_signaler(Arc::clone(&host), None);
    let signaled_ptr = signaled.into_raw() as *mut c_void;
    assert!(is_active_device(signaled_ptr));
    assert_eq!(unsafe { com_release(signaled_ptr) }, 0);
    assert!(!is_active_device(signaled_ptr));
}

#[test]
fn device_registry_multiple_live_devices_and_sret_calls_on_remaining_device() {
    let dev_a = create_device(Arc::new(MockHost::new()));
    let dev_b = create_device(Arc::new(MockHost::new()));
    let dp_a = dev_a.as_void_ptr();
    let dp_b = dev_b.as_void_ptr();
    assert_ne!(dp_a, dp_b);
    assert!(is_active_device(dp_a));
    assert!(is_active_device(dp_b));

    drop(dev_a);
    assert!(!is_active_device(dp_a));
    assert!(is_active_device(dp_b));

    // All four struct-returning slots still work sret-first on B after A is dropped.
    let vtbl_b = unsafe { *(dp_b as *const *const usize) };
    let desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
    let slot25 = slot_fn!(vtbl_b, 25usize, Slot25Fn);
    let mut out25 = D3D12_RESOURCE_ALLOCATION_INFO::default();
    assert_eq!(
        unsafe { slot25(mut_ptr(&mut out25), dp_b, 1, 1, &desc) },
        &raw mut out25
    );
    assert!(out25.size_in_bytes >= 256);
    assert!(out25.alignment >= 1);

    let slot26 = slot_fn!(vtbl_b, 26usize, Slot26Fn);
    let mut out26 = D3D12_HEAP_PROPERTIES::default();
    assert_eq!(
        unsafe { slot26(mut_ptr(&mut out26), dp_b, 0x3C, D3D12_HEAP_TYPE_UPLOAD) },
        &raw mut out26
    );
    assert_eq!(out26.ty, D3D12_HEAP_TYPE_UPLOAD);
    assert_eq!(out26.creation_node_mask, 0x3C);
    assert_eq!(out26.visible_node_mask, 0x3C);

    let sentinel = D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: u64::MAX,
        alignment: 0,
    };
    let slot56 = slot_fn!(vtbl_b, 56usize, Slot56Fn);
    let mut out56 = D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: 1,
        alignment: 2,
    };
    assert_eq!(
        unsafe { slot56(mut_ptr(&mut out56), dp_b, 1, 1, &desc, std::ptr::null_mut()) },
        &raw mut out56
    );
    // Slot 56 answers for a valid descriptor, as slot 25 does.
    assert_eq!(out56, out25);

    let slot68 = slot_fn!(vtbl_b, 68usize, Slot68Fn);
    let mut out68 = D3D12_RESOURCE_ALLOCATION_INFO {
        size_in_bytes: 3,
        alignment: 4,
    };
    assert_eq!(
        unsafe {
            slot68(
                mut_ptr(&mut out68),
                dp_b,
                1,
                1,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        },
        &raw mut out68
    );
    assert_eq!(out68, sentinel);

    assert!(is_active_device(dp_b));
    drop(dev_b);
    assert!(!is_active_device(dp_b));
}

#[test]
fn trace_formatters_produce_clean_room_diagnostics() {
    let device11 = format_iid(Some(&IID_ID3D12DEVICE11));
    assert!(device11.contains("ID3D12Device11"));
    assert!(device11.contains("5405c344-d457-444e-b4dd-2366e45aee39"));
    assert_eq!(
        device11,
        "ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39}"
    );
    assert_eq!(format_iid(None), "null");

    let hex = format_iid_bytes(Some(guid_to_bytes(&IID_ID3D12DEVICE11)));
    assert_eq!(hex, "44c3055457d44e44b4dd2366e45aee39");
    assert_eq!(hex.len(), 32);
    assert!(
        hex.chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    );
    assert_eq!(format_iid_bytes(None), "null");

    let unknown = GUID::new(
        0x0123_4567,
        0x89ab,
        0xcdef,
        [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
    );
    assert_eq!(
        format_guid(&unknown),
        "01234567-89ab-cdef-0123-456789abcdef"
    );
    let unknown_iid = format_iid(Some(&unknown));
    assert!(unknown_iid.starts_with("unknown {"));
    assert!(unknown_iid.contains("01234567-89ab-cdef-0123-456789abcdef"));

    assert_eq!(format_hr(S_OK), "0x00000000 (S_OK)");
    assert_eq!(format_hr(S_FALSE), "0x00000001 (S_FALSE)");
    assert_eq!(format_hr(E_NOINTERFACE), "0x80004002 (E_NOINTERFACE)");
    assert_eq!(format_hr(E_INVALIDARG), "0x80070057 (E_INVALIDARG)");
    assert_eq!(format_hr(E_NOTIMPL), "0x80004001 (E_NOTIMPL)");
    assert_eq!(format_hr(E_POINTER), "0x80004003 (E_POINTER)");

    let cases = [
        (IID_IUNKNOWN, "IUnknown"),
        (IID_ID3D12OBJECT, "ID3D12Object"),
        (IID_ID3D12DEVICE, "ID3D12Device"),
        (IID_ID3D12DEVICE1, "ID3D12Device1"),
        (IID_ID3D12DEVICE2, "ID3D12Device2"),
        (IID_ID3D12DEVICE3, "ID3D12Device3"),
        (IID_ID3D12DEVICE4, "ID3D12Device4"),
        (IID_ID3D12DEVICE5, "ID3D12Device5"),
        (IID_ID3D12DEVICE6, "ID3D12Device6"),
        (IID_ID3D12DEVICE7, "ID3D12Device7"),
        (IID_ID3D12DEVICE8, "ID3D12Device8"),
        (IID_ID3D12DEVICE9, "ID3D12Device9"),
        (IID_ID3D12DEVICE10, "ID3D12Device10"),
        (IID_ID3D12DEVICE11, "ID3D12Device11"),
    ];
    for (iid, name) in cases {
        assert_eq!(iid_name(&iid), Some(name));
    }
    assert_eq!(iid_name(&unknown), None);
}
