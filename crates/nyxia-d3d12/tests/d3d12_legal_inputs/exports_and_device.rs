//! Legal inputs of the D3D12 exports and device queries: features and formats, allocation and
//! footprint information, command list creation and the device probe.

use gantry_host_api::HostGpu;
use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOINTERFACE, GUID, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DEVICE,
    IID_ID3D12DEVICE8, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_IUNKNOWN, S_FALSE, S_OK,
};
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::Arc;

use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_FEATURE_COMMAND_QUEUE_PRIORITY, D3D12_FEATURE_CROSS_NODE, D3D12_FEATURE_D3D12_OPTIONS2,
    D3D12_FEATURE_D3D12_OPTIONS3, D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_D3D12_OPTIONS6,
    D3D12_FEATURE_D3D12_OPTIONS8, D3D12_FEATURE_D3D12_OPTIONS9, D3D12_FEATURE_D3D12_OPTIONS13,
    D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY,
    D3D12_FEATURE_DATA_CROSS_NODE, D3D12_FEATURE_DATA_D3D12_OPTIONS2,
    D3D12_FEATURE_DATA_D3D12_OPTIONS3, D3D12_FEATURE_DATA_D3D12_OPTIONS4,
    D3D12_FEATURE_DATA_D3D12_OPTIONS6, D3D12_FEATURE_DATA_D3D12_OPTIONS8,
    D3D12_FEATURE_DATA_D3D12_OPTIONS9, D3D12_FEATURE_DATA_D3D12_OPTIONS13,
    D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12_FEATURE_DATA_FORMAT_INFO,
    D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS,
    D3D12_FEATURE_FORMAT_INFO, D3D12_FEATURE_FORMAT_SUPPORT,
    D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
    D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
    D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD, D3D12_MIP_REGION, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_D16_UNORM,
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_UNORM,
    DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16_FLOAT,
    DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_SINT,
    DXGI_FORMAT_R32G32B32_FLOAT,
};
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_create_device};

use super::helpers::{
    GuestDeviceEnv, InspectHost, buffer_desc1, com_ref_count, com_release, tex2d_desc1,
};

/// Gap #1 (fixed): `ID3D12Device::CheckFeatureSupport` supports `FORMAT_INFO`, `OPTIONS2`,
/// `COMMAND_QUEUE_PRIORITY`, `OPTIONS3`, `OPTIONS4`, `CROSS_NODE`, `OPTIONS6`, `OPTIONS8`,
/// `OPTIONS9`, `OPTIONS13`, and `OPTIONS16`.
#[test]
fn check_feature_support_options_and_format_info() {
    let host = Arc::new(InspectHost::new().with_depth_bounds(true));
    let env = GuestDeviceEnv::with_host(host);
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();

        let mut fi_color = D3D12_FEATURE_DATA_FORMAT_INFO {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            plane_count: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_INFO,
                (&raw mut fi_color).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32,
            ),
            S_OK
        );
        assert_eq!(fi_color.plane_count, 1);

        let mut fi_ds = D3D12_FEATURE_DATA_FORMAT_INFO {
            format: DXGI_FORMAT_D24_UNORM_S8_UINT,
            plane_count: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_INFO,
                (&raw mut fi_ds).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32,
            ),
            S_OK
        );
        assert_eq!(fi_ds.plane_count, 2);

        let mut fi_d32s8 = D3D12_FEATURE_DATA_FORMAT_INFO {
            format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            plane_count: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_INFO,
                (&raw mut fi_d32s8).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32,
            ),
            S_OK
        );
        assert_eq!(fi_d32s8.plane_count, 2);

        let mut o2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS2,
                (&raw mut o2).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() as u32,
            ),
            S_OK
        );
        assert_eq!(o2.depth_bounds_test_supported, 1);
        assert_eq!(o2.programmable_sample_positions_tier, 0);

        let mut qprio = D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY {
            command_list_type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            priority: 100, // HIGH
            priority_for_type_is_supported: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_COMMAND_QUEUE_PRIORITY,
                (&raw mut qprio).cast(),
                size_of::<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY>() as u32,
            ),
            S_OK
        );
        assert_eq!(qprio.priority_for_type_is_supported, 1);

        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS3,
                (&raw mut o3).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
            ),
            S_OK
        );
        assert_eq!(o3.copy_queue_timestamp_queries_supported, 1);

        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4 {
            msaa_64kb_aligned_texture_supported: 1,
            shared_resource_compatibility_tier: 2,
            native_16bit_shader_ops_supported: 1,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS4,
                (&raw mut o4).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>() as u32,
            ),
            S_OK
        );
        assert_eq!(o4, D3D12_FEATURE_DATA_D3D12_OPTIONS4::default());

        let mut cn = D3D12_FEATURE_DATA_CROSS_NODE::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_CROSS_NODE,
                (&raw mut cn).cast(),
                size_of::<D3D12_FEATURE_DATA_CROSS_NODE>() as u32,
            ),
            S_OK
        );

        let mut o6 = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS6,
                (&raw mut o6).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS6>() as u32,
            ),
            S_OK
        );

        let mut o8 = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS8,
                (&raw mut o8).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS8>() as u32,
            ),
            S_OK
        );

        let mut o9 = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS9,
                (&raw mut o9).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>() as u32,
            ),
            S_OK
        );

        let mut o13 = D3D12_FEATURE_DATA_D3D12_OPTIONS13::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS13,
                (&raw mut o13).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS13>() as u32,
            ),
            S_OK
        );

        let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16 {
            dynamic_depth_bias_supported: 1,
            gpu_upload_heap_supported: 1,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut o16).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
            ),
            S_OK
        );
        assert_eq!(o16.gpu_upload_heap_supported, 0);

        // Wrong buffer size is rejected cleanly.
        assert_eq!(
            (dvt.check_feature_support)(dp, D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), 4),
            E_INVALIDARG
        );
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #2 (fixed): `CheckFeatureSupport(FORMAT_SUPPORT)` and `MULTISAMPLE_QUALITY_LEVELS` report
/// non-zero capabilities for all common typed formats already supported by resource creation.
#[test]
fn check_feature_support_format_support_and_msaa() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();

        for fmt in [
            DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R11G11B10_FLOAT,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8_UNORM,
            DXGI_FORMAT_R8G8_UNORM,
        ] {
            let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                format: fmt,
                support1: 0,
                support2: 0,
            };
            assert_eq!(
                (dvt.check_feature_support)(
                    dp,
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut fs).cast(),
                    size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
                ),
                S_OK
            );
            assert_ne!(fs.support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET, 0);
            assert_ne!(fs.support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE, 0);
            assert_ne!(
                fs.support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
                0
            );

            let mut ms = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
                format: fmt,
                sample_count: 4,
                flags: 0,
                num_quality_levels: 0,
            };
            assert_eq!(
                (dvt.check_feature_support)(
                    dp,
                    D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                    (&raw mut ms).cast(),
                    size_of::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>() as u32,
                ),
                S_OK
            );
            assert_eq!(ms.num_quality_levels, 1);
        }

        let mut d16 = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            format: DXGI_FORMAT_D16_UNORM,
            ..Default::default()
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut d16).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            ),
            S_OK
        );
        assert_ne!(d16.support1 & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL, 0);

        let mut r32_sint = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            format: DXGI_FORMAT_R32_SINT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut r32_sint).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            ),
            S_OK
        );
        assert_ne!(r32_sint.support2 & D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD, 0);

        let mut r16_uint = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            format: DXGI_FORMAT_R16_UINT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut r16_uint).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            ),
            S_OK
        );
        assert_ne!(r16_uint.support1 & D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER, 0);

        for ro_fmt in [
            DXGI_FORMAT_A8_UNORM,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            DXGI_FORMAT_R32G32B32_FLOAT,
        ] {
            let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                format: ro_fmt,
                ..Default::default()
            };
            assert_eq!(
                (dvt.check_feature_support)(
                    dp,
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut fs).cast(),
                    size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
                ),
                S_OK
            );
            assert_ne!(fs.support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE, 0);
        }
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #5 (fixed): `ID3D12Device4::GetResourceAllocationInfo1` (slot 56) computes combined size
/// and alignment and fills `pResourceAllocationInfo1` per-resource offsets and sizes.
#[test]
fn get_resource_allocation_info1() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let descs = [
            D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                256,
                256,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
        ];

        for sret_first in [false, true] {
            let mut total = D3D12_RESOURCE_ALLOCATION_INFO::default();
            let mut infos = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];
            let ret = if sret_first {
                (dvt.get_resource_allocation_info1)(
                    std::ptr::from_mut(&mut total).cast(),
                    dp,
                    0,
                    descs.len() as u32,
                    descs.as_ptr(),
                    infos.as_mut_ptr().cast(),
                )
            } else {
                (dvt.get_resource_allocation_info1)(
                    dp,
                    std::ptr::from_mut(&mut total).cast(),
                    0,
                    descs.len() as u32,
                    descs.as_ptr(),
                    infos.as_mut_ptr().cast(),
                )
            };
            assert_eq!(ret, &raw mut total);
            assert_ne!(total.size_in_bytes, u64::MAX);
            assert!(total.alignment >= 65_536);
            assert_eq!(infos[0].offset, 0);
            assert!(infos[0].size_in_bytes >= 4096);
            assert!(infos[0].alignment >= 65_536);
            assert!(infos[1].offset >= infos[0].size_in_bytes);
            assert_eq!(infos[1].offset % infos[1].alignment, 0);
            assert!(infos[1].size_in_bytes >= 256 * 256 * 4);
            assert_eq!(
                total.size_in_bytes,
                infos[1].offset + infos[1].size_in_bytes
            );
        }
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #6 (fixed): `ID3D12Device8::GetResourceAllocationInfo2` (slot 68) accepts
/// `D3D12_RESOURCE_DESC1` arrays, fills `pResourceAllocationInfo1`, and rejects non-zero
/// sampler-feedback regions with the documented `{ u64::MAX, 0 }` sentinel.
#[test]
fn get_resource_allocation_info2() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let descs = [
            buffer_desc1(16_384, D3D12_RESOURCE_FLAG_NONE),
            tex2d_desc1(
                DXGI_FORMAT_R16G16_FLOAT,
                128,
                128,
                0,
                D3D12_RESOURCE_FLAG_NONE,
            ),
        ];

        let mut total = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut infos = [D3D12_RESOURCE_ALLOCATION_INFO1::default(); 2];
        let ret = (dvt.get_resource_allocation_info2)(
            dp,
            std::ptr::from_mut(&mut total).cast(),
            0,
            descs.len() as u32,
            descs.as_ptr().cast(),
            infos.as_mut_ptr().cast(),
        );
        assert_eq!(ret, &raw mut total);
        assert_ne!(total.size_in_bytes, u64::MAX);
        assert!(total.alignment >= 65_536);
        assert_eq!(infos[0].offset, 0);
        assert!(infos[1].offset >= infos[0].size_in_bytes);
        assert_eq!(
            total.size_in_bytes,
            infos[1].offset + infos[1].size_in_bytes
        );

        let mut bad = descs[1];
        bad.sampler_feedback_mip_region = D3D12_MIP_REGION {
            width: 4,
            height: 4,
            depth: 1,
        };
        let mut bad_total = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let mut untouched = [D3D12_RESOURCE_ALLOCATION_INFO1 {
            offset: 0xAA,
            alignment: 0xBB,
            size_in_bytes: 0xCC,
        }];
        let bad_ret = (dvt.get_resource_allocation_info2)(
            dp,
            std::ptr::from_mut(&mut bad_total).cast(),
            0,
            1,
            (&raw const bad).cast(),
            untouched.as_mut_ptr().cast(),
        );
        assert_eq!(bad_ret, &raw mut bad_total);
        assert_eq!(bad_total.size_in_bytes, u64::MAX);
        assert_eq!(bad_total.alignment, 0);
        assert_eq!(untouched[0].offset, 0xAA);
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #7 (fixed): `ID3D12Device8::GetCopyableFootprints1` (slot 72) computes the same
/// footprints, row counts, row sizes, and total byte count as `GetCopyableFootprints`.
#[test]
fn get_copyable_footprints1() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let desc1 = tex2d_desc1(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            32,
            3,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let desc0 = desc1.prefix();

        let mut layouts0 = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 3];
        let mut rows0 = [0u32; 3];
        let mut row_sizes0 = [0u64; 3];
        let mut total0 = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &desc0,
            0,
            3,
            512,
            layouts0.as_mut_ptr(),
            rows0.as_mut_ptr(),
            row_sizes0.as_mut_ptr(),
            &mut total0,
        );

        let mut layouts1 = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 3];
        let mut rows1 = [0u32; 3];
        let mut row_sizes1 = [0u64; 3];
        let mut total1 = 0u64;
        (dvt.get_copyable_footprints1)(
            dp,
            (&raw const desc1).cast(),
            0,
            3,
            512,
            layouts1.as_mut_ptr().cast(),
            rows1.as_mut_ptr(),
            row_sizes1.as_mut_ptr(),
            &mut total1,
        );

        assert_eq!(layouts1, layouts0);
        assert_eq!(rows1, rows0);
        assert_eq!(row_sizes1, row_sizes0);
        assert_eq!(total1, total0);
        assert!(total1 > 0 && total1 != u64::MAX);
        assert_eq!(layouts1[0].offset, 512);
        assert_eq!(layouts1[0].width, 64);
        assert_eq!(layouts1[0].height, 32);
        assert_eq!(rows1[0], 32);
        assert_eq!(row_sizes1[0], 256);
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #8 (fixed): `ID3D12Device4::CreateCommandList1` (slot 51) supports the `ppCommandList == NULL`
/// probe (`S_FALSE`) and creates a closed command list that opens cleanly on `Reset`.
#[test]
fn create_command_list1_closed_and_probe() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();

        // Capability probe with null output pointer returns S_FALSE for valid IID.
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                0,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );
        let bogus = GUID::new(0x1234_5678, 0x9ABC, 0xDEF0, [1; 8]);
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                0,
                &bogus,
                std::ptr::null_mut(),
            ),
            E_NOINTERFACE
        );

        // Non-zero flags are rejected cleanly.
        let mut bad_cl: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                1,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut bad_cl,
            ),
            E_INVALIDARG
        );
        assert!(bad_cl.is_null());

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COPY,
                0,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        assert!(!cl_ptr.is_null());
        assert_eq!(com_ref_count(cl_ptr), 1);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        assert_eq!((cl_vt.get_type)(cl_ptr), D3D12_COMMAND_LIST_TYPE_COPY);
        // Initially closed: Close() must fail before Reset().
        assert_ne!((cl_vt.close)(cl_ptr), S_OK);

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COPY,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        assert_eq!(com_release(cl_ptr), 0);
        assert_eq!(com_release(alloc_ptr), 0);
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #16 (fixed): `D3D12CreateDevice` with `ppDevice == NULL` acts as a capability probe and
/// returns `S_FALSE` for supported interfaces (`E_NOINTERFACE` for unsupported ones).
#[test]
fn d3d12_create_device_null_probe_returns_s_false() {
    let host: Arc<dyn HostGpu> = Arc::new(InspectHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    unsafe {
        assert_eq!(
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xC000,
                &IID_ID3D12DEVICE,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );
        assert_eq!(
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xC000,
                &IID_ID3D12DEVICE8,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );
        assert_eq!(
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xC000,
                &IID_IUNKNOWN,
                std::ptr::null_mut(),
            ),
            S_FALSE
        );
        let bogus = GUID::new(0x0BAD_F00D, 0x1111, 0x2222, [0xAA; 8]);
        assert_eq!(
            win64_d3d12_create_device(std::ptr::null_mut(), 0xC000, &bogus, std::ptr::null_mut()),
            E_NOINTERFACE
        );
    }
}
