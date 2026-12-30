//! Whole-sequence library workflow tests exercising root-signature serialization, versioned and
//! unversioned deserialization (1.0 and 1.1), DXBC `RTS0` container ingestion, compute pipeline
//! creation, descriptor-table and root-argument binding, dispatch, execution, fence signaling, and
//! COM reference-count hygiene across teardown.

use std::ffi::c_void;

use gantry_host_api::command::DispatchArgs;
use nyxia_d3d12::blob::ID3DBlob;
use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE8, IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE,
    IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, S_OK,
};
use nyxia_d3d12::fence::ID3D12Fence;
use nyxia_d3d12::heap::ID3D12DescriptorHeap;
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::root_sig::{
    ID3D12RootSignatureDeserializer, ID3D12VersionedRootSignatureDeserializer,
    IID_ID3D12ROOT_SIGNATURE_DESERIALIZER, IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
};
use nyxia_d3d12::root_sig_container::{DXBC_CONTAINER_MAGIC, RTS0_FOURCC};
use nyxia_d3d12::types::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
    D3D12_DESCRIPTOR_RANGE1, D3D12_FENCE_FLAG_NONE, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_DESCRIPTOR_TABLE1,
    D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_PARAMETER1,
    D3D12_ROOT_PARAMETER1_UNION, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_DESC1,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_VISIBILITY_ALL, D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION, DXGI_FORMAT_R32_TYPELESS,
};
use nyxia_d3d12::{
    win64_d3d12_create_root_signature_deserializer,
    win64_d3d12_create_versioned_root_signature_deserializer, win64_d3d12_serialize_root_signature,
    win64_d3d12_serialize_versioned_root_signature,
};

use super::helpers::{
    GuestDeviceEnv, build_synthetic_compute_nyxs, build_synthetic_uav_srv_table_compute_nyxs,
    com_query_interface, com_ref_count, com_release,
};

unsafe fn blob_slice(blob_ptr: *mut c_void) -> (*const c_void, usize) {
    // SAFETY: Caller passes a live `ID3DBlob` COM pointer.
    unsafe {
        let blob = &*(blob_ptr as *const ID3DBlob);
        (
            ((*blob.vtbl).get_buffer_pointer)(blob_ptr),
            ((*blob.vtbl).get_buffer_size)(blob_ptr),
        )
    }
}

/// Inspect a serialized 3-parameter compute root signature (`b0` constants, `t0` SRV, `u0` UAV)
/// through both `ID3D12RootSignatureDeserializer` (1.0) and
/// `ID3D12VersionedRootSignatureDeserializer` (unconverted, 1.0, and 1.1) and verify refcounts.
unsafe fn verify_3param_deserializers(data: *const c_void, len: usize, expected_origin: u32) {
    unsafe {
        let mut deser_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_root_signature_deserializer(
                data,
                len,
                &IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
                &mut deser_ptr,
            ),
            S_OK
        );
        assert_eq!(com_ref_count(deser_ptr), 1);
        let deser = &*(deser_ptr as *const ID3D12RootSignatureDeserializer);
        let desc10 = &*((*deser.vtbl).get_root_signature_desc)(deser_ptr);
        assert_eq!(desc10.num_parameters, 3);
        assert_eq!(desc10.num_static_samplers, 0);
        assert_eq!(desc10.flags, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let p0 = &*desc10.p_parameters;
        let p1 = &*desc10.p_parameters.add(1);
        let p2 = &*desc10.p_parameters.add(2);
        assert_eq!(p0.parameter_type, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(p0.u.constants.shader_register, 0);
        assert_eq!(p0.u.constants.num_32bit_values, 2);
        assert_eq!(p1.parameter_type, D3D12_ROOT_PARAMETER_TYPE_SRV);
        assert_eq!(p1.u.descriptor.shader_register, 0);
        assert_eq!(p2.parameter_type, D3D12_ROOT_PARAMETER_TYPE_UAV);
        assert_eq!(p2.u.descriptor.shader_register, 0);
        assert_eq!(com_release(deser_ptr), 0);

        let mut vdeser_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_versioned_root_signature_deserializer(
                data,
                len,
                &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                &mut vdeser_ptr,
            ),
            S_OK
        );
        assert_eq!(com_ref_count(vdeser_ptr), 1);
        let vdeser = &*(vdeser_ptr as *const ID3D12VersionedRootSignatureDeserializer);
        let unconv = &*((*vdeser.vtbl).get_unconverted_root_signature_desc)(vdeser_ptr);
        assert_eq!(unconv.version, expected_origin);

        let mut at_10: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC = std::ptr::null();
        assert_eq!(
            ((*vdeser.vtbl).get_root_signature_desc_at_version)(
                vdeser_ptr,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut at_10,
            ),
            S_OK
        );
        assert_eq!((*at_10).version, D3D_ROOT_SIGNATURE_VERSION_1_0);
        assert_eq!((*at_10).u.desc_1_0.num_parameters, 3);

        let mut at_11: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC = std::ptr::null();
        assert_eq!(
            ((*vdeser.vtbl).get_root_signature_desc_at_version)(
                vdeser_ptr,
                D3D_ROOT_SIGNATURE_VERSION_1_1,
                &mut at_11,
            ),
            S_OK
        );
        assert_eq!((*at_11).version, D3D_ROOT_SIGNATURE_VERSION_1_1);
        assert_eq!((*at_11).u.desc_1_1.num_parameters, 3);
        let vp0 = &*(*at_11).u.desc_1_1.p_parameters;
        let vp1 = &*(*at_11).u.desc_1_1.p_parameters.add(1);
        let vp2 = &*(*at_11).u.desc_1_1.p_parameters.add(2);
        assert_eq!(vp0.u.constants.num_32bit_values, 2);
        assert_eq!(vp1.u.descriptor.shader_register, 0);
        assert_eq!(vp2.u.descriptor.shader_register, 0);

        assert_eq!(com_release(vdeser_ptr), 0);
    }
}

/// Whole library sequence 1: serialize a compute root signature in both 1.0 and 1.1, inspect both
/// blobs through both deserializers in both versions, create the root signature and compute PSO,
/// bind root constants + root SRV + root UAV, dispatch, execute on a compute queue, signal a
/// fence, and release every COM object in standard library teardown order checking refcounts.
#[test]
fn sequence_root_sig_both_versions_deserialize_compute_dispatch_and_refcounts() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    let params_1_0 = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            u: D3D12_ROOT_PARAMETER_UNION {
                constants: D3D12_ROOT_CONSTANTS {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 2,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_SRV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc_1_0 = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params_1_0.len() as u32,
        p_parameters: params_1_0.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };

    let params_1_1 = [
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            u: D3D12_ROOT_PARAMETER1_UNION {
                constants: D3D12_ROOT_CONSTANTS {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 2,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_SRV,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let vdesc_1_1 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
            desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                num_parameters: params_1_1.len() as u32,
                p_parameters: params_1_1.as_ptr(),
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let nyxs = build_synthetic_compute_nyxs();

    unsafe {
        // Device QI refcount check.
        assert_eq!(com_ref_count(dp), 1);
        let mut dev8: *mut c_void = std::ptr::null_mut();
        assert_eq!(com_query_interface(dp, &IID_ID3D12DEVICE8, &mut dev8), S_OK);
        assert_eq!(com_ref_count(dp), 2);
        assert_eq!(com_release(dev8), 1);

        // Serialize both v1.0 and v1.1 and verify both via both deserializers.
        let mut blob10_ptr: *mut c_void = std::ptr::null_mut();
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &desc_1_0,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob10_ptr,
                &mut err_ptr,
            ),
            S_OK
        );
        assert!(err_ptr.is_null());
        assert_eq!(com_ref_count(blob10_ptr), 1);
        let (p10, n10) = blob_slice(blob10_ptr);
        verify_3param_deserializers(p10, n10, D3D_ROOT_SIGNATURE_VERSION_1_0);

        let mut blob11_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_versioned_root_signature(
                &vdesc_1_1,
                &mut blob11_ptr,
                &mut err_ptr,
            ),
            S_OK
        );
        assert!(err_ptr.is_null());
        assert_eq!(com_ref_count(blob11_ptr), 1);
        let (p11, n11) = blob_slice(blob11_ptr);
        verify_3param_deserializers(p11, n11, D3D_ROOT_SIGNATURE_VERSION_1_1);

        let dvt = env.vtbl();
        let mut rs10_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(dp, 0, p10, n10, &IID_ID3D12ROOT_SIGNATURE, &mut rs10_ptr),
            S_OK
        );
        assert_eq!(com_ref_count(rs10_ptr), 1);

        let mut rs11_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(dp, 0, p11, n11, &IID_ID3D12ROOT_SIGNATURE, &mut rs11_ptr),
            S_OK
        );
        assert_eq!(com_ref_count(rs11_ptr), 1);

        // Blobs can be released immediately after CreateRootSignature.
        assert_eq!(com_release(blob11_ptr), 0);
        assert_eq!(com_release(blob10_ptr), 0);

        // Create compute PSO with the v1.1 root signature.
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs11_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr().cast(),
                byte_length: nyxs.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );
        assert_eq!(com_ref_count(pso_ptr), 1);

        // Create compute queue, allocator, closed command list, fence, and buffers.
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        let mut q_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut q_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                0,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let in_desc = D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_NONE);
        let out_desc =
            D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut in_buf: *mut c_void = std::ptr::null_mut();
        let mut out_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &in_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut in_buf,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &out_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out_buf,
            ),
            S_OK
        );

        let in_vt = &*(*(in_buf as *const ID3D12Resource)).vtbl;
        let out_vt = &*(*(out_buf as *const ID3D12Resource)).vtbl;
        let in_va = (in_vt.get_gpu_virtual_address)(in_buf);
        let out_va = (out_vt.get_gpu_virtual_address)(out_buf);
        assert_ne!(in_va, 0);
        assert_ne!(out_va, 0);

        // Record: Reset -> SetComputeRootSignature -> SetPipelineState -> bind -> Dispatch -> Close.
        let cl_vt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
        assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, pso_ptr), S_OK);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs11_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        let constants = [0x1122_3344u32, 0x5566_7788u32];
        (cl_vt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, constants.as_ptr().cast(), 0);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, in_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, out_va);
        (cl_vt.dispatch)(cl_ptr, 4, 2, 1);
        let uav_barrier = D3D12_RESOURCE_BARRIER::uav(out_buf);
        (cl_vt.resource_barrier)(cl_ptr, 1, &uav_barrier);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        // Execute and synchronize with fence.
        let q_vt = &*(*(q_ptr as *const ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(q_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(q_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const ID3D12Fence)).vtbl;
        assert_eq!((f_vt.get_completed_value)(fence_ptr), 1);

        // Verify host observed the dispatch and bound root parameters.
        assert_eq!(
            *env.host.dispatches.lock().unwrap(),
            vec![DispatchArgs::new(4, 2, 1)]
        );
        assert_eq!(
            *env.host.bound_root_constants.lock().unwrap(),
            vec![(0u32, constants.to_vec())]
        );
        assert_eq!(env.host.bound_root_descriptors.lock().unwrap().len(), 2);

        // Teardown in standard library order with refcount checks before every final release.
        for obj in [
            cl_ptr, alloc_ptr, pso_ptr, rs11_ptr, rs10_ptr, out_buf, in_buf, fence_ptr, q_ptr,
        ] {
            assert_eq!(com_ref_count(obj), 1);
            assert_eq!(com_release(obj), 0);
        }
    }

    assert_eq!(env.release_device(), 0);
}

/// Whole library sequence 2: legal root signature with a UAV descriptor table at `u0` (param 0)
/// and an SRV descriptor table at `t0` (param 1), serialized in both 1.0 and 1.1, deserialized
/// in both versions, created, bound with a shader-visible descriptor heap, dispatched, executed,
/// and released cleanly with exact refcount tracking.
#[test]
fn sequence_uav_u0_and_srv_t0_tables_both_versions_bind_dispatch_and_refcounts() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    let r_uav_10 = D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    };
    let r_srv_10 = D3D12_DESCRIPTOR_RANGE {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        offset_in_descriptors_from_table_start: 0,
    };
    let params_10 = [
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &r_uav_10,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &r_srv_10,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc_10 = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: params_10.len() as u32,
        p_parameters: params_10.as_ptr(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };

    let r_uav_11 = D3D12_DESCRIPTOR_RANGE1 {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        flags: 0x2, // DATA_VOLATILE
        offset_in_descriptors_from_table_start: 0,
    };
    let r_srv_11 = D3D12_DESCRIPTOR_RANGE1 {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        num_descriptors: 1,
        base_shader_register: 0,
        register_space: 0,
        flags: 0x2,
        offset_in_descriptors_from_table_start: 0,
    };
    let params_11 = [
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &r_uav_11,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &r_srv_11,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let vdesc_11 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
            desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                num_parameters: params_11.len() as u32,
                p_parameters: params_11.as_ptr(),
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let nyxs = build_synthetic_uav_srv_table_compute_nyxs();

    unsafe {
        let mut blob10: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &desc_10,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob10,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let mut blob11: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_versioned_root_signature(
                &vdesc_11,
                &mut blob11,
                std::ptr::null_mut(),
            ),
            S_OK
        );

        // Verify both blobs deserialize with distinct UAV u0 and SRV t0 tables in both versions.
        for (blob, expected_origin) in [
            (blob10, D3D_ROOT_SIGNATURE_VERSION_1_0),
            (blob11, D3D_ROOT_SIGNATURE_VERSION_1_1),
        ] {
            let (ptr, len) = blob_slice(blob);
            let mut d10: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                win64_d3d12_create_root_signature_deserializer(
                    ptr,
                    len,
                    &IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
                    &mut d10,
                ),
                S_OK
            );
            let deser = &*(d10 as *const ID3D12RootSignatureDeserializer);
            let out = &*((*deser.vtbl).get_root_signature_desc)(d10);
            assert_eq!(out.num_parameters, 2);
            let t0 = (*out.p_parameters).u.descriptor_table;
            let t1 = (*out.p_parameters.add(1)).u.descriptor_table;
            assert_eq!(
                (*t0.p_descriptor_ranges).range_type,
                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
            );
            assert_eq!((*t0.p_descriptor_ranges).base_shader_register, 0);
            assert_eq!(
                (*t1.p_descriptor_ranges).range_type,
                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
            );
            assert_eq!((*t1.p_descriptor_ranges).base_shader_register, 0);
            assert_eq!(com_release(d10), 0);

            let mut vd: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                win64_d3d12_create_versioned_root_signature_deserializer(
                    ptr,
                    len,
                    &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                    &mut vd,
                ),
                S_OK
            );
            let vdeser = &*(vd as *const ID3D12VersionedRootSignatureDeserializer);
            let unconv = &*((*vdeser.vtbl).get_unconverted_root_signature_desc)(vd);
            assert_eq!(unconv.version, expected_origin);
            let mut as11: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC = std::ptr::null();
            assert_eq!(
                ((*vdeser.vtbl).get_root_signature_desc_at_version)(
                    vd,
                    D3D_ROOT_SIGNATURE_VERSION_1_1,
                    &mut as11,
                ),
                S_OK
            );
            assert_eq!((*as11).u.desc_1_1.num_parameters, 2);
            assert_eq!(com_release(vd), 0);
        }

        let dvt = env.vtbl();
        let (p11, n11) = blob_slice(blob11);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(dp, 0, p11, n11, &IID_ID3D12ROOT_SIGNATURE, &mut rs_ptr),
            S_OK
        );
        assert_eq!(com_release(blob11), 0);
        assert_eq!(com_release(blob10), 0);

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr().cast(),
                byte_length: nyxs.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let dh_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut dh_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(dp, &dh_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut dh_ptr),
            S_OK
        );
        let hvt = &*(*(dh_ptr as *const ID3D12DescriptorHeap)).vtbl;
        let cpu0 = (hvt.get_cpu_handle)(dh_ptr);
        let gpu0 = (hvt.get_gpu_handle)(dh_ptr);
        let inc =
            (dvt.get_descriptor_handle_increment_size)(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu0.ptr + inc,
        };
        let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu0.ptr + inc as u64,
        };

        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let uav_buf_desc =
            D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let srv_buf_desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_NONE);
        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        let mut srv_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &uav_buf_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_buf,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &srv_buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_buf,
            ),
            S_OK
        );

        let uav_view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_R32_TYPELESS,
            view_dimension: D3D12_UAV_DIMENSION_BUFFER,
            first_element_or_mip: 0,
            num_elements_or_plane: 64,
            structure_byte_stride: 0,
        };
        (dvt.create_unordered_access_view)(dp, uav_buf, std::ptr::null_mut(), &uav_view, cpu0);
        let srv_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R32_TYPELESS,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 64,
            structure_byte_stride: 0,
        };
        (dvt.create_shader_resource_view)(dp, srv_buf, &srv_view, cpu1);

        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        let mut q_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut q_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list1)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                0,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
        assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, pso_ptr), S_OK);
        let heaps = [dh_ptr];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_descriptor_table)(cl_ptr, 0, gpu0);
        (cl_vt.set_compute_root_descriptor_table)(cl_ptr, 1, gpu1);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(q_ptr as *const ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(q_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(q_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const ID3D12Fence)).vtbl;
        assert_eq!((f_vt.get_completed_value)(fence_ptr), 1);

        assert_eq!(env.host.bound_descriptor_heaps.lock().unwrap().len(), 1);
        // Root tables are bound in no fixed order.
        let mut tables = env.host.bound_tables.lock().unwrap();
        tables.sort_by_key(|table| table.0);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[0].0, 0);
        assert_eq!(tables[0].1[0].first, 0);
        assert_eq!(tables[1].0, 1);
        assert_eq!(tables[1].1[0].first, 1);
        drop(tables);
        assert_eq!(
            *env.host.dispatches.lock().unwrap(),
            vec![DispatchArgs::new(1, 1, 1)]
        );

        for obj in [
            cl_ptr, alloc_ptr, pso_ptr, rs_ptr, dh_ptr, srv_buf, uav_buf, fence_ptr, q_ptr,
        ] {
            assert_eq!(com_ref_count(obj), 1);
            assert_eq!(com_release(obj), 0);
        }
    }

    assert_eq!(env.release_device(), 0);
}

/// Whole library sequence 3: standard DXBC container carrying a v1.1 `RTS0` chunk (UAV `u0` table
/// + SRV `t0` table), verified end-to-end through both deserializers, `CreateRootSignature`,
/// compute pipeline creation, and teardown refcounts.
#[test]
fn sequence_dxbc_rts0_container_uav_u0_srv_t0_and_refcounts() {
    // Build a valid DXBC container with a single v1.1 RTS0 chunk:
    // param 0 = DescriptorTable1(UAV u0, count 1), param 1 = DescriptorTable1(SRV t0, count 1).
    let mut rts0 = Vec::new();
    rts0.extend_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_1.to_le_bytes());
    rts0.extend_from_slice(&2u32.to_le_bytes()); // num_parameters
    rts0.extend_from_slice(&24u32.to_le_bytes()); // parameters_offset
    rts0.extend_from_slice(&0u32.to_le_bytes()); // num_static_samplers
    rts0.extend_from_slice(&0u32.to_le_bytes()); // static_samplers_offset
    rts0.extend_from_slice(&D3D12_ROOT_SIGNATURE_FLAG_NONE.to_le_bytes());

    // Two RootParameterHeaders at offset 24 (2 * 12 = 24 bytes -> payload starts at 48).
    let tbl0_off = 48u32; // 8-byte header + 24-byte DescriptorRange1 = 32 bytes
    let tbl1_off = 80u32;
    rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE.to_le_bytes());
    rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_ALL.to_le_bytes());
    rts0.extend_from_slice(&tbl0_off.to_le_bytes());
    rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE.to_le_bytes());
    rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_ALL.to_le_bytes());
    rts0.extend_from_slice(&tbl1_off.to_le_bytes());

    // Table 0 at 48: num_ranges=1, ranges_offset=56, then UAV u0 range1.
    rts0.extend_from_slice(&1u32.to_le_bytes());
    rts0.extend_from_slice(&56u32.to_le_bytes());
    rts0.extend_from_slice(&D3D12_DESCRIPTOR_RANGE_TYPE_UAV.to_le_bytes());
    rts0.extend_from_slice(&1u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes()); // base_shader_register = u0
    rts0.extend_from_slice(&0u32.to_le_bytes()); // register_space = 0
    rts0.extend_from_slice(&0x2u32.to_le_bytes()); // DATA_VOLATILE
    rts0.extend_from_slice(&0u32.to_le_bytes()); // offset = 0

    // Table 1 at 80: num_ranges=1, ranges_offset=88, then SRV t0 range1.
    rts0.extend_from_slice(&1u32.to_le_bytes());
    rts0.extend_from_slice(&88u32.to_le_bytes());
    rts0.extend_from_slice(&D3D12_DESCRIPTOR_RANGE_TYPE_SRV.to_le_bytes());
    rts0.extend_from_slice(&1u32.to_le_bytes());
    rts0.extend_from_slice(&0u32.to_le_bytes()); // base_shader_register = t0
    rts0.extend_from_slice(&0u32.to_le_bytes()); // register_space = 0
    rts0.extend_from_slice(&0x2u32.to_le_bytes()); // DATA_VOLATILE
    rts0.extend_from_slice(&0u32.to_le_bytes()); // offset = 0

    let part0_off = 32u32 + 4u32;
    let total_size = part0_off + 8 + rts0.len() as u32;
    let mut container = Vec::with_capacity(total_size as usize);
    container.extend_from_slice(&DXBC_CONTAINER_MAGIC);
    container.extend_from_slice(&[0u8; 16]);
    container.extend_from_slice(&1u16.to_le_bytes());
    container.extend_from_slice(&0u16.to_le_bytes());
    container.extend_from_slice(&total_size.to_le_bytes());
    container.extend_from_slice(&1u32.to_le_bytes());
    container.extend_from_slice(&part0_off.to_le_bytes());
    container.extend_from_slice(&RTS0_FOURCC);
    container.extend_from_slice(&(rts0.len() as u32).to_le_bytes());
    container.extend_from_slice(&rts0);

    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;
    let nyxs = build_synthetic_uav_srv_table_compute_nyxs();

    unsafe {
        let mut d10: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_root_signature_deserializer(
                container.as_ptr().cast(),
                container.len(),
                &IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
                &mut d10,
            ),
            S_OK
        );
        let deser = &*(d10 as *const ID3D12RootSignatureDeserializer);
        let desc10 = &*((*deser.vtbl).get_root_signature_desc)(d10);
        assert_eq!(desc10.num_parameters, 2);
        assert_eq!(com_release(d10), 0);

        let mut vd: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_versioned_root_signature_deserializer(
                container.as_ptr().cast(),
                container.len(),
                &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                &mut vd,
            ),
            S_OK
        );
        let vdeser = &*(vd as *const ID3D12VersionedRootSignatureDeserializer);
        let unconv = &*((*vdeser.vtbl).get_unconverted_root_signature_desc)(vd);
        assert_eq!(unconv.version, D3D_ROOT_SIGNATURE_VERSION_1_1);
        assert_eq!(unconv.u.desc_1_1.num_parameters, 2);
        assert_eq!(com_release(vd), 0);

        let dvt = env.vtbl();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                container.as_ptr().cast(),
                container.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        assert_eq!(com_ref_count(rs_ptr), 1);

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr().cast(),
                byte_length: nyxs.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );
        assert_eq!(com_ref_count(pso_ptr), 1);
        assert_eq!(com_release(pso_ptr), 0);
        assert_eq!(com_ref_count(rs_ptr), 1);
        assert_eq!(com_release(rs_ptr), 0);
    }

    assert_eq!(env.release_device(), 0);
}
