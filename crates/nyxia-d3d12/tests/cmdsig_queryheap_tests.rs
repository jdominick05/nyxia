//! Clean-room Win64 ABI and lifecycle tests for `ID3D12Device::CreateCommandSignature` (slot 41)
//! and `ID3D12Device::CreateQueryHeap` (slot 39).

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::Arc;

use gantry_host_api::HostGpu;
use gantry_host_api::mock::MockHost;

use nyxia_d3d12::com::{
    ComPtr, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, IID_ID3D12COMMAND_SIGNATURE,
    IID_ID3D12DEVICE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IID_ID3D12QUERY_HEAP, IID_IUNKNOWN, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::command_signature::{
    DISPATCH_ARGS_BYTES, DISPATCH_MESH_ARGS_BYTES, DISPATCH_RAYS_ARGS_BYTES, DRAW_ARGS_BYTES,
    DRAW_INDEXED_ARGS_BYTES, ID3D12CommandSignature, ID3D12CommandSignatureVtbl,
    INDEX_BUFFER_VIEW_ARGS_BYTES, IndirectArgumentDesc, MAX_COMMAND_SIGNATURE_ARGS,
    ROOT_DESCRIPTOR_ARGS_BYTES, VERTEX_BUFFER_VIEW_ARGS_BYTES, XBOX_EXT_105_ARGS_BYTES,
    is_live_command_signature,
};
use nyxia_d3d12::device::{DeviceOrigin, ID3D12Device, ID3D12DeviceVtbl, create_device};
use nyxia_d3d12::query_heap::{
    ID3D12QueryHeap, ID3D12QueryHeapVtbl, MAX_QUERY_HEAP_COUNT, is_live_query_heap,
};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta, is_live_root_signature};
use nyxia_d3d12::trace::{
    CommandSignatureTraceInfo, format_create_command_signature_trace,
    format_create_query_heap_trace, guid_to_bytes, iid_name, trace_create_command_signature,
    trace_create_query_heap,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_INDIRECT_ARGUMENT_CONSTANT, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT, D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
    D3D12_INDIRECT_ARGUMENT_UNION, D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
    D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS,
};
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

fn make_device() -> ComPtr<ID3D12Device> {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    create_device(host)
}

fn bogus_guid() -> GUID {
    GUID::new(0x1357_2468, 0xaaaa, 0xbbbb, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn make_root_signature(dev: &ComPtr<ID3D12Device>, parameters: Vec<RootParamMeta>) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters,
        static_samplers: Vec::new(),
    };
    let blob = nyrs.encode();
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            blob.as_ptr() as *const c_void,
            blob.len(),
            &nyxia_d3d12::com::IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn release_com(ptr: *mut c_void) -> u32 {
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).release)(ptr)
    }
}

fn add_ref_com(ptr: *mut c_void) -> u32 {
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).add_ref)(ptr)
    }
}

fn query_interface_com(ptr: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> i32 {
    unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        ((*vtbl).query_interface)(ptr, riid, ppv)
    }
}

fn arg_simple(ty: u32) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty,
        data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
    }
}

fn arg_vb(slot: u32) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty: D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
        data: D3D12_INDIRECT_ARGUMENT_UNION {
            vertex_buffer: D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER { slot },
        },
    }
}

fn arg_constant(
    root_parameter_index: u32,
    dest_offset_in_32bit_values: u32,
    num_32bit_values_to_set: u32,
) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
        data: D3D12_INDIRECT_ARGUMENT_UNION {
            constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                root_parameter_index,
                dest_offset_in_32bit_values,
                num_32bit_values_to_set,
            },
        },
    }
}

fn arg_root_desc(ty: u32, root_parameter_index: u32) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty,
        data: D3D12_INDIRECT_ARGUMENT_UNION {
            constant_buffer_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
                root_parameter_index,
            },
        },
    }
}

fn arg_inc_const(
    root_parameter_index: u32,
    dest_offset_in_32bit_values: u32,
) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty: D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
        data: D3D12_INDIRECT_ARGUMENT_UNION {
            incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
                root_parameter_index,
                dest_offset_in_32bit_values,
            },
        },
    }
}

#[test]
fn abi_layout_and_vtable_offsets_match_win64_sdk() {
    assert_eq!(size_of::<D3D12_INDIRECT_ARGUMENT_UNION>(), 12);
    assert_eq!(align_of::<D3D12_INDIRECT_ARGUMENT_UNION>(), 4);
    assert_eq!(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>(), 16);
    assert_eq!(align_of::<D3D12_INDIRECT_ARGUMENT_DESC>(), 4);
    assert_eq!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, ty), 0);
    assert_eq!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, data), 4);

    assert_eq!(size_of::<D3D12_COMMAND_SIGNATURE_DESC>(), 24);
    assert_eq!(align_of::<D3D12_COMMAND_SIGNATURE_DESC>(), 8);
    assert_eq!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, byte_stride), 0);
    assert_eq!(
        offset_of!(D3D12_COMMAND_SIGNATURE_DESC, num_argument_descs),
        4
    );
    assert_eq!(
        offset_of!(D3D12_COMMAND_SIGNATURE_DESC, p_argument_descs),
        8
    );
    assert_eq!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, node_mask), 16);

    assert_eq!(size_of::<D3D12_QUERY_HEAP_DESC>(), 12);
    assert_eq!(align_of::<D3D12_QUERY_HEAP_DESC>(), 4);
    assert_eq!(offset_of!(D3D12_QUERY_HEAP_DESC, ty), 0);
    assert_eq!(offset_of!(D3D12_QUERY_HEAP_DESC, count), 4);
    assert_eq!(offset_of!(D3D12_QUERY_HEAP_DESC, node_mask), 8);

    assert_eq!(size_of::<ID3D12CommandSignatureVtbl>(), 8 * 8);
    assert_eq!(align_of::<ID3D12CommandSignatureVtbl>(), 8);
    assert_eq!(size_of::<ID3D12QueryHeapVtbl>(), 8 * 8);
    assert_eq!(align_of::<ID3D12QueryHeapVtbl>(), 8);

    assert_eq!(offset_of!(ID3D12DeviceVtbl, create_query_heap), 39 * 8);
    assert_eq!(
        offset_of!(ID3D12DeviceVtbl, create_command_signature),
        41 * 8
    );
}

#[test]
fn command_signature_com_lifecycle_and_get_device() {
    let dev = make_device();
    assert_eq!(dev.ref_count(), 1);

    let args = [arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: DISPATCH_ARGS_BYTES,
        num_argument_descs: args.len() as u32,
        p_argument_descs: args.as_ptr(),
        node_mask: 1,
    };

    let mut sig: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_signature)(
            dev.as_void_ptr(),
            &desc,
            std::ptr::null_mut(),
            &IID_ID3D12COMMAND_SIGNATURE,
            &mut sig,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!sig.is_null());
    assert!(is_live_command_signature(sig));
    assert_eq!(dev.ref_count(), 2);

    // QueryInterface across the full inheritance hierarchy.
    for iid in [
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_SIGNATURE,
    ] {
        let mut out = std::ptr::null_mut();
        assert_eq!(query_interface_com(sig, &iid, &mut out), S_OK);
        assert_eq!(out, sig);
        assert_eq!(release_com(out), 1);
    }

    // Unsupported interfaces fail with E_NOINTERFACE and zero *ppv.
    let mut out = 0xDEADusize as *mut c_void;
    assert_eq!(
        query_interface_com(sig, &IID_ID3D12QUERY_HEAP, &mut out),
        E_NOINTERFACE
    );
    assert!(out.is_null());
    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        query_interface_com(sig, &bogus_guid(), &mut out),
        E_NOINTERFACE
    );
    assert!(out.is_null());
    assert_eq!(
        query_interface_com(sig, &IID_ID3D12COMMAND_SIGNATURE, std::ptr::null_mut()),
        E_POINTER
    );
    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        query_interface_com(sig, std::ptr::null(), &mut out),
        E_INVALIDARG
    );
    assert!(out.is_null());

    // ID3D12Object methods.
    let vtbl = unsafe { *(sig as *const *const ID3D12CommandSignatureVtbl) };
    let mut data_sz = 0u32;
    assert_eq!(
        unsafe {
            ((*vtbl).get_private_data)(sig, &bogus_guid(), &mut data_sz, std::ptr::null_mut())
        },
        E_NOTIMPL
    );
    assert_eq!(
        unsafe { ((*vtbl).set_private_data)(sig, &bogus_guid(), 0, std::ptr::null()) },
        S_OK
    );
    assert_eq!(
        unsafe { ((*vtbl).set_private_data_interface)(sig, &bogus_guid(), std::ptr::null()) },
        S_OK
    );
    let name: [u16; 2] = [b'S' as u16, 0];
    assert_eq!(unsafe { ((*vtbl).set_name)(sig, name.as_ptr()) }, S_OK);

    // GetDevice bumps owning device refcount and returns exact device pointer.
    let before = dev.ref_count();
    let mut got_dev = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*vtbl).get_device)(sig, &IID_ID3D12DEVICE, &mut got_dev) },
        S_OK
    );
    assert_eq!(got_dev, dev.as_void_ptr());
    assert_eq!(dev.ref_count(), before + 1);
    assert_eq!(release_com(got_dev), before);

    assert_eq!(
        unsafe { ((*vtbl).get_device)(sig, &IID_ID3D12DEVICE, std::ptr::null_mut()) },
        E_POINTER
    );
    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe { ((*vtbl).get_device)(sig, std::ptr::null(), &mut out) },
        E_INVALIDARG
    );
    assert!(out.is_null());
    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe { ((*vtbl).get_device)(sig, &bogus_guid(), &mut out) },
        E_NOINTERFACE
    );
    assert!(out.is_null());

    // AddRef / Release lifecycle and registry cleanup.
    assert_eq!(add_ref_com(sig), 2);
    assert_eq!(release_com(sig), 1);
    assert_eq!(release_com(sig), 0);
    assert!(!is_live_command_signature(sig));
    assert_eq!(dev.ref_count(), 1);
    // Call through the saved static vtable pointer so freed `sig` is never dereferenced.
    assert_eq!(unsafe { ((*vtbl).unknown.add_ref)(sig) }, 0);
    assert_eq!(unsafe { ((*vtbl).unknown.release)(sig) }, 0);
}

#[test]
fn create_command_signature_positive_variants() {
    let dev = make_device();

    let rs = make_root_signature(
        &dev,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
    );

    let cases: Vec<(
        &str,
        Vec<D3D12_INDIRECT_ARGUMENT_DESC>,
        u32,
        *mut c_void,
        Vec<IndirectArgumentDesc>,
    )> = vec![
        (
            "draw",
            vec![arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
            DRAW_ARGS_BYTES,
            std::ptr::null_mut(),
            vec![IndirectArgumentDesc::Draw],
        ),
        (
            "draw_indexed_with_extra_stride",
            vec![arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED)],
            DRAW_INDEXED_ARGS_BYTES + 12,
            std::ptr::null_mut(),
            vec![IndirectArgumentDesc::DrawIndexed],
        ),
        (
            "dispatch",
            vec![arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
            DISPATCH_ARGS_BYTES,
            std::ptr::null_mut(),
            vec![IndirectArgumentDesc::Dispatch],
        ),
        (
            "vb_ib_draw_indexed",
            vec![
                arg_vb(2),
                arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW),
                arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED),
            ],
            VERTEX_BUFFER_VIEW_ARGS_BYTES + INDEX_BUFFER_VIEW_ARGS_BYTES + DRAW_INDEXED_ARGS_BYTES,
            std::ptr::null_mut(),
            vec![
                IndirectArgumentDesc::VertexBufferView { slot: 2 },
                IndirectArgumentDesc::IndexBufferView,
                IndirectArgumentDesc::DrawIndexed,
            ],
        ),
        (
            "constant_and_draw_indexed",
            vec![
                arg_constant(0, 2, 4),
                arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED),
            ],
            16 + DRAW_INDEXED_ARGS_BYTES,
            rs,
            vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 2,
                    num_32bit_values_to_set: 4,
                },
                IndirectArgumentDesc::DrawIndexed,
            ],
        ),
        (
            "root_descs_and_dispatch",
            vec![
                arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW, 1),
                arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW, 2),
                arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW, 3),
                arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
            ],
            3 * ROOT_DESCRIPTOR_ARGS_BYTES + DISPATCH_ARGS_BYTES,
            rs,
            vec![
                IndirectArgumentDesc::ConstantBufferView {
                    root_parameter_index: 1,
                },
                IndirectArgumentDesc::ShaderResourceView {
                    root_parameter_index: 2,
                },
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index: 3,
                },
                IndirectArgumentDesc::Dispatch,
            ],
        ),
        (
            "dispatch_rays",
            vec![arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS)],
            DISPATCH_RAYS_ARGS_BYTES,
            std::ptr::null_mut(),
            vec![IndirectArgumentDesc::DispatchRays],
        ),
        (
            "dispatch_mesh",
            vec![arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH)],
            DISPATCH_MESH_ARGS_BYTES,
            std::ptr::null_mut(),
            vec![IndirectArgumentDesc::DispatchMesh],
        ),
        (
            "incrementing_constant_and_draw",
            vec![
                arg_inc_const(0, 7),
                arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
            ],
            DRAW_ARGS_BYTES,
            rs,
            vec![
                IndirectArgumentDesc::IncrementingConstant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 7,
                },
                IndirectArgumentDesc::Draw,
            ],
        ),
    ];

    for (name, args, stride, root_sig, expected_args) in cases {
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: stride,
            num_argument_descs: args.len() as u32,
            p_argument_descs: args.as_ptr(),
            node_mask: 1,
        };
        let mut out = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                &desc,
                root_sig,
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK, "case {name}");
        assert!(!out.is_null(), "case {name}");
        let obj = unsafe { ID3D12CommandSignature::from_raw(out) }.expect("live sig");
        assert_eq!(obj.state.byte_stride, stride, "case {name}");
        assert_eq!(obj.state.node_mask, 1, "case {name}");
        assert_eq!(obj.state.arguments, expected_args, "case {name}");
        assert_eq!(
            obj.state.root_signature.is_some(),
            !root_sig.is_null(),
            "case {name}"
        );
        assert_eq!(release_com(out), 0, "case {name}");
    }

    assert_eq!(release_com(rs), 0);
}

#[test]
fn create_command_signature_negative_validation() {
    let dev = make_device();
    let rs = make_root_signature(
        &dev,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
    );

    let dispatch = [arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)];
    let valid_desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: DISPATCH_ARGS_BYTES,
        num_argument_descs: 1,
        p_argument_descs: dispatch.as_ptr(),
        node_mask: 0,
    };

    // Null ppv -> E_POINTER.
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                &valid_desc,
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    // Null/invalid this, null desc, null riid, unsupported riid.
    let mut out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_signature)(
                std::ptr::null_mut(),
                &valid_desc,
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                &valid_desc,
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                &valid_desc,
                std::ptr::null_mut(),
                &IID_ID3D12QUERY_HEAP,
                &mut out,
            )
        },
        E_NOINTERFACE
    );
    assert!(out.is_null());

    let fail_case = |label: &str, desc: &D3D12_COMMAND_SIGNATURE_DESC, root_sig: *mut c_void| {
        let mut p = 0xBEEFusize as *mut c_void;
        let hr = unsafe {
            ((*dev.vtbl).create_command_signature)(
                dev.as_void_ptr(),
                desc,
                root_sig,
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut p,
            )
        };
        assert_eq!(hr, E_INVALIDARG, "expected E_INVALIDARG for {label}");
        assert!(p.is_null(), "ppv must be zeroed for {label}");
    };

    fail_case(
        "zero args",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 16,
            num_argument_descs: 0,
            p_argument_descs: dispatch.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );
    fail_case(
        "over max args",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 16,
            num_argument_descs: MAX_COMMAND_SIGNATURE_ARGS + 1,
            p_argument_descs: dispatch.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );
    fail_case(
        "null p_argument_descs",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 16,
            num_argument_descs: 1,
            p_argument_descs: std::ptr::null(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );
    fail_case(
        "zero stride",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 0,
            num_argument_descs: 1,
            p_argument_descs: dispatch.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );
    fail_case(
        "stride too small",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: DISPATCH_ARGS_BYTES - 1,
            num_argument_descs: 1,
            p_argument_descs: dispatch.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );

    let bad_ty = [arg_simple(12)];
    fail_case(
        "invalid arg type",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 1,
            p_argument_descs: bad_ty.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );

    let no_action = [arg_vb(0)];
    fail_case(
        "missing terminal action",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 1,
            p_argument_descs: no_action.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );

    let two_actions = [
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED),
    ];
    fail_case(
        "action before last slot",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 2,
            p_argument_descs: two_actions.as_ptr(),
            node_mask: 0,
        },
        std::ptr::null_mut(),
    );

    let zero_const = [
        arg_constant(0, 0, 0),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    fail_case(
        "zero constant count",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 2,
            p_argument_descs: zero_const.as_ptr(),
            node_mask: 0,
        },
        rs,
    );

    // Null root signature rejected for every root-modifying argument kind.
    for (label, arg) in [
        ("constant", arg_constant(0, 0, 1)),
        (
            "cbv",
            arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW, 0),
        ),
        (
            "srv",
            arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW, 0),
        ),
        (
            "uav",
            arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW, 0),
        ),
        ("inc_const", arg_inc_const(0, 0)),
    ] {
        let arr = [arg, arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)];
        fail_case(
            label,
            &D3D12_COMMAND_SIGNATURE_DESC {
                byte_stride: 64,
                num_argument_descs: 2,
                p_argument_descs: arr.as_ptr(),
                node_mask: 0,
            },
            std::ptr::null_mut(),
        );
    }

    // Mismatched root param kind and out-of-bounds offset.
    let cbv_on_const = [
        arg_root_desc(D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW, 0),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    fail_case(
        "cbv on constants slot",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 2,
            p_argument_descs: cbv_on_const.as_ptr(),
            node_mask: 0,
        },
        rs,
    );

    let oob_const = [
        arg_constant(0, 3, 2),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    fail_case(
        "constant range past dword_count",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 2,
            p_argument_descs: oob_const.as_ptr(),
            node_mask: 0,
        },
        rs,
    );

    let oob_param = [
        arg_constant(1, 0, 1),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    fail_case(
        "root parameter index out of bounds",
        &D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 64,
            num_argument_descs: 2,
            p_argument_descs: oob_param.as_ptr(),
            node_mask: 0,
        },
        rs,
    );

    assert!(is_live_root_signature(rs));

    // Bogus aligned pointer and wrong-type live COM object must be rejected in BOTH branches
    // (root-modifying args present and absent) without dereferencing.
    let qdesc = D3D12_QUERY_HEAP_DESC {
        ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        count: 4,
        node_mask: 0,
    };
    let mut wrong_obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(
                dev.as_void_ptr(),
                &qdesc,
                &IID_ID3D12QUERY_HEAP,
                &mut wrong_obj,
            )
        },
        S_OK
    );
    let bogus_aligned = 0x1000_0000usize as *mut c_void;
    let const_draw = [
        arg_constant(0, 0, 1),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    for (label, args, bad_rs) in [
        (
            "root-arg + bogus aligned ptr",
            &const_draw[..],
            bogus_aligned,
        ),
        (
            "root-arg + wrong-type live COM obj",
            &const_draw[..],
            wrong_obj,
        ),
        (
            "no-root-arg + bogus aligned ptr",
            &dispatch[..],
            bogus_aligned,
        ),
        (
            "no-root-arg + wrong-type live COM obj",
            &dispatch[..],
            wrong_obj,
        ),
    ] {
        fail_case(
            label,
            &D3D12_COMMAND_SIGNATURE_DESC {
                byte_stride: 64,
                num_argument_descs: args.len() as u32,
                p_argument_descs: args.as_ptr(),
                node_mask: 0,
            },
            bad_rs,
        );
    }
    assert_eq!(release_com(wrong_obj), 0);

    assert_eq!(release_com(rs), 0);
    assert!(!is_live_root_signature(rs));
}

#[test]
fn query_heap_com_lifecycle_and_get_device() {
    let dev = make_device();
    assert_eq!(dev.ref_count(), 1);

    let desc = D3D12_QUERY_HEAP_DESC {
        ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        count: 64,
        node_mask: 1,
    };
    let mut heap: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_query_heap)(dev.as_void_ptr(), &desc, &IID_ID3D12QUERY_HEAP, &mut heap)
    };
    assert_eq!(hr, S_OK);
    assert!(!heap.is_null());
    assert!(is_live_query_heap(heap));
    assert_eq!(dev.ref_count(), 2);

    let obj = unsafe { ID3D12QueryHeap::from_raw(heap) }.expect("live heap");
    assert_eq!(obj.state.desc, desc);

    for iid in [
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12QUERY_HEAP,
    ] {
        let mut out = std::ptr::null_mut();
        assert_eq!(query_interface_com(heap, &iid, &mut out), S_OK);
        assert_eq!(out, heap);
        assert_eq!(release_com(out), 1);
    }

    let mut out = 0xDEADusize as *mut c_void;
    assert_eq!(
        query_interface_com(heap, &IID_ID3D12COMMAND_SIGNATURE, &mut out),
        E_NOINTERFACE
    );
    assert!(out.is_null());
    assert_eq!(
        query_interface_com(heap, &IID_ID3D12QUERY_HEAP, std::ptr::null_mut()),
        E_POINTER
    );

    let vtbl = unsafe { *(heap as *const *const ID3D12QueryHeapVtbl) };
    let mut data_sz = 0u32;
    assert_eq!(
        unsafe {
            ((*vtbl).get_private_data)(heap, &bogus_guid(), &mut data_sz, std::ptr::null_mut())
        },
        E_NOTIMPL
    );
    assert_eq!(
        unsafe { ((*vtbl).set_private_data)(heap, &bogus_guid(), 0, std::ptr::null()) },
        S_OK
    );
    assert_eq!(
        unsafe { ((*vtbl).set_private_data_interface)(heap, &bogus_guid(), std::ptr::null()) },
        S_OK
    );
    let name: [u16; 2] = [b'Q' as u16, 0];
    assert_eq!(unsafe { ((*vtbl).set_name)(heap, name.as_ptr()) }, S_OK);

    let before = dev.ref_count();
    let mut got_dev = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*vtbl).get_device)(heap, &IID_ID3D12DEVICE, &mut got_dev) },
        S_OK
    );
    assert_eq!(got_dev, dev.as_void_ptr());
    assert_eq!(dev.ref_count(), before + 1);
    assert_eq!(release_com(got_dev), before);

    assert_eq!(add_ref_com(heap), 2);
    assert_eq!(release_com(heap), 1);
    assert_eq!(release_com(heap), 0);
    assert!(!is_live_query_heap(heap));
    assert_eq!(dev.ref_count(), 1);
}

#[test]
fn create_query_heap_valid_types_and_negative_validation() {
    let dev = make_device();

    for (ty, count) in [
        (D3D12_QUERY_HEAP_TYPE_OCCLUSION, 16),
        (D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1),
        (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 8),
        (D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, 4),
        (D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS, 2),
        (D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, 32),
        (
            D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1,
            MAX_QUERY_HEAP_COUNT,
        ),
    ] {
        let desc = D3D12_QUERY_HEAP_DESC {
            ty,
            count,
            node_mask: 0,
        };
        let mut out = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_query_heap)(
                dev.as_void_ptr(),
                &desc,
                &IID_ID3D12QUERY_HEAP,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK, "ty={ty} count={count}");
        assert!(!out.is_null());
        let obj = unsafe { ID3D12QueryHeap::from_raw(out) }.expect("live heap");
        assert_eq!(obj.state.desc, desc);
        assert_eq!(release_com(out), 0);
    }

    let valid = D3D12_QUERY_HEAP_DESC {
        ty: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        count: 8,
        node_mask: 0,
    };

    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(
                dev.as_void_ptr(),
                &valid,
                &IID_ID3D12QUERY_HEAP,
                std::ptr::null_mut(),
            )
        },
        E_POINTER
    );

    let mut out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(
                std::ptr::null_mut(),
                &valid,
                &IID_ID3D12QUERY_HEAP,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(
                dev.as_void_ptr(),
                std::ptr::null(),
                &IID_ID3D12QUERY_HEAP,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(dev.as_void_ptr(), &valid, std::ptr::null(), &mut out)
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    out = 0xDEADusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_query_heap)(
                dev.as_void_ptr(),
                &valid,
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        },
        E_NOINTERFACE
    );
    assert!(out.is_null());

    for bad in [
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: 0,
            node_mask: 0,
        },
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: MAX_QUERY_HEAP_COUNT + 1,
            node_mask: 0,
        },
        D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: u32::MAX,
            node_mask: 0,
        },
        D3D12_QUERY_HEAP_DESC {
            ty: 6,
            count: 4,
            node_mask: 0,
        },
        D3D12_QUERY_HEAP_DESC {
            ty: 8,
            count: 4,
            node_mask: 0,
        },
        D3D12_QUERY_HEAP_DESC {
            ty: u32::MAX,
            count: 4,
            node_mask: 0,
        },
    ] {
        let mut p = 0xBEEFusize as *mut c_void;
        let hr = unsafe {
            ((*dev.vtbl).create_query_heap)(dev.as_void_ptr(), &bad, &IID_ID3D12QUERY_HEAP, &mut p)
        };
        assert_eq!(hr, E_INVALIDARG, "desc={bad:?}");
        assert!(p.is_null());
    }
}

#[test]
fn trace_helpers_and_iid_names() {
    assert_eq!(
        iid_name(&IID_ID3D12COMMAND_SIGNATURE),
        Some("ID3D12CommandSignature")
    );
    assert_eq!(iid_name(&IID_ID3D12QUERY_HEAP), Some("ID3D12QueryHeap"));

    let qline = format_create_query_heap_trace(
        0x1000usize as *mut c_void,
        Some(D3D12_QUERY_HEAP_DESC {
            ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            count: 16,
            node_mask: 1,
        }),
        Some(IID_ID3D12QUERY_HEAP),
        S_OK,
    );
    assert_eq!(
        qline,
        "[nyxia-d3d12] CreateQueryHeap(slot=39, this=0x1000, desc={type=1, count=16, nodeMask=0x1}, riid=ID3D12QueryHeap {0d9658ae-ed45-469e-a61d-970ec583cab4}) -> hr=0x00000000 (S_OK)"
    );

    let sline = format_create_command_signature_trace(
        0x2000usize as *mut c_void,
        Some(CommandSignatureTraceInfo {
            byte_stride: 20,
            num_args: 1,
            node_mask: 1,
            arg_type_count: 1,
            arg_types: [D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 0, 0, 0],
        }),
        false,
        Some(IID_ID3D12COMMAND_SIGNATURE),
        "ok",
        S_OK,
    );
    assert_eq!(
        sline,
        "[nyxia-d3d12] CreateCommandSignature(slot=41, this=0x2000, desc={byteStride=20, numArgs=1, nodeMask=0x1, argTypes=[0x1]}, rootSig=null, riid=ID3D12CommandSignature {c36a797c-ec80-4f0a-8985-a7b2475082d1}, reason=ok) -> hr=0x00000000 (S_OK)"
    );

    let err_line = format_create_command_signature_trace(
        0x2000usize as *mut c_void,
        Some(CommandSignatureTraceInfo {
            byte_stride: 12,
            num_args: 2,
            node_mask: 1,
            arg_type_count: 2,
            arg_types: [
                D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                0,
                0,
            ],
        }),
        false,
        Some(IID_ID3D12COMMAND_SIGNATURE),
        "unsupported_arg_type",
        E_INVALIDARG,
    );
    assert_eq!(
        err_line,
        "[nyxia-d3d12] CreateCommandSignature(slot=41, this=0x2000, desc={byteStride=12, numArgs=2, nodeMask=0x1, argTypes=[0x3,0x69]}, rootSig=null, riid=ID3D12CommandSignature {c36a797c-ec80-4f0a-8985-a7b2475082d1}, reason=unsupported_arg_type) -> hr=0x80070057 (E_INVALIDARG)"
    );

    let null_desc_line = format_create_command_signature_trace(
        0x2000usize as *mut c_void,
        None,
        false,
        None,
        "null_desc",
        E_INVALIDARG,
    );
    assert!(null_desc_line.contains("desc=none"));
    assert!(null_desc_line.contains("reason=null_desc"));
    assert!(null_desc_line.contains("hr=0x80070057 (E_INVALIDARG)"));

    // Safe no-ops when tracing is disabled.
    trace_create_query_heap(std::ptr::null_mut(), None, None, E_POINTER);
    trace_create_command_signature(
        std::ptr::null_mut(),
        None,
        false,
        None,
        "null_ppv",
        E_POINTER,
    );
}

#[test]
fn xbox_ext_105_origin_gating_and_validation() {
    assert_eq!(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105, 0x69);
    assert_eq!(XBOX_EXT_105_ARGS_BYTES, 12);

    let ext_desc = IndirectArgumentDesc::XboxExtAction {
        ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
        byte_size: XBOX_EXT_105_ARGS_BYTES,
    };
    assert!(ext_desc.is_action());
    assert!(!ext_desc.modifies_root_argument());
    assert_eq!(ext_desc.byte_size(), Some(12));

    // Create an Xbox-origin device through the real D3D12XboxCreateDevice entry point.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE);
    let mut xdev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut xdev_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!xdev_ptr.is_null());
    let xdev = unsafe { ID3D12Device::from_raw(xdev_ptr) }.expect("live xbox device");
    assert_eq!(xdev.state.device_origin, DeviceOrigin::Xbox);

    // Accept ty=0x69 with byte_stride=12 and byte_stride=16 on Xbox-origin device.
    let ext_only = [arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)];
    for stride in [12u32, 16u32] {
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: stride,
            num_argument_descs: 1,
            p_argument_descs: ext_only.as_ptr(),
            node_mask: 1,
        };
        let mut out = std::ptr::null_mut();
        let hr = unsafe {
            ((*xdev.vtbl).create_command_signature)(
                xdev_ptr,
                &desc,
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        };
        assert_eq!(hr, S_OK, "Xbox should accept 0x69 with stride={stride}");
        assert!(!out.is_null());
        let obj = unsafe { ID3D12CommandSignature::from_raw(out) }.expect("live sig");
        assert_eq!(obj.state.byte_stride, stride);
        assert_eq!(obj.state.node_mask, 1);
        assert_eq!(obj.state.arguments, vec![ext_desc]);
        assert!(obj.state.root_signature.is_none());
        assert_eq!(release_com(out), 0);
    }

    // Reject ty=0x69 on Xbox when byte_stride < 12.
    let small = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: 11,
        num_argument_descs: 1,
        p_argument_descs: ext_only.as_ptr(),
        node_mask: 1,
    };
    let mut out = 0xBEEFusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*xdev.vtbl).create_command_signature)(
                xdev_ptr,
                &small,
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Reject ty=0x69 on Xbox in non-terminal position.
    let non_terminal = [
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105),
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW),
    ];
    let non_term_desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: 64,
        num_argument_descs: non_terminal.len() as u32,
        p_argument_descs: non_terminal.as_ptr(),
        node_mask: 1,
    };
    out = 0xBEEFusize as *mut c_void;
    assert_eq!(
        unsafe {
            ((*xdev.vtbl).create_command_signature)(
                xdev_ptr,
                &non_term_desc,
                std::ptr::null_mut(),
                &IID_ID3D12COMMAND_SIGNATURE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Reject ty=0x69 on Xbox when root signature is bogus or wrong COM type.
    let qdesc = D3D12_QUERY_HEAP_DESC {
        ty: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        count: 4,
        node_mask: 0,
    };
    let mut wrong_obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*xdev.vtbl).create_query_heap)(
                xdev_ptr,
                &qdesc,
                &IID_ID3D12QUERY_HEAP,
                &mut wrong_obj,
            )
        },
        S_OK
    );
    let valid_ext_desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: 12,
        num_argument_descs: 1,
        p_argument_descs: ext_only.as_ptr(),
        node_mask: 1,
    };
    for bad_rs in [0x1000_0000usize as *mut c_void, wrong_obj] {
        out = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                ((*xdev.vtbl).create_command_signature)(
                    xdev_ptr,
                    &valid_ext_desc,
                    bad_rs,
                    &IID_ID3D12COMMAND_SIGNATURE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());
    }
    assert_eq!(release_com(wrong_obj), 0);
    assert_eq!(release_com(xdev_ptr), 0);

    // Reject ty=0x69 on Windows-origin device with E_INVALIDARG.
    let wdev = make_device();
    assert_eq!(wdev.state.device_origin, DeviceOrigin::Windows);
    for stride in [12u32, 16u32] {
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: stride,
            num_argument_descs: 1,
            p_argument_descs: ext_only.as_ptr(),
            node_mask: 1,
        };
        out = 0xBEEFusize as *mut c_void;
        assert_eq!(
            unsafe {
                ((*wdev.vtbl).create_command_signature)(
                    wdev.as_void_ptr(),
                    &desc,
                    std::ptr::null_mut(),
                    &IID_ID3D12COMMAND_SIGNATURE,
                    &mut out,
                )
            },
            E_INVALIDARG,
            "Windows must reject 0x69 with stride={stride}"
        );
        assert!(out.is_null());
    }
}
