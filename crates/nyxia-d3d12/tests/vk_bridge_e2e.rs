//! Real Vulkan 1.3 end-to-end validation tests for `nyxia-d3d12` over `gantry_host::vkhost::VkHost`.
//!
//! Run explicitly with:
//! `cargo test --release -p nyxia-d3d12 --test vk_bridge_e2e -- --ignored --nocapture`

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::sync::Arc;

use gantry_host::context::{Context, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::create_device;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_SHADER_BYTECODE, D3D12_TEXTURE_COPY_LOCATION, DXGI_FORMAT_R8G8B8A8_UNORM,
};

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) };
}

fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let null_soffset = gfx10_spv::gfx10::NULL as u32;
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

fn build_e2e_compute_nyxs() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.push(0x4A02_0300); // v_add_nc_u32 v1, v0, v1
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();

    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_compute_e2e_zero_validation_errors() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;
    const C0: u32 = 0x1000;
    const C1: u32 = 7;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let mut upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let input_words: [u32; LANES] = std::array::from_fn(|i| (i as u32 * 11) + 3);
        let upload_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (upload_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        std::ptr::copy_nonoverlapping(
            input_words.as_ptr() as *const u8,
            up_map as *mut u8,
            BYTES as usize,
        );
        (upload_vt.unmap)(upload_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 2,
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
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let nyxs = build_e2e_compute_nyxs();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr() as *const c_void,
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [
            D3D12_RESOURCE_BARRIER::transition(
                srv_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                uav_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (cl_vt.resource_barrier)(cl_ptr, 2, b_init.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, upload_ptr, 0, BYTES);

        let b_srv = [D3D12_RESOURCE_BARRIER::transition(
            srv_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_srv.as_ptr());

        let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let consts = [C0, C1];
        (cl_vt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, consts.as_ptr() as *const c_void, 0);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, srv_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|i| {
            input_words[i]
                .wrapping_add(C0)
                .wrapping_add(C1)
                .wrapping_add(i as u32)
        });
        assert_eq!(got, want, "64-lane compute readback mismatch");

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(srv_ptr);
        com_release(upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("vk_bridge_compute_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_render_target_clear_readback_zero_validation_errors() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4; // 256 bytes
    const RB_BYTES: u64 = (ROW_PITCH as u64) * (H as u64);

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap
            ),
            S_OK
        );

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    u64::from(W),
                    H,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                ),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex
            ),
            S_OK
        );

        let mut readback_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(RB_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_buf
            ),
            S_OK
        );

        let rtv_vt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_handle = (rtv_vt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_handle);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_rt = [D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_rt.as_ptr());
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_handle, 1, std::ptr::null());
        let clear_color = [0.25f32, 0.5, 0.75, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_handle, &clear_color, 0, std::ptr::null());

        let b_copy = [D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_copy.as_ptr());

        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(rt_tex, 0);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
            readback_buf,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: W,
                height: H,
                depth: 1,
                row_pitch: ROW_PITCH,
            },
        );
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_buf, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut pixels = vec![0u8; RB_BYTES as usize];
        std::ptr::copy_nonoverlapping(rb_map as *const u8, pixels.as_mut_ptr(), RB_BYTES as usize);
        (rb_vt.unmap)(readback_buf, 0, std::ptr::null());

        let expected = [64u8, 128, 191, 255];
        for (idx, px) in pixels.chunks_exact(4).enumerate() {
            for c in 0..4 {
                let diff = px[c].abs_diff(expected[c]);
                assert!(
                    diff <= 1,
                    "pixel {idx} channel {c} mismatch: got {}, expected {} (+/-1)",
                    px[c],
                    expected[c]
                );
            }
        }

        com_release(readback_buf);
        com_release(rt_tex);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_render_target_clear_readback PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn build_dxbc_sig(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let str_base = 8 + elements.len() * 24;
    let mut strings = Vec::new();
    for &(name, sem_idx, sys_val, comp_ty, reg, mask) in elements {
        let name_off = str_base + strings.len();
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        out.extend_from_slice(&(name_off as u32).to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

fn build_dxbc_blob(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_size;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cursor as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn build_shex_stream(prog_type: u16, body_words: &[u32]) -> Vec<u8> {
    let ver = (u32::from(prog_type) << 16) | (5 << 4);
    let total_dwords = (2 + body_words.len()) as u32;
    let mut out = Vec::with_capacity(total_dwords as usize * 4);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sm_op_mask(reg_type: u32, mask: u8, reg: u32) -> [u32; 2] {
    [
        2 | (u32::from(mask) << 4) | (reg_type << 12) | (1 << 20),
        reg,
    ]
}

fn sm_op_swiz(reg_type: u32, reg: u32) -> [u32; 2] {
    [
        2 | (1 << 2) | (0xE4 << 4) | (reg_type << 12) | (1 << 20),
        reg,
    ]
}

fn sm_inst_words(opcode: u16, extra_bits: u32, ops: &[u32]) -> Vec<u32> {
    let len = (1 + ops.len()) as u32;
    let mut w = vec![u32::from(opcode) | extra_bits | (len << 24)];
    w.extend_from_slice(ops);
    w
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_dxbc_triangle_placed_resources_e2e_zero_validation_errors() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::IID_ID3D12HEAP;
    use nyxia_d3d12::heap::ID3D12Heap;
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_DESC, D3D12_INPUT_ELEMENT_DESC,
        D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    assert!(
        host.features().placed_resources,
        "VkHost must support RFC 0021 placed_resources"
    );
    let dev = create_device(Arc::clone(&host));

    // Assemble DXBC SM5.0 VS + PS (D3D12HelloTriangle pattern: POSITION + COLOR)
    let vs_isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vs_osgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let mut vs_body = Vec::new();
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 0))); // dcl_input v0
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 1))); // dcl_input v1
    vs_body.extend(sm_inst_words(
        0x67,
        0,
        &[sm_op_mask(2, 0xF, 0)[0], sm_op_mask(2, 0xF, 0)[1], 1],
    )); // dcl_output_siv o0, position
    vs_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 1))); // dcl_output o1
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 0)[0],
            sm_op_swiz(1, 0)[1],
        ],
    )); // mov o0, v0
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 1)[0],
            sm_op_mask(2, 0xF, 1)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    )); // mov o1, v1
    vs_body.extend(sm_inst_words(0x3E, 0, &[])); // ret
    let vs_dxbc = build_dxbc_blob(&[
        (b"ISGN", &vs_isgn),
        (b"OSGN", &vs_osgn),
        (b"SHEX", &build_shex_stream(1, &vs_body)),
    ]);

    let ps_isgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let ps_osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    ps_body.extend(sm_inst_words(0x62, 2 << 11, &sm_op_mask(1, 0xF, 1))); // dcl_input_ps linear v1
    ps_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 0))); // dcl_output o0
    ps_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    )); // mov o0, v1
    ps_body.extend(sm_inst_words(0x3E, 0, &[])); // ret
    let ps_dxbc = build_dxbc_blob(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &build_shex_stream(0, &ps_body)),
    ]);

    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4; // 256 (aligned to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vertex {
        pos: [f32; 4],
        color: [f32; 4],
    }
    let vertices = [
        Vertex {
            pos: [-0.8, -0.8, 0.5, 1.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
        Vertex {
            pos: [0.8, -0.8, 0.5, 1.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
        Vertex {
            pos: [0.0, 0.8, 0.5, 1.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
    ];
    let vb_bytes = std::mem::size_of_val(&vertices) as u64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        // Serialize root signature via D3D12SerializeRootSignature -> ID3DBlob
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 0,
            p_parameters: std::ptr::null(),
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut()
            ),
            S_OK
        );
        let blob_vt = &*(*(rs_blob as *const ID3DBlob)).vtbl;
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                (blob_vt.get_buffer_pointer)(rs_blob),
                (blob_vt.get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );
        com_release(rs_blob);

        // Input layout + Graphics PSO from DXBC containers
        let input_elems = [
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: b"POSITION\0".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: b"COLOR\0".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: input_elems.as_ptr(),
                num_elements: input_elems.len() as u32,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: nyxia_d3d12::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        let hr = (dvt.create_graphics_pipeline_state)(
            dp,
            &pso_desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut pso_ptr,
        );
        if hr != S_OK {
            let vs_spv =
                nyxia_d3d12::dxbc::compile_dxbc_to_spirv(&vs_dxbc, ShaderStage::Vertex).unwrap();
            let ps_spv =
                nyxia_d3d12::dxbc::compile_dxbc_to_spirv(&ps_dxbc, ShaderStage::Fragment).unwrap();
            let rs_obj = &*(rs_ptr as *const nyxia_d3d12::root_sig::ID3D12RootSignature);
            let res =
                host.create_graphics_pipeline(&gantry_host_api::pipeline::GraphicsPipelineDesc {
                    root_signature: rs_obj.state.id,
                    vertex: gantry_host_api::pipeline::ShaderDesc::new(
                        ShaderStage::Vertex,
                        gantry_host_api::pipeline::ShaderCode::Spirv(&vs_spv),
                        "main",
                    ),
                    fragment: gantry_host_api::pipeline::ShaderDesc::new(
                        ShaderStage::Fragment,
                        gantry_host_api::pipeline::ShaderCode::Spirv(&ps_spv),
                        "main",
                    ),
                    vertices: &[
                        gantry_host_api::pipeline::VertexElement::new(
                            0,
                            0,
                            0,
                            gantry_host_api::pipeline::VertexFormat::Float32x4,
                        ),
                        gantry_host_api::pipeline::VertexElement::new(
                            1,
                            0,
                            16,
                            gantry_host_api::pipeline::VertexFormat::Float32x4,
                        ),
                    ],
                    topology: gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
                    render_targets: &[gantry_host_api::pipeline::RenderTargetState::new(
                        gantry_host_api::resource::Format::R8G8B8A8Unorm,
                    )],
                    depth_format: None,
                    depth: Default::default(),
                    raster: Default::default(),
                    sample_count: 1,
                });
            panic!("create_graphics_pipeline_state failed hr={hr:#x}, host err={res:?}");
        }

        // Create Device, Upload, and Readback heaps + placed resources
        let rt_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            W as u64,
            H,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let mut rt_alloc = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let rt_alloc_ret = (dvt.get_resource_allocation_info)(
            dp,
            std::ptr::from_mut(&mut rt_alloc).cast(),
            0,
            1,
            &rt_desc,
        );
        assert_eq!(rt_alloc_ret, &raw mut rt_alloc);
        let dev_heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: rt_alloc.size_in_bytes.max(256 * 1024),
            properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            alignment: rt_alloc.alignment,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut dev_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(dp, &dev_heap_desc, &IID_ID3D12HEAP, &mut dev_heap),
            S_OK
        );
        let heap_vt = &*(*(dev_heap as *const ID3D12Heap)).vtbl;
        let mut got_heap_desc = D3D12_HEAP_DESC::default();
        let got_heap_desc_ret =
            (heap_vt.get_desc)(dev_heap, std::ptr::from_mut(&mut got_heap_desc).cast());
        assert_eq!(got_heap_desc_ret, std::ptr::from_mut(&mut got_heap_desc));
        assert_eq!(got_heap_desc.size_in_bytes, dev_heap_desc.size_in_bytes);

        let up_heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 64 * 1024,
            properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
            alignment: 0,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut up_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(dp, &up_heap_desc, &IID_ID3D12HEAP, &mut up_heap),
            S_OK
        );

        let rb_heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 64 * 1024,
            properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK),
            alignment: 0,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut rb_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(dp, &rb_heap_desc, &IID_ID3D12HEAP, &mut rb_heap),
            S_OK
        );

        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_placed_resource)(
                dp,
                dev_heap,
                0,
                &rt_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex
            ),
            S_OK
        );

        let mut vb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_placed_resource)(
                dp,
                up_heap,
                0,
                &D3D12_RESOURCE_DESC::buffer(vb_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut vb_res
            ),
            S_OK
        );
        let vb_vt = &*(*(vb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut vb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((vb_vt.map)(vb_res, 0, std::ptr::null(), &mut vb_map), S_OK);
        std::ptr::copy_nonoverlapping(
            vertices.as_ptr() as *const u8,
            vb_map as *mut u8,
            vb_bytes as usize,
        );
        (vb_vt.unmap)(vb_res, 0, std::ptr::null());
        let vb_va = (vb_vt.get_gpu_virtual_address)(vb_res);

        let mut rb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_placed_resource)(
                dp,
                rb_heap,
                0,
                &D3D12_RESOURCE_DESC::buffer(RB_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_res
            ),
            S_OK
        );

        // RTV heap + view
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap
            ),
            S_OK
        );
        let rtv_vt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_h = (rtv_vt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_h);

        // Queue, allocator, command list, fence
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(
                dp,
                &D3D12_COMMAND_QUEUE_DESC {
                    ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                },
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr
            ),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_h, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.5, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_h, &clear, 0, std::ptr::null());
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: std::mem::size_of::<Vertex>() as u32,
        };
        (cl_vt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vbv);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let barrier = D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &barrier);

        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(rt_tex, 0);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
            rb_res,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: W,
                height: H,
                depth: 1,
                row_pitch: ROW_PITCH,
            },
        );
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(rb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_res, 0, std::ptr::null(), &mut rb_map), S_OK);
        let mut pixels = vec![0u8; RB_BYTES as usize];
        std::ptr::copy_nonoverlapping(rb_map as *const u8, pixels.as_mut_ptr(), RB_BYTES as usize);
        (rb_vt.unmap)(rb_res, 0, std::ptr::null());

        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = y * (ROW_PITCH as usize) + x * 4;
            [
                pixels[off],
                pixels[off + 1],
                pixels[off + 2],
                pixels[off + 3],
            ]
        };
        let bg = px_at(0, 0);
        let center = px_at(32, 32);
        assert!(
            bg[0] <= 2 && bg[1] <= 2 && bg[2].abs_diff(128) <= 2 && bg[3] >= 253,
            "bg={bg:?}"
        );
        assert!(
            center[0] <= 2 && center[1] >= 253 && center[2] <= 2 && center[3] >= 253,
            "center={center:?}"
        );

        com_release(rb_res);
        com_release(vb_res);
        com_release(rt_tex);
        com_release(rb_heap);
        com_release(up_heap);
        com_release(dev_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_dxbc_triangle_placed_resources_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn sm_op_cb(slot: u32, vec4_idx: u32) -> [u32; 3] {
    // Operand: 2D immediateIndexed ConstantBuffer (reg_type=8), 4-component swizzle xyzw (sel_mode=1)
    let tok = 2 | (1 << 2) | (0xE4 << 4) | (8 << 12) | (2 << 20);
    [tok, slot, vec4_idx]
}

fn sm_op_res_or_samp(reg_type: u32, slot: u32) -> [u32; 2] {
    // 1D immediateIndexed Resource (7) or Sampler (6), 4-component swizzle xyzw
    let tok = 2 | (2 << 2) | (0xE4 << 4) | (reg_type << 12) | (1 << 20);
    [tok, slot]
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn d3d12_hello_const_buffers_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_CONSTANT_BUFFER_VIEW_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_RESOURCE_STATE_PRESENT,
        D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    // VS: o0 = v0 + cb0[0], o1 = v1
    let vs_isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vs_osgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let mut vs_body = Vec::new();
    let cb_dcl_tok = 2 | (0xF << 4) | (8 << 12) | (2 << 20);
    vs_body.extend(sm_inst_words(0x59, 0, &[cb_dcl_tok, 0, 1])); // dcl_constantbuffer cb0[1]
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 0))); // dcl_input v0
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 1))); // dcl_input v1
    vs_body.extend(sm_inst_words(
        0x67,
        0,
        &[sm_op_mask(2, 0xF, 0)[0], sm_op_mask(2, 0xF, 0)[1], 1],
    )); // dcl_output_siv o0, position
    vs_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 1))); // dcl_output o1
    vs_body.extend(sm_inst_words(
        0x00,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 0)[0],
            sm_op_swiz(1, 0)[1],
            sm_op_cb(0, 0)[0],
            sm_op_cb(0, 0)[1],
            sm_op_cb(0, 0)[2],
        ],
    )); // add o0, v0, cb0[0]
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 1)[0],
            sm_op_mask(2, 0xF, 1)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    )); // mov o1, v1
    vs_body.extend(sm_inst_words(0x3E, 0, &[])); // ret
    let vs_dxbc = build_dxbc_blob(&[
        (b"ISGN", &vs_isgn),
        (b"OSGN", &vs_osgn),
        (b"SHEX", &build_shex_stream(1, &vs_body)),
    ]);

    let ps_isgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let ps_osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    ps_body.extend(sm_inst_words(0x62, 2 << 11, &sm_op_mask(1, 0xF, 1)));
    ps_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 0)));
    ps_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    ));
    ps_body.extend(sm_inst_words(0x3E, 0, &[]));
    let ps_dxbc = build_dxbc_blob(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &build_shex_stream(0, &ps_body)),
    ]);

    const W: u32 = 64;
    const H: u32 = 64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut factory_ptr,
            ),
            S_OK
        );
        drop(factory);
        let f_vt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;

        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (f_vt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc_ptr);
        com_release(factory_ptr);
        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;

        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        // Root signature with 1 DescriptorTable (CBV b0)
        let cbv_range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &cbv_range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let sem_pos = b"POSITION\0";
        let sem_col = b"COLOR\0";
        let input_elems = [
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_pos.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_col.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: input_elems.as_ptr(),
                num_elements: 2,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: nyxia_d3d12::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        // Descriptor heaps: RTV + shader-visible CBV_SRV_UAV
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut cbv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut cbv_heap,
            ),
            S_OK
        );
        let cbv_hvt = &*(*(cbv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cbv_cpu = (cbv_hvt.get_cpu_handle)(cbv_heap);
        let cbv_gpu = (cbv_hvt.get_gpu_handle)(cbv_heap);

        // Constant buffer (256 bytes): offset = [+0.5, 0, 0, 0]
        let mut cb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_res,
            ),
            S_OK
        );
        let cb_vt = &*(*(cb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_res, 0, std::ptr::null(), &mut cb_map), S_OK);
        let cb_data = [0.5f32, 0.0, 0.0, 0.0];
        std::ptr::copy_nonoverlapping(cb_data.as_ptr() as *const u8, cb_map as *mut u8, 16);
        (cb_vt.unmap)(cb_res, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_res);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: cb_va,
                size_in_bytes: 256,
            },
            cbv_cpu,
        );

        // Vertex buffer: triangle at X in [-0.75, -0.25]; CBV shifts it by +0.5 -> [-0.25, +0.25] (center x=32, y=32)
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Vertex {
            pos: [f32; 4],
            col: [f32; 4],
        }
        let verts = [
            Vertex {
                pos: [-0.5, 0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex {
                pos: [-0.25, -0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex {
                pos: [-0.75, -0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        let vb_bytes = std::mem::size_of_val(&verts) as u64;
        let mut vb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(vb_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut vb_res,
            ),
            S_OK
        );
        let vb_vt = &*(*(vb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut vb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((vb_vt.map)(vb_res, 0, std::ptr::null(), &mut vb_map), S_OK);
        std::ptr::copy_nonoverlapping(
            verts.as_ptr() as *const u8,
            vb_map as *mut u8,
            vb_bytes as usize,
        );
        (vb_vt.unmap)(vb_res, 0, std::ptr::null());
        let vb_va = (vb_vt.get_gpu_virtual_address)(vb_res);

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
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

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.5, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());

        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [cbv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, cbv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: std::mem::size_of::<Vertex>() as u32,
        };
        (cl_vt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vbv);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * (W as usize) + x) * 4;
            [
                frame.rgba8[off],
                frame.rgba8[off + 1],
                frame.rgba8[off + 2],
                frame.rgba8[off + 3],
            ]
        };
        let shifted_center = px_at(32, 32);
        let unshifted_left = px_at(16, 32);
        assert!(
            shifted_center[0] <= 2
                && shifted_center[1] >= 253
                && shifted_center[2] <= 2
                && shifted_center[3] >= 253,
            "expected green shifted triangle at (32,32), got {shifted_center:?}"
        );
        assert!(
            unshifted_left[0] <= 2
                && unshifted_left[1] <= 2
                && unshifted_left[2].abs_diff(128) <= 2
                && unshifted_left[3] >= 253,
            "expected blue background at (16,32), got {unshifted_left:?}"
        );

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(vb_res);
        com_release(cb_res);
        com_release(cbv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "d3d12_hello_const_buffers_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn d3d12_hello_texture_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        D3D12_RECT, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT,
        D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_STATIC_SAMPLER_DESC, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
        DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    // VS: POSITION + TEXCOORD -> SV_Position + TEXCOORD
    let vs_isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF), ("TEXCOORD", 0, 0, 3, 1, 0x3)]);
    let vs_osgn = build_dxbc_sig(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
    ]);
    let mut vs_body = Vec::new();
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 0))); // dcl_input v0
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0x3, 1))); // dcl_input v1.xy
    vs_body.extend(sm_inst_words(
        0x67,
        0,
        &[sm_op_mask(2, 0xF, 0)[0], sm_op_mask(2, 0xF, 0)[1], 1],
    )); // dcl_output_siv o0, position
    vs_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0x3, 1))); // dcl_output o1.xy
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 0)[0],
            sm_op_swiz(1, 0)[1],
        ],
    )); // mov o0, v0
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0x3, 1)[0],
            sm_op_mask(2, 0x3, 1)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    )); // mov o1.xy, v1
    vs_body.extend(sm_inst_words(0x3E, 0, &[]));
    let vs_dxbc = build_dxbc_blob(&[
        (b"ISGN", &vs_isgn),
        (b"OSGN", &vs_osgn),
        (b"SHEX", &build_shex_stream(1, &vs_body)),
    ]);

    // PS: sample o0, v1.xyxx, t0, s0
    let ps_isgn = build_dxbc_sig(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
    ]);
    let ps_osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    // dcl_sampler s0 (0x5A, mode=0 default)
    ps_body.extend(sm_inst_words(0x5A, 0, &sm_op_res_or_samp(6, 0)));
    // dcl_resource_texture2d t0 (0x58, dim=2 (Texture2D) in bits 15:11, return_type=5,5,5,5 float)
    ps_body.extend(sm_inst_words(
        0x58,
        2 << 11,
        &[
            sm_op_res_or_samp(7, 0)[0],
            sm_op_res_or_samp(7, 0)[1],
            0x5555,
        ],
    ));
    ps_body.extend(sm_inst_words(0x62, 2 << 11, &sm_op_mask(1, 0x3, 1))); // dcl_input_ps linear v1.xy
    ps_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 0))); // dcl_output o0
    // sample (0x45) o0, v1, t0, s0
    ps_body.extend(sm_inst_words(
        0x45,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
            sm_op_res_or_samp(7, 0)[0],
            sm_op_res_or_samp(7, 0)[1],
            sm_op_res_or_samp(6, 0)[0],
            sm_op_res_or_samp(6, 0)[1],
        ],
    ));
    ps_body.extend(sm_inst_words(0x3E, 0, &[]));
    let ps_dxbc = build_dxbc_blob(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &build_shex_stream(0, &ps_body)),
    ]);

    const W: u32 = 64;
    const H: u32 = 64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut factory_ptr,
            ),
            S_OK
        );
        drop(factory);
        let f_vt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;

        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (f_vt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc_ptr);
        com_release(factory_ptr);
        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;

        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        // Root signature: DescriptorTable(SRV t0) + StaticSampler(s0, Point/Clamp)
        let srv_range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &srv_range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let static_sampler = D3D12_STATIC_SAMPLER_DESC {
            filter: 0,    // D3D12_FILTER_MIN_MAG_MIP_POINT
            address_u: 3, // D3D12_TEXTURE_ADDRESS_MODE_CLAMP
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            shader_register: 0,
            register_space: 0,
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 1,
            p_static_samplers: &static_sampler,
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let sem_pos = b"POSITION\0";
        let sem_uv = b"TEXCOORD\0";
        let input_elems = [
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_pos.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_uv.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: input_elems.as_ptr(),
                num_elements: 2,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: nyxia_d3d12::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        // Checkerboard 2D texture + GetCopyableFootprints + UPLOAD staging buffer
        let tex_desc =
            D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, u64::from(W), H, 0);
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut num_rows = 0u32;
        let mut row_size = 0u64;
        let mut upload_bytes = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &tex_desc,
            0,
            1,
            0,
            &mut footprint,
            &mut num_rows,
            &mut row_size,
            &mut upload_bytes,
        );
        assert_eq!(footprint.row_pitch, 256);
        assert_eq!(num_rows, H);

        let mut tex_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_res,
            ),
            S_OK
        );
        let mut upload_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(upload_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_res,
            ),
            S_OK
        );
        let up_vt = &*(*(upload_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_vt.map)(upload_res, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        let up_slice = std::slice::from_raw_parts_mut(up_map as *mut u8, upload_bytes as usize);
        for y in 0..H {
            for x in 0..W {
                let is_light = ((x < W / 2) ^ (y < H / 2)) == false;
                let px: [u8; 4] = if is_light {
                    [255, 255, 255, 255]
                } else {
                    [32, 32, 32, 255]
                };
                let off = (y * footprint.row_pitch + x * 4) as usize;
                up_slice[off..off + 4].copy_from_slice(&px);
            }
        }
        (up_vt.unmap)(upload_res, 0, std::ptr::null());

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut srv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            ),
            S_OK
        );
        let srv_hvt = &*(*(srv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let srv_cpu = (srv_hvt.get_cpu_handle)(srv_heap);
        let srv_gpu = (srv_hvt.get_gpu_handle)(srv_heap);
        (dvt.create_shader_resource_view)(dp, tex_res, std::ptr::null(), srv_cpu);

        // Fullscreen quad vertex buffer (6 vertices, POSITION + TEXCOORD)
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct TexVertex {
            pos: [f32; 4],
            uv: [f32; 2],
        }
        let quad = [
            TexVertex {
                pos: [-1.0, 1.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            TexVertex {
                pos: [1.0, 1.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            TexVertex {
                pos: [-1.0, -1.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
            TexVertex {
                pos: [1.0, 1.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            TexVertex {
                pos: [1.0, -1.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            TexVertex {
                pos: [-1.0, -1.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        let vb_bytes = std::mem::size_of_val(&quad) as u64;
        let mut vb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(vb_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut vb_res,
            ),
            S_OK
        );
        let vb_vt = &*(*(vb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut vb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((vb_vt.map)(vb_res, 0, std::ptr::null(), &mut vb_map), S_OK);
        std::ptr::copy_nonoverlapping(
            quad.as_ptr() as *const u8,
            vb_map as *mut u8,
            vb_bytes as usize,
        );
        (vb_vt.unmap)(vb_res, 0, std::ptr::null());
        let vb_va = (vb_vt.get_gpu_virtual_address)(vb_res);

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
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

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        // Upload texture via CopyTextureRegion + transition to PIXEL_SHADER_RESOURCE
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(tex_res, 0);
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(upload_res, footprint);
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        let tex_barrier = D3D12_RESOURCE_BARRIER::transition(
            tex_res,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &tex_barrier);

        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.0, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());

        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [srv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, srv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: std::mem::size_of::<TexVertex>() as u32,
        };
        (cl_vt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vbv);
        (cl_vt.draw_instanced)(cl_ptr, 6, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * (W as usize) + x) * 4;
            [
                frame.rgba8[off],
                frame.rgba8[off + 1],
                frame.rgba8[off + 2],
                frame.rgba8[off + 3],
            ]
        };
        let tl = px_at(16, 16);
        let tr = px_at(48, 16);
        let bl = px_at(16, 48);
        let br = px_at(48, 48);
        assert!(tl[0] >= 250 && tl[1] >= 250 && tl[2] >= 250, "tl={tl:?}");
        assert!(
            tr[0].abs_diff(32) <= 2 && tr[1].abs_diff(32) <= 2 && tr[2].abs_diff(32) <= 2,
            "tr={tr:?}"
        );
        assert!(
            bl[0].abs_diff(32) <= 2 && bl[1].abs_diff(32) <= 2 && bl[2].abs_diff(32) <= 2,
            "bl={bl:?}"
        );
        assert!(br[0] >= 250 && br[1] >= 250 && br[2] >= 250, "br={br:?}");

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(vb_res);
        com_release(upload_res);
        com_release(tex_res);
        com_release(srv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("d3d12_hello_texture_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

struct DxilBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    width_stack: Vec<(u32, usize)>,
}

impl DxilBitWriter {
    fn new() -> Self {
        Self {
            bytes: nyxia_d3d12::dxil::LLVM_BITCODE_MAGIC.to_vec(),
            bit_pos: 32,
            width_stack: vec![(2, 0)],
        }
    }

    fn cur_width(&self) -> u32 {
        self.width_stack.last().map_or(2, |w| w.0)
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            if bp / 8 >= self.bytes.len() {
                self.bytes.push(0);
            }
            if ((val >> i) & 1) != 0 {
                self.bytes[bp / 8] |= 1 << (bp % 8);
            }
        }
        self.bit_pos += width as usize;
    }

    fn write_vbr(&mut self, mut val: u64, width: u32) {
        let mask = (1u64 << (width - 1)) - 1;
        let cont = 1u64 << (width - 1);
        loop {
            let chunk = val & mask;
            val >>= width - 1;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            } else {
                self.write_bits(chunk | cont, width);
            }
        }
    }

    fn align_32(&mut self) {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            self.write_bits(0, (32 - rem) as u32);
        }
    }

    fn enter_subblock(&mut self, block_id: u32, new_width: u32) {
        let cw = self.cur_width();
        self.write_bits(1, cw);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_width), 4);
        self.align_32();
        let size_pos = self.bit_pos;
        self.write_bits(0, 32);
        self.width_stack.push((new_width, size_pos));
    }

    fn end_block(&mut self) {
        let cw = self.cur_width();
        self.write_bits(0, cw);
        self.align_32();
        let (_, size_pos) = self.width_stack.pop().expect("block stack");
        let words = ((self.bit_pos - (size_pos + 32)) / 32) as u32;
        let byte_idx = size_pos / 8;
        self.bytes[byte_idx..byte_idx + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn unabbrev(&mut self, code: u64, ops: &[u64]) {
        let cw = self.cur_width();
        self.write_bits(3, cw);
        self.write_vbr(code, 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    fn unabbrev_str(&mut self, code: u64, prefix: &[u64], s: &str) {
        let mut ops = prefix.to_vec();
        for &b in s.as_bytes() {
            ops.push(u64::from(b));
        }
        self.unabbrev(code, &ops);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn dxil_sign_rot(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_program_chunk(kind: u16, bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (u32::from(kind) << 16) | (6u32 << 4);
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
    let mut out = Vec::with_capacity(size_u32 as usize * 4);
    out.extend_from_slice(&prog_ver.to_le_bytes());
    out.extend_from_slice(&size_u32.to_le_bytes());
    out.extend_from_slice(&nyxia_d3d12::dxil::DXIL_MAGIC.to_le_bytes());
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

fn build_e2e_dxil_vs_cbv() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(6, &[]); // 5: handle
    bw.unabbrev(18, &[0, 2, 2, 2, 2]); // 6: {f32,f32,f32,f32}
    bw.unabbrev(21, &[0, 0]); // 7: void()
    bw.unabbrev(21, &[0, 2, 1, 1, 1, 3, 1]); // 8: loadInput
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 9: storeOutput
    bw.unabbrev(21, &[0, 5, 1, 3, 1, 1, 4]); // 10: createHandle
    bw.unabbrev(21, &[0, 6, 1, 1, 5, 1]); // 11: cbufferLoadLegacy
    bw.end_block();

    bw.unabbrev(8, &[7, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[8, 0, 1, 0]); // 1: loadInput
    bw.unabbrev(8, &[9, 0, 1, 0]); // 2: storeOutput
    bw.unabbrev(8, &[10, 0, 1, 0]); // 3: createHandle
    bw.unabbrev(8, &[11, 0, 1, 0]); // 4: cbufferLoadLegacy

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 5
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 6
    bw.unabbrev(4, &[dxil_sign_rot(2)]); // 7
    bw.unabbrev(4, &[dxil_sign_rot(3)]); // 8
    bw.unabbrev(4, &[dxil_sign_rot(4)]); // 9
    bw.unabbrev(4, &[dxil_sign_rot(5)]); // 10
    bw.unabbrev(4, &[dxil_sign_rot(57)]); // 11: CREATE_HANDLE
    bw.unabbrev(4, &[dxil_sign_rot(59)]); // 12
    bw.unabbrev(1, &[3]); // i8
    bw.unabbrev(4, &[dxil_sign_rot(2)]); // 13: CBV class
    bw.unabbrev(1, &[4]); // i1
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 14
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.loadInput.f32");
    bw.unabbrev_str(1, &[2], "dx.op.storeOutput.f32");
    bw.unabbrev_str(1, &[3], "dx.op.createHandle");
    bw.unabbrev_str(1, &[4], "dx.op.cbufferLoadLegacy.f32");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "cb0"); // md 0
    bw.unabbrev(2, &[1, 5]); // md 1: 0
    bw.unabbrev(2, &[1, 6]); // md 2: 1
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]); // md 3
    bw.unabbrev(3, &[4]); // md 4
    bw.unabbrev(3, &[0, 0, 5, 0]); // md 5
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[5]);
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 15u64;
    let rel = |t: u64, c: u64| c - t;

    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(11, nv),
            rel(13, nv),
            rel(5, nv),
            rel(5, nv),
            rel(14, nv),
        ],
    );
    nv += 1; // 15: handle
    bw.unabbrev(
        34,
        &[0, 0, rel(4, nv), rel(12, nv), rel(15, nv), rel(5, nv)],
    );
    nv += 1; // 16: cb
    bw.unabbrev(26, &[rel(16, nv), 0]);
    nv += 1; // 17: dx_off
    for col in [5u64, 6, 7, 8] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(9, nv),
                rel(5, nv),
                rel(5, nv),
                rel(col, nv),
                rel(5, nv),
            ],
        );
        nv += 1;
    } // 18..21: pos
    bw.unabbrev(2, &[rel(18, nv), rel(17, nv), 0]);
    nv += 1; // 22: pos.x + dx_off
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(10, nv),
            rel(5, nv),
            rel(5, nv),
            rel(5, nv),
            rel(22, nv),
        ],
    );
    for (col, src) in [(6u64, 19u64), (7, 20), (8, 21)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(10, nv),
                rel(5, nv),
                rel(5, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    for col in [5u64, 6, 7, 8] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(9, nv),
                rel(6, nv),
                rel(5, nv),
                rel(col, nv),
                rel(5, nv),
            ],
        );
        nv += 1;
    } // 23..26: color
    for (col, src) in [(5u64, 23u64), (6, 24), (7, 25), (8, 26)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(10, nv),
                rel(6, nv),
                rel(5, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(1, &bw.finish());
    let isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    build_dxbc_blob(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn build_e2e_dxil_ps() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[8]); // 3: i8
    bw.unabbrev(21, &[0, 0]); // 4: void()
    bw.unabbrev(21, &[0, 2, 1, 1, 1, 3, 1]); // 5: loadInput
    bw.unabbrev(21, &[0, 0, 1, 1, 1, 3, 2]); // 6: storeOutput
    bw.end_block();

    bw.unabbrev(8, &[4, 0, 0, 0]);
    bw.unabbrev(8, &[5, 0, 1, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 3
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 4
    bw.unabbrev(4, &[dxil_sign_rot(2)]); // 5
    bw.unabbrev(4, &[dxil_sign_rot(3)]); // 6
    bw.unabbrev(4, &[dxil_sign_rot(4)]); // 7
    bw.unabbrev(4, &[dxil_sign_rot(5)]); // 8
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.loadInput.f32");
    bw.unabbrev_str(1, &[2], "dx.op.storeOutput.f32");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 9u64;
    let rel = |t: u64, c: u64| c - t;
    for col in [3u64, 4, 5, 6] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(1, nv),
                rel(7, nv),
                rel(4, nv),
                rel(3, nv),
                rel(col, nv),
                rel(3, nv),
            ],
        );
        nv += 1;
    }
    for (col, src) in [(3u64, 9u64), (4, 10), (5, 11), (6, 12)] {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(2, nv),
                rel(8, nv),
                rel(3, nv),
                rel(3, nv),
                rel(col, nv),
                rel(src, nv),
            ],
        );
    }
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(0, &bw.finish());
    let isgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    build_dxbc_blob(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"DXIL", &dxil)])
}

fn build_e2e_dxil_cs_uav() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(6, &[]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: threadId
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 8: rawBufferStore
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[6, 0, 1, 0]); // 1: threadId
    bw.unabbrev(8, &[7, 0, 1, 0]); // 2: createHandle
    bw.unabbrev(8, &[8, 0, 1, 0]); // 3: rawBufferStore

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 4: 0
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 5: 1
    bw.unabbrev(4, &[dxil_sign_rot(4)]); // 6: 4
    bw.unabbrev(4, &[dxil_sign_rot(57)]); // 7: CREATE_HANDLE
    bw.unabbrev(4, &[dxil_sign_rot(93)]); // 8: THREAD_ID
    bw.unabbrev(4, &[dxil_sign_rot(140)]); // 9: RAW_BUFFER_STORE
    bw.unabbrev(4, &[dxil_sign_rot(64)]); // 10: 64
    bw.unabbrev(4, &[dxil_sign_rot(0x1000)]); // 11: 0x1000
    bw.unabbrev(1, &[2]); // i8
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 12: i8 1 (UAV / mask 1)
    bw.unabbrev(1, &[3]); // i1
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 13: i1 0
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "uav0"); // md 0
    bw.unabbrev(2, &[1, 4]); // md 1: 0
    bw.unabbrev(2, &[1, 5]); // md 2: 1
    bw.unabbrev(2, &[1, 6]); // md 3: 4 (numThreads)
    bw.unabbrev(2, &[1, 10]); // md 4: 64
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]); // md 5
    bw.unabbrev(3, &[6]); // md 6
    bw.unabbrev(3, &[0, 7, 0, 0]); // md 7: dx.resources
    bw.unabbrev(3, &[5, 3, 3]); // md 8: [64, 1, 1]
    bw.unabbrev(3, &[4, 9]); // md 9: props
    bw.unabbrev(3, &[0, 0, 0, 0, 10]); // md 10: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[7]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[10]);
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 14u64;
    let rel = |t: u64, c: u64| c - t;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(8, nv), rel(4, nv)]);
    nv += 1; // 14: tid
    bw.unabbrev(2, &[rel(14, nv), rel(6, nv), 2]);
    nv += 1; // 15: byte_off = tid * 4
    bw.unabbrev(2, &[rel(14, nv), rel(11, nv), 0]);
    nv += 1; // 16: val = tid + 0x1000
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(7, nv),
            rel(12, nv),
            rel(4, nv),
            rel(4, nv),
            rel(13, nv),
        ],
    );
    nv += 1; // 17: handle
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(9, nv),
            rel(17, nv),
            rel(15, nv),
            rel(4, nv),
            rel(16, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(12, nv),
            rel(6, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_sm6_triangle_cbv_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_APPEND_ALIGNED_ELEMENT, D3D12_CONSTANT_BUFFER_VIEW_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_RESOURCE_STATE_PRESENT,
        D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let vs_dxbc = build_e2e_dxil_vs_cbv();
    let ps_dxbc = build_e2e_dxil_ps();

    const W: u32 = 64;
    const H: u32 = 64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut factory_ptr,
            ),
            S_OK
        );
        drop(factory);
        let f_vt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;

        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC::default(),
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (f_vt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc_ptr);
        com_release(factory_ptr);
        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;
        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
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

        let cbv_range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &cbv_range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let sem_pos = b"POSITION\0";
        let sem_col = b"COLOR\0";
        let input_elems = [
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_pos.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                semantic_name: sem_col.as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: D3D12_APPEND_ALIGNED_ELEMENT,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: input_elems.as_ptr(),
                num_elements: 2,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1;

        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut cbv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut cbv_heap,
            ),
            S_OK
        );
        let cbv_hvt = &*(*(cbv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cbv_cpu = (cbv_hvt.get_cpu_handle)(cbv_heap);
        let cbv_gpu = (cbv_hvt.get_gpu_handle)(cbv_heap);

        let mut cb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_res,
            ),
            S_OK
        );
        let cb_vt = &*(*(cb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_res, 0, std::ptr::null(), &mut cb_map), S_OK);
        let cb_data = [0.5f32, 0.0, 0.0, 0.0];
        std::ptr::copy_nonoverlapping(cb_data.as_ptr() as *const u8, cb_map as *mut u8, 16);
        (cb_vt.unmap)(cb_res, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_res);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: cb_va,
                size_in_bytes: 256,
            },
            cbv_cpu,
        );

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Vertex {
            pos: [f32; 4],
            col: [f32; 4],
        }
        let verts = [
            Vertex {
                pos: [-0.5, 0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex {
                pos: [-0.25, -0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
            Vertex {
                pos: [-0.75, -0.5, 0.0, 1.0],
                col: [0.0, 1.0, 0.0, 1.0],
            },
        ];
        let vb_bytes = std::mem::size_of_val(&verts) as u64;
        let mut vb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(vb_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut vb_res,
            ),
            S_OK
        );
        let vb_vt = &*(*(vb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut vb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((vb_vt.map)(vb_res, 0, std::ptr::null(), &mut vb_map), S_OK);
        std::ptr::copy_nonoverlapping(
            verts.as_ptr() as *const u8,
            vb_map as *mut u8,
            vb_bytes as usize,
        );
        (vb_vt.unmap)(vb_res, 0, std::ptr::null());
        let vb_va = (vb_vt.get_gpu_virtual_address)(vb_res);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.5, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());

        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [cbv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, cbv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: std::mem::size_of::<Vertex>() as u32,
        };
        (cl_vt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vbv);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * (W as usize) + x) * 4;
            [
                frame.rgba8[off],
                frame.rgba8[off + 1],
                frame.rgba8[off + 2],
                frame.rgba8[off + 3],
            ]
        };
        let shifted_center = px_at(32, 32);
        let unshifted_left = px_at(16, 32);
        assert!(
            shifted_center[0] <= 2
                && shifted_center[1] >= 253
                && shifted_center[2] <= 2
                && shifted_center[3] >= 253,
            "expected green shifted triangle at (32,32), got {shifted_center:?}"
        );
        assert!(
            unshifted_left[0] <= 2
                && unshifted_left[1] <= 2
                && unshifted_left[2].abs_diff(128) <= 2
                && unshifted_left[3] >= 253,
            "expected blue background at (16,32), got {unshifted_left:?}"
        );

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(vb_res);
        com_release(cb_res);
        com_release(cbv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("dxil_sm6_triangle_cbv_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_sm6_compute_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = build_e2e_dxil_cs_uav();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_init.as_ptr());

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|i| 0x1000u32 + i as u32);
        assert_eq!(got, want, "DXIL 64-lane compute readback mismatch");

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("dxil_sm6_compute_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_triangle_cbv_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT,
        D3D12_RESOURCE_STATE_PRESENT, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_VIEWPORT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let vs_dxbc = include_bytes!("fixtures/tri_vs_6_0.dxil");
    let ps_dxbc = include_bytes!("fixtures/tri_ps_6_0.dxil");

    const W: u32 = 64;
    const H: u32 = 64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut factory_ptr,
            ),
            S_OK
        );
        drop(factory);
        let fvt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        assert_eq!(
            (fvt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr,),
            S_OK
        );
        com_release(sc_ptr);
        com_release(factory_ptr);

        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;
        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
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
                &mut fence_ptr,
            ),
            S_OK
        );

        let cbv_range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &cbv_range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 0,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1;
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut cbv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut cbv_heap,
            ),
            S_OK
        );
        let cbv_hvt = &*(*(cbv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cbv_cpu = (cbv_hvt.get_cpu_handle)(cbv_heap);
        let cbv_gpu = (cbv_hvt.get_gpu_handle)(cbv_heap);

        let mut cb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_res,
            ),
            S_OK
        );
        let cb_vt = &*(*(cb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_res, 0, std::ptr::null(), &mut cb_map), S_OK);
        // u_color = green (0, 1, 0, 1), u_offset = (0.25, 0.0), u_pad = (0, 0)
        let cb_data = [0.0f32, 1.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0];
        std::ptr::copy_nonoverlapping(cb_data.as_ptr() as *const u8, cb_map as *mut u8, 32);
        (cb_vt.unmap)(cb_res, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_res);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: cb_va,
                size_in_bytes: 256,
            },
            cbv_cpu,
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.5, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());

        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [cbv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, cbv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * (W as usize) + x) * 4;
            [
                frame.rgba8[off],
                frame.rgba8[off + 1],
                frame.rgba8[off + 2],
                frame.rgba8[off + 3],
            ]
        };
        let inside_triangle = px_at(40, 32);
        let outside_left = px_at(8, 32);
        assert!(
            inside_triangle[0] <= 2
                && inside_triangle[1] >= 253
                && inside_triangle[2] <= 2
                && inside_triangle[3] >= 253,
            "expected green dxc triangle at (40,32), got {inside_triangle:?}"
        );
        assert!(
            outside_left[0] <= 2
                && outside_left[1] <= 2
                && outside_left[2].abs_diff(128) <= 2
                && outside_left[3] >= 253,
            "expected blue background at (8,32), got {outside_left:?}"
        );

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(cb_res);
        com_release(cbv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "real_dxc_sm6_triangle_cbv_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_compute_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = include_bytes!("fixtures/fill_cs_6_0.dxil");
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_init.as_ptr());

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|i| {
            let x = (i % 8) as u32;
            let y = (i / 8) as u32;
            (x * 131u32) ^ (y * 17u32) ^ 0xA55Au32
        });
        assert_eq!(
            got, want,
            "real dxc.exe DXIL 64-lane compute readback mismatch"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("real_dxc_sm6_compute_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_branch_loop_compute_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 8;
    const BYTES: u64 = (LANES as u64) * 4;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = include_bytes!("fixtures/branch_loop_cs_6_0.dxil");
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_init.as_ptr());

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|x| {
            let x = x as u32;
            let limit = (x & 3) + 2;
            let mut acc = 0u32;
            for i in 0..limit {
                acc = acc.wrapping_mul(3) ^ (i + x + 1);
            }
            if x < 4 {
                (acc ^ 0x1111).wrapping_add(x * 3)
            } else {
                acc.wrapping_add(0x2222) ^ (x * 5)
            }
        });
        assert_eq!(
            got, want,
            "real dxc.exe DXIL branch+loop compute readback mismatch"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "real_dxc_sm6_branch_loop_compute_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_coherent_spin_wait_cs_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    // Flag, then the payload group 0 wrote, then what group 1 read of it.
    const LANES: usize = 17;
    const BYTES: u64 = (LANES as u64) * 4;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        // The flag must start at zero, which a new buffer does not promise.
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let mut zero_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut zero_ptr
            ),
            S_OK
        );
        let zero_vt = &*(*(zero_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut zero_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (zero_vt.map)(zero_ptr, 0, std::ptr::null(), &mut zero_map),
            S_OK
        );
        std::ptr::write_bytes(zero_map as *mut u8, 0, BYTES as usize);
        (zero_vt.unmap)(zero_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = include_bytes!("fixtures/spin_wait_cs_6_0.dxil");
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_init.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, uav_ptr, 0, zero_ptr, 0, BYTES);
        let b_uav = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_uav.as_ptr());

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 2, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|x| match x as u32 {
            0 => 1,
            x => 0x1000 + (x - 1) % 8,
        });
        assert_eq!(
            got, want,
            "workgroup-to-workgroup spin wait readback mismatch"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(zero_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "real_dxc_sm6_coherent_spin_wait_cs_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_branch_ps_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT,
        D3D12_RESOURCE_STATE_PRESENT, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_VIEWPORT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let vs_dxbc = include_bytes!("fixtures/tri_vs_6_0.dxil");
    let ps_dxbc = include_bytes!("fixtures/branch_ps_6_0.dxil");

    const W: u32 = 64;
    const H: u32 = 64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut factory_ptr,
            ),
            S_OK
        );
        drop(factory);
        let fvt = &*(*(factory_ptr as *const IDXGIFactory4)).vtbl;
        let mut sc_ptr: *mut c_void = std::ptr::null_mut();
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        assert_eq!(
            (fvt.create_swap_chain_for_hwnd)(
                factory_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            ),
            S_OK
        );
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc_ptr);
        com_release(factory_ptr);

        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;
        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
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
                &mut fence_ptr,
            ),
            S_OK
        );

        let cbv_range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 1,
                    p_descriptor_ranges: &cbv_range,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
                byte_length: vs_dxbc.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
                byte_length: ps_dxbc.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 0,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1;
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut cbv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut cbv_heap,
            ),
            S_OK
        );
        let cbv_hvt = &*(*(cbv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cbv_cpu = (cbv_hvt.get_cpu_handle)(cbv_heap);
        let cbv_gpu = (cbv_hvt.get_gpu_handle)(cbv_heap);

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let mut cb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_res,
            ),
            S_OK
        );
        let cb_vt = &*(*(cb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_res, 0, std::ptr::null(), &mut cb_map), S_OK);
        let cb_vals = [0.0f32, 1.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0];
        std::ptr::copy_nonoverlapping(cb_vals.as_ptr() as *const u8, cb_map as *mut u8, 32);
        (cb_vt.unmap)(cb_res, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_res);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: cb_va,
                size_in_bytes: 256,
            },
            cbv_cpu,
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.5, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());

        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [cbv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, cbv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * (W as usize) + x) * 4;
            [
                frame.rgba8[off],
                frame.rgba8[off + 1],
                frame.rgba8[off + 2],
                frame.rgba8[off + 3],
            ]
        };
        let inside_triangle = px_at(40, 32);
        // input.col = (0, 1, 0, 1) -> dot3 = 0.5, sqrt(0.51) ~= 0.714 (182), else branch: (0.125, 0.714, 0.75, 1.0)
        assert!(
            inside_triangle[0].abs_diff(32) <= 2
                && inside_triangle[1].abs_diff(182) <= 3
                && inside_triangle[2].abs_diff(191) <= 2
                && inside_triangle[3] >= 253,
            "expected branch_ps_6_0 shaded pixel at (40,32), got {inside_triangle:?}"
        );

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(cb_res);
        com_release(cbv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("real_dxc_sm6_branch_ps_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_tex_sample_ps_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3};
    use nyxia_d3d12::dxgi::{
        DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
        DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, FrameSink, IDXGIFactory4,
        IDXGISwapChain3, create_dxgi_factory4,
    };
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_BOX,
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_CBV, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_PRESENT, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_VISIBILITY_ALL, D3D12_STATIC_SAMPLER_DESC, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_VIEWPORT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let vs_dxil = include_bytes!("fixtures/tri_vs_6_0.dxil");
    let ps_dxil = include_bytes!("fixtures/tex_sample_ps_6_0.dxil");

    const W: u32 = 64;
    const H: u32 = 64;

    // SAFETY: All COM pointers and descriptors are valid for the duration of the test.
    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 1,
            },
        ];
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 2,
                    p_descriptor_ranges: ranges.as_ptr(),
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let static_sampler = D3D12_STATIC_SAMPLER_DESC {
            filter: 0,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            shader_register: 0,
            register_space: 0,
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 1,
            p_static_samplers: &static_sampler,
            flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_dxil.as_ptr() as *const c_void,
                byte_length: vs_dxil.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_dxil.as_ptr() as *const c_void,
                byte_length: ps_dxil.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 0,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
        pso_desc.rasterizer_state.cull_mode = 1;
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr),
            S_OK
        );

        // 4x4 RGBA8 texture: top-right quadrant (x>=2, y<2) is (200, 100, 50, 255).
        let tex_desc = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 0);
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut num_rows = 0u32;
        let mut row_size = 0u64;
        let mut upload_bytes = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &tex_desc,
            0,
            1,
            0,
            &mut footprint,
            &mut num_rows,
            &mut row_size,
            &mut upload_bytes,
        );
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let mut tex_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_res,
            ),
            S_OK
        );
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let mut tex_up: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(upload_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_up,
            ),
            S_OK
        );
        let tup_vt = &*(*(tex_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut tup_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (tup_vt.map)(tex_up, 0, std::ptr::null(), &mut tup_map),
            S_OK
        );
        let dst_slice = std::slice::from_raw_parts_mut(tup_map as *mut u8, upload_bytes as usize);
        let row_pitch = footprint.row_pitch as usize;
        for y in 0..4usize {
            for x in 0..4usize {
                let off = footprint.offset as usize + y * row_pitch + x * 4;
                let px: [u8; 4] = if x >= 2 && y < 2 {
                    [200, 100, 50, 255]
                } else {
                    [10, 20, 30, 255]
                };
                dst_slice[off..off + 4].copy_from_slice(&px);
            }
        }
        (tup_vt.unmap)(tex_up, 0, std::ptr::null());

        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let factory = create_dxgi_factory4(Arc::clone(&host), Arc::clone(&sink), 0);
        let mut fac_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*factory.vtbl).unknown.query_interface)(
                factory.as_void_ptr(),
                &IID_IDXGI_FACTORY4,
                &mut fac_ptr,
            ),
            S_OK
        );
        let fac_vt = &*(*(fac_ptr as *const IDXGIFactory4)).vtbl;
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: W,
            height: H,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            stereo: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: 2,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let mut sc1_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (fac_vt.create_swap_chain_for_hwnd)(
                fac_ptr,
                queue_ptr,
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc1_ptr,
            ),
            S_OK
        );
        com_release(fac_ptr);
        let mut sc3_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            ((*(*(sc1_ptr as *const IDXGISwapChain3)).vtbl)
                .unknown
                .query_interface)(sc1_ptr, &IID_IDXGI_SWAP_CHAIN3, &mut sc3_ptr),
            S_OK
        );
        com_release(sc1_ptr);
        let sc_vt = &*(*(sc3_ptr as *const IDXGISwapChain3)).vtbl;
        let mut bb0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sc_vt.get_buffer)(sc3_ptr, 0, &IID_ID3D12RESOURCE, &mut bb0),
            S_OK
        );

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: 0,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let rtv_hvt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_cpu = (rtv_hvt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, bb0, std::ptr::null(), rtv_cpu);

        let mut srv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            ),
            S_OK
        );
        let srv_hvt = &*(*(srv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let srv_cpu0 = (srv_hvt.get_cpu_handle)(srv_heap);
        let srv_cpu1 = nyxia_d3d12::types::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_cpu0.ptr + 32,
        };
        let srv_gpu = (srv_hvt.get_gpu_handle)(srv_heap);

        let mut cb_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_res,
            ),
            S_OK
        );
        let cb_vt = &*(*(cb_res as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_res, 0, std::ptr::null(), &mut cb_map), S_OK);
        // tri_vs_6_0 passes cb_color as COLOR0 (location 1) -> tex_sample_ps_6_0 reads TEXCOORD0.xy (location 1).
        // Sample at uv = (0.75, 0.25) -> top-right quadrant -> (200, 100, 50, 255).
        let cb_vals = [0.75f32, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        std::ptr::copy_nonoverlapping(cb_vals.as_ptr() as *const u8, cb_map as *mut u8, 32);
        (cb_vt.unmap)(cb_res, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_res);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: cb_va,
                size_in_bytes: 256,
            },
            srv_cpu0,
        );
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: 3, // TEXTURE2D
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 1,
            structure_byte_stride: 0,
        };
        (dvt.create_shader_resource_view)(dp, tex_res, &srv_desc, srv_cpu1);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(tex_res, 0);
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(tex_up, footprint);
        let src_box = D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: 4,
            bottom: 4,
            back: 1,
        };
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, &src_box);
        let to_srv = D3D12_RESOURCE_BARRIER::transition(
            tex_res,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_srv);

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        let to_rt = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_rt);
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 1, std::ptr::null());
        let clear = [0.0f32, 0.0, 0.0, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_cpu, &clear, 0, std::ptr::null());
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let heaps = [srv_heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, srv_gpu);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let to_present = D3D12_RESOURCE_BARRIER::transition(
            bb0,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PRESENT,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_present);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        assert_eq!((sc_vt.present)(sc3_ptr, 0, 0), S_OK);
        let frame = sink.latest_frame().expect("frame published");
        let off = (32 * (W as usize) + 32) * 4;
        let px = &frame.rgba8[off..off + 4];
        assert!(
            px[0].abs_diff(200) <= 2
                && px[1].abs_diff(100) <= 2
                && px[2].abs_diff(50) <= 2
                && px[3] >= 253,
            "expected sampled texel ~(200,100,50,255) at (32,32), got {px:?}"
        );

        com_release(bb0);
        com_release(sc3_ptr);
        com_release(cb_res);
        com_release(tex_up);
        com_release(tex_res);
        com_release(srv_heap);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "real_dxc_sm6_tex_sample_ps_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_tex_rw_cs_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::types::{
        D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_BOX, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_VISIBILITY_ALL, D3D12_TEXTURE_COPY_LOCATION, D3D12_UNORDERED_ACCESS_VIEW_DESC,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let cs_dxil = include_bytes!("fixtures/tex_rw_cs_6_0.dxil");

    // SAFETY: All COM pointers and descriptors are valid for the duration of the test.
    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                offset_in_descriptors_from_table_start: 1,
            },
        ];
        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                    num_descriptor_ranges: 2,
                    p_descriptor_ranges: ranges.as_ptr(),
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxil.as_ptr() as *const c_void,
                byte_length: cs_dxil.len(),
            },
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            node_mask: 0,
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

        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr),
            S_OK
        );

        let src_desc = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 0);
        let dst_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            4,
            4,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut num_rows = 0u32;
        let mut row_size = 0u64;
        let mut staging_bytes = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &src_desc,
            0,
            1,
            0,
            &mut footprint,
            &mut num_rows,
            &mut row_size,
            &mut staging_bytes,
        );

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut src_tex: *mut c_void = std::ptr::null_mut();
        let mut dst_tex: *mut c_void = std::ptr::null_mut();
        let mut up_buf: *mut c_void = std::ptr::null_mut();
        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &src_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut src_tex,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &dst_desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut dst_tex,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(staging_bytes, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut up_buf,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(staging_bytes, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_buf,
            ),
            S_OK
        );

        let up_vt = &*(*(up_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((up_vt.map)(up_buf, 0, std::ptr::null(), &mut up_map), S_OK);
        let up_slice = std::slice::from_raw_parts_mut(up_map as *mut u8, staging_bytes as usize);
        let row_pitch = footprint.row_pitch as usize;
        for y in 0..4usize {
            for x in 0..4usize {
                let off = footprint.offset as usize + y * row_pitch + x * 4;
                up_slice[off] = (x * 40 + 10) as u8;
                up_slice[off + 1] = (y * 50 + 20) as u8;
                up_slice[off + 2] = 128;
                up_slice[off + 3] = 255;
            }
        }
        (up_vt.unmap)(up_buf, 0, std::ptr::null());

        let mut heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap,
            ),
            S_OK
        );
        let hvt = &*(*(heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cpu0 = (hvt.get_cpu_handle)(heap);
        let cpu1 = nyxia_d3d12::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 32 };
        let gpu0 = (hvt.get_gpu_handle)(heap);
        (dvt.create_shader_resource_view)(
            dp,
            src_tex,
            &D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: 3,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 0,
                num_elements_or_mips: 1,
                structure_byte_stride: 0,
            },
            cpu0,
        );
        (dvt.create_unordered_access_view)(
            dp,
            dst_tex,
            std::ptr::null_mut(),
            &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                view_dimension: 4, // TEXTURE2D
                first_element_or_mip: 0,
                num_elements_or_plane: 0,
                structure_byte_stride: 0,
            },
            cpu1,
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(src_tex, 0);
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(up_buf, footprint);
        let box4 = D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: 4,
            bottom: 4,
            back: 1,
        };
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, &box4);
        let to_srv = D3D12_RESOURCE_BARRIER::transition(
            src_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_srv);

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let heaps = [heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_compute_root_descriptor_table)(cl_ptr, 0, gpu0);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let to_src = D3D12_RESOURCE_BARRIER::transition(
            dst_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_src);
        let rb_dst = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(rb_buf, footprint);
        let rb_src = D3D12_TEXTURE_COPY_LOCATION::subresource(dst_tex, 0);
        (cl_vt.copy_texture_region)(cl_ptr, &rb_dst, 0, 0, 0, &rb_src, &box4);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(rb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_buf, 0, std::ptr::null(), &mut rb_map), S_OK);
        let rb_slice = std::slice::from_raw_parts(rb_map as *const u8, staging_bytes as usize);
        for y in 0..4usize {
            for x in 0..4usize {
                let off = footprint.offset as usize + y * row_pitch + x * 4;
                let exp_r = 255u8.saturating_sub((x * 40 + 10) as u8);
                let exp_g = ((y * 50 + 20) as u8) / 2;
                assert!(
                    rb_slice[off].abs_diff(exp_r) <= 1
                        && rb_slice[off + 1].abs_diff(exp_g) <= 1
                        && rb_slice[off + 2].abs_diff(128) <= 1
                        && rb_slice[off + 3] >= 254,
                    "texel ({x},{y}) mismatch: got {:?}, expected ~[{exp_r},{exp_g},128,255]",
                    &rb_slice[off..off + 4]
                );
            }
        }
        (rb_vt.unmap)(rb_buf, 0, std::ptr::null());

        com_release(rb_buf);
        com_release(up_buf);
        com_release(dst_tex);
        com_release(src_tex);
        com_release(heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("real_dxc_sm6_tex_rw_cs_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm66_heap_cs_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::types::{
        D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_CBV,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_VISIBILITY_ALL,
        D3D12_UNORDERED_ACCESS_VIEW_DESC,
    };
    use nyxia_d3d12::win64_d3d12_serialize_root_signature;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    let cs_dxil = include_bytes!("fixtures/sm66_heap_cs_6_6.dxil");

    // SAFETY: All COM pointers and descriptors are valid for the duration of the test.
    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let root_param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
            u: nyxia_d3d12::types::D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &root_param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let rs_b = &*(rs_blob as *const ID3DBlob);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(rs_blob);

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxil.as_ptr() as *const c_void,
                byte_length: cs_dxil.len(),
            },
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            node_mask: 0,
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

        let q_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr),
            S_OK
        );

        const COUNT: usize = 8;
        const BUF_BYTES: u64 = (COUNT * 4) as u64;
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut cb_buf: *mut c_void = std::ptr::null_mut();
        let mut srv_up: *mut c_void = std::ptr::null_mut();
        let mut srv_buf: *mut c_void = std::ptr::null_mut();
        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_buf,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_up,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_buf,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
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
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_buf,
            ),
            S_OK
        );

        let cb_vt = &*(*(cb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_buf, 0, std::ptr::null(), &mut cb_map), S_OK);
        // HeapIndices: srv=1, uav=3, count=8, pad=0
        let cb_words: [u32; 4] = [1, 3, COUNT as u32, 0];
        std::ptr::copy_nonoverlapping(cb_words.as_ptr() as *const u8, cb_map as *mut u8, 16);
        (cb_vt.unmap)(cb_buf, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_buf);

        let sup_vt = &*(*(srv_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut sup_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (sup_vt.map)(srv_up, 0, std::ptr::null(), &mut sup_map),
            S_OK
        );
        let input_words: [u32; COUNT] = [
            0x1111_0000,
            0x2222_0001,
            0x3333_0002,
            0x4444_0003,
            0x5555_0004,
            0x6666_0005,
            0x7777_0006,
            0x8888_0007,
        ];
        std::ptr::copy_nonoverlapping(
            input_words.as_ptr() as *const u8,
            sup_map as *mut u8,
            BUF_BYTES as usize,
        );
        (sup_vt.unmap)(srv_up, 0, std::ptr::null());

        let mut heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    num_descriptors: 4,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap,
            ),
            S_OK
        );
        let hvt = &*(*(heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let cpu0 = (hvt.get_cpu_handle)(heap);
        let cpu_srv1 = nyxia_d3d12::types::D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 32 };
        let cpu_uav3 = nyxia_d3d12::types::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu0.ptr + 3 * 32,
        };
        (dvt.create_shader_resource_view)(
            dp,
            srv_buf,
            &D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: 0,
                view_dimension: 1, // BUFFER
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 0,
                num_elements_or_mips: COUNT as u32,
                structure_byte_stride: 0,
            },
            cpu_srv1,
        );
        (dvt.create_unordered_access_view)(
            dp,
            uav_buf,
            std::ptr::null_mut(),
            &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: 0,
                view_dimension: 1, // BUFFER
                first_element_or_mip: 0,
                num_elements_or_plane: COUNT as u32,
                structure_byte_stride: 0,
            },
            cpu_uav3,
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, srv_buf, 0, srv_up, 0, BUF_BYTES);
        let to_srv = D3D12_RESOURCE_BARRIER::transition(
            srv_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_srv);

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let heaps = [heap];
        (cl_vt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cl_vt.set_compute_root_constant_buffer_view)(cl_ptr, 0, cb_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let to_src = D3D12_RESOURCE_BARRIER::transition(
            uav_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_src);
        (cl_vt.copy_buffer_region)(cl_ptr, rb_buf, 0, uav_buf, 0, BUF_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(rb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_buf, 0, std::ptr::null(), &mut rb_map), S_OK);
        let out_words = std::slice::from_raw_parts(rb_map as *const u32, COUNT);
        for i in 0..COUNT {
            let expected = input_words[i] ^ 0x5A5A_1234;
            assert_eq!(
                out_words[i], expected,
                "sm66_heap_cs_6_6 output[{i}] mismatch"
            );
        }
        (rb_vt.unmap)(rb_buf, 0, std::ptr::null());

        com_release(rb_buf);
        com_release(uav_buf);
        com_release(srv_buf);
        com_release(srv_up);
        com_release(cb_buf);
        com_release(heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!("real_dxc_sm66_heap_cs_e2e PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn real_dxc_sm6_wave_tgsm_atomic_rs11_e2e() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::root_sig::{
        ID3D12VersionedRootSignatureDeserializer, IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
    };
    use nyxia_d3d12::types::{
        D3D_ROOT_SIGNATURE_VERSION_1_1, D3D_SHADER_MODEL_6_6, D3D12_FEATURE_D3D12_OPTIONS1,
        D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
        D3D12_FEATURE_DATA_D3D12_OPTIONS12, D3D12_FEATURE_DATA_ROOT_SIGNATURE,
        D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_SHADER_MODEL,
        D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER1,
        D3D12_ROOT_PARAMETER1_UNION, D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAG_NONE,
        D3D12_SHADER_VISIBILITY_ALL, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
    };
    use nyxia_d3d12::{
        win64_d3d12_create_versioned_root_signature_deserializer,
        win64_d3d12_serialize_versioned_root_signature,
    };

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));
    let dp = dev.as_void_ptr();

    let cs_bytes = include_bytes!("fixtures/wave_tgsm_atomic_cs_6_0.dxil");

    const COUNT: usize = 64;
    const BUF_BYTES: u64 = (COUNT * 4) as u64;

    unsafe {
        let dvt = &*dev.vtbl;

        // 1. Verify CheckFeatureSupport on live device
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o1).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32,
            ),
            S_OK
        );
        assert_eq!(o1.wave_ops, 0);

        let mut rs_feat = D3D12_FEATURE_DATA_ROOT_SIGNATURE {
            highest_version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_ROOT_SIGNATURE,
                (&raw mut rs_feat).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() as u32,
            ),
            S_OK
        );
        assert_eq!(rs_feat.highest_version, D3D_ROOT_SIGNATURE_VERSION_1_1);

        let mut sm_feat = D3D12_FEATURE_DATA_SHADER_MODEL {
            highest_shader_model: D3D_SHADER_MODEL_6_6,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut sm_feat).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32,
            ),
            S_OK
        );
        assert_eq!(sm_feat.highest_shader_model, D3D_SHADER_MODEL_6_6);

        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o12).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            ),
            S_OK
        );
        assert_eq!(o12.enhanced_barriers_supported, 0);

        // 2. Serialize & Deserialize Root Signature 1.1 (root UAV u0)
        let param = D3D12_ROOT_PARAMETER1 {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
            u: D3D12_ROOT_PARAMETER1_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs11_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    num_parameters: 1,
                    p_parameters: &param,
                    num_static_samplers: 0,
                    p_static_samplers: std::ptr::null(),
                    flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                },
            },
        };
        let mut blob_ptr: *mut c_void = std::ptr::null_mut();
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_versioned_root_signature(&rs11_desc, &mut blob_ptr, &mut err_ptr),
            S_OK
        );
        let blob = blob_ptr as *mut ID3DBlob;
        let blob_data = ((*(*blob).vtbl).get_buffer_pointer)(blob_ptr);
        let blob_len = ((*(*blob).vtbl).get_buffer_size)(blob_ptr);

        let mut deser_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_create_versioned_root_signature_deserializer(
                blob_data,
                blob_len,
                &IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
                &mut deser_ptr,
            ),
            S_OK
        );
        let deser = deser_ptr as *mut ID3D12VersionedRootSignatureDeserializer;
        let mut v11_ptr: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC = std::ptr::null();
        assert_eq!(
            ((*(*deser).vtbl).get_root_signature_desc_at_version)(
                deser_ptr,
                D3D_ROOT_SIGNATURE_VERSION_1_1,
                &mut v11_ptr,
            ),
            S_OK
        );
        assert_eq!((*v11_ptr).u.desc_1_1.num_parameters, 1);

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                blob_data,
                blob_len,
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        com_release(deser_ptr);
        com_release(blob_ptr);

        // 3. Create Compute PSO + Queue + Allocator + List + Fence
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_bytes.as_ptr().cast(),
                byte_length: cs_bytes.len(),
            },
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            node_mask: 0,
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

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qd = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qd, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr),
            S_OK
        );

        // 4. Zero-initialized UAV buffer + upload + readback
        let default_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let upload_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let readback_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let uav_desc =
            D3D12_RESOURCE_DESC::buffer(BUF_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &uav_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_buf,
            ),
            S_OK
        );

        let mut up_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut up_buf,
            ),
            S_OK
        );
        let up_vt = &*(*(up_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((up_vt.map)(up_buf, 0, std::ptr::null(), &mut up_map), S_OK);
        std::ptr::write_bytes(up_map.cast::<u8>(), 0, BUF_BYTES as usize);
        (up_vt.unmap)(up_buf, 0, std::ptr::null());

        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_buf,
            ),
            S_OK
        );

        let uav_vt = &*(*(uav_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_buf);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, uav_buf, 0, up_buf, 0, BUF_BYTES);
        let to_uav = D3D12_RESOURCE_BARRIER::transition(
            uav_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_uav);

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let to_src = D3D12_RESOURCE_BARRIER::transition(
            uav_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &to_src);
        (cl_vt.copy_buffer_region)(cl_ptr, rb_buf, 0, uav_buf, 0, BUF_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        // 5. Verify TGSM, Barrier, Wave intrinsics (for ANY subgroup width), and Buffer Atomics
        let rb_vt = &*(*(rb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_buf, 0, std::ptr::null(), &mut rb_map), S_OK);
        let out = std::slice::from_raw_parts(rb_map as *const u32, COUNT);

        for t in 0..8usize {
            let expected_peer = ((t + 1) & 7) as u32 + 1;
            assert_eq!(out[t], expected_peer, "TGSM peer[{t}] mismatch");
        }
        assert_eq!(out[16], 36, "InterlockedAdd sum 1..=8 mismatch");
        assert_eq!(out[17], 0xFF, "InterlockedOr bitmask mismatch");

        let lane_count = out[18] as usize;
        assert!(
            lane_count >= 4,
            "unexpected subgroup lane_count={lane_count}"
        );
        assert_eq!(out[19], 3, "WaveActiveAllTrue / WaveActiveAnyTrue mismatch");
        assert_eq!(out[36], 0xF, "WaveActiveBitOr mismatch");

        for t in 0..8usize {
            let sg_start = (t / lane_count) * lane_count;
            let sg_end = (sg_start + lane_count).min(8);
            let expected_wave_sum: u32 = (sg_start..sg_end).map(|k| (k + 1) as u32).sum();
            assert_eq!(
                out[8 + t],
                expected_wave_sum,
                "WaveActiveSum[{t}] mismatch (lane_count={lane_count})"
            );
            assert_eq!(
                out[20 + t],
                (sg_start + 10) as u32,
                "WaveReadLaneFirst[{t}] mismatch"
            );
            assert_eq!(
                out[28 + t],
                ((t ^ 1) + 100) as u32,
                "WaveReadLaneAt[{t}] mismatch"
            );
            assert_eq!(
                out[37 + t],
                (t % lane_count) as u32,
                "WaveGetLaneIndex[{t}] mismatch"
            );
        }

        (rb_vt.unmap)(rb_buf, 0, std::ptr::null());

        com_release(rb_buf);
        com_release(up_buf);
        com_release(uav_buf);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "real_dxc_sm6_wave_tgsm_atomic_rs11_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

const I64_E2E_WORD3_TAG: u32 = 0x5A40_0000;
const I64_E2E_WORD3_EXPECTED: u32 = I64_E2E_WORD3_TAG | 0x001F_FFFF;

fn build_e2e_dxil_cs_i64_ops() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW
    bw.enter_subblock(17, 4);
    let ty_void = 0u64;
    let ty_i32 = 1u64;
    let ty_i8 = 2u64;
    let ty_i1 = 3u64;
    let ty_i64 = 4u64;
    let ty_handle = 5u64;
    let ty_raw_i64 = 6u64;
    let ty_d4 = 7u64;
    let ty_main = 8u64;
    let ty_tid = 9u64;
    let ty_ch = 10u64;
    let ty_raw = 11u64;
    let ty_gstore = 12u64;

    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(7, &[64]); // 4: i64
    bw.unabbrev(6, &[]); // 5: handle
    bw.unabbrev(18, &[0, ty_i64, ty_i64, ty_i64, ty_i64, ty_i32]); // 6: rawBufferLoad.i64 ret
    bw.unabbrev(18, &[0, ty_i32, ty_i32, ty_i32, ty_i32]); // 7: { i32, i32, i32, i32 }
    bw.unabbrev(21, &[0, ty_void]); // 8: void()
    bw.unabbrev(21, &[0, ty_i32, ty_i32, ty_i32]); // 9: threadId
    bw.unabbrev(21, &[0, ty_handle, ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]); // 10: createHandle
    bw.unabbrev(
        21,
        &[
            0, ty_raw_i64, ty_i32, ty_handle, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
    ); // 11: rawBufferLoad.i64
    bw.unabbrev(21, &[0, ty_void, ty_i32, ty_i64, ty_d4, ty_i32, ty_i32]); // 12: global_store_dwordx4_with_cache
    bw.end_block();

    // Functions (values 0..5)
    let fn_main = 0u64;
    let fn_tid = 1u64;
    let fn_ch = 2u64;
    let fn_raw = 3u64;
    let fn_gstore = 4u64;
    bw.unabbrev(8, &[ty_main, 0, 0, 0]);
    bw.unabbrev(8, &[ty_tid, 0, 1, 0]);
    bw.unabbrev(8, &[ty_ch, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw, 0, 1, 0]);
    bw.unabbrev(8, &[ty_gstore, 0, 1, 0]);

    // Constants (values 5..)
    const VAL_CROSS: u64 = 0x1234_5678_9ABC_DEF1;
    const VAL_NEG_CROSS: i64 = 0x8000_0001_0000_0002u64 as i64;
    const VAL_NEG_LO_HI_BIT: i64 = 0xFFFF_FFFF_8000_0000u64 as i64;
    const VAL_NEG_LO_MAX_POS: i64 = 0xFFFF_FFFF_7FFF_FFFFu64 as i64;

    bw.enter_subblock(11, 4);
    let mut nc = 5u64;
    let mut push_c = |bw: &mut DxilBitWriter, raw_vbr: u64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[raw_vbr]);
        id
    };

    bw.unabbrev(1, &[ty_i32]);
    let c_i32_0 = push_c(&mut bw, dxil_sign_rot(0));
    let c_i32_1 = push_c(&mut bw, dxil_sign_rot(1));
    let c_i32_4 = push_c(&mut bw, dxil_sign_rot(4));
    let c_i32_8 = push_c(&mut bw, dxil_sign_rot(8));
    let c_i32_16 = push_c(&mut bw, dxil_sign_rot(16));
    let c_op_ch = push_c(&mut bw, dxil_sign_rot(57));
    let c_op_tid = push_c(&mut bw, dxil_sign_rot(93));
    let c_op_raw = push_c(&mut bw, dxil_sign_rot(139));
    let c_word3_tag = push_c(&mut bw, dxil_sign_rot(i64::from(I64_E2E_WORD3_TAG)));
    let c_bits: Vec<u64> = (0u32..21)
        .map(|bit| push_c(&mut bw, dxil_sign_rot(i64::from(1u32 << bit))))
        .collect();

    bw.unabbrev(1, &[ty_i8]);
    let c_i8_srv = push_c(&mut bw, dxil_sign_rot(0));
    let c_i8_mask3 = push_c(&mut bw, dxil_sign_rot(3));

    bw.unabbrev(1, &[ty_i1]);
    let c_i1_false = push_c(&mut bw, dxil_sign_rot(0));

    bw.unabbrev(1, &[ty_i64]);
    let c_i64_0 = push_c(&mut bw, dxil_sign_rot(0));
    let c_i64_1 = push_c(&mut bw, dxil_sign_rot(1));
    let c_i64_13 = push_c(&mut bw, dxil_sign_rot(13));
    let c_i64_32 = push_c(&mut bw, dxil_sign_rot(32));
    let c_i64_63 = push_c(&mut bw, dxil_sign_rot(63));
    let c_i64_neg1 = push_c(&mut bw, dxil_sign_rot(-1));
    let c_i64_neg2 = push_c(&mut bw, dxil_sign_rot(-2));
    let c_i64_lo_max = push_c(&mut bw, dxil_sign_rot(0x0000_0000_FFFF_FFFF));
    let c_i64_hi_one = push_c(&mut bw, dxil_sign_rot(0x0000_0001_0000_0000));
    let c_i64_min = push_c(&mut bw, 1); // i64::MIN in LLVM sign-rotated encoding
    let c_val_cross = push_c(&mut bw, dxil_sign_rot(VAL_CROSS as i64));
    let c_val_cross_shl1 = push_c(&mut bw, dxil_sign_rot(VAL_CROSS.wrapping_shl(1) as i64));
    let c_val_cross_shl13 = push_c(&mut bw, dxil_sign_rot(VAL_CROSS.wrapping_shl(13) as i64));
    let c_val_cross_lshr1 = push_c(&mut bw, dxil_sign_rot(VAL_CROSS.wrapping_shr(1) as i64));
    let c_val_cross_lshr13 = push_c(&mut bw, dxil_sign_rot(VAL_CROSS.wrapping_shr(13) as i64));
    let c_val_neg_cross = push_c(&mut bw, dxil_sign_rot(VAL_NEG_CROSS));
    let c_val_neg_cross_ashr1 = push_c(&mut bw, dxil_sign_rot(VAL_NEG_CROSS >> 1));
    let c_val_neg_cross_ashr13 = push_c(&mut bw, dxil_sign_rot(VAL_NEG_CROSS >> 13));
    let c_val_neg_lo_hi_bit = push_c(&mut bw, dxil_sign_rot(VAL_NEG_LO_HI_BIT));
    let c_val_neg_lo_max_pos = push_c(&mut bw, dxil_sign_rot(VAL_NEG_LO_MAX_POS));

    bw.unabbrev(1, &[ty_d4]);
    let c_undef_d4 = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[fn_main], "main");
    bw.unabbrev_str(1, &[fn_tid], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[fn_ch], "dx.op.createHandle");
    bw.unabbrev_str(1, &[fn_raw], "dx.op.rawBufferLoad.i64");
    bw.unabbrev_str(1, &[fn_gstore], "xbox.global_store_dwordx4_with_cache");
    bw.end_block();

    // METADATA_BLOCK_ID
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "srv0"); // md 0
    bw.unabbrev(2, &[1, c_i32_0]); // md 1: 0
    bw.unabbrev(2, &[1, c_i32_1]); // md 2: 1
    bw.unabbrev(2, &[1, c_i32_4]); // md 3: 4 (numThreads tag)
    bw.unabbrev(2, &[1, c_i32_16]); // md 4: 16 (numThreads.x)
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]); // md 5: (range=0, undef, "srv0", space=0, reg=0, count=1)
    bw.unabbrev(3, &[6]); // md 6: srv list
    bw.unabbrev(3, &[7, 0, 0, 0]); // md 7: dx.resources
    bw.unabbrev(3, &[5, 3, 3]); // md 8: [16, 1, 1]
    bw.unabbrev(3, &[4, 9]); // md 9: props
    bw.unabbrev(3, &[0, 0, 0, 0, 10]); // md 10: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[7]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[10]);
    bw.end_block();

    // FUNCTION_BLOCK_ID for main
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]); // 1 block
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    let tid = nv;
    bw.unabbrev(
        34,
        &[0, 0, rel(fn_tid, nv), rel(c_op_tid, nv), rel(c_i32_0, nv)],
    );
    nv += 1;

    let handle = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_srv, nv),
            rel(c_i32_0, nv),
            rel(c_i32_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;

    // rawBufferLoad.i64(opcode=139, handle, index=0, elemOff=0, mask=3, align=8)
    let loaded = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw, nv),
            rel(c_op_raw, nv),
            rel(handle, nv),
            rel(c_i32_0, nv),
            rel(c_i32_0, nv),
            rel(c_i8_mask3, nv),
            rel(c_i32_8, nv),
        ],
    );
    nv += 1;

    let base = nv;
    bw.unabbrev(26, &[rel(loaded, nv), 0]); // extractvalue srv[0]
    nv += 1;
    let delta = nv;
    bw.unabbrev(26, &[rel(loaded, nv), 1]); // extractvalue srv[1]
    nv += 1;

    let tid_bytes = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_i32_16, nv), 2]); // tid * 16
    nv += 1;
    let tid_bytes_64 = nv;
    bw.unabbrev(3, &[rel(tid_bytes, nv), ty_i64, 1]); // zext i32 -> i64
    nv += 1;

    // addr = (base + delta) + zext(tid * 16) â€” crosses 32-bit carry boundary!
    let addr0 = nv;
    bw.unabbrev(2, &[rel(base, nv), rel(delta, nv), 0]); // add i64
    nv += 1;
    let addr = nv;
    bw.unabbrev(2, &[rel(addr0, nv), rel(tid_bytes_64, nv), 0]); // add i64
    nv += 1;

    // Word 0 & Word 1: carry_sum = 0x0000_0000_FFFF_FFFF + zext(tid + 1)
    let tid_p1 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_i32_1, nv), 0]); // add i32
    nv += 1;
    let tid_p1_64 = nv;
    bw.unabbrev(3, &[rel(tid_p1, nv), ty_i64, 1]); // zext i32 -> i64
    nv += 1;
    let carry_sum = nv;
    bw.unabbrev(2, &[rel(c_i64_lo_max, nv), rel(tid_p1_64, nv), 0]); // add i64
    nv += 1;
    let word0 = nv;
    bw.unabbrev(3, &[rel(carry_sum, nv), ty_i32, 0]); // trunc -> i32 (expect tid)
    nv += 1;
    let carry_hi = nv;
    bw.unabbrev(2, &[rel(carry_sum, nv), rel(c_i64_32, nv), 8]); // lshr 32
    nv += 1;
    let word1 = nv;
    bw.unabbrev(3, &[rel(carry_hi, nv), ty_i32, 0]); // trunc -> i32 (expect 1)
    nv += 1;

    // Word 2: ((0x1_0000_0000 - 1) & lshr(ashr(i64::MIN, 32), 32)) ^ shl(1, 0) == 0xFFFF_FFFE
    let borrow_diff = nv;
    bw.unabbrev(2, &[rel(c_i64_hi_one, nv), rel(c_i64_1, nv), 1]); // sub i64
    nv += 1;
    let neg_sign = nv;
    bw.unabbrev(2, &[rel(c_i64_min, nv), rel(c_i64_32, nv), 9]); // ashr 32
    nv += 1;
    let neg_hi = nv;
    bw.unabbrev(2, &[rel(neg_sign, nv), rel(c_i64_32, nv), 8]); // lshr 32
    nv += 1;
    let masked = nv;
    bw.unabbrev(2, &[rel(borrow_diff, nv), rel(neg_hi, nv), 10]); // and i64
    nv += 1;
    let shl0 = nv;
    bw.unabbrev(2, &[rel(c_i64_1, nv), rel(c_i64_0, nv), 7]); // shl 0
    nv += 1;
    let xored = nv;
    bw.unabbrev(2, &[rel(masked, nv), rel(shl0, nv), 12]); // xor i64
    nv += 1;
    let word2 = nv;
    bw.unabbrev(3, &[rel(xored, nv), ty_i32, 0]); // trunc -> i32 (expect 0xFFFF_FFFE)
    nv += 1;

    // Word 3: 21-bit semantic check mask OR'd with WORD3_TAG (expect 0x5A5F_FFFF).
    let emit_binop = |bw: &mut DxilBitWriter, nv: &mut u64, lhs: u64, rhs: u64, op: u64| -> u64 {
        let id = *nv;
        bw.unabbrev(2, &[rel(lhs, id), rel(rhs, id), op]);
        *nv += 1;
        id
    };
    let emit_cmp = |bw: &mut DxilBitWriter, nv: &mut u64, lhs: u64, rhs: u64, pred: u64| -> u64 {
        let id = *nv;
        bw.unabbrev(28, &[rel(lhs, id), rel(rhs, id), pred]);
        *nv += 1;
        id
    };
    let mut accum = c_word3_tag;
    let acc_flag = |bw: &mut DxilBitWriter,
                    nv: &mut u64,
                    acc: &mut u64,
                    cond: u64,
                    bit_idx: usize,
                    expect_true: bool| {
        let (t_val, f_val) = if expect_true {
            (c_bits[bit_idx], c_i32_0)
        } else {
            (c_i32_0, c_bits[bit_idx])
        };
        let sel = *nv;
        bw.unabbrev(29, &[rel(t_val, sel), rel(f_val, sel), rel(cond, sel)]);
        *nv += 1;
        let next_acc = *nv;
        bw.unabbrev(2, &[rel(*acc, next_acc), rel(sel, next_acc), 11]); // or i32
        *nv += 1;
        *acc = next_acc;
    };

    // Signed & unsigned icmp predicates (including equal-hi/different-lo tie-breaks).
    let c0 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_0, 40); // slt: -1 <s 0 (true)
    acc_flag(&mut bw, &mut nv, &mut accum, c0, 0, true);
    let c1 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_neg2, 38); // sgt: -1 >s -2 (true)
    acc_flag(&mut bw, &mut nv, &mut accum, c1, 1, true);
    let c2 = emit_cmp(&mut bw, &mut nv, c_i64_neg2, c_i64_neg2, 39); // sge: -2 >=s -2 (true)
    acc_flag(&mut bw, &mut nv, &mut accum, c2, 2, true);
    let c3 = emit_cmp(&mut bw, &mut nv, c_i64_neg2, c_i64_neg1, 41); // sle: -2 <=s -1 (true)
    acc_flag(&mut bw, &mut nv, &mut accum, c3, 3, true);
    let c4 = emit_cmp(
        &mut bw,
        &mut nv,
        c_val_neg_lo_hi_bit,
        c_val_neg_lo_max_pos,
        38,
    ); // sgt: unsigned lo
    acc_flag(&mut bw, &mut nv, &mut accum, c4, 4, true);
    let c5 = emit_cmp(&mut bw, &mut nv, c_i64_lo_max, c_i64_hi_one, 36); // ult: hi-word compare
    acc_flag(&mut bw, &mut nv, &mut accum, c5, 5, true);
    let c6 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_0, 34); // ugt: u64::MAX >u 0
    acc_flag(&mut bw, &mut nv, &mut accum, c6, 6, true);
    let c7 = emit_cmp(&mut bw, &mut nv, c_val_cross, c_val_cross, 32); // eq: identical
    acc_flag(&mut bw, &mut nv, &mut accum, c7, 7, true);
    let c8 = emit_cmp(&mut bw, &mut nv, c_i64_neg2, c_i64_neg1, 33); // ne: different lo
    acc_flag(&mut bw, &mut nv, &mut accum, c8, 8, true);

    // <32 cross-word shifts and shift-63 ashr sign-fill.
    let s_shl1 = emit_binop(&mut bw, &mut nv, c_val_cross, c_i64_1, 7);
    let c9 = emit_cmp(&mut bw, &mut nv, s_shl1, c_val_cross_shl1, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c9, 9, true);
    let s_shl13 = emit_binop(&mut bw, &mut nv, c_val_cross, c_i64_13, 7);
    let c10 = emit_cmp(&mut bw, &mut nv, s_shl13, c_val_cross_shl13, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c10, 10, true);
    let s_lshr1 = emit_binop(&mut bw, &mut nv, c_val_cross, c_i64_1, 8);
    let c11 = emit_cmp(&mut bw, &mut nv, s_lshr1, c_val_cross_lshr1, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c11, 11, true);
    let s_lshr13 = emit_binop(&mut bw, &mut nv, c_val_cross, c_i64_13, 8);
    let c12 = emit_cmp(&mut bw, &mut nv, s_lshr13, c_val_cross_lshr13, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c12, 12, true);
    let s_ashr1 = emit_binop(&mut bw, &mut nv, c_val_neg_cross, c_i64_1, 9);
    let c13 = emit_cmp(&mut bw, &mut nv, s_ashr1, c_val_neg_cross_ashr1, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c13, 13, true);
    let s_ashr13 = emit_binop(&mut bw, &mut nv, c_val_neg_cross, c_i64_13, 9);
    let c14 = emit_cmp(&mut bw, &mut nv, s_ashr13, c_val_neg_cross_ashr13, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c14, 14, true);
    let s_ashr63_neg = emit_binop(&mut bw, &mut nv, c_val_neg_cross, c_i64_63, 9);
    let c15 = emit_cmp(&mut bw, &mut nv, s_ashr63_neg, c_i64_neg1, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c15, 15, true);
    let s_ashr63_pos = emit_binop(&mut bw, &mut nv, c_val_cross, c_i64_63, 9);
    let c16 = emit_cmp(&mut bw, &mut nv, s_ashr63_pos, c_i64_0, 32);
    acc_flag(&mut bw, &mut nv, &mut accum, c16, 16, true);

    // Negated checks (must evaluate false).
    let c17 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_neg2, 32); // eq: false (diff lo)
    acc_flag(&mut bw, &mut nv, &mut accum, c17, 17, false);
    let c18 = emit_cmp(&mut bw, &mut nv, c_val_cross, c_val_cross, 33); // ne: false (equal)
    acc_flag(&mut bw, &mut nv, &mut accum, c18, 18, false);
    let c19 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_neg2, 40); // slt: false (equal-hi)
    acc_flag(&mut bw, &mut nv, &mut accum, c19, 19, false);
    let c20 = emit_cmp(&mut bw, &mut nv, c_i64_neg1, c_i64_0, 36); // ult: false (u64::MAX !< 0)
    acc_flag(&mut bw, &mut nv, &mut accum, c20, 20, false);

    let word3 = accum;

    let agg0 = nv;
    bw.unabbrev(27, &[rel(c_undef_d4, nv), rel(word0, nv), 0]);
    nv += 1;
    let agg1 = nv;
    bw.unabbrev(27, &[rel(agg0, nv), rel(word1, nv), 1]);
    nv += 1;
    let agg2 = nv;
    bw.unabbrev(27, &[rel(agg1, nv), rel(word2, nv), 2]);
    nv += 1;
    let agg3 = nv;
    bw.unabbrev(27, &[rel(agg2, nv), rel(word3, nv), 3]);
    nv += 1;

    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_gstore, nv),
            rel(c_i32_0, nv),
            rel(addr, nv),
            rel(agg3, nv),
            rel(c_i32_0, nv),
            rel(c_i32_0, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_sm6_i64_ops_global_store_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 16;
    const SRV_BYTES: u64 = 16; // 2 * u64
    const UAV_BYTES: u64 = (LANES as u64) * 16; // 16 * dwordx4

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        // Choose a carry_delta that always forces a low-to-high 32-bit carry
        // when added to base = uav_va.wrapping_sub(carry_delta), for any uav_va.
        let uav_va_lo = uav_va as u32;
        let carry_delta = if uav_va_lo != u32::MAX {
            u64::from(uav_va_lo) + 1
        } else {
            0
        };
        let base_va = uav_va.wrapping_sub(carry_delta);
        assert_eq!(base_va.wrapping_add(carry_delta), uav_va);
        if uav_va_lo != u32::MAX {
            assert_eq!(base_va as u32, u32::MAX);
            assert!(
                (base_va as u32).checked_add(carry_delta as u32).is_none(),
                "carry_delta must force a 32-bit carry boundary"
            );
        }

        let up_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        let init_vals = [base_va, carry_delta];
        std::ptr::copy_nonoverlapping(
            init_vals.as_ptr() as *const u8,
            up_map as *mut u8,
            SRV_BYTES as usize,
        );
        (up_vt.unmap)(upload_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            }],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = build_e2e_dxil_cs_i64_ops();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, upload_ptr, 0, SRV_BYTES);
        let b_prep = [
            D3D12_RESOURCE_BARRIER::transition(
                srv_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                uav_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (cl_vt.resource_barrier)(cl_ptr, b_prep.len() as u32, b_prep.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 0, srv_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, UAV_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES * 4];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        for lane in 0..LANES {
            let expected = [lane as u32, 1u32, 0xFFFF_FFFEu32, I64_E2E_WORD3_EXPECTED];
            assert_eq!(
                &got[lane * 4..lane * 4 + 4],
                &expected,
                "lane {lane} i64 ops global_store readback mismatch"
            );
        }

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(srv_ptr);
        com_release(upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "dxil_sm6_i64_ops_global_store_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn build_e2e_dxil_cs_alloca_pun_global_load() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW
    bw.enter_subblock(17, 4);
    let ty_void = 0u64;
    let ty_i32 = 1u64;
    let ty_i8 = 2u64;
    let ty_i1 = 3u64;
    let ty_i64 = 4u64;
    let ty_f32 = 5u64;
    let ty_handle = 6u64;
    let ty_arr_f4 = 7u64;
    let ty_ptr_i32 = 8u64;
    let ty_raw_i64 = 9u64;
    let ty_x3 = 10u64;
    let ty_x4 = 11u64;
    let ty_main = 12u64;
    let ty_tid = 13u64;
    let ty_ch = 14u64;
    let ty_raw_ld = 15u64;
    let ty_gl3 = 16u64;
    let ty_gl4 = 17u64;
    let ty_bin_f32 = 18u64;
    let ty_atomic = 19u64;
    let ty_raw_st = 20u64;

    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(7, &[64]); // 4: i64
    bw.unabbrev(3, &[]); // 5: float
    bw.unabbrev(6, &[]); // 6: handle
    bw.unabbrev(11, &[4, ty_f32]); // 7: [4 x float]
    bw.unabbrev(8, &[ty_i32]); // 8: i32*
    bw.unabbrev(18, &[0, ty_i64, ty_i64, ty_i64, ty_i64, ty_i32]); // 9: rawBufferLoad.i64 ret
    bw.unabbrev(18, &[0, ty_i32, ty_i32, ty_i32]); // 10: { i32, i32, i32 }
    bw.unabbrev(18, &[0, ty_i32, ty_i32, ty_i32, ty_i32]); // 11: { i32, i32, i32, i32 }
    bw.unabbrev(21, &[0, ty_void]); // 12: void()
    bw.unabbrev(21, &[0, ty_i32, ty_i32, ty_i32]); // 13: threadId
    bw.unabbrev(21, &[0, ty_handle, ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]); // 14: createHandle
    bw.unabbrev(
        21,
        &[
            0, ty_raw_i64, ty_i32, ty_handle, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
    ); // 15: rawBufferLoad.i64
    bw.unabbrev(21, &[0, ty_x3, ty_i32, ty_i64, ty_i32, ty_i32]); // 16: global_load_dwordx3
    bw.unabbrev(21, &[0, ty_x4, ty_i32, ty_i64, ty_i32, ty_i32]); // 17: global_load_dwordx4
    bw.unabbrev(21, &[0, ty_f32, ty_i32, ty_f32, ty_f32]); // 18: dx.op.binary.f32
    bw.unabbrev(
        21,
        &[
            0, ty_i32, ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32,
        ],
    ); // 19: dx.op.atomicBinOp.i32
    bw.unabbrev(
        21,
        &[
            0, ty_void, ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8,
            ty_i32,
        ],
    ); // 20: dx.op.rawBufferStore.i32
    bw.end_block();

    // Functions (values 0..9)
    let fn_main = 0u64;
    let fn_tid = 1u64;
    let fn_ch = 2u64;
    let fn_raw_ld = 3u64;
    let fn_gl3 = 4u64;
    let fn_gl4 = 5u64;
    let fn_bin_f32 = 6u64;
    let fn_atomic = 7u64;
    let fn_raw_st = 8u64;
    bw.unabbrev(8, &[ty_main, 0, 0, 0]);
    bw.unabbrev(8, &[ty_tid, 0, 1, 0]);
    bw.unabbrev(8, &[ty_ch, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw_ld, 0, 1, 0]);
    bw.unabbrev(8, &[ty_gl3, 0, 1, 0]);
    bw.unabbrev(8, &[ty_gl4, 0, 1, 0]);
    bw.unabbrev(8, &[ty_bin_f32, 0, 1, 0]);
    bw.unabbrev(8, &[ty_atomic, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw_st, 0, 1, 0]);

    // Constants (values 9..)
    bw.enter_subblock(11, 4);
    let mut nc = 9u64;
    let mut push_c = |bw: &mut DxilBitWriter, raw_vbr: u64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[raw_vbr]);
        id
    };

    bw.unabbrev(1, &[ty_i32]);
    let c_0 = push_c(&mut bw, dxil_sign_rot(0));
    let c_1 = push_c(&mut bw, dxil_sign_rot(1));
    let c_2 = push_c(&mut bw, dxil_sign_rot(2));
    let c_3 = push_c(&mut bw, dxil_sign_rot(3));
    let c_4 = push_c(&mut bw, dxil_sign_rot(4));
    let c_8 = push_c(&mut bw, dxil_sign_rot(8));
    let c_11 = push_c(&mut bw, dxil_sign_rot(11));
    let c_16 = push_c(&mut bw, dxil_sign_rot(16));
    let c_28 = push_c(&mut bw, dxil_sign_rot(28));
    let c_32 = push_c(&mut bw, dxil_sign_rot(32));
    let c_36 = push_c(&mut bw, dxil_sign_rot(36));
    let c_48 = push_c(&mut bw, dxil_sign_rot(48));
    let c_counter_off = push_c(&mut bw, dxil_sign_rot(16 * 48));
    let c_op_fmax = push_c(&mut bw, dxil_sign_rot(35));
    let c_op_fmin = push_c(&mut bw, dxil_sign_rot(36));
    let c_op_ch = push_c(&mut bw, dxil_sign_rot(57));
    let c_op_atomic = push_c(&mut bw, dxil_sign_rot(78));
    let c_op_tid = push_c(&mut bw, dxil_sign_rot(93));
    let c_op_raw_ld = push_c(&mut bw, dxil_sign_rot(139));
    let c_op_raw_st = push_c(&mut bw, dxil_sign_rot(140));

    bw.unabbrev(1, &[ty_i8]);
    let c_i8_srv = push_c(&mut bw, dxil_sign_rot(0));
    let c_i8_uav = push_c(&mut bw, dxil_sign_rot(1));
    let c_i8_mask1 = push_c(&mut bw, dxil_sign_rot(1));
    let c_i8_mask3 = push_c(&mut bw, dxil_sign_rot(3));
    let c_i8_mask7 = push_c(&mut bw, dxil_sign_rot(7));
    let c_i8_mask15 = push_c(&mut bw, dxil_sign_rot(15));

    bw.unabbrev(1, &[ty_i1]);
    let c_i1_false = push_c(&mut bw, dxil_sign_rot(0));

    bw.unabbrev(1, &[ty_i64]);
    let c_i64_16 = push_c(&mut bw, dxil_sign_rot(16));
    drop(push_c);

    bw.unabbrev(1, &[ty_i32]);
    let c_undef_i32 = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[fn_main], "main");
    bw.unabbrev_str(1, &[fn_tid], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[fn_ch], "dx.op.createHandle");
    bw.unabbrev_str(1, &[fn_raw_ld], "dx.op.rawBufferLoad.i64");
    bw.unabbrev_str(1, &[fn_gl3], "xbox.global_load_dwordx3_with_cache");
    bw.unabbrev_str(1, &[fn_gl4], "xbox.global_load_dwordx4_with_cache");
    bw.unabbrev_str(1, &[fn_bin_f32], "dx.op.binary.f32");
    bw.unabbrev_str(1, &[fn_atomic], "dx.op.atomicBinOp.i32");
    bw.unabbrev_str(1, &[fn_raw_st], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "t0"); // md 0
    bw.unabbrev_str(1, &[], "u0"); // md 1
    bw.unabbrev(2, &[1, c_0]); // md 2: 0
    bw.unabbrev(2, &[1, c_1]); // md 3: 1
    bw.unabbrev(2, &[1, c_4]); // md 4: 4 (numThreads tag)
    bw.unabbrev(2, &[1, c_16]); // md 5: 16 (numThreads.x)
    bw.unabbrev(2, &[1, c_11]); // md 6: 11 (RawBuffer)
    bw.unabbrev(3, &[3, 0, 1, 3, 3, 4, 7]); // md 7: t0
    bw.unabbrev(3, &[3, 0, 2, 3, 3, 4, 7]); // md 8: u0
    bw.unabbrev(3, &[8]); // md 9: srv list
    bw.unabbrev(3, &[9]); // md 10: uav list
    bw.unabbrev(3, &[10, 11, 0, 0]); // md 11: dx.resources
    bw.unabbrev(3, &[6, 4, 4]); // md 12: [16, 1, 1]
    bw.unabbrev(3, &[5, 13]); // md 13: props
    bw.unabbrev(3, &[0, 0, 0, 0, 14]); // md 14: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[11]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[14]);
    bw.end_block();

    // FUNCTION_BLOCK_ID for main
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]); // 1 block
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    let tid = nv;
    bw.unabbrev(
        34,
        &[0, 0, rel(fn_tid, nv), rel(c_op_tid, nv), rel(c_0, nv)],
    );
    nv += 1;
    let h_srv = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_srv, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let raw_ld = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_ld, nv),
            rel(c_op_raw_ld, nv),
            rel(h_srv, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i8_mask3, nv),
            rel(c_8, nv),
        ],
    );
    nv += 1;
    let base_va = nv;
    bw.unabbrev(26, &[rel(raw_ld, nv), 0]);
    nv += 1;
    let carry_delta = nv;
    bw.unabbrev(26, &[rel(raw_ld, nv), 1]);
    nv += 1;
    let src_va_4 = nv;
    bw.unabbrev(2, &[rel(base_va, nv), rel(carry_delta, nv), 0]); // add i64
    nv += 1;
    let src_va_3 = nv;
    bw.unabbrev(2, &[rel(src_va_4, nv), rel(c_i64_16, nv), 0]); // add i64
    nv += 1;

    let x4 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_gl4, nv),
            rel(c_0, nv),
            rel(src_va_4, nv),
            rel(c_0, nv),
            rel(c_0, nv),
        ],
    );
    nv += 1;
    let x3 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_gl3, nv),
            rel(c_0, nv),
            rel(src_va_3, nv),
            rel(c_0, nv),
            rel(c_0, nv),
        ],
    );
    nv += 1;

    // alloca [4 x float], count = absolute value ID c_1, explicit_type = 0x40
    let buf = nv;
    bw.unabbrev(19, &[ty_arr_f4, ty_i32, c_1, 0x40]);
    nv += 1;

    // Dynamic indices derived from threadId (runtime SSA evaluating to 2 and 3).
    let zero_dyn = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_0, nv), 10]); // and i32 tid, 0
    nv += 1;
    let dyn2 = nv;
    bw.unabbrev(2, &[rel(zero_dyn, nv), rel(c_2, nv), 11]); // or i32 0, 2
    nv += 1;
    let dyn3 = nv;
    bw.unabbrev(2, &[rel(zero_dyn, nv), rel(c_3, nv), 11]); // or i32 0, 3
    nv += 1;

    let idx_vals = [c_0, c_1, dyn2, dyn3];
    let mut loaded_f = [0u64; 4];
    let mut punned_i = [0u64; 4];
    for i in 0..4usize {
        let w = nv;
        bw.unabbrev(26, &[rel(x4, nv), i as u64]);
        nv += 1;
        let pf = nv;
        bw.unabbrev(
            43,
            &[
                0,
                ty_arr_f4,
                rel(buf, nv),
                rel(c_0, nv),
                rel(idx_vals[i], nv),
            ],
        );
        nv += 1;
        let pi = nv;
        bw.unabbrev(3, &[rel(pf, nv), ty_ptr_i32, 11]); // bitcast float* -> i32*
        nv += 1;
        bw.unabbrev(44, &[rel(pi, nv), rel(w, nv), 0, 0]); // store i32
        let lf = nv;
        bw.unabbrev(20, &[rel(pf, nv), ty_f32, 0, 0]); // load float
        nv += 1;
        loaded_f[i] = lf;
        let bi = nv;
        bw.unabbrev(3, &[rel(lf, nv), ty_i32, 11]); // bitcast float -> i32
        nv += 1;
        punned_i[i] = bi;
    }

    let min01 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmin, nv),
            rel(loaded_f[0], nv),
            rel(loaded_f[1], nv),
        ],
    );
    nv += 1;
    let min23 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmin, nv),
            rel(loaded_f[2], nv),
            rel(loaded_f[3], nv),
        ],
    );
    nv += 1;
    let fmin_all = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmin, nv),
            rel(min01, nv),
            rel(min23, nv),
        ],
    );
    nv += 1;
    let max01 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmax, nv),
            rel(loaded_f[0], nv),
            rel(loaded_f[1], nv),
        ],
    );
    nv += 1;
    let max23 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmax, nv),
            rel(loaded_f[2], nv),
            rel(loaded_f[3], nv),
        ],
    );
    nv += 1;
    let fmax_all = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_bin_f32, nv),
            rel(c_op_fmax, nv),
            rel(max01, nv),
            rel(max23, nv),
        ],
    );
    nv += 1;

    let min_bits = nv;
    bw.unabbrev(3, &[rel(fmin_all, nv), ty_i32, 11]);
    nv += 1;
    let max_bits = nv;
    bw.unabbrev(3, &[rel(fmax_all, nv), ty_i32, 11]);
    nv += 1;

    let ticket = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_atomic, nv),
            rel(c_op_atomic, nv),
            rel(h_uav, nv),
            rel(c_0, nv), // Add
            rel(c_counter_off, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_1, nv),
        ],
    );
    nv += 1;

    let e0 = nv;
    bw.unabbrev(26, &[rel(x3, nv), 0]);
    nv += 1;
    let e1 = nv;
    bw.unabbrev(26, &[rel(x3, nv), 1]);
    nv += 1;
    let e2 = nv;
    bw.unabbrev(26, &[rel(x3, nv), 2]);
    nv += 1;

    let lane_base = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_48, nv), 2]); // mul i32 tid, 48
    nv += 1;
    let off_16 = nv;
    bw.unabbrev(2, &[rel(lane_base, nv), rel(c_16, nv), 0]);
    nv += 1;
    let off_28 = nv;
    bw.unabbrev(2, &[rel(lane_base, nv), rel(c_28, nv), 0]);
    nv += 1;
    let off_32 = nv;
    bw.unabbrev(2, &[rel(lane_base, nv), rel(c_32, nv), 0]);
    nv += 1;
    let off_36 = nv;
    bw.unabbrev(2, &[rel(lane_base, nv), rel(c_36, nv), 0]);
    nv += 1;

    // mask 15: 4 punned dwords
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(lane_base, nv),
            rel(c_undef_i32, nv),
            rel(punned_i[0], nv),
            rel(punned_i[1], nv),
            rel(punned_i[2], nv),
            rel(punned_i[3], nv),
            rel(c_i8_mask15, nv),
            rel(c_4, nv),
        ],
    );
    // mask 7: 3 dwords from dwordx3
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(off_16, nv),
            rel(c_0, nv),
            rel(e0, nv),
            rel(e1, nv),
            rel(e2, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask7, nv),
            rel(c_4, nv),
        ],
    );
    // mask 1: FMin bits, FMax bits, atomic ticket
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(off_28, nv),
            rel(c_undef_i32, nv),
            rel(min_bits, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask1, nv),
            rel(c_4, nv),
        ],
    );
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(off_32, nv),
            rel(c_undef_i32, nv),
            rel(max_bits, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask1, nv),
            rel(c_4, nv),
        ],
    );
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(off_36, nv),
            rel(c_undef_i32, nv),
            rel(ticket, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask1, nv),
            rel(c_4, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_sm6_alloca_pun_global_load_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 16;
    const LANE_STRIDE_WORDS: usize = 12; // 48 bytes
    const COUNTER_WORD: usize = LANES * LANE_STRIDE_WORDS;
    const SRV_BYTES: u64 = 64; // [base_va: u64, carry_delta: u64, 7 * f32, pad]
    const UAV_WORDS: usize = COUNTER_WORD + 4;
    const UAV_BYTES: u64 = (UAV_WORDS * 4) as u64;
    const SRC_FLOATS: [f32; 7] = [-3.25, 1.5, 4.75, -0.5, 2.0, -7.125, 9.5];
    const EXPECT_FMIN: f32 = -3.25;
    const EXPECT_FMAX: f32 = 4.75;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut upload_srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut upload_uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);
        let src_va = srv_va.wrapping_add(16);

        // Choose carry_delta dynamically so base_va + carry_delta crosses a 32-bit carry
        // boundary for any src_va on any Vulkan driver.
        let src_va_lo = src_va as u32;
        let carry_delta = if src_va_lo != u32::MAX {
            u64::from(src_va_lo) + 1
        } else {
            0
        };
        let base_va = src_va.wrapping_sub(carry_delta);
        assert_eq!(base_va.wrapping_add(carry_delta), src_va);
        if src_va_lo != u32::MAX {
            assert_eq!(base_va as u32, u32::MAX);
            assert!(
                (base_va as u32).checked_add(carry_delta as u32).is_none(),
                "carry_delta must force a 32-bit carry boundary"
            );
        }

        let up_srv_vt = &*(*(upload_srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_srv_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_srv_vt.map)(upload_srv_ptr, 0, std::ptr::null(), &mut up_srv_map),
            S_OK
        );
        let mut srv_init = [0u8; SRV_BYTES as usize];
        srv_init[0..8].copy_from_slice(&base_va.to_le_bytes());
        srv_init[8..16].copy_from_slice(&carry_delta.to_le_bytes());
        for (i, &f) in SRC_FLOATS.iter().enumerate() {
            srv_init[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        std::ptr::copy_nonoverlapping(srv_init.as_ptr(), up_srv_map as *mut u8, srv_init.len());
        (up_srv_vt.unmap)(upload_srv_ptr, 0, std::ptr::null());

        let up_uav_vt = &*(*(upload_uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_uav_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_uav_vt.map)(upload_uav_ptr, 0, std::ptr::null(), &mut up_uav_map),
            S_OK
        );
        std::ptr::write_bytes(up_uav_map as *mut u8, 0, UAV_BYTES as usize);
        (up_uav_vt.unmap)(upload_uav_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = build_e2e_dxil_cs_alloca_pun_global_load();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, upload_srv_ptr, 0, SRV_BYTES);
        (cl_vt.copy_buffer_region)(cl_ptr, uav_ptr, 0, upload_uav_ptr, 0, UAV_BYTES);
        let b_prep = [
            D3D12_RESOURCE_BARRIER::transition(
                srv_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                uav_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (cl_vt.resource_barrier)(cl_ptr, b_prep.len() as u32, b_prep.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 0, srv_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, UAV_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = vec![0u32; UAV_WORDS];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let mut tickets = [false; LANES];
        for lane in 0..LANES {
            let base = lane * LANE_STRIDE_WORDS;
            let expected_x4: [u32; 4] = [
                SRC_FLOATS[0].to_bits(),
                SRC_FLOATS[1].to_bits(),
                SRC_FLOATS[2].to_bits(),
                SRC_FLOATS[3].to_bits(),
            ];
            let expected_x3: [u32; 3] = [
                SRC_FLOATS[4].to_bits(),
                SRC_FLOATS[5].to_bits(),
                SRC_FLOATS[6].to_bits(),
            ];
            assert_eq!(
                &got[base..base + 4],
                &expected_x4,
                "lane {lane} mask 15 punned dwordx4 mismatch"
            );
            assert_eq!(
                &got[base + 4..base + 7],
                &expected_x3,
                "lane {lane} mask 7 dwordx3 mismatch"
            );
            assert_eq!(
                got[base + 7],
                EXPECT_FMIN.to_bits(),
                "lane {lane} FMin bits mismatch"
            );
            assert_eq!(
                got[base + 8],
                EXPECT_FMAX.to_bits(),
                "lane {lane} FMax bits mismatch"
            );
            let ticket = got[base + 9] as usize;
            assert!(
                ticket < LANES,
                "lane {lane} atomic ticket {ticket} out of range"
            );
            assert!(
                !tickets[ticket],
                "duplicate atomic ticket {ticket} on lane {lane}"
            );
            tickets[ticket] = true;
        }
        assert!(
            tickets.iter().all(|&t| t),
            "atomic tickets must form permutation 0..LANES"
        );
        assert_eq!(
            got[COUNTER_WORD], LANES as u32,
            "final atomic counter must equal LANES"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(srv_ptr);
        com_release(upload_uav_ptr);
        com_release(upload_srv_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "dxil_sm6_alloca_pun_global_load_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn build_e2e_dxil_cs_nested_do_while_header_if() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW
    bw.enter_subblock(17, 4);
    let ty_void = 0u64;
    let ty_i32 = 1u64;
    let ty_i8 = 2u64;
    let ty_i1 = 3u64;
    let ty_i64 = 4u64;
    let ty_handle = 5u64;
    let ty_arr_i4 = 6u64;
    let ty_raw_i64 = 7u64;
    let ty_x4 = 8u64;
    let ty_main = 9u64;
    let ty_tid = 10u64;
    let ty_ch = 11u64;
    let ty_raw_ld = 12u64;
    let ty_gl4 = 13u64;
    let ty_raw_st = 14u64;

    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(7, &[64]); // 4: i64
    bw.unabbrev(6, &[]); // 5: handle
    bw.unabbrev(11, &[4, ty_i32]); // 6: [4 x i32]
    bw.unabbrev(18, &[0, ty_i64, ty_i64, ty_i64, ty_i64, ty_i32]); // 7: rawBufferLoad.i64 ret
    bw.unabbrev(18, &[0, ty_i32, ty_i32, ty_i32, ty_i32]); // 8: { i32, i32, i32, i32 }
    bw.unabbrev(21, &[0, ty_void]); // 9: void()
    bw.unabbrev(21, &[0, ty_i32, ty_i32, ty_i32]); // 10: threadId
    bw.unabbrev(21, &[0, ty_handle, ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]); // 11: createHandle
    bw.unabbrev(
        21,
        &[
            0, ty_raw_i64, ty_i32, ty_handle, ty_i32, ty_i32, ty_i8, ty_i32,
        ],
    ); // 12: rawBufferLoad.i64
    bw.unabbrev(21, &[0, ty_x4, ty_i32, ty_i64, ty_i32, ty_i32]); // 13: global_load_dwordx4
    bw.unabbrev(
        21,
        &[
            0, ty_void, ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8,
            ty_i32,
        ],
    ); // 14: rawBufferStore.i32
    bw.end_block();

    // Functions (values 0..6)
    let fn_main = 0u64;
    let fn_tid = 1u64;
    let fn_ch = 2u64;
    let fn_raw_ld = 3u64;
    let fn_gl4 = 4u64;
    let fn_raw_st = 5u64;
    bw.unabbrev(8, &[ty_main, 0, 0, 0]);
    bw.unabbrev(8, &[ty_tid, 0, 1, 0]);
    bw.unabbrev(8, &[ty_ch, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw_ld, 0, 1, 0]);
    bw.unabbrev(8, &[ty_gl4, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw_st, 0, 1, 0]);

    // Constants (values 6..)
    bw.enter_subblock(11, 4);
    let mut nc = 6u64;
    let mut push_c = |bw: &mut DxilBitWriter, raw_vbr: u64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[raw_vbr]);
        id
    };

    bw.unabbrev(1, &[ty_i32]);
    let c_0 = push_c(&mut bw, dxil_sign_rot(0));
    let c_1 = push_c(&mut bw, dxil_sign_rot(1));
    let c_2 = push_c(&mut bw, dxil_sign_rot(2));
    let c_3 = push_c(&mut bw, dxil_sign_rot(3));
    let c_4 = push_c(&mut bw, dxil_sign_rot(4));
    let c_8 = push_c(&mut bw, dxil_sign_rot(8));
    let c_100 = push_c(&mut bw, dxil_sign_rot(100));
    let c_200 = push_c(&mut bw, dxil_sign_rot(200));
    let c_op_ch = push_c(&mut bw, dxil_sign_rot(57));
    let c_op_tid = push_c(&mut bw, dxil_sign_rot(93));
    let c_op_raw_ld = push_c(&mut bw, dxil_sign_rot(139));
    let c_op_raw_st = push_c(&mut bw, dxil_sign_rot(140));

    bw.unabbrev(1, &[ty_i8]);
    let c_i8_srv = push_c(&mut bw, dxil_sign_rot(0));
    let c_i8_uav = push_c(&mut bw, dxil_sign_rot(1));
    let c_i8_mask1 = push_c(&mut bw, dxil_sign_rot(1));

    bw.unabbrev(1, &[ty_i1]);
    let c_i1_false = push_c(&mut bw, dxil_sign_rot(0));

    bw.unabbrev(1, &[ty_i64]);
    let c_i64_8 = push_c(&mut bw, dxil_sign_rot(8));
    drop(push_c);

    bw.unabbrev(1, &[ty_i32]);
    let c_undef_i32 = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[fn_main], "main");
    bw.unabbrev_str(1, &[fn_tid], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[fn_ch], "dx.op.createHandle");
    bw.unabbrev_str(1, &[fn_raw_ld], "dx.op.rawBufferLoad.i64");
    bw.unabbrev_str(1, &[fn_gl4], "xbox.global_load_dwordx4_with_cache");
    bw.unabbrev_str(1, &[fn_raw_st], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "t0"); // md 0
    bw.unabbrev_str(1, &[], "u0"); // md 1
    bw.unabbrev(2, &[1, c_0]); // md 2: 0
    bw.unabbrev(2, &[1, c_1]); // md 3: 1
    bw.unabbrev(2, &[1, c_4]); // md 4: 4 (numThreads tag)
    bw.unabbrev(2, &[1, c_8]); // md 5: 8 (numThreads.x)
    bw.unabbrev(2, &[1, c_8]); // md 6: 8 (unused pad)
    bw.unabbrev(3, &[3, 0, 1, 3, 3, 4, 7]); // md 7: t0
    bw.unabbrev(3, &[3, 0, 2, 3, 3, 4, 7]); // md 8: u0
    bw.unabbrev(3, &[8]); // md 9: srv list
    bw.unabbrev(3, &[9]); // md 10: uav list
    bw.unabbrev(3, &[10, 11, 0, 0]); // md 11: dx.resources
    bw.unabbrev(3, &[6, 4, 4]); // md 12: [8, 1, 1]
    bw.unabbrev(3, &[5, 13]); // md 13: props
    bw.unabbrev(3, &[0, 0, 0, 0, 14]); // md 14: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[11]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[14]);
    bw.end_block();

    // FUNCTION_BLOCK_ID: 10 blocks (0..9)
    // BB 0: load tid, handles, base_va, xbox.global_load_dwordx4_with_cache -> alloca[4]; br (tid==0) -> 9, 1
    // BB 1: br (tid==1) -> 9, 2  (Shape D)
    // BB 2: H_out (split!) -> ((oi & 1)==0) ? 3 : 5 (Shape B)
    // BB 3: br 4
    // BB 4: H_in1 (bottom-tested) -> (i1_n==2) ? 5 : 4 (Shape C + Shape A1)
    // BB 5: J (shared join of BB 2 & BB 4) -> br 6
    // BB 6: H_in2 (bottom-tested) -> (i2_n==2) ? 7 : 6 (Shape A1)
    // BB 7: L_out (bottom-tested) -> (oi_n==3) ? 8 : 2 (Shape A1)
    // BB 8: br 9
    // BB 9: phi + rawBufferStore.i32 + ret void
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[10]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;
    let phi_i32 = |bw: &mut DxilBitWriter, cur: u64, inc: &[(u64, u64)]| {
        let mut ops = vec![ty_i32];
        for &(v, bb) in inc {
            ops.push(dxil_sign_rot(cur as i64 - v as i64));
            ops.push(bb);
        }
        bw.unabbrev(16, &ops);
    };

    // BB 0
    let tid = nv;
    bw.unabbrev(
        34,
        &[0, 0, rel(fn_tid, nv), rel(c_op_tid, nv), rel(c_0, nv)],
    );
    nv += 1;
    let h_srv = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_srv, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let raw_ld = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_ld, nv),
            rel(c_op_raw_ld, nv),
            rel(h_srv, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i8_mask1, nv),
            rel(c_8, nv),
        ],
    );
    nv += 1;
    let base_va = nv;
    bw.unabbrev(26, &[rel(raw_ld, nv), 0]);
    nv += 1;
    let src_va = nv;
    bw.unabbrev(2, &[rel(base_va, nv), rel(c_i64_8, nv), 0]); // add i64 base_va, 8
    nv += 1;
    let x4 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_gl4, nv),
            rel(c_0, nv),
            rel(src_va, nv),
            rel(c_0, nv),
            rel(c_0, nv),
        ],
    );
    nv += 1;
    let buf = nv;
    bw.unabbrev(19, &[ty_arr_i4, ty_i32, c_1, 0x40]); // alloca [4 x i32]
    nv += 1;

    let idxs = [c_0, c_1, c_2, c_3];
    let mut w = [0u64; 4];
    for i in 0..4usize {
        let ex = nv;
        bw.unabbrev(26, &[rel(x4, nv), i as u64]);
        nv += 1;
        let ptr = nv;
        bw.unabbrev(
            43,
            &[0, ty_arr_i4, rel(buf, nv), rel(c_0, nv), rel(idxs[i], nv)],
        );
        nv += 1;
        bw.unabbrev(44, &[rel(ptr, nv), rel(ex, nv), 0, 0]);
        let ld = nv;
        bw.unabbrev(20, &[rel(ptr, nv), ty_i32, 0, 0]);
        nv += 1;
        w[i] = ld;
    }

    let exit0_val = nv;
    bw.unabbrev(2, &[rel(w[0], nv), rel(c_100, nv), 0]);
    nv += 1;
    let exit1_val = nv;
    bw.unabbrev(2, &[rel(w[1], nv), rel(c_200, nv), 0]);
    nv += 1;
    let oi_init = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_1, nv), 10]); // tid & 1
    nv += 1;
    let c_tid0 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c_0, nv), 32]); // eq
    nv += 1;
    bw.unabbrev(11, &[9, 1, rel(c_tid0, nv)]);

    // BB 1 (Shape D second early exit)
    let c_tid1 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c_1, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[9, 2, rel(c_tid1, nv)]);

    // Pre-compute back-edge SSA IDs with exact assertions below.
    let i1_n_pred = nv + 6;
    let a1_n_pred = nv + 7;
    let i2_n_pred = nv + 12;
    let a2_n_pred = nv + 13;
    let oi_n_pred = nv + 15;
    let acc_n_pred = nv + 16;

    // BB 2 (H_out, split)
    let oi = nv;
    phi_i32(&mut bw, nv, &[(oi_init, 1), (oi_n_pred, 7)]);
    nv += 1;
    let acc = nv;
    phi_i32(&mut bw, nv, &[(c_0, 1), (acc_n_pred, 7)]);
    nv += 1;
    let oi_par = nv;
    bw.unabbrev(2, &[rel(oi, nv), rel(c_1, nv), 10]);
    nv += 1;
    let c_hdr = nv;
    bw.unabbrev(28, &[rel(oi_par, nv), rel(c_0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[3, 5, rel(c_hdr, nv)]);

    // BB 3
    bw.unabbrev(11, &[4]);

    // BB 4 (H_in1, bottom-tested, exits to J=5)
    let i1 = nv;
    phi_i32(&mut bw, nv, &[(c_0, 3), (i1_n_pred, 4)]);
    nv += 1;
    let a1 = nv;
    phi_i32(&mut bw, nv, &[(acc, 3), (a1_n_pred, 4)]);
    nv += 1;
    let i1_n = nv;
    assert_eq!(i1_n, i1_n_pred);
    bw.unabbrev(2, &[rel(i1, nv), rel(c_1, nv), 0]);
    nv += 1;
    let a1_n = nv;
    assert_eq!(a1_n, a1_n_pred);
    bw.unabbrev(2, &[rel(a1, nv), rel(w[2], nv), 0]);
    nv += 1;
    let d1 = nv;
    bw.unabbrev(28, &[rel(i1_n, nv), rel(c_2, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[5, 4, rel(d1, nv)]);

    // BB 5 (J: shared join)
    let j_acc = nv;
    phi_i32(&mut bw, nv, &[(acc, 2), (a1_n, 4)]);
    nv += 1;
    bw.unabbrev(11, &[6]);

    // BB 6 (H_in2, bottom-tested, exits to L_out=7)
    let i2 = nv;
    phi_i32(&mut bw, nv, &[(c_0, 5), (i2_n_pred, 6)]);
    nv += 1;
    let a2 = nv;
    phi_i32(&mut bw, nv, &[(j_acc, 5), (a2_n_pred, 6)]);
    nv += 1;
    let i2_n = nv;
    assert_eq!(i2_n, i2_n_pred);
    bw.unabbrev(2, &[rel(i2, nv), rel(c_1, nv), 0]);
    nv += 1;
    let a2_n = nv;
    assert_eq!(a2_n, a2_n_pred);
    bw.unabbrev(2, &[rel(a2, nv), rel(w[3], nv), 0]);
    nv += 1;
    let d2 = nv;
    bw.unabbrev(28, &[rel(i2_n, nv), rel(c_2, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[7, 6, rel(d2, nv)]);

    // BB 7 (L_out, bottom-tested)
    let oi_n = nv;
    assert_eq!(oi_n, oi_n_pred);
    bw.unabbrev(2, &[rel(oi, nv), rel(c_1, nv), 0]);
    nv += 1;
    let acc_n = nv;
    assert_eq!(acc_n, acc_n_pred);
    bw.unabbrev(2, &[rel(a2_n, nv), rel(w[0], nv), 0]);
    nv += 1;
    let d_out = nv;
    bw.unabbrev(28, &[rel(oi_n, nv), rel(c_3, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[8, 2, rel(d_out, nv)]);

    // BB 8 (loop exit -> final exit BB 9)
    bw.unabbrev(11, &[9]);

    // BB 9 (final exit E)
    let out_val = nv;
    phi_i32(&mut bw, nv, &[(exit0_val, 0), (exit1_val, 1), (acc_n, 8)]);
    nv += 1;
    let byte_off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_4, nv), 2]); // tid * 4
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(byte_off, nv),
            rel(c_undef_i32, nv),
            rel(out_val, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask1, nv),
            rel(c_4, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_cfg_nested_do_while_header_if_e2e() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 8;
    const WEIGHTS: [u32; 4] = [11, 23, 37, 41];
    const SRV_BYTES: u64 = 32; // [base_va: u64, w0..w3: u32, pad]
    const UAV_BYTES: u64 = (LANES * 4) as u64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut upload_srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut srv_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(SRV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut srv_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let up_vt = &*(*(upload_srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (up_vt.map)(upload_srv_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        let mut srv_init = [0u8; SRV_BYTES as usize];
        srv_init[0..8].copy_from_slice(&srv_va.to_le_bytes());
        for (i, &val) in WEIGHTS.iter().enumerate() {
            srv_init[8 + i * 4..8 + (i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        std::ptr::copy_nonoverlapping(srv_init.as_ptr(), up_map as *mut u8, srv_init.len());
        (up_vt.unmap)(upload_srv_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let cs_dxbc = build_e2e_dxil_cs_nested_do_while_header_if();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, upload_srv_ptr, 0, SRV_BYTES);
        let b_prep = [D3D12_RESOURCE_BARRIER::transition(
            srv_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_prep.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 0, srv_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, UAV_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        for lane in 0..LANES {
            let expected = if lane == 0 {
                WEIGHTS[0] + 100
            } else if lane == 1 {
                WEIGHTS[1] + 200
            } else {
                let mut oi = (lane & 1) as u32;
                let mut acc = 0u32;
                loop {
                    if (oi & 1) == 0 {
                        let mut i1 = 0u32;
                        loop {
                            i1 += 1;
                            acc = acc.wrapping_add(WEIGHTS[2]);
                            if i1 == 2 {
                                break;
                            }
                        }
                    }
                    let mut i2 = 0u32;
                    loop {
                        i2 += 1;
                        acc = acc.wrapping_add(WEIGHTS[3]);
                        if i2 == 2 {
                            break;
                        }
                    }
                    oi += 1;
                    acc = acc.wrapping_add(WEIGHTS[0]);
                    if oi == 3 {
                        break;
                    }
                }
                acc
            };
            assert_eq!(
                got[lane], expected,
                "lane {lane} nested do-while header-if readback mismatch: got={}, expected={expected}",
                got[lane]
            );
        }

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(srv_ptr);
        com_release(upload_srv_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "dxil_cfg_nested_do_while_header_if_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn xbox_slot_133_sampled_depth_stencil_shader_resource_e2e() {
    use nyxia_d3d12::com::{GUID, IID_ID3D12DEVICE11};
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::types::{
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_FLAG_NONE,
        DXGI_FORMAT_R32G8X24_TYPELESS,
    };
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    type Slot133Fn = nyxia_guest_fn_ptr!(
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

    let baseline = validation_errors();
    let vk_ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(vk_ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let rt_ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = rt_ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `dev_riid` is a valid 16-byte IID and `dev_ptr` is a writable out pointer.
    let hr = unsafe {
        win64_d3d12_xbox_create_device(
            std::ptr::null_mut(),
            std::ptr::null(),
            &dev_riid,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());

    // SAFETY: Xbox-origin device vtable carries discovery slot 133.
    let f133: Slot133Fn = unsafe {
        let vtbl = *(dev_ptr as *const *const usize);
        let raw = *vtbl.add(133);
        assert_ne!(raw, 0);
        std::mem::transmute::<usize, Slot133Fn>(raw)
    };
    let riid = (&IID_ID3D12RESOURCE as *const GUID) as usize;

    // 1. Sampleable R32G8X24_TYPELESS depth-stencil texture in D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.
    let sampled_ds = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        64,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    );
    let mut sampled_out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        f133(
            dev_ptr,
            0x6000_0000,
            (&sampled_ds as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE as usize,
            0,
            riid,
            (&mut sampled_out as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(
        hr, S_OK,
        "sampled DS in SHADER_RESOURCE layout must succeed"
    );
    assert!(!sampled_out.is_null());

    // 2. Non-sampleable depth-stencil texture (DENY_SHADER_RESOURCE) in DEPTH_STENCIL_WRITE.
    let denied_ds = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R32G8X24_TYPELESS,
        64,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    );
    let mut denied_out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        f133(
            dev_ptr,
            0x6100_0000,
            (&denied_ds as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
            0,
            riid,
            (&mut denied_out as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK, "DENY_SHADER_RESOURCE DS must succeed");
    assert!(!denied_out.is_null());

    // 3. Buffer with D3D12_BARRIER_LAYOUT_UNDEFINED.
    let buf_desc = D3D12_RESOURCE_DESC::buffer(0x1000, D3D12_RESOURCE_FLAG_NONE);
    let mut buf_out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        f133(
            dev_ptr,
            0x6200_0000,
            (&buf_desc as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            riid,
            (&mut buf_out as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK, "buffer with UNDEFINED layout must succeed");
    assert!(!buf_out.is_null());

    unsafe {
        com_release(buf_out);
        com_release(denied_out);
        com_release(sampled_out);
        com_release(dev_ptr);
    }
    drop(_guard);
    drop(rt_ctx);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "xbox_slot_133_sampled_depth_stencil_shader_resource_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn xbox_heap_cbv_indexed_and_scalar_loads_e2e() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;
    use nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl;
    use nyxia_d3d12::com::IID_ID3D12DEVICE11;
    use nyxia_d3d12::heap::ID3D12DescriptorHeap;
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::types::{
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    fn encode_smem(opcode: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
        let w0 = 0xF400_0000 | (opcode << 18) | (sdata << 6) | (sbase >> 1);
        let w1 = (0x7D << 25) | (offset & 0x1F_FFFF);
        [w0, w1]
    }

    fn encode_mubuf_ex(
        opcode: u32,
        vdata: u32,
        vaddr: u32,
        srsrc_base: u32,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) -> [u32; 2] {
        let null_soffset = gfx10_spv::gfx10::NULL as u32;
        let w0 = 0xE000_0000
            | (opcode << 18)
            | u32::from(offset)
            | if offen { 1 << 12 } else { 0 }
            | if idxen { 1 << 13 } else { 0 };
        let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
        [w0, w1]
    }

    fn build_indexed_and_scalar_cbv_nyxs() -> Vec<u8> {
        let mut words = Vec::new();
        // s[4:7] = V# from descriptor table range 0 slot 0 at s[2:3].
        words.extend(encode_smem(0x02, 4, 2, 0)); // s_load_dwordx4 s[4:7], s[2:3], 0x0
        // s[12:15] = static scalar CBV load at byte offset 0x20 (register 2).
        words.extend(encode_smem(0x0A, 12, 4, 0x20)); // s_buffer_load_dwordx4 s[12:15], s[4:7], 0x20
        // v[4:7] = dynamically indexed CBV load at constant-register index v0 (0..4).
        words.extend(encode_mubuf_ex(0x0E, 4, 0, 4, 0, false, true)); // buffer_load_dwordx4 v[4:7], v0, s[4:7] idxen
        // Store indexed row at byte offset v0 * 16 in output UAV s[8:11].
        words.push(0x3404_0084); // v_lshlrev_b32 v2, 4, v0
        words.extend(encode_mubuf_ex(0x1E, 4, 2, 8, 0, true, false)); // buffer_store_dwordx4 v[4:7], v2, s[8:11] offen
        // Copy scalar row 2 to v[12:15] and store at fixed byte offset 64 (slot 4).
        for i in 0u32..4 {
            words.push(0x7E00_0200 | ((12 + i) << 17) | (12 + i)); // v_mov_b32 v(12+i), s(12+i)
        }
        words.extend(encode_mubuf_ex(0x1E, 12, 0, 8, 64, false, false)); // buffer_store_dwordx4 v[12:15], v0, s[8:11] offset:64
        words.push(0xBF81_0000); // s_endpgm
        let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();

        NyxsShaderPackage {
            stage: ShaderStage::Compute,
            workgroup: [4, 1, 1],
            code,
            inputs: vec![NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: NyxsInputKind::ThreadIdInGroup(0),
            }],
            exports: Vec::new(),
            root_shapes: vec![NyxsRootShape::Table(1), NyxsRootShape::Descriptor],
            sgpr_bindings: vec![
                (2, NyxsSgprBinding::TableLo { field: 0, range: 0 }),
                (3, NyxsSgprBinding::TableHi { field: 0, range: 0 }),
                (8, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
                (9, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
                (10, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
                (11, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            ],
            initialized_sgprs: None,
            lds_dwords: 0,
            wave64: false,
            has_static_samplers: false,
        }
        .encode()
    }

    const CB_BYTES: u64 = 256;
    const OUT_BYTES: u64 = 256;
    const CB_ROWS: [[u32; 4]; 4] = [
        [0x1011_1213, 0x1415_1617, 0x1819_1A1B, 0x1C1D_1E1F],
        [0x2021_2223, 0x2425_2627, 0x2829_2A2B, 0x2C2D_2E2F],
        [0x3031_3233, 0x3435_3637, 0x3839_3A3B, 0x3C3D_3E3F],
        [0x4041_4243, 0x4445_4647, 0x4849_4A4B, 0x4C4D_4E4F],
    ];

    let baseline = validation_errors();
    let vk_ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(vk_ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let rt_ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = rt_ctx.enter();

    let dev_riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_riid,
                &mut dp,
            )
        },
        S_OK
    );

    unsafe {
        let dvt = &*(*(dp as *const nyxia_d3d12::device::ID3D12Device)).vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut cb_ptr: *mut c_void = std::ptr::null_mut();
        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();

        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(CB_BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut cb_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(OUT_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(OUT_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        // Populate 4 distinct 16-byte constant registers in the CBV buffer.
        let cb_vt = &*(*(cb_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut cb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!((cb_vt.map)(cb_ptr, 0, std::ptr::null(), &mut cb_map), S_OK);
        std::ptr::write_bytes(cb_map as *mut u8, 0, CB_BYTES as usize);
        std::ptr::copy_nonoverlapping(
            CB_ROWS.as_ptr() as *const u8,
            cb_map as *mut u8,
            std::mem::size_of_val(&CB_ROWS),
        );
        (cb_vt.unmap)(cb_ptr, 0, std::ptr::null());
        let cb_va = (cb_vt.get_gpu_virtual_address)(cb_ptr);

        // Create a shader-visible CBV_SRV_UAV descriptor heap and populate slot 0 via Xbox CBV.
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        assert_eq!(
            (dvt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap_ptr),
            S_OK
        );
        let hvt = &*(*(heap_ptr as *const ID3D12DescriptorHeap)).vtbl;
        let cpu0 = (hvt.get_cpu_handle)(heap_ptr);
        let gpu0 = (hvt.get_gpu_handle)(heap_ptr);
        let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: cb_va,
            size_in_bytes: CB_BYTES as u32,
        };
        (dvt.create_constant_buffer_view)(dp, &cbv_desc, cpu0);

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 1)],
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let nyxs = build_indexed_and_scalar_cbv_nyxs();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr() as *const c_void,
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
                &mut pso_ptr
            ),
            S_OK
        );

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        // Xbox-origin command list uses the Xbox vtable layout for root/heap methods.
        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl
            as *const _ as *const ID3D12XboxGraphicsCommandListVtbl;
        let xvt = &*cl_vt;
        let b_uav = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (xvt.resource_barrier)(cl_ptr, 1, b_uav.as_ptr());
        let heaps = [heap_ptr];
        (xvt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_descriptor_table)(cl_ptr, 0, gpu0);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 1, uav_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (xvt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, OUT_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [[0u32; 4]; 5];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            std::mem::size_of_val(&got),
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        for idx in 0..4 {
            assert_eq!(
                got[idx], CB_ROWS[idx],
                "dynamically indexed CBV load row {idx} mismatch (got {:08x?}, want {:08x?})",
                got[idx], CB_ROWS[idx]
            );
        }
        assert_eq!(
            got[4], CB_ROWS[2],
            "scalar s_buffer_load_dwordx4 at offset 0x20 mismatch"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(heap_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(cb_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(dp);
    }
    drop(_guard);
    drop(rt_ctx);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "xbox_heap_cbv_indexed_and_scalar_loads_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn encode_spirv_inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push((((operands.len() + 1) as u32) << 16) | (opcode & 0xFFFF));
    out.extend_from_slice(operands);
}

fn encode_spirv_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

/// Build a self-contained Vulkan 1.3 SPIR-V full-screen triangle vertex shader using
/// `BuiltIn VertexIndex` (no vertex buffers required), declaring Gantry's 1-`u32`
/// `PushConstant` block matching an empty root signature (RFC 0008 section 6.3).
fn build_fullscreen_triangle_vs_spirv() -> Vec<u8> {
    // IDs:
    // 1: void, 2: fn() -> void, 3: main, 4: f32, 5: v4f32, 6: *Output v4f32, 7: gl_Position
    // 8: i32, 9: *Input i32, 10: gl_VertexIndex, 11: bool
    // 12: c_i1, 13: c_i2, 14: c_neg1, 15: c_3, 16: c_0, 17: c_1
    // 18: label, 19: idx, 20: is1, 21: is2, 22: x, 23: y, 24: pos
    // 25: u32, 26: push-constant Block struct { u32 }, 27: *PushConstant struct, 28: pc var
    let mut w = vec![0x0723_0203u32, 0x0001_0300, 0, 29, 0];
    encode_spirv_inst(&mut w, 17 /* OpCapability */, &[1]); // Shader
    encode_spirv_inst(&mut w, 14 /* OpMemoryModel */, &[0, 1]); // Logical GLSL450
    let mut ep = vec![0 /* Vertex */, 3];
    ep.extend(encode_spirv_str("main"));
    ep.extend_from_slice(&[7, 10]);
    encode_spirv_inst(&mut w, 15 /* OpEntryPoint */, &ep);
    encode_spirv_inst(
        &mut w,
        71, /* OpDecorate */
        &[7, 11 /* BuiltIn */, 0 /* Position */],
    );
    encode_spirv_inst(
        &mut w,
        71, /* OpDecorate */
        &[10, 11 /* BuiltIn */, 42 /* VertexIndex */],
    );
    encode_spirv_inst(&mut w, 71 /* OpDecorate */, &[26, 2 /* Block */]);
    encode_spirv_inst(
        &mut w,
        72, /* OpMemberDecorate */
        &[26, 0, 35 /* Offset */, 0],
    );
    encode_spirv_inst(&mut w, 19 /* OpTypeVoid */, &[1]);
    encode_spirv_inst(&mut w, 33 /* OpTypeFunction */, &[2, 1]);
    encode_spirv_inst(&mut w, 22 /* OpTypeFloat */, &[4, 32]);
    encode_spirv_inst(&mut w, 23 /* OpTypeVector */, &[5, 4, 4]);
    encode_spirv_inst(&mut w, 32 /* OpTypePointer */, &[6, 3 /* Output */, 5]);
    encode_spirv_inst(&mut w, 59 /* OpVariable */, &[6, 7, 3 /* Output */]);
    encode_spirv_inst(&mut w, 21 /* OpTypeInt */, &[8, 32, 1]);
    encode_spirv_inst(&mut w, 32 /* OpTypePointer */, &[9, 1 /* Input */, 8]);
    encode_spirv_inst(&mut w, 59 /* OpVariable */, &[9, 10, 1 /* Input */]);
    encode_spirv_inst(&mut w, 20 /* OpTypeBool */, &[11]);
    encode_spirv_inst(&mut w, 21 /* OpTypeInt */, &[25, 32, 0]);
    encode_spirv_inst(&mut w, 30 /* OpTypeStruct */, &[26, 25]);
    encode_spirv_inst(
        &mut w,
        32, /* OpTypePointer */
        &[27, 9 /* PushConstant */, 26],
    );
    encode_spirv_inst(
        &mut w,
        59, /* OpVariable */
        &[27, 28, 9 /* PushConstant */],
    );
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[8, 12, 1]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[8, 13, 2]);
    encode_spirv_inst(
        &mut w,
        43, /* OpConstant */
        &[4, 14, (-1.0f32).to_bits()],
    );
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 15, 3.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 16, 0.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 17, 1.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 54 /* OpFunction */, &[1, 3, 0, 2]);
    encode_spirv_inst(&mut w, 248 /* OpLabel */, &[18]);
    encode_spirv_inst(&mut w, 61 /* OpLoad */, &[8, 19, 10]);
    encode_spirv_inst(&mut w, 170 /* OpIEqual */, &[11, 20, 19, 12]);
    encode_spirv_inst(&mut w, 170 /* OpIEqual */, &[11, 21, 19, 13]);
    encode_spirv_inst(&mut w, 169 /* OpSelect */, &[4, 22, 20, 15, 14]);
    encode_spirv_inst(&mut w, 169 /* OpSelect */, &[4, 23, 21, 15, 14]);
    encode_spirv_inst(
        &mut w,
        80, /* OpCompositeConstruct */
        &[5, 24, 22, 23, 16, 17],
    );
    encode_spirv_inst(&mut w, 62 /* OpStore */, &[7, 24]);
    encode_spirv_inst(&mut w, 253 /* OpReturn */, &[]);
    encode_spirv_inst(&mut w, 56 /* OpFunctionEnd */, &[]);
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Build a Vulkan 1.3 SPIR-V fragment shader that intentionally exports `vec4<f32>` at each
/// `Location 0..outputs.len()` using raw 32-bit float bit patterns (matching `gfx10-spv`
/// `exp mrtN` emission before per-PSO integer render-target adaptation), plus Gantry's 1-`u32`
/// `PushConstant` block matching an empty root signature.
fn build_float_export_frag_spirv(outputs: &[[u32; 4]]) -> Vec<u8> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let void_ty = alloc();
    let fn_ty = alloc();
    let main_fn = alloc();
    let f32_ty = alloc();
    let v4f32_ty = alloc();
    let ptr_out_v4f32 = alloc();
    let u32_ty = alloc();
    let pc_struct_ty = alloc();
    let ptr_pc_struct = alloc();
    let pc_var = alloc();
    let label = alloc();

    let mut var_ids = Vec::with_capacity(outputs.len());
    let mut const_groups = Vec::with_capacity(outputs.len());
    for &bits in outputs {
        let var_id = alloc();
        let c0 = alloc();
        let c1 = alloc();
        let c2 = alloc();
        let c3 = alloc();
        let cv4 = alloc();
        var_ids.push(var_id);
        const_groups.push((var_id, [c0, c1, c2, c3], cv4, bits));
    }

    let mut w = vec![0x0723_0203u32, 0x0001_0300, 0, next_id, 0];
    encode_spirv_inst(&mut w, 17 /* OpCapability */, &[1]); // Shader
    encode_spirv_inst(&mut w, 14 /* OpMemoryModel */, &[0, 1]); // Logical GLSL450
    let mut ep = vec![4 /* Fragment */, main_fn];
    ep.extend(encode_spirv_str("main"));
    ep.extend_from_slice(&var_ids);
    encode_spirv_inst(&mut w, 15 /* OpEntryPoint */, &ep);
    encode_spirv_inst(
        &mut w,
        16, /* OpExecutionMode */
        &[main_fn, 7 /* OriginUpperLeft */],
    );
    encode_spirv_inst(
        &mut w,
        71, /* OpDecorate */
        &[pc_struct_ty, 2 /* Block */],
    );
    encode_spirv_inst(
        &mut w,
        72, /* OpMemberDecorate */
        &[pc_struct_ty, 0, 35 /* Offset */, 0],
    );
    for (loc, &var_id) in var_ids.iter().enumerate() {
        encode_spirv_inst(
            &mut w,
            71, /* OpDecorate */
            &[var_id, 30 /* Location */, loc as u32],
        );
    }
    encode_spirv_inst(&mut w, 19 /* OpTypeVoid */, &[void_ty]);
    encode_spirv_inst(&mut w, 33 /* OpTypeFunction */, &[fn_ty, void_ty]);
    encode_spirv_inst(&mut w, 22 /* OpTypeFloat */, &[f32_ty, 32]);
    encode_spirv_inst(&mut w, 23 /* OpTypeVector */, &[v4f32_ty, f32_ty, 4]);
    encode_spirv_inst(
        &mut w,
        32, /* OpTypePointer */
        &[ptr_out_v4f32, 3 /* Output */, v4f32_ty],
    );
    encode_spirv_inst(&mut w, 21 /* OpTypeInt */, &[u32_ty, 32, 0]);
    encode_spirv_inst(&mut w, 30 /* OpTypeStruct */, &[pc_struct_ty, u32_ty]);
    encode_spirv_inst(
        &mut w,
        32, /* OpTypePointer */
        &[ptr_pc_struct, 9 /* PushConstant */, pc_struct_ty],
    );
    encode_spirv_inst(
        &mut w,
        59, /* OpVariable */
        &[ptr_pc_struct, pc_var, 9 /* PushConstant */],
    );
    for &(var_id, cs, cv4, bits) in &const_groups {
        for i in 0..4 {
            encode_spirv_inst(&mut w, 43 /* OpConstant */, &[f32_ty, cs[i], bits[i]]);
        }
        encode_spirv_inst(
            &mut w,
            44, /* OpConstantComposite */
            &[v4f32_ty, cv4, cs[0], cs[1], cs[2], cs[3]],
        );
        encode_spirv_inst(
            &mut w,
            59, /* OpVariable */
            &[ptr_out_v4f32, var_id, 3 /* Output */],
        );
    }
    encode_spirv_inst(
        &mut w,
        54, /* OpFunction */
        &[void_ty, main_fn, 0, fn_ty],
    );
    encode_spirv_inst(&mut w, 248 /* OpLabel */, &[label]);
    for &(var_id, _, cv4, _) in &const_groups {
        encode_spirv_inst(&mut w, 62 /* OpStore */, &[var_id, cv4]);
    }
    encode_spirv_inst(&mut w, 253 /* OpReturn */, &[]);
    encode_spirv_inst(&mut w, 56 /* OpFunctionEnd */, &[]);
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_integer_rt_fragment_output_adapt_e2e_zero_validation_errors() {
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_VIEWPORT, DXGI_FORMAT, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_SINT,
        DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::{ID3DBlob, win64_d3d12_serialize_root_signature};

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const W: u32 = 16;
    const H: u32 = 16;
    const ROW_PITCH: u32 = 256; // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
    const RB_BYTES: u64 = (ROW_PITCH as u64) * (H as u64);

    let vs_spv = build_fullscreen_triangle_vs_spirv();

    // Helper: create PSO with float-exporting fragment SPIR-V, draw full-screen triangle into
    // `formats`, and read back each render target's raw bytes (`H * ROW_PITCH` per target).
    let run_case = |formats: &[DXGI_FORMAT], frag_outputs: &[[u32; 4]]| -> Vec<Vec<u8>> {
        let ps_spv = build_float_export_frag_spirv(frag_outputs);
        unsafe {
            let dvt = &*dev.vtbl;
            let dp = dev.as_void_ptr();

            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                num_parameters: 0,
                p_parameters: std::ptr::null(),
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: 0,
            };
            let mut rs_blob: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                win64_d3d12_serialize_root_signature(
                    &rs_desc,
                    D3D_ROOT_SIGNATURE_VERSION_1_0,
                    &mut rs_blob,
                    std::ptr::null_mut()
                ),
                S_OK
            );
            let blob_vt = &*(*(rs_blob as *const ID3DBlob)).vtbl;
            let mut rs_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_root_signature)(
                    dp,
                    0,
                    (blob_vt.get_buffer_pointer)(rs_blob),
                    (blob_vt.get_buffer_size)(rs_blob),
                    &IID_ID3D12ROOT_SIGNATURE,
                    &mut rs_ptr
                ),
                S_OK
            );
            com_release(rs_blob);

            let mut rtv_formats = [0u32; 8];
            for (i, &fmt) in formats.iter().enumerate() {
                rtv_formats[i] = fmt;
            }
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                vs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: vs_spv.as_ptr() as *const c_void,
                    byte_length: vs_spv.len(),
                },
                ps: D3D12_SHADER_BYTECODE {
                    shader_bytecode: ps_spv.as_ptr() as *const c_void,
                    byte_length: ps_spv.len(),
                },
                blend_state: Default::default(),
                sample_mask: u32::MAX,
                rasterizer_state: Default::default(),
                depth_stencil_state: Default::default(),
                input_layout: D3D12_INPUT_LAYOUT_DESC {
                    input_element_descs: std::ptr::null(),
                    num_elements: 0,
                },
                primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                num_render_targets: formats.len() as u32,
                rtv_formats,
                dsv_format: 0,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                node_mask: 0,
                flags: 0,
            };
            pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
            pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

            let mut pso_ptr: *mut c_void = std::ptr::null_mut();
            let hr = (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            );
            assert_eq!(
                hr, S_OK,
                "CreateGraphicsPipelineState failed for formats={formats:?} with hr={hr:#x}"
            );

            let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
            let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

            let mut rtv_heap: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_descriptor_heap)(
                    dp,
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                        num_descriptors: formats.len() as u32,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        node_mask: 0,
                    },
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut rtv_heap
                ),
                S_OK
            );
            let rtv_vt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
            let rtv_base = (rtv_vt.get_cpu_handle)(rtv_heap);
            let rtv_inc =
                (dvt.get_descriptor_handle_increment_size)(dp, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

            let mut rt_texs = Vec::with_capacity(formats.len());
            let mut rb_bufs = Vec::with_capacity(formats.len());
            let mut rtv_handles = Vec::with_capacity(formats.len());

            for (i, &fmt) in formats.iter().enumerate() {
                let mut rt_tex: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dp,
                        &default_hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::texture_2d(
                            fmt,
                            u64::from(W),
                            H,
                            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ),
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut rt_tex
                    ),
                    S_OK
                );
                let mut rb_buf: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dp,
                        &readback_hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(RB_BYTES, 0),
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut rb_buf
                    ),
                    S_OK
                );
                let mut h = rtv_base;
                h.ptr = h.ptr.wrapping_add(i * (rtv_inc as usize));
                (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), h);
                rt_texs.push(rt_tex);
                rb_bufs.push(rb_buf);
                rtv_handles.push(h);
            }

            let mut queue_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_command_queue)(
                    dp,
                    &D3D12_COMMAND_QUEUE_DESC {
                        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    },
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut queue_ptr
                ),
                S_OK
            );
            let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_command_allocator)(
                    dp,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr
                ),
                S_OK
            );
            let mut cl_ptr: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_command_list)(
                    dp,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    pso_ptr,
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr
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

            let cl_vt =
                &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
            let vp = D3D12_VIEWPORT {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: W as f32,
                height: H as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = D3D12_RECT {
                left: 0,
                top: 0,
                right: W as i32,
                bottom: H as i32,
            };
            (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
            (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
            (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
            (cl_vt.om_set_render_targets)(
                cl_ptr,
                rtv_handles.len() as u32,
                rtv_handles.as_ptr(),
                0,
                std::ptr::null(),
            );
            let zero_clear = [0.0f32; 4];
            for &h in &rtv_handles {
                (cl_vt.clear_render_target_view)(cl_ptr, h, &zero_clear, 0, std::ptr::null());
            }
            (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

            for (i, (&rt_tex, &rb_buf)) in rt_texs.iter().zip(&rb_bufs).enumerate() {
                let barrier = D3D12_RESOURCE_BARRIER::transition(
                    rt_tex,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
                (cl_vt.resource_barrier)(cl_ptr, 1, &barrier);
                let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(rt_tex, 0);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
                    rb_buf,
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        offset: 0,
                        format: formats[i],
                        width: W,
                        height: H,
                        depth: 1,
                        row_pitch: ROW_PITCH,
                    },
                );
                (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
            }
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);

            let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
            let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
            assert_eq!(
                (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
                S_OK
            );

            let mut results = Vec::with_capacity(rb_bufs.len());
            for &rb_buf in &rb_bufs {
                let rb_vt = &*(*(rb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
                let mut mapped: *mut c_void = std::ptr::null_mut();
                assert_eq!((rb_vt.map)(rb_buf, 0, std::ptr::null(), &mut mapped), S_OK);
                let mut bytes = vec![0u8; RB_BYTES as usize];
                std::ptr::copy_nonoverlapping(
                    mapped as *const u8,
                    bytes.as_mut_ptr(),
                    RB_BYTES as usize,
                );
                (rb_vt.unmap)(rb_buf, 0, std::ptr::null());
                results.push(bytes);
            }

            com_release(fence_ptr);
            com_release(cl_ptr);
            com_release(alloc_ptr);
            com_release(queue_ptr);
            for p in rb_bufs {
                com_release(p);
            }
            for p in rt_texs {
                com_release(p);
            }
            com_release(rtv_heap);
            com_release(pso_ptr);
            com_release(rs_ptr);
            results
        }
    };

    // 1. Single R32Uint target: exact 32-bit bitcasted pattern preserved.
    const EXPECTED_U32: u32 = 0x4123_4567;
    let r32u = run_case(&[DXGI_FORMAT_R32_UINT], &[[EXPECTED_U32, 0, 0, 0]]);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * ROW_PITCH as usize + x * 4;
            let got = u32::from_le_bytes(r32u[0][off..off + 4].try_into().unwrap());
            assert_eq!(got, EXPECTED_U32, "R32Uint pixel ({x},{y}) mismatch");
        }
    }

    // 2. Single R32Sint target: negative 32-bit signed bit pattern preserved.
    const EXPECTED_I32_BITS: u32 = 0xC123_4567;
    let r32s = run_case(&[DXGI_FORMAT_R32_SINT], &[[EXPECTED_I32_BITS, 0, 0, 0]]);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * ROW_PITCH as usize + x * 4;
            let got = i32::from_le_bytes(r32s[0][off..off + 4].try_into().unwrap());
            assert_eq!(
                got, EXPECTED_I32_BITS as i32,
                "R32Sint pixel ({x},{y}) mismatch"
            );
        }
    }

    // 3. Single R8Uint target: in-range integer bit pattern `0x0000_00A5` (165) exported
    //    through `vec4<f32>` and bitcasted to 32-bit `uvec4` preserves the exact 8-bit value
    //    `0xA5` across hardware and software Vulkan implementations (values > 255 are
    //    implementation-defined in Vulkan, e.g. clamped to 255 on AMD hardware).
    const EXPECTED_R8_BITS: u32 = 0x0000_00A5;
    let r8u = run_case(&[DXGI_FORMAT_R8_UINT], &[[EXPECTED_R8_BITS, 0, 0, 0]]);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * ROW_PITCH as usize + x;
            assert_eq!(
                r8u[0][off], 0xA5,
                "R8Uint pixel ({x},{y}) expected exact bitcasted u8 value 0xA5"
            );
        }
    }

    // 4. Mixed MRT `[R8G8B8A8Unorm, R32Uint]`: slot 0 stays float (green), slot 1 bitcasts.
    const EXPECTED_MRT_U32: u32 = 0x4155_AA33;
    let mrt = run_case(
        &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT],
        &[
            [
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
            [EXPECTED_MRT_U32, 0, 0, 0],
        ],
    );
    for y in 0..H as usize {
        for x in 0..W as usize {
            let off = y * ROW_PITCH as usize + x * 4;
            let got_rgba = &mrt[0][off..off + 4];
            assert_eq!(
                got_rgba,
                &[0u8, 255, 0, 255],
                "MRT RT0 R8G8B8A8Unorm pixel ({x},{y}) mismatch"
            );
            let got_u32 = u32::from_le_bytes(mrt[1][off..off + 4].try_into().unwrap());
            assert_eq!(
                got_u32, EXPECTED_MRT_U32,
                "MRT RT1 R32Uint pixel ({x},{y}) mismatch"
            );
        }
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_integer_rt_fragment_output_adapt_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_null_uav_global_barrier_e2e_zero_validation_errors() {
    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;
    const C0_A: u32 = 0x1000;
    const C1_A: u32 = 7;
    const C0_B: u32 = 0x200;
    const C1_B: u32 = 19;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let mut upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        let mut mid_ptr: *mut c_void = std::ptr::null_mut();
        let mut out_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut upload_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut src_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut mid_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let input_words: [u32; LANES] = std::array::from_fn(|i| (i as u32 * 17) + 5);
        let upload_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut up_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (upload_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
            S_OK
        );
        std::ptr::copy_nonoverlapping(
            input_words.as_ptr() as *const u8,
            up_map as *mut u8,
            BYTES as usize,
        );
        (upload_vt.unmap)(upload_ptr, 0, std::ptr::null());

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 2,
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
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let nyxs = build_e2e_compute_nyxs();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr() as *const c_void,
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
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b_init = [
            D3D12_RESOURCE_BARRIER::transition(
                src_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                mid_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                out_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (cl_vt.resource_barrier)(cl_ptr, b_init.len() as u32, b_init.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, src_ptr, 0, upload_ptr, 0, BYTES);

        let b_src = [D3D12_RESOURCE_BARRIER::transition(
            src_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_src.as_ptr());

        let src_vt = &*(*(src_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mid_vt = &*(*(mid_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let out_vt = &*(*(out_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let src_va = (src_vt.get_gpu_virtual_address)(src_ptr);
        let mid_va = (mid_vt.get_gpu_virtual_address)(mid_ptr);
        let out_va = (out_vt.get_gpu_virtual_address)(out_ptr);

        // Dispatch 1: src -> mid.
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let consts_a = [C0_A, C1_A];
        (cl_vt.set_compute_root_32bit_constants)(
            cl_ptr,
            0,
            2,
            consts_a.as_ptr() as *const c_void,
            0,
        );
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, src_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, mid_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        // Device-wide NULL-resource UAV barrier (lowered to HostGpu::global_barriers).
        let b_null_uav = [D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut())];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_null_uav.as_ptr());

        // Dispatch 2: mid -> out (reads back the UAV output of Dispatch 1).
        let consts_b = [C0_B, C1_B];
        (cl_vt.set_compute_root_32bit_constants)(
            cl_ptr,
            0,
            2,
            consts_b.as_ptr() as *const c_void,
            0,
        );
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, mid_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, out_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            out_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, out_ptr, 0, BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let want: [u32; LANES] = std::array::from_fn(|i| {
            let after_first = input_words[i]
                .wrapping_add(C0_A)
                .wrapping_add(C1_A)
                .wrapping_add(i as u32);
            after_first
                .wrapping_add(C0_B)
                .wrapping_add(C1_B)
                .wrapping_add(i as u32)
        });
        assert_eq!(got, want, "chained NULL-UAV compute readback mismatch");

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(out_ptr);
        com_release(mid_ptr);
        com_release(src_ptr);
        com_release(upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_null_uav_global_barrier_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a fullscreen-triangle SPIR-V vertex shader whose `PushConstant` block declares a single
/// `uvec4` at offset 0 matching a 1-`Descriptor` root signature (RFC 0008 §6.3).
fn build_fullscreen_triangle_vs_spirv_root_descriptor() -> Vec<u8> {
    // IDs:
    // 1: void, 2: fn() -> void, 3: main, 4: f32, 5: v4f32, 6: *Output v4f32, 7: gl_Position
    // 8: i32, 9: *Input i32, 10: gl_VertexIndex, 11: bool
    // 12: c_i1, 13: c_i2, 14: c_neg1, 15: c_3, 16: c_0, 17: c_1
    // 18: label, 19: idx, 20: is1, 21: is2, 22: x, 23: y, 24: pos
    // 25: u32, 26: uvec4, 27: push-constant Block struct { uvec4 }, 28: *PushConstant, 29: pc var
    let mut w = vec![0x0723_0203u32, 0x0001_0300, 0, 30, 0];
    encode_spirv_inst(&mut w, 17 /* OpCapability */, &[1]); // Shader
    encode_spirv_inst(&mut w, 14 /* OpMemoryModel */, &[0, 1]); // Logical GLSL450
    let mut ep = vec![0 /* Vertex */, 3];
    ep.extend(encode_spirv_str("main"));
    ep.extend_from_slice(&[7, 10]);
    encode_spirv_inst(&mut w, 15 /* OpEntryPoint */, &ep);
    encode_spirv_inst(
        &mut w,
        71, /* OpDecorate */
        &[7, 11 /* BuiltIn */, 0 /* Position */],
    );
    encode_spirv_inst(
        &mut w,
        71, /* OpDecorate */
        &[10, 11 /* BuiltIn */, 42 /* VertexIndex */],
    );
    encode_spirv_inst(&mut w, 71 /* OpDecorate */, &[27, 2 /* Block */]);
    encode_spirv_inst(
        &mut w,
        72, /* OpMemberDecorate */
        &[27, 0, 35 /* Offset */, 0],
    );
    encode_spirv_inst(&mut w, 19 /* OpTypeVoid */, &[1]);
    encode_spirv_inst(&mut w, 33 /* OpTypeFunction */, &[2, 1]);
    encode_spirv_inst(&mut w, 22 /* OpTypeFloat */, &[4, 32]);
    encode_spirv_inst(&mut w, 23 /* OpTypeVector */, &[5, 4, 4]);
    encode_spirv_inst(&mut w, 32 /* OpTypePointer */, &[6, 3 /* Output */, 5]);
    encode_spirv_inst(&mut w, 59 /* OpVariable */, &[6, 7, 3 /* Output */]);
    encode_spirv_inst(&mut w, 21 /* OpTypeInt */, &[8, 32, 1]);
    encode_spirv_inst(&mut w, 32 /* OpTypePointer */, &[9, 1 /* Input */, 8]);
    encode_spirv_inst(&mut w, 59 /* OpVariable */, &[9, 10, 1 /* Input */]);
    encode_spirv_inst(&mut w, 20 /* OpTypeBool */, &[11]);
    encode_spirv_inst(&mut w, 21 /* OpTypeInt */, &[25, 32, 0]);
    encode_spirv_inst(&mut w, 23 /* OpTypeVector */, &[26, 25, 4]);
    encode_spirv_inst(&mut w, 30 /* OpTypeStruct */, &[27, 26]);
    encode_spirv_inst(
        &mut w,
        32, /* OpTypePointer */
        &[28, 9 /* PushConstant */, 27],
    );
    encode_spirv_inst(
        &mut w,
        59, /* OpVariable */
        &[28, 29, 9 /* PushConstant */],
    );
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[8, 12, 1]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[8, 13, 2]);
    encode_spirv_inst(
        &mut w,
        43, /* OpConstant */
        &[4, 14, (-1.0f32).to_bits()],
    );
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 15, 3.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 16, 0.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 43 /* OpConstant */, &[4, 17, 1.0f32.to_bits()]);
    encode_spirv_inst(&mut w, 54 /* OpFunction */, &[1, 3, 0, 2]);
    encode_spirv_inst(&mut w, 248 /* OpLabel */, &[18]);
    encode_spirv_inst(&mut w, 61 /* OpLoad */, &[8, 19, 10]);
    encode_spirv_inst(&mut w, 170 /* OpIEqual */, &[11, 20, 19, 12]);
    encode_spirv_inst(&mut w, 170 /* OpIEqual */, &[11, 21, 19, 13]);
    encode_spirv_inst(&mut w, 169 /* OpSelect */, &[4, 22, 20, 15, 14]);
    encode_spirv_inst(&mut w, 169 /* OpSelect */, &[4, 23, 21, 15, 14]);
    encode_spirv_inst(
        &mut w,
        80, /* OpCompositeConstruct */
        &[5, 24, 22, 23, 16, 17],
    );
    encode_spirv_inst(&mut w, 62 /* OpStore */, &[7, 24]);
    encode_spirv_inst(&mut w, 253 /* OpReturn */, &[]);
    encode_spirv_inst(&mut w, 56 /* OpFunctionEnd */, &[]);
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Build a clean-room GFX10.3 fragment shader (`NYXS`) with no color outputs that writes
/// `0xA500_1000 + y * 16 + x` into root UAV `u0` (`s[0:3]`) for every rasterized pixel `(x, y)`.
fn build_attachmentless_uav_ps_nyxs() -> Vec<u8> {
    let mut words = Vec::new();
    // v0 = u32(Position.x), v1 = u32(Position.y)
    words.push(0x7E00_0F00); // v_cvt_u32_f32 v0, v0
    words.push(0x7E02_0F01); // v_cvt_u32_f32 v1, v1
    words.push(0x3402_0284); // v_lshlrev_b32 v1, 4, v1 (y * 16)
    words.push(0x4A00_0300); // v_add_nc_u32 v0, v0, v1 (idx = y * 16 + x)
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0 (byte_offset = idx * 4)
    words.push(0x4A02_00FF); // v_add_nc_u32 v1, literal, v0
    words.push(0xA500_1000); // literal = 0xA500_1000
    words.extend(encode_mubuf(0x1C, 1, 2, 0, 0, true)); // buffer_store_dword v1, v2, s[0:3] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();

    NyxsShaderPackage {
        stage: ShaderStage::Fragment,
        workgroup: [1, 1, 1],
        code,
        inputs: vec![
            nyxia_d3d12::shader::NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: nyxia_d3d12::shader::NyxsInputKind::Position(0),
            },
            nyxia_d3d12::shader::NyxsInput {
                is_sgpr: false,
                reg: 1,
                kind: nyxia_d3d12::shader::NyxsInputKind::Position(1),
            },
        ],
        exports: Vec::new(),
        root_shapes: vec![NyxsRootShape::Descriptor],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, NyxsSgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, NyxsSgprBinding::Descriptor { field: 0, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_attachmentless_uav_draw_e2e_zero_validation_errors() {
    use nyxia_d3d12::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_LAYOUT_DESC,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_ROOT_DESCRIPTOR,
        D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_UNION,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_SHADER_VISIBILITY_ALL, D3D12_VIEWPORT,
        DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use nyxia_d3d12::{ID3DBlob, win64_d3d12_serialize_root_signature};

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const W: u32 = 16;
    const H: u32 = 16;
    const COUNT: usize = (W * H) as usize;
    const BUF_BYTES: u64 = (COUNT * 4) as u64;

    let vs_spv = build_fullscreen_triangle_vs_spirv_root_descriptor();
    let ps_nyxs = build_attachmentless_uav_ps_nyxs();

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let param = D3D12_ROOT_PARAMETER {
            parameter_type: D3D12_ROOT_PARAMETER_TYPE_UAV,
            u: D3D12_ROOT_PARAMETER_UNION {
                descriptor: D3D12_ROOT_DESCRIPTOR {
                    shader_register: 0,
                    register_space: 0,
                },
            },
            shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: 1,
            p_parameters: &param,
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: 0,
        };
        let mut rs_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut()
            ),
            S_OK
        );
        let blob_vt = &*(*(rs_blob as *const ID3DBlob)).vtbl;
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                (blob_vt.get_buffer_pointer)(rs_blob),
                (blob_vt.get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );
        com_release(rs_blob);

        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs_spv.as_ptr() as *const c_void,
                byte_length: vs_spv.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: ps_nyxs.as_ptr() as *const c_void,
                byte_length: ps_nyxs.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 0,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 0,
            rtv_formats: [DXGI_FORMAT_UNKNOWN; 8],
            dsv_format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        let hr = (dvt.create_graphics_pipeline_state)(
            dp,
            &pso_desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut pso_ptr,
        );
        assert_eq!(
            hr, S_OK,
            "attachment-less CreateGraphicsPipelineState failed with hr={hr:#x}"
        );

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_buf
            ),
            S_OK
        );
        let uav_vt = &*(*(uav_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_buf);
        assert_ne!(uav_va, 0);

        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BUF_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rb_buf
            ),
            S_OK
        );

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_queue)(
                dp,
                &D3D12_COMMAND_QUEUE_DESC {
                    ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                },
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue_ptr
            ),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_graphics_root_unordered_access_view)(cl_ptr, 0, uav_va);
        // Zero RTVs and null DSV -> attachment-less render pass derived from scissor/viewport.
        (cl_vt.om_set_render_targets)(cl_ptr, 0, std::ptr::null(), 0, std::ptr::null());
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        let barrier = D3D12_RESOURCE_BARRIER::transition(
            uav_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        (cl_vt.resource_barrier)(cl_ptr, 1, &barrier);
        (cl_vt.copy_buffer_region)(cl_ptr, rb_buf, 0, uav_buf, 0, BUF_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(rb_buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!((rb_vt.map)(rb_buf, 0, std::ptr::null(), &mut mapped), S_OK);
        let words = std::slice::from_raw_parts(mapped as *const u32, COUNT);
        for y in 0..H {
            for x in 0..W {
                let idx = (y * W + x) as usize;
                let expected = 0xA500_1000u32 + (idx as u32);
                assert_eq!(
                    words[idx], expected,
                    "attachment-less UAV pixel ({x},{y}) mismatch: got {:#x}, expected {:#x}",
                    words[idx], expected
                );
            }
        }
        (rb_vt.unmap)(rb_buf, 0, std::ptr::null());

        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(rb_buf);
        com_release(uav_buf);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_attachmentless_uav_draw_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_deferred_buffer_release_before_fence_wait_e2e() {
    use nyxia_d3d12::com::IID_ID3D12HEAP;
    use nyxia_d3d12::types::D3D12_HEAP_DESC;

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;
    const ITERATIONS: u32 = 16;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );

        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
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

        let nyrs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 2,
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
            static_samplers: Vec::new(),
        }
        .encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let nyxs = build_e2e_compute_nyxs();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr() as *const c_void,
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
                &mut pso_ptr
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let dev_heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 256 * 1024,
            properties: default_hp,
            alignment: 0,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut dev_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(dp, &dev_heap_desc, &IID_ID3D12HEAP, &mut dev_heap),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;

        for iter in 0..ITERATIONS {
            if iter > 0 {
                assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
            }

            let mut upload_ptr: *mut c_void = std::ptr::null_mut();
            let mut srv_ptr: *mut c_void = std::ptr::null_mut();
            let mut uav_ptr: *mut c_void = std::ptr::null_mut();

            assert_eq!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut upload_ptr
                ),
                S_OK
            );

            // Alternate between committed SRV + placed UAV and placed SRV + committed UAV so both
            // committed and placed non-imported buffers are stress-tested under immediate Release.
            if iter % 2 == 0 {
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dp,
                        &default_hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut srv_ptr
                    ),
                    S_OK
                );
                assert_eq!(
                    (dvt.create_placed_resource)(
                        dp,
                        dev_heap,
                        64 * 1024,
                        &D3D12_RESOURCE_DESC::buffer(
                            BYTES,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        ),
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut uav_ptr
                    ),
                    S_OK
                );
            } else {
                assert_eq!(
                    (dvt.create_placed_resource)(
                        dp,
                        dev_heap,
                        0,
                        &D3D12_RESOURCE_DESC::buffer(BYTES, 0),
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut srv_ptr
                    ),
                    S_OK
                );
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dp,
                        &default_hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(
                            BYTES,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        ),
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut uav_ptr
                    ),
                    S_OK
                );
            }

            let c0: u32 = 0x2000 + iter * 17;
            let c1: u32 = 5 + iter;
            let input_words: [u32; LANES] =
                std::array::from_fn(|i| (i as u32 * 13).wrapping_add(iter * 31 + 1));
            let upload_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut up_map: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (upload_vt.map)(upload_ptr, 0, std::ptr::null(), &mut up_map),
                S_OK
            );
            std::ptr::copy_nonoverlapping(
                input_words.as_ptr() as *const u8,
                up_map as *mut u8,
                BYTES as usize,
            );
            (upload_vt.unmap)(upload_ptr, 0, std::ptr::null());

            let b_init = [
                D3D12_RESOURCE_BARRIER::transition(
                    srv_ptr,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    uav_ptr,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ];
            (cl_vt.resource_barrier)(cl_ptr, 2, b_init.as_ptr());
            (cl_vt.copy_buffer_region)(cl_ptr, srv_ptr, 0, upload_ptr, 0, BYTES);
            let b_srv = [D3D12_RESOURCE_BARRIER::transition(
                srv_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )];
            (cl_vt.resource_barrier)(cl_ptr, 1, b_srv.as_ptr());

            let srv_vt = &*(*(srv_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let srv_va = (srv_vt.get_gpu_virtual_address)(srv_ptr);
            let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

            (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
            (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
            let consts = [c0, c1];
            (cl_vt.set_compute_root_32bit_constants)(
                cl_ptr,
                0,
                2,
                consts.as_ptr() as *const c_void,
                0,
            );
            (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, srv_va);
            (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

            let b_readback = [D3D12_RESOURCE_BARRIER::transition(
                uav_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )];
            (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
            (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, BYTES);

            // Half the iterations release BEFORE Close/Execute; the other half release AFTER
            // ExecuteCommandLists and BEFORE waiting on the fence.
            let release_before_close = (iter / 2) % 2 == 0;
            if release_before_close {
                com_release(upload_ptr);
                com_release(srv_ptr);
                com_release(uav_ptr);
            }

            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            let fence_target = u64::from(iter + 1);
            assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, fence_target), S_OK);

            if !release_before_close {
                com_release(upload_ptr);
                com_release(srv_ptr);
                com_release(uav_ptr);
            }

            assert_eq!(
                (f_vt.set_event_on_completion)(fence_ptr, fence_target, std::ptr::null_mut()),
                S_OK
            );

            let mut rb_map: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
                S_OK
            );
            let mut got = [0u32; LANES];
            std::ptr::copy_nonoverlapping(
                rb_map as *const u8,
                got.as_mut_ptr() as *mut u8,
                BYTES as usize,
            );
            (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

            let want: [u32; LANES] = std::array::from_fn(|i| {
                input_words[i]
                    .wrapping_add(c0)
                    .wrapping_add(c1)
                    .wrapping_add(i as u32)
            });
            assert_eq!(
                got, want,
                "iter {iter} 64-lane compute readback mismatch after immediate buffer Release"
            );
        }

        com_release(dev_heap);
        com_release(readback_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_deferred_buffer_release_before_fence_wait_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a clean-room SPIR-V 1.6 compute shader (`LocalSize 16 1 1`) that executes the exact
/// GPU binary-search lookup against `VaTableEntry` (32-byte stride) and routes misses to the
/// dedicated 68 KiB read-only zero-sentinel (loads) or writable scratch-sink (stores).
///
/// Push constants (`RootParameter::Constants { count: 12 }`, 48 bytes):
/// - `0..2`: `table_bda` (`u64`)
/// - `2`:    `entry_count` (`u32`)
/// - `3`:    `flags` (`u32`)
/// - `4..6`: `zero_sentinel_bda` (`u64`)
/// - `6..8`: `sink_sentinel_bda` (`u64`)
/// - `8..10`: `req_buf_bda` (`u64`) — array of 16 × 32-byte requests
///   (`+0x00 guest_va: u64`, `+0x08 access_bytes: u64`, `+0x10 op: u32 (0=read,1=write)`, `+0x14 write_val: u32`)
/// - `10..12`: `out_buf_bda` (`u64`) — array of 16 × 16-byte outputs
///   (`+0x00 resolved_bda: u64`, `+0x08 read_val: u32`, `+0x0C hit_flag: u32`)
fn build_va_table_lookup_compute_spirv() -> Vec<u32> {
    const MAGIC: u32 = 0x0723_0203;
    const VERSION: u32 = 0x0001_0600;
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_U_CONVERT: u32 = 113;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_IADD: u32 = 128;
    const OP_ISUB: u32 = 130;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_SELECT: u32 = 169;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_U_GREATER_THAN: u32 = 172;
    const OP_U_LESS_THAN: u32 = 176;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_AND: u32 = 199;
    const OP_PHI: u32 = 245;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_RETURN: u32 = 253;

    const CAP_SHADER: u32 = 1;
    const CAP_INT64: u32 = 11;
    const CAP_PSB: u32 = 5347;
    const ADDR_PSB64: u32 = 5348;
    const MEM_GLSL450: u32 = 1;
    const EXEC_GLCOMPUTE: u32 = 5;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const SC_INPUT: u32 = 1;
    const SC_PUSH_CONSTANT: u32 = 9;
    const SC_PSB: u32 = 5349;
    const DEC_BLOCK: u32 = 2;
    const DEC_BUILTIN: u32 = 11;
    const DEC_OFFSET: u32 = 35;
    const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    const MEM_ALIGNED: u32 = 2;

    struct Spv {
        next_id: u32,
        words: Vec<u32>,
    }
    impl Spv {
        fn new() -> Self {
            Self {
                next_id: 1,
                words: vec![MAGIC, VERSION, 0, 0, 0],
            }
        }
        fn id(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }
        fn op(&mut self, opcode: u32, operands: &[u32]) {
            let wc = (operands.len() as u32) + 1;
            self.words.push((wc << 16) | opcode);
            self.words.extend_from_slice(operands);
        }
        fn encode_str(s: &str) -> Vec<u32> {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            while !bytes.len().is_multiple_of(4) {
                bytes.push(0);
            }
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        fn finish(mut self) -> Vec<u32> {
            self.words[3] = self.next_id;
            self.words
        }
    }

    let mut s = Spv::new();
    s.op(OP_CAPABILITY, &[CAP_SHADER]);
    s.op(OP_CAPABILITY, &[CAP_INT64]);
    s.op(OP_CAPABILITY, &[CAP_PSB]);
    let ext = Spv::encode_str("SPV_KHR_physical_storage_buffer");
    s.op(OP_EXTENSION, &ext);
    s.op(OP_MEMORY_MODEL, &[ADDR_PSB64, MEM_GLSL450]);

    let main_fn = s.id();
    let var_push = s.id();
    let var_gid = s.id();
    let mut ep = vec![EXEC_GLCOMPUTE, main_fn];
    ep.extend(Spv::encode_str("main"));
    ep.push(var_push);
    ep.push(var_gid);
    s.op(OP_ENTRY_POINT, &ep);
    s.op(
        OP_EXECUTION_MODE,
        &[main_fn, EXEC_MODE_LOCAL_SIZE, 16, 1, 1],
    );

    // Decorations
    let ty_push_struct = s.id();
    s.op(OP_DECORATE, &[ty_push_struct, DEC_BLOCK]);
    for i in 0..12u32 {
        s.op(OP_MEMBER_DECORATE, &[ty_push_struct, i, DEC_OFFSET, i * 4]);
    }
    s.op(
        OP_DECORATE,
        &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );

    // Types
    let ty_void = s.id();
    s.op(OP_TYPE_VOID, &[ty_void]);
    let ty_bool = s.id();
    s.op(OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = s.id();
    s.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_u64 = s.id();
    s.op(OP_TYPE_INT, &[ty_u64, 64, 0]);
    let ty_uvec3 = s.id();
    s.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);

    let mut push_members = vec![ty_push_struct];
    push_members.extend([ty_u32; 12]);
    s.op(OP_TYPE_STRUCT, &push_members);

    let ty_ptr_push_struct = s.id();
    s.op(
        OP_TYPE_POINTER,
        &[ty_ptr_push_struct, SC_PUSH_CONSTANT, ty_push_struct],
    );
    let ty_ptr_push_u32 = s.id();
    s.op(
        OP_TYPE_POINTER,
        &[ty_ptr_push_u32, SC_PUSH_CONSTANT, ty_u32],
    );
    let ty_ptr_in_uvec3 = s.id();
    s.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    let ty_ptr_psb_u32 = s.id();
    s.op(OP_TYPE_POINTER, &[ty_ptr_psb_u32, SC_PSB, ty_u32]);
    let ty_ptr_psb_u64 = s.id();
    s.op(OP_TYPE_POINTER, &[ty_ptr_psb_u64, SC_PSB, ty_u64]);
    let ty_fn = s.id();
    s.op(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    // Constants
    let c_false = s.id();
    s.op(OP_CONSTANT_FALSE, &[ty_bool, c_false]);
    let c_u32: Vec<u32> = (0..12u32)
        .map(|v| {
            let id = s.id();
            s.op(OP_CONSTANT, &[ty_u32, id, v]);
            id
        })
        .collect();
    let const_u64 = |s: &mut Spv, val: u64| -> u32 {
        let id = s.id();
        s.op(OP_CONSTANT, &[ty_u64, id, val as u32, (val >> 32) as u32]);
        id
    };
    let c_u64_0 = const_u64(&mut s, 0);
    let c_u64_4 = const_u64(&mut s, 4);
    let c_u64_5 = const_u64(&mut s, 5);
    let c_u64_8 = const_u64(&mut s, 8);
    let c_u64_12 = const_u64(&mut s, 12);
    let c_u64_16 = const_u64(&mut s, 16);
    let c_u64_20 = const_u64(&mut s, 20);
    let c_u64_32 = const_u64(&mut s, 32);
    let c_u64_mask16 = const_u64(&mut s, nyxia_d3d12::cmdlist::VA_SENTINEL_OFFSET_MASK_16);

    // Global variables
    s.op(
        OP_VARIABLE,
        &[ty_ptr_push_struct, var_push, SC_PUSH_CONSTANT],
    );
    s.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    // Helpers for loading push constants and PSB scalars
    let load_pc_u32 = |s: &mut Spv, idx: usize| -> u32 {
        let ptr = s.id();
        s.op(
            OP_ACCESS_CHAIN,
            &[ty_ptr_push_u32, ptr, var_push, c_u32[idx]],
        );
        let val = s.id();
        s.op(OP_LOAD, &[ty_u32, val, ptr]);
        val
    };
    let load_pc_u64 = |s: &mut Spv, idx: usize| -> u32 {
        let lo32 = load_pc_u32(s, idx);
        let hi32 = load_pc_u32(s, idx + 1);
        let lo64 = s.id();
        s.op(OP_U_CONVERT, &[ty_u64, lo64, lo32]);
        let hi64 = s.id();
        s.op(OP_U_CONVERT, &[ty_u64, hi64, hi32]);
        let hi_sh = s.id();
        s.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, hi_sh, hi64, c_u64_32]);
        let full = s.id();
        s.op(OP_BITWISE_OR, &[ty_u64, full, lo64, hi_sh]);
        full
    };
    let load_psb_u64 = |s: &mut Spv, addr: u32| -> u32 {
        let ptr = s.id();
        s.op(OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u64, ptr, addr]);
        let val = s.id();
        s.op(OP_LOAD, &[ty_u64, val, ptr, MEM_ALIGNED, 8]);
        val
    };
    let load_psb_u32 = |s: &mut Spv, addr: u32| -> u32 {
        let ptr = s.id();
        s.op(OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, ptr, addr]);
        let val = s.id();
        s.op(OP_LOAD, &[ty_u32, val, ptr, MEM_ALIGNED, 4]);
        val
    };
    let store_psb_u64 = |s: &mut Spv, addr: u32, val: u32| {
        let ptr = s.id();
        s.op(OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u64, ptr, addr]);
        s.op(OP_STORE, &[ptr, val, MEM_ALIGNED, 8]);
    };
    let store_psb_u32 = |s: &mut Spv, addr: u32, val: u32| {
        let ptr = s.id();
        s.op(OP_CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, ptr, addr]);
        s.op(OP_STORE, &[ptr, val, MEM_ALIGNED, 4]);
    };

    // Pre-allocate labels
    let lbl_entry = s.id();
    let lbl_loop_hdr = s.id();
    let lbl_loop_body = s.id();
    let lbl_loop_cont = s.id();
    let lbl_loop_merge = s.id();
    let lbl_check_cand = s.id();
    let lbl_check_merge = s.id();
    let lbl_do_write = s.id();
    let lbl_do_read = s.id();
    let lbl_op_merge = s.id();

    s.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    s.op(OP_LABEL, &[lbl_entry]);

    let table_bda = load_pc_u64(&mut s, 0);
    let entry_count = load_pc_u32(&mut s, 2);
    let zero_sentinel_bda = load_pc_u64(&mut s, 4);
    let sink_sentinel_bda = load_pc_u64(&mut s, 6);
    let req_buf_bda = load_pc_u64(&mut s, 8);
    let out_buf_bda = load_pc_u64(&mut s, 10);

    let gid_vec = s.id();
    s.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    let lane = s.id();
    s.op(OP_COMPOSITE_EXTRACT, &[ty_u32, lane, gid_vec, 0]);
    let lane64 = s.id();
    s.op(OP_U_CONVERT, &[ty_u64, lane64, lane]);

    // Load request[lane] (32-byte stride: lane64 << 5)
    let req_off = s.id();
    s.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, req_off, lane64, c_u64_5]);
    let req_base = s.id();
    s.op(OP_IADD, &[ty_u64, req_base, req_buf_bda, req_off]);
    let guest_va = load_psb_u64(&mut s, req_base);
    let req_acc_addr = s.id();
    s.op(OP_IADD, &[ty_u64, req_acc_addr, req_base, c_u64_8]);
    let access_bytes = load_psb_u64(&mut s, req_acc_addr);
    let req_op_addr = s.id();
    s.op(OP_IADD, &[ty_u64, req_op_addr, req_base, c_u64_16]);
    let op_kind = load_psb_u32(&mut s, req_op_addr);
    let req_wv_addr = s.id();
    s.op(OP_IADD, &[ty_u64, req_wv_addr, req_base, c_u64_20]);
    let write_val = load_psb_u32(&mut s, req_wv_addr);

    // Binary search [lo=0, hi=entry_count) for first entry with guest_va_start > guest_va
    let phi_lo = s.id();
    let phi_hi = s.id();
    let lo_next = s.id();
    let hi_next = s.id();
    s.op(OP_BRANCH, &[lbl_loop_hdr]);

    s.op(OP_LABEL, &[lbl_loop_hdr]);
    s.op(
        OP_PHI,
        &[ty_u32, phi_lo, c_u32[0], lbl_entry, lo_next, lbl_loop_cont],
    );
    s.op(
        OP_PHI,
        &[
            ty_u32,
            phi_hi,
            entry_count,
            lbl_entry,
            hi_next,
            lbl_loop_cont,
        ],
    );
    let loop_cond = s.id();
    s.op(OP_U_LESS_THAN, &[ty_bool, loop_cond, phi_lo, phi_hi]);
    s.op(OP_LOOP_MERGE, &[lbl_loop_merge, lbl_loop_cont, 0]);
    s.op(
        OP_BRANCH_CONDITIONAL,
        &[loop_cond, lbl_loop_body, lbl_loop_merge],
    );

    s.op(OP_LABEL, &[lbl_loop_body]);
    let span = s.id();
    s.op(OP_ISUB, &[ty_u32, span, phi_hi, phi_lo]);
    let half = s.id();
    s.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, half, span, c_u32[1]]);
    let mid = s.id();
    s.op(OP_IADD, &[ty_u32, mid, phi_lo, half]);
    let mid64 = s.id();
    s.op(OP_U_CONVERT, &[ty_u64, mid64, mid]);
    let e_off = s.id();
    s.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, e_off, mid64, c_u64_5]);
    let e_addr = s.id();
    s.op(OP_IADD, &[ty_u64, e_addr, table_bda, e_off]);
    let mid_guest_va = load_psb_u64(&mut s, e_addr);
    let le = s.id();
    s.op(OP_U_LESS_THAN_EQUAL, &[ty_bool, le, mid_guest_va, guest_va]);
    let mid_p1 = s.id();
    s.op(OP_IADD, &[ty_u32, mid_p1, mid, c_u32[1]]);
    s.op(OP_SELECT, &[ty_u32, lo_next, le, mid_p1, phi_lo]);
    s.op(OP_SELECT, &[ty_u32, hi_next, le, phi_hi, mid]);
    s.op(OP_BRANCH, &[lbl_loop_cont]);

    s.op(OP_LABEL, &[lbl_loop_cont]);
    s.op(OP_BRANCH, &[lbl_loop_hdr]);

    // Check candidate `lo - 1` if `lo > 0 && guest_va != 0 && access_bytes != 0`
    s.op(OP_LABEL, &[lbl_loop_merge]);
    let lo_gt_0 = s.id();
    s.op(OP_U_GREATER_THAN, &[ty_bool, lo_gt_0, phi_lo, c_u32[0]]);
    let va_nz = s.id();
    s.op(OP_I_NOT_EQUAL, &[ty_bool, va_nz, guest_va, c_u64_0]);
    let acc_nz = s.id();
    s.op(OP_I_NOT_EQUAL, &[ty_bool, acc_nz, access_bytes, c_u64_0]);
    let c1 = s.id();
    s.op(OP_LOGICAL_AND, &[ty_bool, c1, lo_gt_0, va_nz]);
    let has_cand = s.id();
    s.op(OP_LOGICAL_AND, &[ty_bool, has_cand, c1, acc_nz]);
    s.op(OP_SELECTION_MERGE, &[lbl_check_merge, 0]);
    s.op(
        OP_BRANCH_CONDITIONAL,
        &[has_cand, lbl_check_cand, lbl_check_merge],
    );

    s.op(OP_LABEL, &[lbl_check_cand]);
    let idx = s.id();
    s.op(OP_ISUB, &[ty_u32, idx, phi_lo, c_u32[1]]);
    let idx64 = s.id();
    s.op(OP_U_CONVERT, &[ty_u64, idx64, idx]);
    let cand_off = s.id();
    s.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, cand_off, idx64, c_u64_5]);
    let cand_base = s.id();
    s.op(OP_IADD, &[ty_u64, cand_base, table_bda, cand_off]);
    let cand_gstart = load_psb_u64(&mut s, cand_base);
    let cand_len_addr = s.id();
    s.op(OP_IADD, &[ty_u64, cand_len_addr, cand_base, c_u64_8]);
    let cand_len = load_psb_u64(&mut s, cand_len_addr);
    let cand_hbda_addr = s.id();
    s.op(OP_IADD, &[ty_u64, cand_hbda_addr, cand_base, c_u64_16]);
    let cand_hbda = load_psb_u64(&mut s, cand_hbda_addr);

    let off = s.id();
    s.op(OP_ISUB, &[ty_u64, off, guest_va, cand_gstart]);
    let in_len = s.id();
    s.op(OP_U_LESS_THAN, &[ty_bool, in_len, off, cand_len]);
    let rem = s.id();
    s.op(OP_ISUB, &[ty_u64, rem, cand_len, off]);
    let fits = s.id();
    s.op(OP_U_LESS_THAN_EQUAL, &[ty_bool, fits, access_bytes, rem]);
    let cand_hit = s.id();
    s.op(OP_LOGICAL_AND, &[ty_bool, cand_hit, in_len, fits]);
    let cand_resolved = s.id();
    s.op(OP_IADD, &[ty_u64, cand_resolved, cand_hbda, off]);
    s.op(OP_BRANCH, &[lbl_check_merge]);

    s.op(OP_LABEL, &[lbl_check_merge]);
    let is_hit = s.id();
    s.op(
        OP_PHI,
        &[
            ty_bool,
            is_hit,
            c_false,
            lbl_loop_merge,
            cand_hit,
            lbl_check_cand,
        ],
    );
    let hit_bda = s.id();
    s.op(
        OP_PHI,
        &[
            ty_u64,
            hit_bda,
            c_u64_0,
            lbl_loop_merge,
            cand_resolved,
            lbl_check_cand,
        ],
    );

    let is_write = s.id();
    s.op(OP_I_NOT_EQUAL, &[ty_bool, is_write, op_kind, c_u32[0]]);
    let masked_off = s.id();
    s.op(
        OP_BITWISE_AND,
        &[ty_u64, masked_off, guest_va, c_u64_mask16],
    );
    let zero_fb = s.id();
    s.op(OP_IADD, &[ty_u64, zero_fb, zero_sentinel_bda, masked_off]);
    let sink_fb = s.id();
    s.op(OP_IADD, &[ty_u64, sink_fb, sink_sentinel_bda, masked_off]);
    let miss_bda = s.id();
    s.op(OP_SELECT, &[ty_u64, miss_bda, is_write, sink_fb, zero_fb]);
    let final_bda = s.id();
    s.op(OP_SELECT, &[ty_u64, final_bda, is_hit, hit_bda, miss_bda]);

    s.op(OP_SELECTION_MERGE, &[lbl_op_merge, 0]);
    s.op(
        OP_BRANCH_CONDITIONAL,
        &[is_write, lbl_do_write, lbl_do_read],
    );

    s.op(OP_LABEL, &[lbl_do_write]);
    store_psb_u32(&mut s, final_bda, write_val);
    s.op(OP_BRANCH, &[lbl_op_merge]);

    s.op(OP_LABEL, &[lbl_do_read]);
    let loaded_val = load_psb_u32(&mut s, final_bda);
    s.op(OP_BRANCH, &[lbl_op_merge]);

    s.op(OP_LABEL, &[lbl_op_merge]);
    let out_val = s.id();
    s.op(
        OP_PHI,
        &[
            ty_u32,
            out_val,
            c_u32[0],
            lbl_do_write,
            loaded_val,
            lbl_do_read,
        ],
    );
    let hit_u32 = s.id();
    s.op(OP_SELECT, &[ty_u32, hit_u32, is_hit, c_u32[1], c_u32[0]]);

    // Store output[lane] (16-byte stride: lane64 << 4)
    let out_off = s.id();
    s.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u64, out_off, lane64, c_u64_4]);
    let out_base = s.id();
    s.op(OP_IADD, &[ty_u64, out_base, out_buf_bda, out_off]);
    store_psb_u64(&mut s, out_base, final_bda);
    let out_val_addr = s.id();
    s.op(OP_IADD, &[ty_u64, out_val_addr, out_base, c_u64_8]);
    store_psb_u32(&mut s, out_val_addr, out_val);
    let out_hit_addr = s.id();
    s.op(OP_IADD, &[ty_u64, out_hit_addr, out_base, c_u64_12]);
    store_psb_u32(&mut s, out_hit_addr, hit_u32);

    s.op(OP_RETURN, &[]);
    s.op(OP_FUNCTION_END, &[]);
    s.finish()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_va_table_gpu_lookup_and_sentinels_e2e_zero_validation_errors() {
    use gantry_host_api::command::{CommandListKind, DispatchArgs, RootConstants, SubmitDesc};
    use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    };
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
    use nyxia_d3d12::cmdlist::{
        BufferAddressRegistry, GpuVaTableOwner, VA_SENTINEL_ALLOC_BYTES, sentinel_load_bda,
        sentinel_store_bda,
    };
    use nyxia_d3d12::exports::XboxPageMappingOp;
    use nyxia_d3d12::resource::{DeferredBufferReaper, DeviceTimeline};

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();

    let registry = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let owner = GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&registry),
        Arc::clone(&reaper),
    );

    let rw_usage = BufferUsage {
        shader_read: true,
        unordered_access: true,
        copy_source: true,
        copy_dest: true,
        ..BufferUsage::default()
    };

    // Allocate 3 live target buffers (4 KiB each) + request buffer (512 B) + output buffer (256 B).
    let buf_a = host
        .create_buffer(&BufferDesc::new(4096, rw_usage).in_memory(MemoryClass::Upload))
        .expect("buf_a");
    let buf_b = host
        .create_buffer(&BufferDesc::new(4096, rw_usage).in_memory(MemoryClass::Upload))
        .expect("buf_b");
    let buf_c = host
        .create_buffer(&BufferDesc::new(4096, rw_usage).in_memory(MemoryClass::Upload))
        .expect("buf_c");
    let req_buf = host
        .create_buffer(&BufferDesc::new(16 * 32, rw_usage).in_memory(MemoryClass::Upload))
        .expect("req_buf");
    let out_buf = host
        .create_buffer(&BufferDesc::new(16 * 16, rw_usage).in_memory(MemoryClass::Upload))
        .expect("out_buf");

    let bda_a = host.buffer_address(buf_a).expect("bda_a");
    let bda_b = host.buffer_address(buf_b).expect("bda_b");
    let bda_c = host.buffer_address(buf_c).expect("bda_c");
    let req_bda = host.buffer_address(req_buf).expect("req_bda");
    let out_bda = host.buffer_address(out_buf).expect("out_bda");

    // Pre-fill buf_a, buf_b, buf_c with distinct recognizable u32 patterns.
    let fill_words = |buf_id, tag: u32| {
        let mut words = [0u32; 1024];
        for (i, w) in words.iter_mut().enumerate() {
            *w = tag | (i as u32);
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut mapped = host.map_buffer(buf_id, 0, 4096).expect("map fill");
        mapped.write(0, &bytes).expect("write fill");
        host.unmap_buffer(mapped);
    };
    fill_words(buf_a, 0xA000_0000);
    fill_words(buf_b, 0xB000_0000);
    fill_words(buf_c, 0xC000_0000);

    // Register:
    // - buf_a at 0x1_0000_0000 (4 KiB UMA slab)
    // - buf_b at 0x1_0000_0400 (1 KiB committed buffer shadowing middle of buf_a!)
    // - buf_c at 0x2_0000_0000 (4 KiB committed buffer) + placed extent [0x2_0000_0000 .. +256 B)
    // - UpdatePageMappingsX sparse alias 0x3_0000_0000 (64 KiB) -> 0x2_0000_0000 (intersects buf_c)
    registry.insert_uma_slab(0x1_0000_0000, 4096, buf_a);
    registry.insert(0x1_0000_0400, 1024, buf_b);
    registry.insert(0x2_0000_0000, 4096, buf_c);
    let _placed_tok = registry
        .insert_placed_extent(0x2_0000_0000, 256)
        .expect("placed token");
    registry.apply_page_mapping_ops(&[XboxPageMappingOp::Map {
        dest_va: 0x3_0000_0000,
        backing_va: 0x2_0000_0000,
        byte_len: 64 * 1024,
    }]);

    // Build compute pipeline from our raw SPIR-V VA-lookup shader.
    let rs = host
        .create_root_signature(&RootSignatureDesc {
            parameters: &[RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 12,
            }],
            static_samplers: &[],
        })
        .expect("root sig");
    let spirv_words = build_va_table_lookup_compute_spirv();
    let pso = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs,
            ShaderDesc {
                stage: ShaderStage::Compute,
                code: ShaderCode::Spirv(&spirv_words),
                entry_point: "main",
            },
        ))
        .expect("compute pipeline");

    #[derive(Clone, Copy)]
    struct Req {
        guest_va: u64,
        access_bytes: u64,
        op: u32,
        write_val: u32,
    }
    let requests: [Req; 16] = [
        // 0: Valid read from buf_a prefix
        Req {
            guest_va: 0x1_0000_0000,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 1: Valid read from LIFO-overlapped buf_b (shadows buf_a+0x400)
        Req {
            guest_va: 0x1_0000_0400,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 2: Valid read from buf_a suffix after buf_b (buf_a+0x800 -> word 512)
        Req {
            guest_va: 0x1_0000_0800,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 3: Valid read from buf_c at exact placed extent end-4 (word 63)
        Req {
            guest_va: 0x2_0000_00FC,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 4: Straddling OOB read across placed extent boundary (remaining 4 < 8) -> zero sentinel
        Req {
            guest_va: 0x2_0000_00FC,
            access_bytes: 8,
            op: 0,
            write_val: 0,
        },
        // 5: Valid read via UpdatePageMappingsX sparse alias -> buf_c[4]
        Req {
            guest_va: 0x3_0000_0010,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 6: Unmapped unaligned guest VA read -> zero sentinel
        Req {
            guest_va: 0xDEAD_0000_1237,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 7: Zero guest VA read -> zero sentinel
        Req {
            guest_va: 0,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 8: Valid write to buf_a[4]
        Req {
            guest_va: 0x1_0000_0010,
            access_bytes: 4,
            op: 1,
            write_val: 0xCAFE_1111,
        },
        // 9: Valid write to LIFO-overlapped buf_b[4] (must NOT touch buf_a!)
        Req {
            guest_va: 0x1_0000_0410,
            access_bytes: 4,
            op: 1,
            write_val: 0xBEEF_2222,
        },
        // 10: Unmapped OOB write -> sink sentinel (must NOT corrupt zero sentinel or live bufs)
        Req {
            guest_va: 0x9_9999_0020,
            access_bytes: 4,
            op: 1,
            write_val: 0xBAD0_DEAD,
        },
        // 11: Straddling OOB write at buf_a end-4 (8 bytes) -> sink sentinel
        Req {
            guest_va: 0x1_0000_0FFC,
            access_bytes: 8,
            op: 1,
            write_val: 0xBAD1_DEAD,
        },
        // 12: High-tail OOB write (0xFFFF masked to 0xFFF0 + tail slack) -> sink sentinel
        Req {
            guest_va: 0x7_0000_FFFF,
            access_bytes: 4,
            op: 1,
            write_val: 0xBAD2_DEAD,
        },
        // 13: High-tail OOB read (0xFFFF masked to 0xFFF0 + tail slack) -> zero sentinel (still 0!)
        Req {
            guest_va: 0x7_0000_FFFF,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 14: Unmapped gap read between buf_a and buf_c -> zero sentinel
        Req {
            guest_va: 0x1_8000_0000,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
        // 15: Exact end boundary read (buf_a end) -> zero sentinel
        Req {
            guest_va: 0x1_0000_1000,
            access_bytes: 4,
            op: 0,
            write_val: 0,
        },
    ];
    let write_requests = || {
        let mut bytes = Vec::with_capacity(16 * 32);
        for r in &requests {
            bytes.extend_from_slice(&r.guest_va.to_le_bytes());
            bytes.extend_from_slice(&r.access_bytes.to_le_bytes());
            bytes.extend_from_slice(&r.op.to_le_bytes());
            bytes.extend_from_slice(&r.write_val.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        let mut mapped = host.map_buffer(req_buf, 0, 16 * 32).expect("map req");
        mapped.write(0, &bytes).expect("write req");
        host.unmap_buffer(mapped);
    };
    write_requests();

    // Pass 1: Upload v1 via `sync_snapshot_with_copy` (device-local table + GlobalBarrier) and dispatch!
    let cmd1 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd1");
    host.begin_command_list(cmd1).expect("begin cmd1");
    let upload1 = owner
        .sync_snapshot_with_copy(cmd1, CommandListKind::Compute)
        .expect("sync v1");
    assert!(upload1.uploaded_new_version);
    assert_eq!(upload1.binding.header.version, 1);

    let hdr1 = upload1.binding.header;
    let table1_buf = upload1.binding.table_buffer;
    let zero_sentinel_buf = upload1.binding.zero_sentinel_buffer;
    let shader_dw = hdr1.to_shader_dwords();
    let pc1: [u32; 12] = [
        shader_dw[0],
        shader_dw[1],
        shader_dw[2],
        shader_dw[3],
        shader_dw[4],
        shader_dw[5],
        shader_dw[6],
        shader_dw[7],
        req_bda as u32,
        (req_bda >> 32) as u32,
        out_bda as u32,
        (out_bda >> 32) as u32,
    ];
    host.bind_compute_pipeline(cmd1, pso).expect("bind pso");
    host.set_root_constants(
        cmd1,
        RootConstants {
            parameter: 0,
            data: &pc1,
        },
    )
    .expect("set pc1");
    host.dispatch(cmd1, DispatchArgs { x: 1, y: 1, z: 1 })
        .expect("dispatch 1");
    host.global_barriers(
        cmd1,
        &[GlobalBarrier {
            before: SyncStages::COMPUTE_SHADING,
            before_access: MemoryAccess::SHADER_WRITE,
            after: SyncStages::ALL,
            after_access: MemoryAccess::ANY_READ,
        }],
    )
    .expect("post-dispatch barrier");
    host.end_command_list(cmd1).expect("end cmd1");

    let fence = host.create_fence(0).expect("fence");
    host.submit(&SubmitDesc::new(&[cmd1]).signalling(fence, 1))
        .expect("submit 1");
    host.wait_fence(fence, 1, Some(5_000_000_000))
        .expect("wait 1");
    upload1.commit_after_submit();
    host.destroy_command_list(cmd1);

    // Read back outputs from Pass 1.
    let read_outputs = || -> [(u64, u32, u32); 16] {
        let mut raw = [0u8; 16 * 16];
        let mut mapped = host.map_buffer(out_buf, 0, 16 * 16).expect("map out");
        mapped.read(0, &mut raw).expect("read out");
        host.unmap_buffer(mapped);
        std::array::from_fn(|i| {
            let b = &raw[i * 16..(i + 1) * 16];
            (
                u64::from_le_bytes(b[0..8].try_into().unwrap()),
                u32::from_le_bytes(b[8..12].try_into().unwrap()),
                u32::from_le_bytes(b[12..16].try_into().unwrap()),
            )
        })
    };
    let read_word = |buf_id, word_idx: usize| -> u32 {
        let mut raw = [0u8; 4];
        let mut mapped = host
            .map_buffer(buf_id, (word_idx * 4) as u64, 4)
            .expect("map word");
        mapped.read(0, &mut raw).expect("read word");
        host.unmap_buffer(mapped);
        u32::from_le_bytes(raw)
    };

    let out1 = read_outputs();
    // Hits:
    assert_eq!(out1[0], (bda_a, 0xA000_0000, 1), "lane 0 buf_a prefix");
    assert_eq!(out1[1], (bda_b, 0xB000_0000, 1), "lane 1 LIFO buf_b");
    assert_eq!(
        out1[2],
        (bda_a + 0x800, 0xA000_0000 | 512, 1),
        "lane 2 buf_a suffix"
    );
    assert_eq!(
        out1[3],
        (bda_c + 0xFC, 0xC000_0000 | 63, 1),
        "lane 3 placed end-4"
    );
    assert_eq!(
        out1[5],
        (bda_c + 0x10, 0xC000_0000 | 4, 1),
        "lane 5 sparse alias"
    );
    assert_eq!(out1[8], (bda_a + 0x10, 0, 1), "lane 8 valid write buf_a");
    assert_eq!(out1[9], (bda_b + 0x10, 0, 1), "lane 9 valid write buf_b");

    // Misses -> zero sentinel (loads) or sink sentinel (stores):
    for &(lane, guest_va, is_write) in &[
        (4usize, 0x2_0000_00FCu64, false),
        (6, 0xDEAD_0000_1237, false),
        (7, 0, false),
        (10, 0x9_9999_0020, true),
        (11, 0x1_0000_0FFC, true),
        (12, 0x7_0000_FFFF, true),
        (13, 0x7_0000_FFFF, false),
        (14, 0x1_8000_0000, false),
        (15, 0x1_0000_1000, false),
    ] {
        let want_bda = if is_write {
            sentinel_store_bda(hdr1.sink_sentinel_bda, guest_va)
        } else {
            sentinel_load_bda(hdr1.zero_sentinel_bda, guest_va)
        };
        assert_eq!(
            out1[lane],
            (want_bda, 0, 0),
            "lane {lane} OOB sentinel fallback mismatch"
        );
    }

    // Verify valid writes landed in exact target buffers and OOB writes corrupted NOTHING!
    assert_eq!(read_word(buf_a, 4), 0xCAFE_1111);
    assert_eq!(read_word(buf_b, 4), 0xBEEF_2222);
    // buf_a at offset 0x410 (word 260) was shadowed by buf_b, so it MUST be untouched!
    assert_eq!(read_word(buf_a, 260), 0xA000_0000 | 260);
    // buf_a tail word 1023 (straddled by lane 11 OOB write) MUST be untouched!
    assert_eq!(read_word(buf_a, 1023), 0xA000_0000 | 1023);
    // Dedicated read-only zero_sentinel MUST remain 100% zero across all 68 KiB!
    {
        let mut zero_bytes = vec![0xFFu8; VA_SENTINEL_ALLOC_BYTES as usize];
        let mut mapped = host
            .map_buffer(zero_sentinel_buf, 0, VA_SENTINEL_ALLOC_BYTES)
            .expect("map zero sentinel");
        mapped.read(0, &mut zero_bytes).expect("read zero sentinel");
        host.unmap_buffer(mapped);
        assert!(
            zero_bytes.iter().all(|&b| b == 0),
            "zero sentinel was corrupted by OOB stores!"
        );
    }

    // Pass 2: Remove buf_b from registry -> publish v2 via `sync_snapshot_with_copy`!
    // Lane 1 (0x1_0000_0400) must now resolve to buf_a + 0x400 (word 256)!
    registry.remove_by_id(buf_b);
    let cmd2 = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmd2");
    host.begin_command_list(cmd2).expect("begin cmd2");
    let upload2 = owner
        .sync_snapshot_with_copy(cmd2, CommandListKind::Compute)
        .expect("sync v2");
    assert!(upload2.uploaded_new_version);
    assert_eq!(upload2.binding.header.version, 2);
    assert_ne!(upload2.binding.table_buffer, table1_buf);

    let hdr2 = upload2.binding.header;
    let shader_dw2 = hdr2.to_shader_dwords();
    let pc2: [u32; 12] = [
        shader_dw2[0],
        shader_dw2[1],
        shader_dw2[2],
        shader_dw2[3],
        shader_dw2[4],
        shader_dw2[5],
        shader_dw2[6],
        shader_dw2[7],
        req_bda as u32,
        (req_bda >> 32) as u32,
        out_bda as u32,
        (out_bda >> 32) as u32,
    ];
    host.bind_compute_pipeline(cmd2, pso).expect("bind pso 2");
    host.set_root_constants(
        cmd2,
        RootConstants {
            parameter: 0,
            data: &pc2,
        },
    )
    .expect("set pc2");
    host.dispatch(cmd2, DispatchArgs { x: 1, y: 1, z: 1 })
        .expect("dispatch 2");
    host.global_barriers(
        cmd2,
        &[GlobalBarrier {
            before: SyncStages::COMPUTE_SHADING,
            before_access: MemoryAccess::SHADER_WRITE,
            after: SyncStages::ALL,
            after_access: MemoryAccess::ANY_READ,
        }],
    )
    .expect("post-dispatch barrier 2");
    host.end_command_list(cmd2).expect("end cmd2");

    host.submit(&SubmitDesc::new(&[cmd2]).signalling(fence, 2))
        .expect("submit 2");
    host.wait_fence(fence, 2, Some(5_000_000_000))
        .expect("wait 2");
    upload2.commit_after_submit();
    host.destroy_command_list(cmd2);

    let out2 = read_outputs();
    assert_eq!(
        out2[1],
        (bda_a + 0x400, 0xA000_0000 | 256, 1),
        "lane 1 must fall through to buf_a+0x400 after buf_b removal in v2"
    );

    // Clean teardown
    drop(owner);
    let _ = reaper.drain_live(&*host);
    let _ = host.wait_idle();
    host.destroy_fence(fence);
    host.destroy_compute_pipeline(pso);
    host.destroy_root_signature(rs);
    host.destroy_buffer(out_buf);
    host.destroy_buffer(req_buf);
    host.destroy_buffer(buf_c);
    host.destroy_buffer(buf_b);
    host.destroy_buffer(buf_a);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_va_table_gpu_lookup_and_sentinels_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a clean-room DXIL compute shader exercising `#934` VA->BDA translation over
/// second-order guest pointers read from root UAV `u0`:
/// - `global_load_dword`, `s_load_dword`, straddling `global_load_dwordx4`
/// - `global_store_dword`, straddling `global_store_dwordx4`
/// - `global_atomic_add`, `global_atomic_fmax` (CAS loop)
/// - unmapped OOB store -> unmapped OOB load / atomic_add / atomic_fmax (proving atomics skip
///   and return 0 rather than touching `sink_sentinel`), straddling `end-2` atomic, and null-VA load.
fn build_dxil_va_translate_e2e_dxbc() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4);

    // TYPE_BLOCK_ID (17)
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[1]); // 1: i1
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[32]); // 3: i32
    bw.unabbrev(7, &[64]); // 4: i64
    bw.unabbrev(3, &[]); // 5: f32
    bw.unabbrev(6, &[]); // 6: handle (opaque)
    bw.unabbrev(18, &[0, 4, 4, 4, 4, 3]); // 7: {i64,i64,i64,i64,i32} (rawBufferLoad.i64)
    bw.unabbrev(18, &[0, 3, 3, 3, 3]); // 8: {i32,i32,i32,i32} (dwordx4)
    bw.unabbrev(21, &[0, 0]); // 9: void()
    bw.unabbrev(21, &[0, 6, 3, 2, 3, 3, 1]); // 10: createHandle
    bw.unabbrev(21, &[0, 7, 3, 6, 3, 3, 2, 3]); // 11: rawBufferLoad.i64
    bw.unabbrev(21, &[0, 0, 3, 6, 3, 3, 3, 3, 3, 3, 2, 3]); // 12: rawBufferStore.i32
    bw.unabbrev(21, &[0, 3, 3, 4, 3, 3]); // 13: global_load_dword / s_load_dword
    bw.unabbrev(21, &[0, 8, 3, 4, 3, 3]); // 14: global_load_dwordx4
    bw.unabbrev(21, &[0, 0, 3, 4, 3, 3, 3]); // 15: global_store_dword
    bw.unabbrev(21, &[0, 0, 3, 4, 8, 3, 3]); // 16: global_store_dwordx4
    bw.unabbrev(21, &[0, 3, 3, 4, 3]); // 17: global_atomic_add
    bw.unabbrev(21, &[0, 5, 3, 4, 5]); // 18: global_atomic_fmax
    bw.end_block();

    // Functions (val IDs 0..=9)
    bw.unabbrev(8, &[9, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[10, 0, 1, 0]); // 1: dx.op.createHandle
    bw.unabbrev(8, &[11, 0, 1, 0]); // 2: dx.op.rawBufferLoad.i64
    bw.unabbrev(8, &[12, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32
    bw.unabbrev(8, &[13, 0, 1, 0]); // 4: xbox.global_load_dword_with_cache
    bw.unabbrev(8, &[14, 0, 1, 0]); // 5: xbox.global_load_dwordx4_with_cache
    bw.unabbrev(8, &[13, 0, 1, 0]); // 6: xbox.s_load_dword_with_cache
    bw.unabbrev(8, &[15, 0, 1, 0]); // 7: xbox.global_store_dword_with_cache
    bw.unabbrev(8, &[16, 0, 1, 0]); // 8: xbox.global_store_dwordx4_with_cache
    bw.unabbrev(8, &[17, 0, 1, 0]); // 9: xbox.global_atomic_add
    bw.unabbrev(8, &[18, 0, 1, 0]); // 10: xbox.global_atomic_fmax

    // Global constants (val IDs 11..)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[3]); // i32
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 11: 0
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 12: 1
    bw.unabbrev(4, &[dxil_sign_rot(4)]); // 13: 4
    bw.unabbrev(4, &[dxil_sign_rot(11)]); // 14: 11 (RawBuffer)
    bw.unabbrev(4, &[dxil_sign_rot(0xBEEF_0001u32 as i32 as i64)]); // 15
    bw.unabbrev(4, &[dxil_sign_rot(0xBEEF_0002u32 as i32 as i64)]); // 16
    bw.unabbrev(4, &[dxil_sign_rot(0xBEEF_0003u32 as i32 as i64)]); // 17
    bw.unabbrev(4, &[dxil_sign_rot(0xBEEF_0004u32 as i32 as i64)]); // 18
    bw.unabbrev(1, &[8]); // {i32,i32,i32,i32}
    bw.unabbrev(7, &[15, 16, 17, 18]); // 19: aggregate storex4 payload
    bw.end_block();

    // VALUE_SYMTAB_BLOCK (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.createHandle");
    bw.unabbrev_str(1, &[2], "dx.op.rawBufferLoad.i64");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.unabbrev_str(1, &[4], "xbox.global_load_dword_with_cache");
    bw.unabbrev_str(1, &[5], "xbox.global_load_dwordx4_with_cache");
    bw.unabbrev_str(1, &[6], "xbox.s_load_dword_with_cache");
    bw.unabbrev_str(1, &[7], "xbox.global_store_dword_with_cache");
    bw.unabbrev_str(1, &[8], "xbox.global_store_dwordx4_with_cache");
    bw.unabbrev_str(1, &[9], "xbox.global_atomic_add");
    bw.unabbrev_str(1, &[10], "xbox.global_atomic_fmax");
    bw.end_block();

    // METADATA_BLOCK (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "main"); // md 0
    bw.unabbrev(2, &[3, 13]); // md 1: 4 (numThreads tag)
    bw.unabbrev(2, &[3, 12]); // md 2: 1
    bw.unabbrev(3, &[3, 3, 3]); // md 3: [1, 1, 1]
    bw.unabbrev(3, &[2, 4]); // md 4: props
    bw.unabbrev(2, &[9, 0]); // md 5: fn main
    bw.unabbrev(3, &[6, 1, 0, 0, 5]); // md 6: entryPoint
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[6]);
    bw.unabbrev_str(1, &[], "u0"); // md 7
    bw.unabbrev(2, &[3, 11]); // md 8: 0
    bw.unabbrev(2, &[3, 14]); // md 9: 11 (RawBuffer)
    bw.unabbrev(3, &[9, 0, 8, 9, 9, 3, 10, 0, 0]); // md 10: uav desc
    bw.unabbrev(3, &[11]); // md 11: uav list
    bw.unabbrev(3, &[0, 12, 0, 0]); // md 12: dx.resources
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[12]);
    bw.end_block();

    // FUNCTION_BLOCK (12) for `main`
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]); // 1 block
    let mut nv = 20usize;
    let mut local_consts: Vec<(usize, u64, u64)> = Vec::new(); // (ty, rec_code, val)
    let mut add_lc_i32 = |v: i64, nv: &mut usize| -> usize {
        let id = *nv;
        *nv += 1;
        local_consts.push((3, 4, dxil_sign_rot(v)));
        id
    };
    let c0 = add_lc_i32(0, &mut nv);
    let c4 = add_lc_i32(4, &mut nv);
    let c8 = add_lc_i32(8, &mut nv);
    let c32 = add_lc_i32(32, &mut nv);
    let c42 = add_lc_i32(42, &mut nv);
    let c57 = add_lc_i32(57, &mut nv);
    let c64 = add_lc_i32(64, &mut nv);
    let c77 = add_lc_i32(77, &mut nv);
    let c99 = add_lc_i32(99, &mut nv);
    let c128 = add_lc_i32(128, &mut nv);
    let c132 = add_lc_i32(132, &mut nv);
    let c136 = add_lc_i32(136, &mut nv);
    let c139 = add_lc_i32(139, &mut nv);
    let c140 = add_lc_i32(140, &mut nv);
    let c144 = add_lc_i32(144, &mut nv);
    let c148 = add_lc_i32(148, &mut nv);
    let c152 = add_lc_i32(152, &mut nv);
    let c156 = add_lc_i32(156, &mut nv);
    let c160 = add_lc_i32(160, &mut nv);
    let c164 = add_lc_i32(164, &mut nv);
    let c168 = add_lc_i32(168, &mut nv);
    let c172 = add_lc_i32(172, &mut nv);
    let c176 = add_lc_i32(176, &mut nv);
    let c_cafe = add_lc_i32(0xCAFE_1337u32 as i32 as i64, &mut nv);
    let c_poison = add_lc_i32(0x7F7F_0000u32 as i32 as i64, &mut nv);
    let c_undef32 = {
        let id = nv;
        nv += 1;
        local_consts.push((3, 3, 0));
        id
    };
    let c_i8_1 = {
        let id = nv;
        nv += 1;
        local_consts.push((2, 4, dxil_sign_rot(1)));
        id
    };
    let c_i8_f = {
        let id = nv;
        nv += 1;
        local_consts.push((2, 4, dxil_sign_rot(0xF)));
        id
    };
    let c_i1_0 = {
        let id = nv;
        nv += 1;
        local_consts.push((1, 4, dxil_sign_rot(0)));
        id
    };
    let cf_425 = {
        let id = nv;
        nv += 1;
        local_consts.push((5, 6, u64::from(4.25f32.to_bits())));
        id
    };
    let cf_100 = {
        let id = nv;
        nv += 1;
        local_consts.push((5, 6, u64::from(1.0f32.to_bits())));
        id
    };

    bw.enter_subblock(11, 4);
    let mut cur_ty = usize::MAX;
    for (ty, code, val) in local_consts {
        if ty != cur_ty {
            bw.unabbrev(1, &[ty as u64]);
            cur_ty = ty;
        }
        if code == 3 {
            bw.unabbrev(3, &[]);
        } else {
            bw.unabbrev(code, &[val]);
        }
    }
    bw.end_block();

    let call = |bw: &mut DxilBitWriter,
                nv: &mut usize,
                callee: usize,
                args: &[usize],
                has_res: bool|
     -> usize {
        let mut ops = vec![0u64, 0, (*nv - callee) as u64];
        for &a in args {
            ops.push((*nv - a) as u64);
        }
        bw.unabbrev(34, &ops);
        if has_res {
            let id = *nv;
            *nv += 1;
            id
        } else {
            0
        }
    };
    let extract = |bw: &mut DxilBitWriter, nv: &mut usize, agg: usize, idx: u64| -> usize {
        bw.unabbrev(26, &[(*nv - agg) as u64, idx]);
        let id = *nv;
        *nv += 1;
        id
    };
    let bitcast_f2i = |bw: &mut DxilBitWriter, nv: &mut usize, v: usize| -> usize {
        bw.unabbrev(3, &[(*nv - v) as u64, 3, 11]); // CAST_BITCAST to i32 (ty 3)
        let id = *nv;
        *nv += 1;
        id
    };

    let h = call(&mut bw, &mut nv, 1, &[c57, c_i8_1, c0, c0, c_i1_0], true);
    // Load second-order guest VAs from ctrl_buf[0..72]:
    // batch0 [0..32]: va0, va1, va2, va3
    let b0 = call(
        &mut bw,
        &mut nv,
        2,
        &[c139, h, c0, c_undef32, c_i8_f, c8],
        true,
    );
    let va0 = extract(&mut bw, &mut nv, b0, 0);
    let va1 = extract(&mut bw, &mut nv, b0, 1);
    let va2 = extract(&mut bw, &mut nv, b0, 2);
    let va3 = extract(&mut bw, &mut nv, b0, 3);
    // batch1 [32..64]: va4, va5, va6, va7
    let b1 = call(
        &mut bw,
        &mut nv,
        2,
        &[c139, h, c32, c_undef32, c_i8_f, c8],
        true,
    );
    let va4 = extract(&mut bw, &mut nv, b1, 0);
    let va5 = extract(&mut bw, &mut nv, b1, 1);
    let va6 = extract(&mut bw, &mut nv, b1, 2);
    let va7 = extract(&mut bw, &mut nv, b1, 3);
    // batch2 [64..72]: va8 (null VA)
    let b2 = call(
        &mut bw,
        &mut nv,
        2,
        &[c139, h, c64, c_undef32, c_i8_1, c8],
        true,
    );
    let va8 = extract(&mut bw, &mut nv, b2, 0);

    // 1. Mapped loads: global_load_dword(va0), s_load_dword(va1)
    let out0 = call(&mut bw, &mut nv, 4, &[c0, va0, c0, c0], true);
    let out1 = call(&mut bw, &mut nv, 6, &[c0, va1, c0, c0], true);
    // 2. Mapped atomics: global_atomic_add(va2, 42), global_atomic_fmax(va3, 4.25)
    let out2 = call(&mut bw, &mut nv, 9, &[c0, va2, c42], true);
    let out3_f = call(&mut bw, &mut nv, 10, &[c0, va3, cf_425], true);
    let out3 = bitcast_f2i(&mut bw, &mut nv, out3_f);
    // 3. Straddling load dwordx4 at end - 8 (va5): 2 in-bounds + 2 OOB zero_sentinel
    let strad_ld = call(&mut bw, &mut nv, 5, &[c0, va5, c0, c0], true);
    let out4 = extract(&mut bw, &mut nv, strad_ld, 0);
    let out5 = extract(&mut bw, &mut nv, strad_ld, 1);
    let out6 = extract(&mut bw, &mut nv, strad_ld, 2);
    let out7 = extract(&mut bw, &mut nv, strad_ld, 3);
    // 4. Mapped store + straddling store dwordx4 at end - 8 (va5)
    call(&mut bw, &mut nv, 7, &[c0, va4, c_cafe, c0, c0], false);
    call(&mut bw, &mut nv, 8, &[c0, va5, 19, c0, c0], false);
    // 5. OOB unmapped store (writes 0x7F7F_0000 to sink_sentinel at va6 & 0xFFF0), followed by
    //    OOB load + OOB atomic_add + OOB atomic_fmax at the EXACT SAME unmapped VA (va6)!
    //    Loads must read 0 from zero_sentinel; atomics must SKIP and return 0 (never 0x7F7F_0000)!
    call(&mut bw, &mut nv, 7, &[c0, va6, c_poison, c0, c0], false);
    let out8 = call(&mut bw, &mut nv, 4, &[c0, va6, c0, c0], true);
    let out9 = call(&mut bw, &mut nv, 9, &[c0, va6, c99], true);
    let out10_f = call(&mut bw, &mut nv, 10, &[c0, va6, cf_100], true);
    let out10 = bitcast_f2i(&mut bw, &mut nv, out10_f);
    // 6. Straddling OOB atomic_add at end - 2 (va7, only 2B remaining < 4B) -> skip & return 0!
    let out11 = call(&mut bw, &mut nv, 9, &[c0, va7, c77], true);
    // 7. Null VA load (va8 == 0) -> return 0!
    let out12 = call(&mut bw, &mut nv, 4, &[c0, va8, c0, c0], true);

    // Store all 13 observed outputs into ctrl_buf[128..180].
    let outputs = [
        (c128, out0),
        (c132, out1),
        (c136, out2),
        (c140, out3),
        (c144, out4),
        (c148, out5),
        (c152, out6),
        (c156, out7),
        (c160, out8),
        (c164, out9),
        (c168, out10),
        (c172, out11),
        (c176, out12),
    ];
    for (off_c, val_id) in outputs {
        call(
            &mut bw,
            &mut nv,
            3,
            &[
                c140, h, off_c, c_undef32, val_id, c_undef32, c_undef32, c_undef32, c_i8_1, c4,
            ],
            false,
        );
    }
    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn dxil_va_translate_second_order_and_oob_safety_e2e() {
    use nyxia_d3d12::cmdlist::VA_SENTINEL_ALLOC_BYTES;
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let dxbc = build_dxil_va_translate_e2e_dxbc();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let nyrs = rs.encode();

    const CTRL_BYTES: u64 = 256;
    const TARGET_BYTES: u64 = 64;
    const SYNTH_GUEST_VA: u64 = 0x7_0000_1000;

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut ctrl_up: *mut c_void = std::ptr::null_mut();
        let mut ctrl_uav: *mut c_void = std::ptr::null_mut();
        let mut ctrl_rb: *mut c_void = std::ptr::null_mut();
        let mut target_up: *mut c_void = std::ptr::null_mut();
        let mut target_uav: *mut c_void = std::ptr::null_mut();
        let mut target_rb: *mut c_void = std::ptr::null_mut();

        for (out, hp, bytes, flags, state) in [
            (
                &mut ctrl_up,
                &upload_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut ctrl_uav,
                &default_hp,
                CTRL_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut ctrl_rb,
                &readback_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut target_up,
                &upload_hp,
                TARGET_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut target_uav,
                &default_hp,
                TARGET_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut target_rb,
                &readback_hp,
                TARGET_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ] {
            assert_eq!(
                (dvt.create_committed_resource)(
                    dev_ptr,
                    hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                    state,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    out,
                ),
                S_OK
            );
        }

        let ctrl_res = &*(ctrl_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let target_res = &*(target_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let ctrl_va = ((*ctrl_res.vtbl).get_gpu_virtual_address)(ctrl_uav);
        let target_host_bda = ((*target_res.vtbl).get_gpu_virtual_address)(target_uav);
        assert_ne!(
            target_host_bda, SYNTH_GUEST_VA,
            "synthetic guest VA must differ from real host BDA to prove GPU VA translation"
        );
        // Register the distinct synthetic guest VA alias (`0x7_0000_1000`) -> `target_uav`'s
        // real Vulkan host BDA so the shader MUST translate via `#933`'s `VaTable`.
        let target_buf_id = match target_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer resource"),
        };
        dev.state
            .buffer_addrs
            .insert(SYNTH_GUEST_VA, TARGET_BYTES, target_buf_id);

        // Populate initial `target_buf` dwords.
        let mut target_init = [0u32; (TARGET_BYTES / 4) as usize];
        target_init[0] = 0x1122_3344;
        target_init[1] = 0x5566_7788;
        target_init[2] = 100;
        target_init[3] = 1.5f32.to_bits();
        target_init[14] = 0xAAAA_0001;
        target_init[15] = 0xAAAA_0002;
        {
            let vt = &*(*(target_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(target_up, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                target_init.as_ptr() as *const u8,
                mapped as *mut u8,
                TARGET_BYTES as usize,
            );
            (vt.unmap)(target_up, 0, std::ptr::null());
        }

        // Populate `ctrl_buf` second-order guest VAs.
        let mut ctrl_init = [0u64; (CTRL_BYTES / 8) as usize];
        ctrl_init[0] = SYNTH_GUEST_VA; // +0: global_load_dword
        ctrl_init[1] = SYNTH_GUEST_VA + 4; // +4: s_load_dword
        ctrl_init[2] = SYNTH_GUEST_VA + 8; // +8: global_atomic_add
        ctrl_init[3] = SYNTH_GUEST_VA + 12; // +12: global_atomic_fmax (CAS)
        ctrl_init[4] = SYNTH_GUEST_VA + 16; // +16: global_store_dword
        ctrl_init[5] = SYNTH_GUEST_VA + TARGET_BYTES - 8; // end - 8: straddling dwordx4 load & store
        ctrl_init[6] = 0xDEAD_0000_5670; // unmapped OOB store + load + atomics
        ctrl_init[7] = SYNTH_GUEST_VA + TARGET_BYTES - 2; // end - 2: straddling 4B atomic -> skip!
        ctrl_init[8] = 0; // null VA load -> 0
        {
            let vt = &*(*(ctrl_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(ctrl_up, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                ctrl_init.as_ptr() as *const u8,
                mapped as *mut u8,
                CTRL_BYTES as usize,
            );
            (vt.unmap)(ctrl_up, 0, std::ptr::null());
        }

        // Create root signature & Xbox deferred DXIL compute PSO (auto-translated + augmented).
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: dxbc.as_ptr() as *const c_void,
                byte_length: dxbc.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dev_ptr,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);

        let b_up = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                target_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 2, b_up.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, target_uav, 0, target_up, 0, TARGET_BYTES);
        let b_uav = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                target_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 2, b_uav.as_ptr());

        (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_rb = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                target_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 2, b_rb.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, target_rb, 0, target_uav, 0, TARGET_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        // Strict #933 P1 contract: VA table is NOT published before ExecuteCommandLists!
        assert!(dev.state.va_table.current_va_table_binding().is_none());

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        let va_binding = dev
            .state
            .va_table
            .current_va_table_binding()
            .expect("VA table published after ExecuteCommandLists");
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );
        let _ = host.wait_idle();

        // Read back `ctrl_rb` outputs [128..180] and `target_rb` [0..64].
        let mut ctrl_out = [0u32; (CTRL_BYTES / 4) as usize];
        {
            let vt = &*(*(ctrl_rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(ctrl_rb, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                ctrl_out.as_mut_ptr() as *mut u8,
                CTRL_BYTES as usize,
            );
            (vt.unmap)(ctrl_rb, 0, std::ptr::null());
        }
        let mut target_out = [0u32; (TARGET_BYTES / 4) as usize];
        {
            let vt = &*(*(target_rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(target_rb, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                target_out.as_mut_ptr() as *mut u8,
                TARGET_BYTES as usize,
            );
            (vt.unmap)(target_rb, 0, std::ptr::null());
        }

        // Verify second-order translated loads, atomics (incl. CAS), straddling dwordx4, and OOB safety!
        let o = &ctrl_out[32..45];
        assert_eq!(
            o[0], 0x1122_3344,
            "second-order global_load_dword via synthetic VA"
        );
        assert_eq!(
            o[1], 0x5566_7788,
            "second-order s_load_dword via synthetic VA"
        );
        assert_eq!(o[2], 100, "second-order global_atomic_add old value");
        assert_eq!(
            o[3],
            1.5f32.to_bits(),
            "second-order global_atomic_fmax CAS old value"
        );
        assert_eq!(
            o[4], 0xAAAA_0001,
            "straddling dwordx4 load lane 0 (in-bounds)"
        );
        assert_eq!(
            o[5], 0xAAAA_0002,
            "straddling dwordx4 load lane 1 (in-bounds)"
        );
        assert_eq!(
            o[6], 0,
            "straddling dwordx4 load lane 2 (OOB -> zero_sentinel)"
        );
        assert_eq!(
            o[7], 0,
            "straddling dwordx4 load lane 3 (OOB -> zero_sentinel)"
        );
        assert_eq!(o[8], 0, "unmapped OOB global_load_dword must return 0");
        assert_eq!(
            o[9], 0,
            "unmapped OOB global_atomic_add must skip and return 0 (never sink garbage!)"
        );
        assert_eq!(
            o[10], 0,
            "unmapped OOB global_atomic_fmax CAS must skip and return 0.0 (never sink garbage!)"
        );
        assert_eq!(
            o[11], 0,
            "straddling end-2 OOB global_atomic_add must skip and return 0"
        );
        assert_eq!(o[12], 0, "null-VA global_load_dword must return 0");

        // Verify target buffer mutations landed cleanly and straddling end-2 atomic touched nothing!
        assert_eq!(target_out[2], 142, "global_atomic_add updated target[2]");
        assert_eq!(
            target_out[3],
            4.25f32.to_bits(),
            "global_atomic_fmax CAS updated target[3]"
        );
        assert_eq!(
            target_out[4], 0xCAFE_1337,
            "global_store_dword updated target[4]"
        );
        assert_eq!(
            target_out[14], 0xBEEF_0001,
            "straddling dwordx4 store lane 0"
        );
        assert_eq!(
            target_out[15], 0xBEEF_0002,
            "straddling dwordx4 store lane 1 untouched by straddling end-2 atomic"
        );

        // Verify dedicated read-only zero_sentinel remained 100% zero across all 68 KiB!
        {
            let mut zeros = vec![0xFFu8; VA_SENTINEL_ALLOC_BYTES as usize];
            let mut mapped = host
                .map_buffer(va_binding.zero_sentinel_buffer, 0, VA_SENTINEL_ALLOC_BYTES)
                .expect("map zero sentinel");
            mapped.read(0, &mut zeros).expect("read zero sentinel");
            host.unmap_buffer(mapped);
            assert!(
                zeros.iter().all(|&b| b == 0),
                "zero_sentinel was polluted by OOB stores or atomics!"
            );
        }

        // Remove synthetic alias before releasing resources & device.
        dev.state.buffer_addrs.remove_by_id(target_buf_id);
        for ptr in [
            pso_ptr, rs_ptr, target_rb, target_uav, target_up, ctrl_rb, ctrl_uav, ctrl_up,
            fence_ptr, cl_ptr, alloc_ptr, queue_ptr, dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "dxil_va_translate_second_order_and_oob_safety_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a clean-room `NOBC` + `XBCH` v3 + `FSSM` v0x101 compute DXBC container for `#935` E2E:
/// - `local_size = [4, 1, 1]` (lanes 0..1 active under EXEC, lanes 2..3 EXEC-masked inactive)
/// - Root UAV `u0` in `s[0:3]`
/// - Second-order `global_load_dword`, `global_store_dword`, `global_atomic_add` (predicated!)
/// - `image_bvh64_intersect_ray` against both a mapped synthetic-VA BVH (`box32` + `triangle`)
///   and an unmapped OOB BVH (`0xDEAD_0000_0000` -> `[0xFFFF_FFFF; 4]`)
fn build_fssm_va_bvh_e2e_spirv(rs: &NyrsRootSignature) -> (Vec<u32>, usize) {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use nyxia_d3d12::dxbc::parse_dxbc_container;
    use nyxia_d3d12::nobc_fssm::{
        FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC,
        XBCH_VERSION, compile_nobc_fssm_to_spirv_with_options_meta,
    };
    use nyxia_d3d12::shader::ShaderCompileOptions;

    let enc_mubuf_load = |vdst: u32, voff: u32, srsrc: u32, offset: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x0C << 18) | (1 << 12) | (offset & 0xFFF),
            (125 << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | voff,
        ]
    };
    let enc_mubuf_store = |vdata: u32, voff: u32, srsrc: u32, offset: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x1C << 18) | (1 << 12) | (offset & 0xFFF),
            (125 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | voff,
        ]
    };
    let enc_global_load = |vdst: u32, vaddr: u32, offset: u32| -> [u32; 2] {
        [
            0xDC00_8000 | (0x0C << 18) | (offset & 0xFFF),
            (vdst << 24) | (0x7D << 16) | vaddr,
        ]
    };
    let enc_global_store = |vaddr: u32, vdata: u32, offset: u32| -> [u32; 2] {
        [
            0xDC00_8000 | (0x1C << 18) | (offset & 0xFFF),
            (0x7D << 16) | (vdata << 8) | vaddr,
        ]
    };
    let enc_global_atomic_add = |vdst: u32, vaddr: u32, vdata: u32| -> [u32; 2] {
        [
            0xDC00_8000 | (0x32 << 18) | (1 << 16),
            (vdst << 24) | (0x7D << 16) | (vdata << 8) | vaddr,
        ]
    };
    let enc_image_bvh64 = |vdst: u32, vaddr: u32, srsrc: u32| -> [u32; 2] {
        let op: u32 = 0xE7;
        [
            0xF000_0000
                | ((op & 0x7F) << 18)
                | (1 << 15)
                | (1 << 12)
                | (0xF << 8)
                | ((op >> 7) & 1),
            ((srsrc >> 2) << 16) | (vdst << 8) | vaddr,
        ]
    };

    let mut isa: Vec<u32> = Vec::new();
    // v1 = v0 * 128 (per-lane input byte offset)
    isa.push(0x3402_0087); // v_lshlrev_b32 v1, 7, v0
    // Load shared BVH T# descriptors from u0[512..544] into s[4:7] (mapped) and s[8:11] (unmapped)
    isa.push(0xF428_0100);
    isa.push(0xFA00_0200); // s_buffer_load_dwordx4 s[4:7], s[0:3], 512
    isa.push(0xF428_0200);
    isa.push(0xFA00_0210); // s_buffer_load_dwordx4 s[8:11], s[0:3], 528

    // Load per-lane second-order guest VAs from u0[v1 + 0..16]:
    // v[2:3] = ptr_va, v[4:5] = ptr_store_va
    isa.extend_from_slice(&enc_mubuf_load(2, 1, 0, 0));
    isa.extend_from_slice(&enc_mubuf_load(3, 1, 0, 4));
    isa.extend_from_slice(&enc_mubuf_load(4, 1, 0, 8));
    isa.extend_from_slice(&enc_mubuf_load(5, 1, 0, 12));
    // Load 12 BVH ray/node-ptr dwords into v[10:21] from u0[v1 + 16..64]
    for i in 0..12u32 {
        isa.extend_from_slice(&enc_mubuf_load(10 + i, 1, 0, 16 + i * 4));
    }
    // Load per-lane store payload into v6 from u0[v1 + 64]
    isa.extend_from_slice(&enc_mubuf_load(6, 1, 0, 64));
    // Load per-lane atomic delta into v7 from u0[v1 + 68]
    isa.extend_from_slice(&enc_mubuf_load(7, 1, 0, 68));

    // Initialize output VGPRs with distinct sentinels so EXEC-masked lanes (2 & 3) MUST preserve them!
    // v30..v32 = data outputs, v34..v37 = mapped BVH outputs, v38..v41 = unmapped BVH outputs
    for (reg, lit) in [
        (30u32, 0xAAAA_0000u32),
        (31, 0xAAAA_0001),
        (32, 0xAAAA_0002),
        (34, 0x5555_0000),
        (35, 0x5555_0001),
        (36, 0x5555_0002),
        (37, 0x5555_0003),
        (38, 0x6666_0000),
        (39, 0x6666_0001),
        (40, 0x6666_0002),
        (41, 0x6666_0003),
    ] {
        isa.push(0x7E00_02FF | (reg << 17));
        isa.push(lit);
    }

    // Narrow EXEC to lanes 0 and 1 (`v0 < 2`); lanes 2 and 3 become EXEC-masked inactive!
    isa.push(0xBE8C_047E); // s_mov_b64 s[12:13], exec
    isa.push(0x7DA8_0082); // v_cmpx_gt_u32 2, v0 (true iff 2 > v0)

    // Predicated second-order guest-VA ops (active lanes 0 & 1 only):
    // 1. global_store_dword(ptr_store_va + 4, v6):
    //    - Lane 0: writes 0xCAFE_BABE to SYNTH_DATA_VA + 12 (data[3])
    //    - Lane 1: writes 0x7F7F_0000 to unmapped 0xDEAD_0000_5674 (sink_sentinel)
    isa.extend_from_slice(&enc_global_store(4, 6, 4));
    // 2. global_load_dword v30, ptr_va:
    //    - Lane 0: reads 0x1234_5678 from SYNTH_DATA_VA + 0
    //    - Lane 1: reads 0 from zero_sentinel (unmapped 0xDEAD_0000_5674 -> NEVER 0x7F7F_0000!)
    isa.extend_from_slice(&enc_global_load(30, 2, 0));
    // 3. global_atomic_add v31, ptr_store_va, v7 (glc):
    //    - Lane 0: adds 10 to SYNTH_DATA_VA + 8 (old=100, new=110)
    //    - Lane 1: unmapped 0xDEAD_0000_5670 -> skipped, returns 0!
    isa.extend_from_slice(&enc_global_atomic_add(31, 4, 7));
    // 4. global_load_dword v32, ptr_store_va + 4 (after store!):
    //    - Lane 0: reads back 0xCAFE_BABE from SYNTH_DATA_VA + 12
    //    - Lane 1: reads 0 from zero_sentinel (proving OOB store to sink_sentinel did NOT pollute!)
    isa.extend_from_slice(&enc_global_load(32, 4, 4));
    // 5. Translated `image_bvh64_intersect_ray` against mapped synthetic-VA BVH (`s[4:7]`):
    //    - Lane 0: box32 node -> sorted hit child pointers
    //    - Lane 1: triangle node -> exact triangle hit
    isa.extend_from_slice(&enc_image_bvh64(34, 10, 4));
    // 6. Translated `image_bvh64_intersect_ray` against unmapped OOB BVH (`s[8:11]`):
    //    - Both active lanes -> `gantry_bvh_translate_va` returns 0u64 -> `[0xFFFF_FFFF; 4]`
    isa.extend_from_slice(&enc_image_bvh64(38, 10, 8));

    // Restore EXEC for all 4 lanes and store every lane's outputs into `u0[576 + lane * 64 ..]`.
    isa.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    isa.push(0x3430_0086); // v_lshlrev_b32 v24, 6, v0 (v24 = lane * 64)
    for (slot, reg) in [
        (0u32, 30u32),
        (1, 31),
        (2, 32),
        (3, 0),
        (4, 34),
        (5, 35),
        (6, 36),
        (7, 37),
        (8, 38),
        (9, 39),
        (10, 40),
        (11, 41),
    ] {
        isa.extend_from_slice(&enc_mubuf_store(reg, 24, 0, 576 + slot * 4));
    }
    isa.push(S_ENDPGM);

    let isa_bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_off = 0x140usize;
    let code_size = isa_bytes.len();
    let code_end = code_off + code_size;
    let ud_off = code_end;
    let total_len = ud_off + 20;
    let mut fssm = vec![0u8; total_len];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    fssm[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    fssm[0x138..0x13C].copy_from_slice(&(4u32 << 1).to_le_bytes()); // USER_SGPR = 4
    fssm[0x13C..0x140].copy_from_slice(&4u32.to_le_bytes()); // local_size.x = 4
    fssm[code_off..code_end].copy_from_slice(&isa_bytes);
    // Single user_data entry: param 0 (4 dwords, offset 0) -> s[0:3]
    fssm[ud_off..ud_off + 4].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 4..ud_off + 8].copy_from_slice(&4u32.to_le_bytes());
    fssm[ud_off + 8..ud_off + 12].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 12..ud_off + 16].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 16..ud_off + 20].copy_from_slice(&0u32.to_le_bytes());

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (5u32 << 16) | (6u32 << 4);
    let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total_dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&NOBC_MAGIC);
    dxil.extend_from_slice(&xbch);

    let dxbc = build_dxbc_blob(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
    let compiled = compile_nobc_fssm_to_spirv_with_options_meta(
        &container,
        &dxil,
        ShaderStage::Compute,
        Some(rs),
        ShaderCompileOptions {
            fssm_bvh_software_guest_va: true,
            ..ShaderCompileOptions::default()
        },
    )
    .expect("compile FSSM BVH + VA translate E2E shader");
    let word_count = compiled.words.len();
    (compiled.words, word_count)
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn fssm_va_translate_bvh_second_order_oob_and_exec_e2e() {
    use std::time::Instant;

    use nyxia_d3d12::cmdlist::VA_SENTINEL_ALLOC_BYTES;
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::pipeline::parse_compute_spirv_meta_with_roots;
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let nyrs = rs.encode();

    let (spirv_words, spirv_word_count) = build_fssm_va_bvh_e2e_spirv(&rs);
    let meta = parse_compute_spirv_meta_with_roots(&spirv_words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(!meta.uses_unguarded_psb_bitcast);
    assert!(meta.uses_va_translated_bda);
    assert_eq!(meta.va_table_root_param, Some(1));
    let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    const CTRL_BYTES: u64 = 1024;
    const DATA_BYTES: u64 = 64;
    const BVH_BYTES: u64 = 256;
    const SYNTH_DATA_VA: u64 = 0x7_0000_2000;
    const SYNTH_BVH_VA: u64 = 0x7_0000_4000;
    const UNMAPPED_OOB_VA: u64 = 0xDEAD_0000_5670;
    const UNMAPPED_BVH_VA: u64 = 0xDEAD_0000_0000;

    let make_bvh_tsharp = |base: u64, size_42: u64| -> [u32; 4] {
        let base_40 = base >> 8;
        [
            base_40 as u32,
            (((base_40 >> 32) as u32) & 0xFF) | (1u32 << 31), // sort_enable = 1
            size_42 as u32,
            (((size_42 >> 32) as u32) & 0x3FF) | (8u32 << 28), // type = 8, tri_mode = 0
        ]
    };

    let pso_compile_ms;

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut ctrl_up: *mut c_void = std::ptr::null_mut();
        let mut ctrl_uav: *mut c_void = std::ptr::null_mut();
        let mut ctrl_rb: *mut c_void = std::ptr::null_mut();
        let mut data_up: *mut c_void = std::ptr::null_mut();
        let mut data_uav: *mut c_void = std::ptr::null_mut();
        let mut data_rb: *mut c_void = std::ptr::null_mut();
        let mut bvh_up: *mut c_void = std::ptr::null_mut();
        let mut bvh_uav: *mut c_void = std::ptr::null_mut();

        for (out, hp, bytes, flags, state) in [
            (
                &mut ctrl_up,
                &upload_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut ctrl_uav,
                &default_hp,
                CTRL_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut ctrl_rb,
                &readback_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut data_up,
                &upload_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut data_uav,
                &default_hp,
                DATA_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut data_rb,
                &readback_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut bvh_up,
                &upload_hp,
                BVH_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut bvh_uav,
                &default_hp,
                BVH_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ] {
            assert_eq!(
                (dvt.create_committed_resource)(
                    dev_ptr,
                    hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                    state,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    out,
                ),
                S_OK
            );
        }

        let ctrl_res = &*(ctrl_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let data_res = &*(data_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let bvh_res = &*(bvh_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let ctrl_va = ((*ctrl_res.vtbl).get_gpu_virtual_address)(ctrl_uav);
        let data_host_bda = ((*data_res.vtbl).get_gpu_virtual_address)(data_uav);
        let bvh_host_bda = ((*bvh_res.vtbl).get_gpu_virtual_address)(bvh_uav);
        assert_ne!(data_host_bda, SYNTH_DATA_VA);
        assert_ne!(bvh_host_bda, SYNTH_BVH_VA);

        let data_buf_id = match data_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer"),
        };
        let bvh_buf_id = match bvh_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer"),
        };
        // Register synthetic guest VAs -> real host BDAs so BOTH global_* and BVH MUST translate!
        dev.state
            .buffer_addrs
            .insert(SYNTH_DATA_VA, DATA_BYTES, data_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_BVH_VA, BVH_BYTES, bvh_buf_id);

        // Populate target `data_uav` initial dwords.
        let mut data_init = [0u32; (DATA_BYTES / 4) as usize];
        data_init[0] = 0x1234_5678;
        data_init[2] = 100;
        {
            let vt = &*(*(data_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(data_up, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                data_init.as_ptr() as *const u8,
                mapped as *mut u8,
                DATA_BYTES as usize,
            );
            (vt.unmap)(data_up, 0, std::ptr::null());
        }

        // Populate synthetic-VA BVH buffer (`bvh_uav`):
        // - Granule 0 (+0..+128): RDNA2 `box32` node (`ptr = 5`) with 2 hitting children:
        //   - child 0 (`0x2005`): z in [4.0, 6.0] (farther)
        //   - child 1 (`0x1005`): z in [1.0, 2.0] (nearer -> sorted FIRST!)
        //   - child 2 & 3: empty (`0xFFFF_FFFF`)
        // - Granule 2 (+128..+192): RDNA2 `triangle` node (`ptr = 16`, tag 0) at z = 2.0:
        //   - v0=(0,0,2), v1=(2,0,2), v2=(0,2,2), tri_id=0x0F_04_06_09
        let mut bvh_init = [0u32; (BVH_BYTES / 4) as usize];
        // box32 children [0..4]
        bvh_init[0] = 0x2005;
        bvh_init[1] = 0x1005;
        bvh_init[2] = u32::MAX;
        bvh_init[3] = u32::MAX;
        // child 0 bounds at dword 4 (+16)
        for (k, v) in [-1.0f32, -1.0, 4.0, 1.0, 1.0, 6.0].into_iter().enumerate() {
            bvh_init[4 + k] = v.to_bits();
        }
        // child 1 bounds at dword 10 (+40)
        for (k, v) in [-1.0f32, -1.0, 1.0, 1.0, 1.0, 2.0].into_iter().enumerate() {
            bvh_init[10 + k] = v.to_bits();
        }
        // triangle node at dword 32 (+128)
        for (k, v) in [0.0f32, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2.0]
            .into_iter()
            .enumerate()
        {
            bvh_init[32 + k] = v.to_bits();
        }
        bvh_init[32 + 15] = 0x0F_04_06_09; // tri_id at +60
        {
            let vt = &*(*(bvh_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(bvh_up, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                bvh_init.as_ptr() as *const u8,
                mapped as *mut u8,
                BVH_BYTES as usize,
            );
            (vt.unmap)(bvh_up, 0, std::ptr::null());
        }

        // Populate `ctrl_uav` per-lane inputs (4 lanes * 128B = 512B) + shared BVH T# descriptors.
        let mut ctrl_init = [0u32; (CTRL_BYTES / 4) as usize];
        let write_lane = |buf: &mut [u32],
                          lane: usize,
                          ptr_va: u64,
                          ptr_store_va: u64,
                          bvh_ptr: u64,
                          store_val: u32,
                          atomic_delta: u32| {
            let base = lane * 32;
            buf[base] = ptr_va as u32;
            buf[base + 1] = (ptr_va >> 32) as u32;
            buf[base + 2] = ptr_store_va as u32;
            buf[base + 3] = (ptr_store_va >> 32) as u32;
            // BVH 12 dwords at base + 4..16: ptr64, extent, orig(3), dir(3), inv_dir(3)
            buf[base + 4] = bvh_ptr as u32;
            buf[base + 5] = (bvh_ptr >> 32) as u32;
            buf[base + 6] = 10.0f32.to_bits();
            buf[base + 7] = 0.25f32.to_bits();
            buf[base + 8] = 0.25f32.to_bits();
            buf[base + 9] = 0.0f32.to_bits();
            buf[base + 10] = 0.0f32.to_bits();
            buf[base + 11] = 0.0f32.to_bits();
            buf[base + 12] = 1.0f32.to_bits();
            buf[base + 13] = f32::INFINITY.to_bits();
            buf[base + 14] = f32::INFINITY.to_bits();
            buf[base + 15] = 1.0f32.to_bits();
            buf[base + 16] = store_val;
            buf[base + 17] = atomic_delta;
        };
        // Lane 0 (active): mapped data VA + box32 node ptr (`5`)
        write_lane(
            &mut ctrl_init,
            0,
            SYNTH_DATA_VA,
            SYNTH_DATA_VA + 8,
            5,
            0xCAFE_BABE,
            10,
        );
        // Lane 1 (active): unmapped OOB data VA (`0xDEAD_0000_5674` load after store!) + triangle node ptr (`16`)
        write_lane(
            &mut ctrl_init,
            1,
            UNMAPPED_OOB_VA + 4,
            UNMAPPED_OOB_VA,
            16,
            0x7F7F_0000,
            99,
        );
        // Lane 2 (EXEC-masked inactive): poisoned unmapped VA + mapped store VA (must NOT touch memory!)
        write_lane(
            &mut ctrl_init,
            2,
            0xDEAD_0000_1230,
            SYNTH_DATA_VA + 8,
            5,
            0xBAD0_0002,
            50,
        );
        // Lane 3 (EXEC-masked inactive): valid VAs (must NOT touch memory or atomic counter!)
        write_lane(
            &mut ctrl_init,
            3,
            SYNTH_DATA_VA,
            SYNTH_DATA_VA + 8,
            5,
            0xBAD0_0003,
            75,
        );
        // Shared BVH T# descriptors at dword 128 (+512) and dword 132 (+528)
        let t_mapped = make_bvh_tsharp(SYNTH_BVH_VA, 15);
        let t_unmapped = make_bvh_tsharp(UNMAPPED_BVH_VA, 15);
        ctrl_init[128..132].copy_from_slice(&t_mapped);
        ctrl_init[132..136].copy_from_slice(&t_unmapped);
        {
            let vt = &*(*(ctrl_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(ctrl_up, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                ctrl_init.as_ptr() as *const u8,
                mapped as *mut u8,
                CTRL_BYTES as usize,
            );
            (vt.unmap)(ctrl_up, 0, std::ptr::null());
        }

        // Create root signature & Xbox compute PSO from the `#935`-rewritten FSSM+BVH SPIR-V!
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let t_create = Instant::now();
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dev_ptr,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );
        let create_ms = t_create.elapsed().as_secs_f64() * 1000.0;

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);

        let b_up = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                data_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                bvh_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 3, b_up.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, data_uav, 0, data_up, 0, DATA_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, bvh_uav, 0, bvh_up, 0, BVH_BYTES);
        let b_uav = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                data_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                bvh_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 3, b_uav.as_ptr());

        let t_bind = Instant::now();
        (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
        pso_compile_ms = create_ms + t_bind.elapsed().as_secs_f64() * 1000.0;
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_rb = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                data_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 2, b_rb.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, data_rb, 0, data_uav, 0, DATA_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        // Execute and sync via `#933` `GpuVaTableOwner`!
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        let va_binding = dev
            .state
            .va_table
            .current_va_table_binding()
            .expect("VA table published after ExecuteCommandLists");
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );
        let _ = host.wait_idle();

        let mut ctrl_out = [0u32; (CTRL_BYTES / 4) as usize];
        {
            let vt = &*(*(ctrl_rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(ctrl_rb, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                ctrl_out.as_mut_ptr() as *mut u8,
                CTRL_BYTES as usize,
            );
            (vt.unmap)(ctrl_rb, 0, std::ptr::null());
        }
        let mut data_out = [0u32; (DATA_BYTES / 4) as usize];
        {
            let vt = &*(*(data_rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(data_rb, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                data_out.as_mut_ptr() as *mut u8,
                DATA_BYTES as usize,
            );
            (vt.unmap)(data_rb, 0, std::ptr::null());
        }

        let lane_out = |lane: usize| -> &[u32] {
            let base = 144 + lane * 16; // byte 576 / 4 = 144
            &ctrl_out[base..base + 12]
        };

        // Lane 0 (active, mapped synthetic guest VAs):
        let l0 = lane_out(0);
        assert_eq!(l0[0], 0x1234_5678, "lane 0 second-order global_load_dword");
        assert_eq!(
            l0[1], 100,
            "lane 0 second-order global_atomic_add old value"
        );
        assert_eq!(
            l0[2], 0xCAFE_BABE,
            "lane 0 read-after-write global_store_dword"
        );
        assert_eq!(l0[3], 0, "lane 0 id");
        assert_eq!(
            &l0[4..8],
            &[0x1005, 0x2005, u32::MAX, u32::MAX],
            "lane 0 box32 BVH intersection via synthetic VA (nearer child 0x1005 sorted first!)"
        );
        assert_eq!(
            &l0[8..12],
            &[u32::MAX; 4],
            "lane 0 unmapped OOB BVH T# must yield [0xFFFF_FFFF; 4]"
        );

        // Lane 1 (active, OOB data VA + mapped triangle BVH node):
        let l1 = lane_out(1);
        assert_eq!(
            l1[0], 0,
            "lane 1 unmapped OOB global_load_dword must read 0 from zero_sentinel (never sink garbage!)"
        );
        assert_eq!(
            l1[1], 0,
            "lane 1 unmapped OOB global_atomic_add must skip and return 0"
        );
        assert_eq!(
            l1[2], 0,
            "lane 1 OOB load after OOB store at same address must still read 0"
        );
        assert_eq!(l1[3], 1, "lane 1 id");
        let tri_t_num = f32::from_bits(l1[4]);
        let tri_t_denom = f32::from_bits(l1[5]);
        assert!(
            tri_t_denom != 0.0 && ((tri_t_num / tri_t_denom) - 2.0).abs() < 1e-4,
            "lane 1 triangle hit distance expected 2.0, got {tri_t_num}/{tri_t_denom}"
        );
        assert_eq!(l1[6], 0x0F_04_06_09, "lane 1 triangle_id");
        assert_eq!(l1[7], 1, "lane 1 triangle hit_status");
        assert_eq!(
            &l1[8..12],
            &[u32::MAX; 4],
            "lane 1 unmapped OOB BVH T# must yield [0xFFFF_FFFF; 4]"
        );

        // Lanes 2 & 3 (EXEC-masked inactive): MUST preserve old VGPR sentinels!
        for (lane, expected_id) in [(2usize, 2u32), (3, 3)] {
            let l = lane_out(lane);
            assert_eq!(l[0], 0xAAAA_0000, "inactive lane {lane} preserved v30");
            assert_eq!(l[1], 0xAAAA_0001, "inactive lane {lane} preserved v31");
            assert_eq!(l[2], 0xAAAA_0002, "inactive lane {lane} preserved v32");
            assert_eq!(l[3], expected_id, "inactive lane {lane} id");
            assert_eq!(
                &l[4..8],
                &[0x5555_0000, 0x5555_0001, 0x5555_0002, 0x5555_0003],
                "inactive lane {lane} preserved mapped BVH VGPR sentinels"
            );
            assert_eq!(
                &l[8..12],
                &[0x6666_0000, 0x6666_0001, 0x6666_0002, 0x6666_0003],
                "inactive lane {lane} preserved unmapped BVH VGPR sentinels"
            );
        }

        // Verify target buffer mutations landed ONLY from active lane 0!
        assert_eq!(
            data_out[2], 110,
            "data[2] must be 110 (only active lane 0 added 10; inactive lanes 2 & 3 skipped!)"
        );
        assert_eq!(
            data_out[3], 0xCAFE_BABE,
            "data[3] must be 0xCAFE_BABE (untouched by inactive lanes 2 & 3!)"
        );

        // Verify dedicated read-only zero_sentinel remained 100% zero across all 68 KiB!
        {
            let mut zeros = vec![0xFFu8; VA_SENTINEL_ALLOC_BYTES as usize];
            let mut mapped = host
                .map_buffer(va_binding.zero_sentinel_buffer, 0, VA_SENTINEL_ALLOC_BYTES)
                .expect("map zero sentinel");
            mapped.read(0, &mut zeros).expect("read zero sentinel");
            host.unmap_buffer(mapped);
            assert!(
                zeros.iter().all(|&b| b == 0),
                "zero_sentinel was polluted by OOB stores or atomics!"
            );
        }

        dev.state.buffer_addrs.remove_by_id(data_buf_id);
        dev.state.buffer_addrs.remove_by_id(bvh_buf_id);
        for ptr in [
            pso_ptr, rs_ptr, bvh_uav, bvh_up, data_rb, data_uav, data_up, ctrl_rb, ctrl_uav,
            ctrl_up, fence_ptr, cl_ptr, alloc_ptr, queue_ptr, dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "fssm_va_translate_bvh_second_order_oob_and_exec_e2e PASS: adapter={adapter_name} | spirv_words={spirv_word_count} | pso_compile_ms={pso_compile_ms:.2} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn fssm_va_write_protected_shadow_safe_read_ok_write_denied_e2e() {
    use nyxia_d3d12::cmdlist::VA_SENTINEL_ALLOC_BYTES;
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::pipeline::parse_compute_spirv_meta_with_roots;
    use nyxia_d3d12::rt_control::DiagPsbUmaMode;
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let nyrs = rs.encode();

    let (spirv_words, _) = build_fssm_va_bvh_e2e_spirv(&rs);
    let meta = parse_compute_spirv_meta_with_roots(&spirv_words, Some(&rs.parameters));
    assert!(!meta.uses_unrooted_bda);
    assert!(meta.uses_va_translated_bda);
    assert!(meta.mutating_va_translated);
    let spirv_bytes: Vec<u8> = spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    const CTRL_BYTES: u64 = 1024;
    const DATA_BYTES: u64 = 64;
    const BVH_BYTES: u64 = 256;
    const SYNTH_WP_UMA_VA: u64 = 0x7_0000_2000;
    const SYNTH_RW_VA: u64 = 0x7_0000_3000;
    const SYNTH_WP_BVH_VA: u64 = 0x7_0000_4000;
    const UNMAPPED_BVH_VA: u64 = 0xDEAD_0000_0000;

    let make_bvh_tsharp = |base: u64, size_42: u64| -> [u32; 4] {
        let base_40 = base >> 8;
        [
            base_40 as u32,
            (((base_40 >> 32) as u32) & 0xFF) | (1u32 << 31),
            size_42 as u32,
            (((size_42 >> 32) as u32) & 0x3FF) | (8u32 << 28),
        ]
    };

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;
        // Enable `ShadowArena` so `mutating_va_translated` dispatches bind the `shadow_safe` VA
        // table (marking unshadowed UMA slabs with `VA_ENTRY_FLAG_WRITE_PROTECTED`).
        dev.state
            .rt_control
            .set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut ctrl_up: *mut c_void = std::ptr::null_mut();
        let mut ctrl_uav: *mut c_void = std::ptr::null_mut();
        let mut ctrl_rb: *mut c_void = std::ptr::null_mut();
        let mut wp_up: *mut c_void = std::ptr::null_mut();
        let mut wp_uav: *mut c_void = std::ptr::null_mut();
        let mut wp_rb: *mut c_void = std::ptr::null_mut();
        let mut rw_up: *mut c_void = std::ptr::null_mut();
        let mut rw_uav: *mut c_void = std::ptr::null_mut();
        let mut rw_rb: *mut c_void = std::ptr::null_mut();
        let mut bvh_up: *mut c_void = std::ptr::null_mut();
        let mut bvh_uav: *mut c_void = std::ptr::null_mut();

        for (out, hp, bytes, flags, state) in [
            (
                &mut ctrl_up,
                &upload_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut ctrl_uav,
                &default_hp,
                CTRL_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut ctrl_rb,
                &readback_hp,
                CTRL_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut wp_up,
                &upload_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut wp_uav,
                &default_hp,
                DATA_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut wp_rb,
                &readback_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut rw_up,
                &upload_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut rw_uav,
                &default_hp,
                DATA_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &mut rw_rb,
                &readback_hp,
                DATA_BYTES,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            (
                &mut bvh_up,
                &upload_hp,
                BVH_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ),
            (
                &mut bvh_uav,
                &default_hp,
                BVH_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ] {
            assert_eq!(
                (dvt.create_committed_resource)(
                    dev_ptr,
                    hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                    state,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    out,
                ),
                S_OK
            );
        }

        let ctrl_res = &*(ctrl_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let wp_res = &*(wp_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let rw_res = &*(rw_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let bvh_res = &*(bvh_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let ctrl_va = ((*ctrl_res.vtbl).get_gpu_virtual_address)(ctrl_uav);
        let wp_buf_id = match wp_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer"),
        };
        let rw_buf_id = match rw_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer"),
        };
        let bvh_buf_id = match bvh_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer"),
        };

        // Register `wp_uav` and `bvh_uav` as UNSHADOWED UMA slabs (write-protected under
        // `shadow_safe`), and `rw_uav` as a normal non-UMA buffer (writable)!
        dev.state
            .buffer_addrs
            .insert_uma_slab(SYNTH_WP_UMA_VA, DATA_BYTES, wp_buf_id);
        dev.state
            .buffer_addrs
            .insert_uma_slab(SYNTH_WP_BVH_VA, BVH_BYTES, bvh_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_RW_VA, DATA_BYTES, rw_buf_id);

        let upload_u32 = |res_ptr: *mut c_void, src: &[u32]| {
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const u8,
                mapped as *mut u8,
                std::mem::size_of_val(src),
            );
            (vt.unmap)(res_ptr, 0, std::ptr::null());
        };

        let mut wp_init = [0u32; (DATA_BYTES / 4) as usize];
        wp_init[0] = 0x1234_5678;
        wp_init[2] = 100;
        wp_init[3] = 0x5A5A_5A5A; // sentinel that write-protected store MUST leave untouched!
        upload_u32(wp_up, &wp_init);

        let mut rw_init = [0u32; (DATA_BYTES / 4) as usize];
        rw_init[0] = 0x8765_4321;
        rw_init[2] = 200;
        rw_init[3] = 0x1111_2222;
        upload_u32(rw_up, &rw_init);

        let mut bvh_init = [0u32; (BVH_BYTES / 4) as usize];
        bvh_init[0] = 0x2005;
        bvh_init[1] = 0x1005;
        bvh_init[2] = u32::MAX;
        bvh_init[3] = u32::MAX;
        for (k, v) in [-1.0f32, -1.0, 4.0, 1.0, 1.0, 6.0].into_iter().enumerate() {
            bvh_init[4 + k] = v.to_bits();
        }
        for (k, v) in [-1.0f32, -1.0, 1.0, 1.0, 1.0, 2.0].into_iter().enumerate() {
            bvh_init[10 + k] = v.to_bits();
        }
        for (k, v) in [0.0f32, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 2.0]
            .into_iter()
            .enumerate()
        {
            bvh_init[32 + k] = v.to_bits();
        }
        bvh_init[32 + 15] = 0x0F_04_06_09;
        upload_u32(bvh_up, &bvh_init);

        let mut ctrl_init = [0u32; (CTRL_BYTES / 4) as usize];
        let write_lane = |buf: &mut [u32],
                          lane: usize,
                          ptr_va: u64,
                          ptr_store_va: u64,
                          bvh_ptr: u64,
                          store_val: u32,
                          atomic_delta: u32| {
            let base = lane * 32;
            buf[base] = ptr_va as u32;
            buf[base + 1] = (ptr_va >> 32) as u32;
            buf[base + 2] = ptr_store_va as u32;
            buf[base + 3] = (ptr_store_va >> 32) as u32;
            buf[base + 4] = bvh_ptr as u32;
            buf[base + 5] = (bvh_ptr >> 32) as u32;
            buf[base + 6] = 10.0f32.to_bits();
            buf[base + 7] = 0.25f32.to_bits();
            buf[base + 8] = 0.25f32.to_bits();
            buf[base + 9] = 0.0f32.to_bits();
            buf[base + 10] = 0.0f32.to_bits();
            buf[base + 11] = 0.0f32.to_bits();
            buf[base + 12] = 1.0f32.to_bits();
            buf[base + 13] = f32::INFINITY.to_bits();
            buf[base + 14] = f32::INFINITY.to_bits();
            buf[base + 15] = 1.0f32.to_bits();
            buf[base + 16] = store_val;
            buf[base + 17] = atomic_delta;
        };
        // Lane 0 (active): write-protected unshadowed UMA slab + WP BVH box32 node.
        write_lane(
            &mut ctrl_init,
            0,
            SYNTH_WP_UMA_VA,
            SYNTH_WP_UMA_VA + 8,
            5,
            0xCAFE_BABE,
            10,
        );
        // Lane 1 (active): writable non-UMA buffer + WP BVH triangle node.
        write_lane(
            &mut ctrl_init,
            1,
            SYNTH_RW_VA,
            SYNTH_RW_VA + 8,
            16,
            0xBEEF_F00D,
            25,
        );
        // Lanes 2 & 3: EXEC-masked inactive.
        write_lane(
            &mut ctrl_init,
            2,
            SYNTH_WP_UMA_VA,
            SYNTH_RW_VA + 8,
            5,
            0xBAD0_0002,
            50,
        );
        write_lane(
            &mut ctrl_init,
            3,
            SYNTH_RW_VA,
            SYNTH_WP_UMA_VA + 8,
            5,
            0xBAD0_0003,
            75,
        );
        ctrl_init[128..132].copy_from_slice(&make_bvh_tsharp(SYNTH_WP_BVH_VA, 15));
        ctrl_init[132..136].copy_from_slice(&make_bvh_tsharp(UNMAPPED_BVH_VA, 15));
        upload_u32(ctrl_up, &ctrl_init);

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dev_ptr,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);

        let b_up = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                wp_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                rw_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                bvh_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 4, b_up.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, wp_uav, 0, wp_up, 0, DATA_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, rw_uav, 0, rw_up, 0, DATA_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, bvh_uav, 0, bvh_up, 0, BVH_BYTES);
        let b_uav = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                wp_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                rw_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                bvh_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 4, b_uav.as_ptr());

        (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_rb = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                wp_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                rw_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, 3, b_rb.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, wp_rb, 0, wp_uav, 0, DATA_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, rw_rb, 0, rw_uav, 0, DATA_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        let safe_binding = dev
            .state
            .va_table
            .current_shadow_safe_va_table_binding()
            .expect("shadow-safe VA table must be published for mutating_va_translated dispatch");
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );
        let _ = host.wait_idle();

        let readback_u32 = |res_ptr: *mut c_void, dst: &mut [u32]| {
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                dst.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(dst),
            );
            (vt.unmap)(res_ptr, 0, std::ptr::null());
        };
        let mut ctrl_out = [0u32; (CTRL_BYTES / 4) as usize];
        let mut wp_out = [0u32; (DATA_BYTES / 4) as usize];
        let mut rw_out = [0u32; (DATA_BYTES / 4) as usize];
        readback_u32(ctrl_rb, &mut ctrl_out);
        readback_u32(wp_rb, &mut wp_out);
        readback_u32(rw_rb, &mut rw_out);

        let lane_out = |lane: usize| -> &[u32] {
            let base = 144 + lane * 16;
            &ctrl_out[base..base + 12]
        };

        // Lane 0 (write-protected unshadowed UMA slab + WP BVH box32):
        let l0 = lane_out(0);
        assert_eq!(
            l0[0], 0x1234_5678,
            "load (is_write=false) from write-protected UMA slab MUST read real data"
        );
        assert_eq!(
            l0[1], 0,
            "atomic (is_write=true) on write-protected UMA slab MUST be skipped and return 0"
        );
        assert_eq!(
            l0[2], 0x5A5A_5A5A,
            "load after denied store on write-protected UMA slab MUST still observe original value"
        );
        assert_eq!(
            &l0[4..8],
            &[0x1005, 0x2005, u32::MAX, u32::MAX],
            "BVH box32 traversal (is_write=false) on write-protected UMA slab MUST hit real nodes"
        );
        assert_eq!(
            wp_out[2], 100,
            "write-protected UMA buffer atomic target MUST remain completely untouched"
        );
        assert_eq!(
            wp_out[3], 0x5A5A_5A5A,
            "write-protected UMA buffer store target MUST remain completely untouched"
        );

        // Lane 1 (writable non-UMA buffer + WP BVH triangle):
        let l1 = lane_out(1);
        assert_eq!(l1[0], 0x8765_4321, "writable non-UMA load");
        assert_eq!(l1[1], 200, "writable non-UMA atomic old value");
        assert_eq!(l1[2], 0xBEEF_F00D, "writable non-UMA read-after-write");
        let tri_t_num = f32::from_bits(l1[4]);
        let tri_t_denom = f32::from_bits(l1[5]);
        assert!(
            tri_t_denom != 0.0 && ((tri_t_num / tri_t_denom) - 2.0).abs() < 1e-4,
            "BVH triangle traversal on write-protected UMA slab must hit at t=2.0"
        );
        assert_eq!(l1[6], 0x0F_04_06_09, "WP BVH triangle_id");
        assert_eq!(l1[7], 1, "WP BVH triangle hit_status");
        assert_eq!(rw_out[2], 225, "writable non-UMA atomic must land");
        assert_eq!(rw_out[3], 0xBEEF_F00D, "writable non-UMA store must land");

        // Zero sentinel remains 100% zero across all 68 KiB.
        {
            let mut zeros = vec![0xFFu8; VA_SENTINEL_ALLOC_BYTES as usize];
            let mut mapped = host
                .map_buffer(
                    safe_binding.zero_sentinel_buffer,
                    0,
                    VA_SENTINEL_ALLOC_BYTES,
                )
                .expect("map zero sentinel");
            mapped.read(0, &mut zeros).expect("read zero sentinel");
            host.unmap_buffer(mapped);
            assert!(zeros.iter().all(|&b| b == 0), "zero_sentinel was polluted!");
        }

        dev.state.buffer_addrs.remove_by_id(wp_buf_id);
        dev.state.buffer_addrs.remove_by_id(rw_buf_id);
        dev.state.buffer_addrs.remove_by_id(bvh_buf_id);
        for ptr in [
            pso_ptr, rs_ptr, bvh_uav, bvh_up, rw_rb, rw_uav, rw_up, wp_rb, wp_uav, wp_up, ctrl_rb,
            ctrl_uav, ctrl_up, fence_ptr, cl_ptr, alloc_ptr, queue_ptr, dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "fssm_va_write_protected_shadow_safe_read_ok_write_denied_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

// ============================================================================
// Wave 85 Phase 2 (`#936`): Full 3-Stage End-to-End Vertical-Slice RT Proof
// (`vk_bridge_bvh_va_table_e2e`)
// ============================================================================

/// Pure-Rust deterministic reference oracle matching RDNA2 `box32` + watertight
/// `triangle` (`CheckedPortable`) intersection and Pass 2's exact closest-hit /
/// RGBA8 / diagnostic packing for `vk_bridge_bvh_va_table_e2e`.
fn bvh_va_e2e_reference_oracle(
    tris: &[[[f32; 3]; 3]; 4],
    inv_t: [f32; 3],
    rays: &[(f32, [f32; 3], [f32; 3], u32)],
) -> (Vec<u32>, Vec<[u32; 4]>) {
    const TLAS_DECOY_PTR: u32 = 0x0000_0016;
    const TLAS_INST_PTR: u32 = 0x0000_001E;
    const BLAS_CHILD_PTRS: [u32; 4] = [16, 24, 32, 40];
    const TRI_IDS: [u32; 4] = [0x0100, 0x0200, 0x0300, 0x0400];
    const SENTINEL_IMG: u32 = 0xAA55_00FF;
    const SENTINEL_DIAG: [u32; 4] = [0x55AA_0000, 0x55AA_0001, 0x55AA_0002, 0x55AA_0003];

    let f32_key = |bits: u32| -> u32 {
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    const KEY_POS_ZERO: u32 = 0x8000_0000;
    const KEY_POS_INF: u32 = 0xFF80_0000;

    // Exact per-triangle AABBs and combined world-space BLAS AABB (matching Pass 1).
    let mut tri_aabbs = [([0.0f32; 3], [0.0f32; 3]); 4];
    let mut blas_min = [f32::INFINITY; 3];
    let mut blas_max = [f32::NEG_INFINITY; 3];
    for (t, verts) in tris.iter().enumerate() {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in verts {
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        tri_aabbs[t] = (lo, hi);
        for a in 0..3 {
            blas_min[a] = blas_min[a].min(lo[a]);
            blas_max[a] = blas_max[a].max(hi[a]);
        }
    }
    let world_min = std::array::from_fn(|a| blas_min[a] - inv_t[a]);
    let world_max = std::array::from_fn(|a| blas_max[a] - inv_t[a]);

    let box32_intersect = |orig: [f32; 3],
                           inv_dir: [f32; 3],
                           extent: f32,
                           children: [u32; 4],
                           aabbs: [([f32; 3], [f32; 3]); 4]|
     -> [u32; 4] {
        let ext_key = f32_key(extent.to_bits());
        let mut out_ptrs = [u32::MAX; 4];
        let mut out_keys = [u32::MAX; 4];
        for c in 0..4 {
            if children[c] == u32::MAX {
                continue;
            }
            let (lo, hi) = aabbs[c];
            let mut tnear = KEY_POS_ZERO;
            let mut tfar = KEY_POS_INF;
            for a in 0..3 {
                let t0 = (lo[a] - orig[a]) * inv_dir[a];
                let t1 = (hi[a] - orig[a]) * inv_dir[a];
                if t0.is_nan() || t1.is_nan() {
                    continue;
                }
                let k0 = f32_key(t0.to_bits());
                let k1 = f32_key(t1.to_bits());
                tnear = tnear.max(k0.min(k1));
                tfar = tfar.min(k0.max(k1));
            }
            if tnear <= tfar.min(ext_key) {
                out_ptrs[c] = children[c];
                out_keys[c] = tnear;
            }
        }
        let mut pairs: [(u64, u32); 4] =
            std::array::from_fn(|i| ((u64::from(out_keys[i]) << 2) | (i as u64), out_ptrs[i]));
        for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
            if pairs[a].0 > pairs[b].0 {
                pairs.swap(a, b);
            }
        }
        pairs.map(|(_, p)| p)
    };

    let tri_intersect =
        |orig: [f32; 3], dir: [f32; 3], inv_dir: [f32; 3], extent: f32, verts: [[f32; 3]; 3]| {
            let abs_d = dir.map(f32::abs);
            let mut kz = 0usize;
            if abs_d[1] > abs_d[kz] {
                kz = 1;
            }
            if abs_d[2] > abs_d[kz] {
                kz = 2;
            }
            let mut kx = (kz + 1) % 3;
            let mut ky = (kz + 2) % 3;
            if dir[kz].is_sign_negative() {
                std::mem::swap(&mut kx, &mut ky);
            }
            let inv_z = inv_dir[kz];
            let sx = dir[kx] * inv_z;
            let sy = dir[ky] * inv_z;
            let shear = |v: [f32; 3]| -> [f32; 3] {
                let tx = v[kx] - orig[kx];
                let ty = v[ky] - orig[ky];
                let tz = v[kz] - orig[kz];
                [tx - sx * tz, ty - sy * tz, inv_z * tz]
            };
            let a = shear(verts[0]);
            let b = shear(verts[1]);
            let c = shear(verts[2]);
            let u = b[0] * c[1] - b[1] * c[0];
            let v = c[0] * a[1] - c[1] * a[0];
            let w = a[0] * b[1] - a[1] * b[0];
            let t_den = (u + v) + w;
            let t_num = ((u * a[2]) + (v * b[2])) + (w * c[2]);
            let canon_bits = |x: f32| -> u32 {
                let b = x.to_bits();
                if (b & 0x7FFF_FFFF) == 0 { 0 } else { b }
            };
            let u_b = canon_bits(u);
            let v_b = canon_bits(v);
            let w_b = canon_bits(w);
            let ge0 = |x: u32| (x & 0x8000_0000) == 0;
            let le0 = |x: u32| (x & 0x8000_0000) != 0 || x == 0;
            let edges_ok = (ge0(u_b) && ge0(v_b) && ge0(w_b)) || (le0(u_b) && le0(v_b) && le0(w_b));
            let td_b = canon_bits(t_den);
            let tn_b = canon_bits(t_num);
            let max_t_num = extent * f32::from_bits(td_b & 0x7FFF_FFFF);
            let t_sign_ok = tn_b == 0 || ((tn_b & 0x8000_0000) == (td_b & 0x8000_0000));
            let dist_ok = f32_key(tn_b & 0x7FFF_FFFF) <= f32_key(max_t_num.to_bits());
            let hit = t_den.is_finite()
                && t_num.is_finite()
                && edges_ok
                && td_b != 0
                && t_sign_ok
                && extent >= 0.0
                && dist_ok;
            (tn_b, td_b, hit)
        };

    let tlas_aabbs = [
        ([-4.0, -4.0, 6.0], [4.0, 4.0, 8.0]),
        (world_min, world_max),
        ([0.0; 3], [0.0; 3]),
        ([0.0; 3], [0.0; 3]),
    ];
    let tlas_children = [TLAS_DECOY_PTR, TLAS_INST_PTR, u32::MAX, u32::MAX];

    let mut out_img = Vec::with_capacity(rays.len());
    let mut out_diag = Vec::with_capacity(rays.len());
    for (lane, &(extent, world_orig, dir, flags)) in rays.iter().enumerate() {
        if lane >= 60 {
            out_img.push(SENTINEL_IMG);
            out_diag.push(SENTINEL_DIAG);
            continue;
        }
        if flags == 1 {
            out_img.push(0xFFFF_00FF);
            out_diag.push([u32::MAX; 4]);
            continue;
        }
        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        let tlas_hits = box32_intersect(world_orig, inv_dir, extent, tlas_children, tlas_aabbs);
        let tlas_first = tlas_hits[0];
        let tlas_valid = tlas_first == TLAS_INST_PTR;

        let obj_orig = [
            world_orig[0] + inv_t[0],
            world_orig[1] + inv_t[1],
            world_orig[2] + inv_t[2],
        ];
        let blas_hits = box32_intersect(obj_orig, inv_dir, extent, BLAS_CHILD_PTRS, tri_aabbs);
        let blas_first = blas_hits[0];

        let mut best_hit = 0u32;
        let mut best_tri_id = 0u32;
        let mut best_t_num = 0u32;
        let mut best_t_den = 0u32;
        let mut best_abs_num = 0.0f32;
        let mut best_abs_den = 1.0f32;
        for &c_ptr in &blas_hits {
            if let Some(ti) = BLAS_CHILD_PTRS.iter().position(|&p| p == c_ptr) {
                let (tn_b, td_b, hit) = tri_intersect(obj_orig, dir, inv_dir, extent, tris[ti]);
                if hit && tlas_valid {
                    let cand_abs_num = f32::from_bits(tn_b & 0x7FFF_FFFF);
                    let cand_abs_den = f32::from_bits(td_b & 0x7FFF_FFFF);
                    let closer = (cand_abs_num * best_abs_den) < (best_abs_num * cand_abs_den);
                    if best_hit == 0 || closer {
                        best_hit = 1;
                        best_tri_id = TRI_IDS[ti];
                        best_t_num = tn_b;
                        best_t_den = td_b;
                        best_abs_num = cand_abs_num;
                        best_abs_den = cand_abs_den;
                    }
                }
            }
        }
        let rgba = if best_hit == 1 {
            let r = best_tri_id >> 3;
            let g = ((best_t_num >> 16) & 0xFF) << 8;
            0xFF80_0000 | g | r
        } else {
            0xFF10_1010
        };
        let diag = [
            best_t_num,
            best_t_den,
            best_tri_id | best_hit,
            (tlas_first << 16) | (blas_first & 0xFFFF),
        ];
        out_img.push(rgba);
        out_diag.push(diag);
    }
    (out_img, out_diag)
}

/// Pass 1 DXIL compute shader (`#934` VA-translated):
/// Reads second-order guest VAs (`verts_va, blas_va, tlas_va, xform_va`) from root UAV `u0`,
/// reads 4 triangles' vertices from `verts_va` and `inv_t` from `xform_va`, builds the BLAS
/// `box32` + 4 `triangle` nodes at `blas_va`, and builds the world-space transformed TLAS
/// `box32` node at `tlas_va` — all via VA-translated `xbox.global_{load,store}_dword_with_cache`.
fn build_dxil_bvh_builder_dxbc() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4);

    // TYPE_BLOCK_ID (17)
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[1]); // 1: i1
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[32]); // 3: i32
    bw.unabbrev(7, &[64]); // 4: i64
    bw.unabbrev(3, &[]); // 5: f32
    bw.unabbrev(6, &[]); // 6: handle (opaque)
    bw.unabbrev(18, &[0, 4, 4, 4, 4, 3]); // 7: {i64,i64,i64,i64,i32} (rawBufferLoad.i64)
    bw.unabbrev(21, &[0, 0]); // 8: void()
    bw.unabbrev(21, &[0, 6, 3, 2, 3, 3, 1]); // 9: createHandle
    bw.unabbrev(21, &[0, 7, 3, 6, 3, 3, 2, 3]); // 10: rawBufferLoad.i64
    bw.unabbrev(21, &[0, 3, 3, 4, 3, 3]); // 11: xbox.global_load_dword_with_cache
    bw.unabbrev(21, &[0, 0, 3, 4, 3, 3, 3]); // 12: xbox.global_store_dword_with_cache
    bw.unabbrev(21, &[0, 5, 3, 5, 5]); // 13: dx.op.binary.f32
    bw.end_block();

    // Functions (val IDs 0..=5)
    bw.unabbrev(8, &[8, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[9, 0, 1, 0]); // 1: dx.op.createHandle
    bw.unabbrev(8, &[10, 0, 1, 0]); // 2: dx.op.rawBufferLoad.i64
    bw.unabbrev(8, &[11, 0, 1, 0]); // 3: xbox.global_load_dword_with_cache
    bw.unabbrev(8, &[12, 0, 1, 0]); // 4: xbox.global_store_dword_with_cache
    bw.unabbrev(8, &[13, 0, 1, 0]); // 5: dx.op.binary.f32

    // Global constants (val IDs 6..=9)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[3]); // i32
    bw.unabbrev(4, &[dxil_sign_rot(0)]); // 6: 0
    bw.unabbrev(4, &[dxil_sign_rot(1)]); // 7: 1
    bw.unabbrev(4, &[dxil_sign_rot(4)]); // 8: 4
    bw.unabbrev(4, &[dxil_sign_rot(11)]); // 9: 11 (RawBuffer)
    bw.end_block();

    // VALUE_SYMTAB_BLOCK (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.createHandle");
    bw.unabbrev_str(1, &[2], "dx.op.rawBufferLoad.i64");
    bw.unabbrev_str(1, &[3], "xbox.global_load_dword_with_cache");
    bw.unabbrev_str(1, &[4], "xbox.global_store_dword_with_cache");
    bw.unabbrev_str(1, &[5], "dx.op.binary.f32");
    bw.end_block();

    // METADATA_BLOCK (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "main"); // md 0
    bw.unabbrev(2, &[3, 8]); // md 1: 4 (numThreads tag)
    bw.unabbrev(2, &[3, 7]); // md 2: 1
    bw.unabbrev(3, &[3, 3, 3]); // md 3: [1, 1, 1]
    bw.unabbrev(3, &[2, 4]); // md 4: props
    bw.unabbrev(2, &[8, 0]); // md 5: fn main
    bw.unabbrev(3, &[6, 1, 0, 0, 5]); // md 6: entryPoint
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[6]);
    bw.unabbrev_str(1, &[], "u0"); // md 7
    bw.unabbrev(2, &[3, 6]); // md 8: 0
    bw.unabbrev(2, &[3, 9]); // md 9: 11 (RawBuffer)
    bw.unabbrev(3, &[9, 0, 8, 9, 9, 3, 10, 0, 0]); // md 10: uav desc
    bw.unabbrev(3, &[11]); // md 11: uav list
    bw.unabbrev(3, &[0, 12, 0, 0]); // md 12: dx.resources
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[12]);
    bw.end_block();

    // FUNCTION_BLOCK (12) for `main`
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]); // 1 block
    let mut nv = 10usize;
    let mut local_consts: Vec<(usize, u64, u64)> = Vec::new();
    let mut add_i32 = |v: i64, nv: &mut usize| -> usize {
        let id = *nv;
        *nv += 1;
        local_consts.push((3, 4, dxil_sign_rot(v)));
        id
    };
    let c0 = add_i32(0, &mut nv);
    let c8 = add_i32(8, &mut nv);
    let c35 = add_i32(35, &mut nv); // DXOP_FMAX
    let c36 = add_i32(36, &mut nv); // DXOP_FMIN
    let c57 = add_i32(57, &mut nv); // DXOP_CREATE_HANDLE
    let c139 = add_i32(139, &mut nv); // DXOP_RAW_BUFFER_LOAD
    let c_ch0 = add_i32(16, &mut nv);
    let c_ch1 = add_i32(24, &mut nv);
    let c_ch2 = add_i32(32, &mut nv);
    let c_ch3 = add_i32(40, &mut nv);
    let c_tid0 = add_i32(0x0100, &mut nv);
    let c_tid1 = add_i32(0x0200, &mut nv);
    let c_tid2 = add_i32(0x0300, &mut nv);
    let c_tid3 = add_i32(0x0400, &mut nv);
    let c_tlas_c0 = add_i32(0x0000_0016, &mut nv);
    let c_tlas_c1 = add_i32(0x0000_001E, &mut nv);
    let c_empty = add_i32(-1, &mut nv);
    let c_decoy_neg4 = add_i32((-4.0f32).to_bits() as i32 as i64, &mut nv);
    let c_decoy_pos4 = add_i32(4.0f32.to_bits() as i32 as i64, &mut nv);
    let c_decoy_pos6 = add_i32(6.0f32.to_bits() as i32 as i64, &mut nv);
    let c_decoy_pos8 = add_i32(8.0f32.to_bits() as i32 as i64, &mut nv);
    let c_undef32 = {
        let id = nv;
        nv += 1;
        local_consts.push((3, 3, 0));
        id
    };
    let c_i8_1 = {
        let id = nv;
        nv += 1;
        local_consts.push((2, 4, dxil_sign_rot(1)));
        id
    };
    let c_i8_f = {
        let id = nv;
        nv += 1;
        local_consts.push((2, 4, dxil_sign_rot(0xF)));
        id
    };
    let c_i1_0 = {
        let id = nv;
        nv += 1;
        local_consts.push((1, 4, dxil_sign_rot(0)));
        id
    };
    // Pre-allocate i64 byte-offset constants `0..=380` in steps of 4.
    let mut off_i64 = Vec::with_capacity(96);
    for off in (0..=380i64).step_by(4) {
        let id = nv;
        nv += 1;
        local_consts.push((4, 4, dxil_sign_rot(off)));
        off_i64.push(id);
    }

    bw.enter_subblock(11, 4);
    let mut cur_ty = usize::MAX;
    for (ty, code, val) in local_consts {
        if ty != cur_ty {
            bw.unabbrev(1, &[ty as u64]);
            cur_ty = ty;
        }
        if code == 3 {
            bw.unabbrev(3, &[]);
        } else {
            bw.unabbrev(code, &[val]);
        }
    }
    bw.end_block();

    let call = |bw: &mut DxilBitWriter,
                nv: &mut usize,
                callee: usize,
                args: &[usize],
                has_res: bool|
     -> usize {
        let mut ops = vec![0u64, 0, (*nv - callee) as u64];
        for &a in args {
            ops.push((*nv - a) as u64);
        }
        bw.unabbrev(34, &ops);
        if has_res {
            let id = *nv;
            *nv += 1;
            id
        } else {
            0
        }
    };
    let extract = |bw: &mut DxilBitWriter, nv: &mut usize, agg: usize, idx: u64| -> usize {
        bw.unabbrev(26, &[(*nv - agg) as u64, idx]);
        let id = *nv;
        *nv += 1;
        id
    };
    let binop =
        |bw: &mut DxilBitWriter, nv: &mut usize, lhs: usize, rhs: usize, op: u64| -> usize {
            bw.unabbrev(2, &[(*nv - lhs) as u64, (*nv - rhs) as u64, op]);
            let id = *nv;
            *nv += 1;
            id
        };
    let cast = |bw: &mut DxilBitWriter, nv: &mut usize, v: usize, dest_ty: u64| -> usize {
        bw.unabbrev(3, &[(*nv - v) as u64, dest_ty, 11]); // CAST_BITCAST
        let id = *nv;
        *nv += 1;
        id
    };
    let va_at =
        |bw: &mut DxilBitWriter, nv: &mut usize, base_va: usize, byte_off: usize| -> usize {
            if byte_off == 0 {
                base_va
            } else {
                binop(bw, nv, base_va, off_i64[byte_off / 4], 0) // i64 Add
            }
        };
    let gload_i32 =
        |bw: &mut DxilBitWriter, nv: &mut usize, base_va: usize, byte_off: usize| -> usize {
            let addr = va_at(bw, nv, base_va, byte_off);
            call(bw, nv, 3, &[c0, addr, c0, c0], true)
        };
    let gstore_i32 =
        |bw: &mut DxilBitWriter, nv: &mut usize, base_va: usize, byte_off: usize, val: usize| {
            let addr = va_at(bw, nv, base_va, byte_off);
            call(bw, nv, 4, &[c0, addr, val, c0, c0], false);
        };

    // Load 4 second-order synthetic guest VAs from ctrl_buf[0..32]:
    let h = call(&mut bw, &mut nv, 1, &[c57, c_i8_1, c0, c0, c_i1_0], true);
    let hdr = call(
        &mut bw,
        &mut nv,
        2,
        &[c139, h, c0, c_undef32, c_i8_f, c8],
        true,
    );
    let verts_va = extract(&mut bw, &mut nv, hdr, 0);
    let blas_va = extract(&mut bw, &mut nv, hdr, 1);
    let tlas_va = extract(&mut bw, &mut nv, hdr, 2);
    let xform_va = extract(&mut bw, &mut nv, hdr, 3);

    // Load inv_t (3 f32s) from xform_va[0..12]:
    let mut inv_t_f = [0usize; 3];
    for a in 0..3 {
        let raw = gload_i32(&mut bw, &mut nv, xform_va, a * 4);
        inv_t_f[a] = cast(&mut bw, &mut nv, raw, 5);
    }

    // Build all 4 triangle nodes & BLAS box32 children + AABBs dynamically on GPU:
    let child_consts = [c_ch0, c_ch1, c_ch2, c_ch3];
    let tid_consts = [c_tid0, c_tid1, c_tid2, c_tid3];
    let mut blas_min_f = [0usize; 3];
    let mut blas_max_f = [0usize; 3];
    for t in 0..4usize {
        let mut vf = [[0usize; 3]; 3];
        let tri_dst_base = 128 + t * 64;
        for v in 0..3usize {
            for a in 0..3usize {
                let k = v * 3 + a;
                let w_i32 = gload_i32(&mut bw, &mut nv, verts_va, t * 36 + k * 4);
                gstore_i32(&mut bw, &mut nv, blas_va, tri_dst_base + k * 4, w_i32);
                vf[v][a] = cast(&mut bw, &mut nv, w_i32, 5);
            }
        }
        gstore_i32(&mut bw, &mut nv, blas_va, tri_dst_base + 60, tid_consts[t]);
        gstore_i32(&mut bw, &mut nv, blas_va, t * 4, child_consts[t]);

        let aabb_dst = 16 + t * 24;
        for a in 0..3usize {
            let mn01 = call(&mut bw, &mut nv, 5, &[c36, vf[0][a], vf[1][a]], true);
            let mn = call(&mut bw, &mut nv, 5, &[c36, mn01, vf[2][a]], true);
            let mx01 = call(&mut bw, &mut nv, 5, &[c35, vf[0][a], vf[1][a]], true);
            let mx = call(&mut bw, &mut nv, 5, &[c35, mx01, vf[2][a]], true);
            let mn_i = cast(&mut bw, &mut nv, mn, 3);
            let mx_i = cast(&mut bw, &mut nv, mx, 3);
            gstore_i32(&mut bw, &mut nv, blas_va, aabb_dst + a * 4, mn_i);
            gstore_i32(&mut bw, &mut nv, blas_va, aabb_dst + 12 + a * 4, mx_i);
            if t == 0 {
                blas_min_f[a] = mn;
                blas_max_f[a] = mx;
            } else {
                blas_min_f[a] = call(&mut bw, &mut nv, 5, &[c36, blas_min_f[a], mn], true);
                blas_max_f[a] = call(&mut bw, &mut nv, 5, &[c35, blas_max_f[a], mx], true);
            }
        }
    }

    // Build TLAS root box32 at tlas_va[0..128]:
    // child 0 = far decoy box (0x16, [-4,-4,6]..[4,4,8])
    // child 1 = transformed BLAS instance box (0x1E, world_min..world_max)
    gstore_i32(&mut bw, &mut nv, tlas_va, 0, c_tlas_c0);
    gstore_i32(&mut bw, &mut nv, tlas_va, 4, c_tlas_c1);
    gstore_i32(&mut bw, &mut nv, tlas_va, 8, c_empty);
    gstore_i32(&mut bw, &mut nv, tlas_va, 12, c_empty);
    for (k, c) in [
        c_decoy_neg4,
        c_decoy_neg4,
        c_decoy_pos6,
        c_decoy_pos4,
        c_decoy_pos4,
        c_decoy_pos8,
    ]
    .into_iter()
    .enumerate()
    {
        gstore_i32(&mut bw, &mut nv, tlas_va, 16 + k * 4, c);
    }
    for a in 0..3usize {
        let wmin = binop(&mut bw, &mut nv, blas_min_f[a], inv_t_f[a], 1); // fsub
        let wmax = binop(&mut bw, &mut nv, blas_max_f[a], inv_t_f[a], 1); // fsub
        let wmin_i = cast(&mut bw, &mut nv, wmin, 3);
        let wmax_i = cast(&mut bw, &mut nv, wmax, 3);
        gstore_i32(&mut bw, &mut nv, tlas_va, 40 + a * 4, wmin_i);
        gstore_i32(&mut bw, &mut nv, tlas_va, 52 + a * 4, wmax_i);
    }

    bw.unabbrev(10, &[]); // ret void
    bw.end_block();
    bw.end_block();

    let dxil = build_dxil_program_chunk(5, &bw.finish());
    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

/// Pass 2 clean-room `NOBC` + `XBCH` v3 + `FSSM` v0x101 compute DXBC container (`local_size = [64, 1, 1]`):
/// Compiled through the NEW default production path (`CreateComputePipelineState`, zero opt-in flags!).
/// Traverses TLAS `box32` -> transforms ray via second-order `xform_va` -> traverses BLAS `box32` +
/// 4 sorted triangle candidates via `image_bvh64_intersect_ray` (`BvhMode::Software` + `GuestVaHook`),
/// runs the unmapped `0xDEAD_0000_0000` OOB BVH safety test on lane 59, preserves EXEC-masked inactive
/// sentinel VGPRs on lanes 60..63, and outputs an 8x8 RGBA8 image + 64x4 `u32` diagnostics.
fn build_fssm_bvh_traverser_dxbc() -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use nyxia_d3d12::nobc_fssm::{
        FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC, XBCH_VERSION,
    };

    const RAY_BASE: u32 = 64;
    const IMG_BASE: u32 = 3200;
    const DIAG_BASE: u32 = 3456;

    let enc_s_buf_ldx2 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF424_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    let enc_s_ldx4 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF408_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    let enc_mubuf_ld = |vdst: u32, voff: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x0C << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | (vdst << 8) | voff,
        ]
    };
    let enc_mubuf_st = |vdata: u32, voff: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x1C << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | (vdata << 8) | voff,
        ]
    };
    let enc_bvh64 = |vdst: u32, vaddr: u32, srsrc: u32| -> [u32; 2] {
        [0xF19C_9F01, ((srsrc >> 2) << 16) | (vdst << 8) | vaddr]
    };
    let v_mov_imm = |vdst: u32, imm: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | (128 + imm) };
    let v_mov_lit = |vdst: u32, lit: u32| -> [u32; 2] { [0x7E00_02FF | (vdst << 17), lit] };
    let v_mov_v = |vdst: u32, vsrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | (256 + vsrc) };
    let v_lshlrev_imm = |vdst: u32, sh: u32, vsrc1: u32| -> u32 {
        0x3400_0000 | (vdst << 17) | (vsrc1 << 9) | (128 + sh)
    };
    let v_lshrrev_imm = |vdst: u32, sh: u32, vsrc1: u32| -> u32 {
        0x2C00_0000 | (vdst << 17) | (vsrc1 << 9) | (128 + sh)
    };
    let v_add_nc = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x4A00_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_add_f32_sv = |vdst: u32, ssrc0: u32, vsrc1: u32| -> u32 {
        0x0600_0000 | (vdst << 17) | (vsrc1 << 9) | ssrc0
    };
    let v_mul_f32_vv = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x1000_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_and_lit = |vdst: u32, lit: u32, vsrc1: u32| -> [u32; 2] {
        [0x3600_00FF | (vdst << 17) | (vsrc1 << 9), lit]
    };
    let v_or_vv = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x3800_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_cndmask = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x0200_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_cmp_eq_imm = |imm: u32, vsrc1: u32| -> u32 { 0x7D84_0000 | (vsrc1 << 9) | (128 + imm) };
    let v_cmp_lt_f32 =
        |vsrc0: u32, vsrc1: u32| -> u32 { 0x7C02_0000 | (vsrc1 << 9) | (256 + vsrc0) };
    let s_mov_vcc = |sdst: u32| -> u32 { 0xBE80_036A | (sdst << 16) };
    let s_and_vcc = |ssrc1: u32| -> u32 { 0x876A_006A | (ssrc1 << 8) };
    let s_or_vcc = |ssrc1: u32| -> u32 { 0x886A_006A | (ssrc1 << 8) };

    let mut isa: Vec<u32> = Vec::new();
    // Load second-order `xform_va` (`u64`) from ctrl_buf[24..32] into s[4:5],
    // then VA-translated `s_load_dwordx4` for inv_t (s[8:11]), tlas_tsharp (s[12:15]),
    // blas_tsharp (s[16:19]), and oob_tsharp (s[20:23]).
    isa.extend_from_slice(&enc_s_buf_ldx2(4, 0, 24));
    isa.extend_from_slice(&enc_s_ldx4(8, 4, 0));
    isa.extend_from_slice(&enc_s_ldx4(12, 4, 16));
    isa.extend_from_slice(&enc_s_ldx4(16, 4, 32));
    isa.extend_from_slice(&enc_s_ldx4(20, 4, 48));

    // Per-lane ray offset: v1 = v0 * 48 = (v0 << 5) + (v0 << 4).
    isa.push(v_lshlrev_imm(1, 5, 0));
    isa.push(v_lshlrev_imm(2, 4, 0));
    isa.push(v_add_nc(1, 1, 2));

    // Load ray packet: extent (v12), world_orig (v[4:6]), dir (v[16:18]), inv_dir (v[19:21]), flags (v3).
    isa.extend_from_slice(&enc_mubuf_ld(12, 1, RAY_BASE));
    isa.extend_from_slice(&enc_mubuf_ld(4, 1, RAY_BASE + 4));
    isa.extend_from_slice(&enc_mubuf_ld(5, 1, RAY_BASE + 8));
    isa.extend_from_slice(&enc_mubuf_ld(6, 1, RAY_BASE + 12));
    isa.extend_from_slice(&enc_mubuf_ld(16, 1, RAY_BASE + 16));
    isa.extend_from_slice(&enc_mubuf_ld(17, 1, RAY_BASE + 20));
    isa.extend_from_slice(&enc_mubuf_ld(18, 1, RAY_BASE + 24));
    isa.extend_from_slice(&enc_mubuf_ld(19, 1, RAY_BASE + 28));
    isa.extend_from_slice(&enc_mubuf_ld(20, 1, RAY_BASE + 32));
    isa.extend_from_slice(&enc_mubuf_ld(21, 1, RAY_BASE + 36));
    isa.extend_from_slice(&enc_mubuf_ld(3, 1, RAY_BASE + 40));

    // Pre-initialize output VGPRs with distinct sentinels (must remain untouched on EXEC-masked lanes 60..63!).
    isa.extend_from_slice(&v_mov_lit(30, 0xAA55_00FF));
    isa.extend_from_slice(&v_mov_lit(31, 0x55AA_0000));
    isa.extend_from_slice(&v_mov_lit(32, 0x55AA_0001));
    isa.extend_from_slice(&v_mov_lit(33, 0x55AA_0002));
    isa.extend_from_slice(&v_mov_lit(34, 0x55AA_0003));

    // Narrow Wave32 EXEC to lanes `0..60` (`60 > v0`); lanes `60..63` become EXEC-masked inactive!
    isa.push(0xBE98_037E); // s_mov_b32 s24, exec_lo
    isa.push(0x7DA8_00BC); // v_cmpx_gt_u32 60, v0 (60 = 128 + 60 = 0xBC)

    // 1. TLAS box32 traversal (`ptr = 5`, world_orig in v[13:15]):
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.push(v_mov_v(13, 4));
    isa.push(v_mov_v(14, 5));
    isa.push(v_mov_v(15, 6));
    isa.extend_from_slice(&enc_bvh64(40, 10, 12)); // TLAS -> v[40:43]
    // s25 = (v40 == 0x1E) (active transformed BLAS instance sorted first!)
    isa.push(v_cmp_eq_imm(0x1E, 40));
    isa.push(s_mov_vcc(25));

    // 2. Transform ray origin World -> Object (`obj_orig = world_orig + inv_t`):
    isa.push(v_add_f32_sv(7, 8, 4));
    isa.push(v_add_f32_sv(8, 9, 5));
    isa.push(v_add_f32_sv(9, 10, 6));

    // 3. BLAS root box32 traversal (`ptr = 5`, obj_orig in v[13:15]):
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.push(v_mov_v(13, 7));
    isa.push(v_mov_v(14, 8));
    isa.push(v_mov_v(15, 9));
    isa.extend_from_slice(&enc_bvh64(44, 10, 16)); // BLAS box32 -> v[44:47]

    // 4. Closest-hit traversal across all 4 sorted candidate child pointers v44..v47:
    isa.push(v_mov_imm(22, 0)); // best_hit = 0
    isa.push(v_mov_imm(23, 0)); // best_tri_id = 0
    isa.push(v_mov_imm(24, 0)); // best_t_num = 0
    isa.push(v_mov_imm(25, 0)); // best_t_den = 0
    isa.push(v_mov_imm(26, 0)); // best_abs_num = 0.0
    isa.extend_from_slice(&v_mov_lit(27, 1.0f32.to_bits())); // best_abs_den = 1.0

    for cand_reg in 44u32..48u32 {
        isa.push(v_mov_v(10, cand_reg));
        isa.push(v_mov_imm(11, 0));
        isa.extend_from_slice(&enc_bvh64(50, 10, 16)); // tri intersect -> v[50:53]
        // s26 = (v53 == 1) && tlas_valid (s25)
        isa.push(v_cmp_eq_imm(1, 53));
        isa.push(s_and_vcc(25));
        isa.push(s_mov_vcc(26));
        // Exact cross-multiplied depth comparison: |t_num| * best_abs_den < best_abs_num * |t_den|
        isa.extend_from_slice(&v_and_lit(28, 0x7FFF_FFFF, 50));
        isa.extend_from_slice(&v_and_lit(29, 0x7FFF_FFFF, 51));
        isa.push(v_mul_f32_vv(58, 28, 27));
        isa.push(v_mul_f32_vv(59, 26, 29));
        isa.push(v_cmp_lt_f32(58, 59));
        isa.push(s_mov_vcc(27));
        isa.push(v_cmp_eq_imm(0, 22)); // best_hit == 0
        isa.push(s_or_vcc(27));
        isa.push(s_and_vcc(26)); // take_hit
        isa.push(v_mov_imm(58, 1));
        isa.push(v_cndmask(22, 22, 58));
        isa.push(v_cndmask(23, 23, 52));
        isa.push(v_cndmask(24, 24, 50));
        isa.push(v_cndmask(25, 25, 51));
        isa.push(v_cndmask(26, 26, 28));
        isa.push(v_cndmask(27, 27, 29));
    }

    // Pack RGBA8 pixel into v30: hit -> 0xFF80_0000 | (((best_t_num >> 16) & 0xFF) << 8) | (best_tri_id >> 3), miss -> 0xFF10_1010
    isa.push(v_lshrrev_imm(28, 3, 23));
    isa.push(v_lshrrev_imm(29, 16, 24));
    isa.extend_from_slice(&v_and_lit(29, 0xFF, 29));
    isa.push(v_lshlrev_imm(29, 8, 29));
    isa.push(v_or_vv(28, 28, 29));
    isa.extend_from_slice(&v_mov_lit(29, 0xFF80_0000));
    isa.push(v_or_vv(28, 28, 29));
    isa.extend_from_slice(&v_mov_lit(29, 0xFF10_1010));
    isa.push(v_cmp_eq_imm(1, 22));
    isa.push(v_cndmask(30, 29, 28));

    // Pack normal diagnostics into v[31:34]:
    isa.push(v_mov_v(31, 24)); // best_t_num
    isa.push(v_mov_v(32, 25)); // best_t_den
    isa.push(v_or_vv(33, 23, 22)); // best_tri_id | best_hit
    isa.push(v_lshlrev_imm(28, 16, 40)); // tlas_first << 16
    isa.extend_from_slice(&v_and_lit(29, 0xFFFF, 44)); // blas_first & 0xFFFF
    isa.push(v_or_vv(34, 28, 29));

    // 5. Unmapped OOB BVH safety check (`oob_tsharp`, base = 0xDEAD_0000_0000 -> [0xFFFF_FFFF; 4]):
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.extend_from_slice(&enc_bvh64(54, 10, 20));
    isa.push(v_cmp_eq_imm(1, 3)); // flags == 1 (lane 59)
    isa.extend_from_slice(&v_mov_lit(58, 0xFFFF_00FF));
    isa.push(v_cndmask(30, 30, 58));
    isa.push(v_cndmask(31, 31, 54));
    isa.push(v_cndmask(32, 32, 55));
    isa.push(v_cndmask(33, 33, 56));
    isa.push(v_cndmask(34, 34, 57));

    // Restore Wave32 EXEC for all 64 lanes and write 8x8 RGBA8 image + 64x4 diagnostics.
    isa.push(0xBEFE_0318); // s_mov_b32 exec_lo, s24
    isa.push(v_lshlrev_imm(28, 2, 0)); // v28 = lane * 4
    isa.extend_from_slice(&enc_mubuf_st(30, 28, IMG_BASE));
    isa.push(v_lshlrev_imm(29, 4, 0)); // v29 = lane * 16
    isa.extend_from_slice(&enc_mubuf_st(31, 29, DIAG_BASE));
    isa.extend_from_slice(&enc_mubuf_st(32, 29, DIAG_BASE + 4));
    isa.extend_from_slice(&enc_mubuf_st(33, 29, DIAG_BASE + 8));
    isa.extend_from_slice(&enc_mubuf_st(34, 29, DIAG_BASE + 12));
    isa.push(S_ENDPGM);

    let isa_bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_off = 0x140usize;
    let code_size = isa_bytes.len();
    let code_end = code_off + code_size;
    let ud_off = code_end;
    let total_len = ud_off + 20;
    let mut fssm = vec![0u8; total_len];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    fssm[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    fssm[0x138..0x13C].copy_from_slice(&(4u32 << 1).to_le_bytes()); // USER_SGPR = 4
    fssm[0x13C..0x140].copy_from_slice(&64u32.to_le_bytes()); // local_size.x = 64
    fssm[code_off..code_end].copy_from_slice(&isa_bytes);
    // Single user_data entry: param 0 (4 dwords, offset 0) -> s[0:3]
    fssm[ud_off..ud_off + 4].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 4..ud_off + 8].copy_from_slice(&4u32.to_le_bytes());
    fssm[ud_off + 8..ud_off + 12].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 12..ud_off + 16].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 16..ud_off + 20].copy_from_slice(&0u32.to_le_bytes());

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (5u32 << 16) | (6u32 << 4);
    let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total_dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&NOBC_MAGIC);
    dxil.extend_from_slice(&xbch);

    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_bvh_va_table_e2e() {
    use nyxia_d3d12::cmdlist::VA_SENTINEL_ALLOC_BYTES;
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, fssm_emit_counters,
        win64_d3d12_xbox_create_device,
    };

    const CTRL_BYTES: u64 = 4608;
    const VERTS_BYTES: u64 = 256;
    const BLAS_BYTES: u64 = 512;
    const TLAS_BYTES: u64 = 256;
    const XFORM_BYTES: u64 = 128;

    const SYNTH_VERTS_VA: u64 = 0x7_0010_0000;
    const SYNTH_BLAS_VA: u64 = 0x7_0020_0000;
    const SYNTH_TLAS_VA: u64 = 0x7_0030_0000;
    const SYNTH_XFORM_VA_A: u64 = 0x7_0040_0000;
    const SYNTH_XFORM_VA_B: u64 = 0x7_0040_1000;
    const SYNTH_XFORM_VA_C: u64 = 0x7_0040_2000;
    const UNMAPPED_BVH_VA: u64 = 0xDEAD_0000_0000;

    const RAY_BASE: usize = 64;
    const IMG_BASE: usize = 3200;
    const DIAG_BASE: usize = 3456;

    let make_bvh_tsharp = |base: u64, size_42: u64| -> [u32; 4] {
        let base_40 = base >> 8;
        [
            base_40 as u32,
            (((base_40 >> 32) as u32) & 0xFF) | (1u32 << 31), // sort_enable = 1
            size_42 as u32,
            (((size_42 >> 32) as u32) & 0x3FF) | (8u32 << 28), // type = 8, tri_mode = 0
        ]
    };

    // Clean-room 4-triangle scene (Stage A & B vertices):
    // - Tri 0 & Tri 1: quad at z=2.0 sharing exact watertight diagonal (0,0,2)--(2,2,2)
    // - Tri 2: front occluder at z=1.0 (sorted first by BLAS box32 ahead of Tri 0 & 1)
    // - Tri 3: secondary background triangle at z=3.0
    let tris_ab: [[[f32; 3]; 3]; 4] = [
        [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 2.0]],
        [[0.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0]],
        [[0.25, 0.25, 1.0], [1.25, 0.25, 1.0], [0.25, 1.25, 1.0]],
        [[-1.5, 0.0, 3.0], [-0.25, 0.0, 3.0], [-0.25, 1.5, 3.0]],
    ];
    // Stage C refitted vertices (in-place BLAS refit with updated Z depths):
    let tris_c: [[[f32; 3]; 3]; 4] = [
        [[0.0, 0.0, 2.75], [2.0, 0.0, 2.75], [2.0, 2.0, 2.75]],
        [[0.0, 0.0, 2.75], [2.0, 2.0, 2.75], [0.0, 2.0, 2.75]],
        [[0.25, 0.25, 1.5], [1.25, 0.25, 1.5], [0.25, 1.25, 1.5]],
        [[-1.5, 0.0, 3.5], [-0.25, 0.0, 3.5], [-0.25, 1.5, 3.5]],
    ];

    let build_rays = |shift_world: [f32; 2]| -> Vec<(f32, [f32; 3], [f32; 3], u32)> {
        let mut rays = Vec::with_capacity(64);
        // Lanes 0..56: 7x8 deterministic grid covering all 4 triangles + shared diagonal + misses.
        for row in 0..7usize {
            let y = -0.25 + (row as f32) * 0.375;
            for col in 0..8usize {
                let x = -1.75 + (col as f32) * 0.5;
                rays.push((10.0, [x, y, 0.0], [0.0, 0.0, 1.0], 0));
            }
        }
        // Lane 56: Watertight shared-edge ray on exact diagonal (1.0, 1.0) in object space.
        rays.push((
            10.0,
            [1.0 + shift_world[0], 1.0 + shift_world[1], 0.0],
            [0.0, 0.0, 1.0],
            0,
        ));
        // Lane 57: Occluded closer-box sort ray hitting Tri 2 (z=1.0/1.5) ahead of Tri 0/1 (z=2.0/2.75).
        rays.push((
            10.0,
            [0.5 + shift_world[0], 0.5 + shift_world[1], 0.0],
            [0.0, 0.0, 1.0],
            0,
        ));
        // Lane 58: Short t_max miss ray (extent = 0.5 < nearest triangle z).
        rays.push((
            0.5,
            [0.5 + shift_world[0], 0.5 + shift_world[1], 0.0],
            [0.0, 0.0, 1.0],
            0,
        ));
        // Lane 59: Unmapped guest VA (`0xDEAD_0000_0000`) OOB safety ray.
        rays.push((10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 1));
        // Lanes 60..63: EXEC-masked inactive lanes (must preserve pre-loaded sentinel VGPRs!).
        for _ in 60..64 {
            rays.push((10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0));
        }
        rays
    };

    let pack_verts = |tris: &[[[f32; 3]; 3]; 4]| -> Vec<u8> {
        let mut buf = vec![0u8; VERTS_BYTES as usize];
        let mut off = 0usize;
        for tri in tris {
            for v in tri {
                for c in v {
                    buf[off..off + 4].copy_from_slice(&c.to_bits().to_le_bytes());
                    off += 4;
                }
            }
        }
        buf
    };

    let pack_xform = |inv_t: [f32; 3]| -> Vec<u8> {
        let mut words = vec![0u32; (XFORM_BYTES / 4) as usize];
        words[0] = inv_t[0].to_bits();
        words[1] = inv_t[1].to_bits();
        words[2] = inv_t[2].to_bits();
        words[3] = 0;
        words[4..8].copy_from_slice(&make_bvh_tsharp(SYNTH_TLAS_VA, 7));
        words[8..12].copy_from_slice(&make_bvh_tsharp(SYNTH_BLAS_VA, 7));
        words[12..16].copy_from_slice(&make_bvh_tsharp(UNMAPPED_BVH_VA, 7));
        words[16] = SYNTH_BLAS_VA as u32;
        words[17] = (SYNTH_BLAS_VA >> 32) as u32;
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };

    let pack_ctrl = |xform_va: u64, rays: &[(f32, [f32; 3], [f32; 3], u32)]| -> Vec<u8> {
        let mut words = vec![0u32; (CTRL_BYTES / 4) as usize];
        let hdr = [
            SYNTH_VERTS_VA,
            SYNTH_BLAS_VA,
            SYNTH_TLAS_VA,
            xform_va,
            UNMAPPED_BVH_VA,
        ];
        for (i, &va) in hdr.iter().enumerate() {
            words[i * 2] = va as u32;
            words[i * 2 + 1] = (va >> 32) as u32;
        }
        for (lane, &(extent, orig, dir, flags)) in rays.iter().enumerate() {
            let base = (RAY_BASE / 4) + lane * 12;
            words[base] = extent.to_bits();
            words[base + 1] = orig[0].to_bits();
            words[base + 2] = orig[1].to_bits();
            words[base + 3] = orig[2].to_bits();
            words[base + 4] = dir[0].to_bits();
            words[base + 5] = dir[1].to_bits();
            words[base + 6] = dir[2].to_bits();
            words[base + 7] = (1.0 / dir[0]).to_bits();
            words[base + 8] = (1.0 / dir[1]).to_bits();
            words[base + 9] = (1.0 / dir[2]).to_bits();
            words[base + 10] = flags;
            words[base + 11] = 0;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };

    let baseline = validation_errors();
    let fssm_before = fssm_emit_counters();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let pass1_dxbc = build_dxil_bvh_builder_dxbc();
    let pass2_dxbc = build_fssm_bvh_traverser_dxbc();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let nyrs = rs.encode();

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let create_buf =
            |hp: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: u32, state: u32| -> *mut c_void {
                let mut out: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dev_ptr,
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                        state,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut out,
                    ),
                    S_OK
                );
                out
            };
        let upload_bytes = |res_ptr: *mut c_void, data: &[u8]| {
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
            (vt.unmap)(res_ptr, 0, std::ptr::null());
        };
        let buf_id_of = |res_ptr: *mut c_void| -> gantry_host_api::handle::BufferId {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            match r.state.inner.handle {
                nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
                _ => panic!("expected buffer"),
            }
        };
        let host_va_of = |res_ptr: *mut c_void| -> u64 {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            ((*r.vtbl).get_gpu_virtual_address)(res_ptr)
        };

        let ctrl_up = create_buf(&upload_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_GENERIC_READ);
        let ctrl_uav = create_buf(
            &default_hp,
            CTRL_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let ctrl_rb = create_buf(&readback_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_COPY_DEST);

        let verts_up = create_buf(
            &upload_hp,
            VERTS_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let verts_uav = create_buf(
            &default_hp,
            VERTS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let blas_uav = create_buf(
            &default_hp,
            BLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let tlas_uav = create_buf(
            &default_hp,
            TLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let ctrl_va = host_va_of(ctrl_uav);
        assert_ne!(host_va_of(verts_uav), SYNTH_VERTS_VA);
        assert_ne!(host_va_of(blas_uav), SYNTH_BLAS_VA);
        assert_ne!(host_va_of(tlas_uav), SYNTH_TLAS_VA);

        let verts_buf_id = buf_id_of(verts_uav);
        let blas_buf_id = buf_id_of(blas_uav);
        let tlas_buf_id = buf_id_of(tlas_uav);
        dev.state
            .buffer_addrs
            .insert(SYNTH_VERTS_VA, VERTS_BYTES, verts_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_BLAS_VA, BLAS_BYTES, blas_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_TLAS_VA, TLAS_BYTES, tlas_buf_id);

        // Create root signature and BOTH production compute PSOs directly from raw DXBC bytes:
        // - Pass 1: DXIL compute shader (`#934` VA-translated BVH builder / refitter)
        // - Pass 2: NOBC+XBCH+FSSM compute shader compiled via NEW default production path!
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let create_pso = |dxbc: &[u8]| -> *mut c_void {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: dxbc.as_ptr() as *const c_void,
                    byte_length: dxbc.len(),
                },
                node_mask: 0,
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                flags: 0,
            };
            let mut pso: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso,
                ),
                S_OK
            );
            pso
        };
        let pso_pass1 = create_pso(&pass1_dxbc);
        let pso_pass2 = create_pso(&pass2_dxbc);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;

        let read_stage_outputs = |rb: *mut c_void| -> (Vec<u32>, Vec<[u32; 4]>) {
            let mut raw = vec![0u32; (CTRL_BYTES / 4) as usize];
            let vt = &*(*(rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(rb, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                raw.as_mut_ptr() as *mut u8,
                CTRL_BYTES as usize,
            );
            (vt.unmap)(rb, 0, std::ptr::null());
            let img = raw[IMG_BASE / 4..IMG_BASE / 4 + 64].to_vec();
            let diag = (0..64)
                .map(|i| {
                    let b = DIAG_BASE / 4 + i * 4;
                    [raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]
                })
                .collect();
            (img, diag)
        };

        let run_stage = |stage_idx: u64,
                         stage_label: &str,
                         tris: &[[[f32; 3]; 3]; 4],
                         inv_t: [f32; 3],
                         rays: &[(f32, [f32; 3], [f32; 3], u32)],
                         xform_va: u64,
                         release_xform_before_fence: bool|
         -> (Vec<u32>, Vec<[u32; 4]>) {
            if stage_idx > 1 {
                assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
            }
            let xform_up = create_buf(
                &upload_hp,
                XFORM_BYTES,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let xform_uav = create_buf(
                &default_hp,
                XFORM_BYTES,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );
            assert_ne!(host_va_of(xform_uav), xform_va);
            let xform_buf_id = buf_id_of(xform_uav);
            dev.state
                .buffer_addrs
                .insert(xform_va, XFORM_BYTES, xform_buf_id);

            upload_bytes(verts_up, &pack_verts(tris));
            upload_bytes(xform_up, &pack_xform(inv_t));
            upload_bytes(ctrl_up, &pack_ctrl(xform_va, rays));

            let prev_state = if stage_idx == 1 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            };
            let prev_ctrl_state = if stage_idx == 1 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_COPY_SOURCE
            };
            let mut b_up = vec![
                D3D12_RESOURCE_BARRIER::transition(
                    ctrl_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    prev_ctrl_state,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    verts_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    prev_state,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    xform_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ];
            if stage_idx == 1 {
                b_up.push(D3D12_RESOURCE_BARRIER::transition(
                    blas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                b_up.push(D3D12_RESOURCE_BARRIER::transition(
                    tlas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            (xvt.resource_barrier)(cl_ptr, b_up.len() as u32, b_up.as_ptr());
            (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
            (xvt.copy_buffer_region)(cl_ptr, verts_uav, 0, verts_up, 0, VERTS_BYTES);
            (xvt.copy_buffer_region)(cl_ptr, xform_uav, 0, xform_up, 0, XFORM_BYTES);

            let b_uav = [
                D3D12_RESOURCE_BARRIER::transition(
                    ctrl_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    verts_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    xform_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ];
            (xvt.resource_barrier)(cl_ptr, b_uav.len() as u32, b_uav.as_ptr());

            // Pass 1: DXIL compute shader constructs/refits BLAS + TLAS at synthetic guest VAs!
            (xvt.set_pipeline_state)(cl_ptr, pso_pass1);
            (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
            (xvt.dispatch)(cl_ptr, 1, 1, 1);

            // Global `pResource == NULL` UAV barrier (`#931`) synchronizing Pass 1 -> Pass 2!
            let global_uav = D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
            (xvt.resource_barrier)(cl_ptr, 1, &global_uav);

            // Pass 2: FSSM compute shader (default production BvhMode::Software + GuestVaHook)
            // traverses TLAS + BLAS via GPU VA->BDA table (`#933`/`#935`)!
            (xvt.set_pipeline_state)(cl_ptr, pso_pass2);
            (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
            (xvt.dispatch)(cl_ptr, 1, 1, 1);

            let b_rb = D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            (xvt.resource_barrier)(cl_ptr, 1, &b_rb);
            (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
            assert_eq!((xvt.close)(cl_ptr), S_OK);

            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, stage_idx), S_OK);

            // Exercise `#932` `DeferredBufferReaper`: release the in-flight transform buffer
            // BEFORE waiting on the GPU fence!
            if release_xform_before_fence {
                dev.state.buffer_addrs.remove_by_id(xform_buf_id);
                com_release(xform_uav);
                com_release(xform_up);
            }

            assert_eq!(
                (f_vt.set_event_on_completion)(fence_ptr, stage_idx, std::ptr::null_mut()),
                S_OK
            );
            let _ = host.wait_idle();

            if !release_xform_before_fence {
                dev.state.buffer_addrs.remove_by_id(xform_buf_id);
                com_release(xform_uav);
                com_release(xform_up);
            }

            let (got_img, got_diag) = read_stage_outputs(ctrl_rb);
            let (want_img, want_diag) = bvh_va_e2e_reference_oracle(tris, inv_t, rays);
            for lane in 0..64usize {
                assert_eq!(
                    got_img[lane], want_img[lane],
                    "{stage_label} lane {lane} RGBA8 mismatch: got=0x{:08X}, expected=0x{:08X}",
                    got_img[lane], want_img[lane]
                );
                assert_eq!(
                    got_diag[lane], want_diag[lane],
                    "{stage_label} lane {lane} diag mismatch: got={:08X?}, expected={:08X?}",
                    got_diag[lane], want_diag[lane]
                );
            }
            (got_img, got_diag)
        };

        // Stage A: Static BLAS + TLAS (identity transform; release xform_a BEFORE fence wait!).
        let rays_a = build_rays([0.0, 0.0]);
        let (img_a, diag_a) = run_stage(
            1,
            "StageA_Static",
            &tris_ab,
            [0.0, 0.0, 0.0],
            &rays_a,
            SYNTH_XFORM_VA_A,
            true,
        );
        // Spot-check safety invariants on Stage A:
        assert_eq!(
            diag_a[56][2] & 1,
            1,
            "Stage A lane 56 watertight shared-edge ray MUST hit with zero crack"
        );
        assert_eq!(
            diag_a[57][2], 0x0301,
            "Stage A lane 57 occluded closer-box ray MUST hit Tri 2 (0x0300)"
        );
        assert_eq!(
            diag_a[57][3], 0x001E_0020,
            "Stage A lane 57 MUST sort TLAS inst (0x1E) and BLAS closer child Tri 2 (0x20) first"
        );
        assert_eq!(
            diag_a[58][2], 0,
            "Stage A lane 58 short t_max ray MUST miss"
        );
        assert_eq!(
            diag_a[59],
            [u32::MAX; 4],
            "Stage A lane 59 unmapped 0xDEAD_0000_0000 MUST return [0xFFFF_FFFF; 4]"
        );
        for lane in 60..64 {
            assert_eq!(img_a[lane], 0xAA55_00FF, "EXEC-masked lane {lane} pixel");
            assert_eq!(
                diag_a[lane],
                [0x55AA_0000, 0x55AA_0001, 0x55AA_0002, 0x55AA_0003],
                "EXEC-masked lane {lane} diag"
            );
        }

        // Stage B: Dynamic Transform / TLAS Update (inv_t = (-0.5, 0.25, -0.5) => object moved by (+0.5, -0.25, +0.5);
        // release xform_b BEFORE fence wait too!).
        let rays_b = build_rays([0.5, -0.25]);
        let (img_b, diag_b) = run_stage(
            2,
            "StageB_DynamicTransform",
            &tris_ab,
            [-0.5, 0.25, -0.5],
            &rays_b,
            SYNTH_XFORM_VA_B,
            true,
        );
        assert_ne!(
            img_a[0..56],
            img_b[0..56],
            "Stage B transform MUST shift hit coordinates relative to Stage A"
        );
        assert_eq!(
            diag_b[57][2], 0x0301,
            "Stage B lane 57 shifted ray MUST still hit Tri 2"
        );
        let stage_a_depth = f32::from_bits(diag_a[57][0]) / f32::from_bits(diag_a[57][1]);
        let stage_b_depth = f32::from_bits(diag_b[57][0]) / f32::from_bits(diag_b[57][1]);
        assert!(
            (stage_a_depth - 1.0).abs() < 1e-6 && (stage_b_depth - 1.5).abs() < 1e-6,
            "Stage B depth must shift from 1.0 to 1.5 (got A={stage_a_depth}, B={stage_b_depth})"
        );

        // Stage C: Dynamic Geometry / In-Place BLAS Refit (Tri 2 z=1.5 -> world z=2.0, Tri 0/1 z=2.75 -> world z=3.25).
        let (img_c, diag_c) = run_stage(
            3,
            "StageC_BlasRefit",
            &tris_c,
            [-0.5, 0.25, -0.5],
            &rays_b,
            SYNTH_XFORM_VA_C,
            false,
        );
        assert_ne!(
            img_b[0..56],
            img_c[0..56],
            "Stage C BLAS refit MUST update depth-encoded pixels relative to Stage B"
        );
        let stage_c_tri2_depth = f32::from_bits(diag_c[57][0]) / f32::from_bits(diag_c[57][1]);
        let stage_c_edge_depth = f32::from_bits(diag_c[56][0]) / f32::from_bits(diag_c[56][1]);
        assert!(
            (stage_c_tri2_depth - 2.0).abs() < 1e-6 && (stage_c_edge_depth - 3.25).abs() < 1e-6,
            "Stage C refit depths expected 2.0 and 3.25, got {stage_c_tri2_depth} and {stage_c_edge_depth}"
        );

        // Verify dedicated read-only 68 KiB `zero_sentinel` remained 100% zero across all 3 stages!
        let va_binding = dev
            .state
            .va_table
            .current_va_table_binding()
            .expect("VA table published");
        {
            let mut zeros = vec![0xFFu8; VA_SENTINEL_ALLOC_BYTES as usize];
            let mut mapped = host
                .map_buffer(va_binding.zero_sentinel_buffer, 0, VA_SENTINEL_ALLOC_BYTES)
                .expect("map zero sentinel");
            mapped.read(0, &mut zeros).expect("read zero sentinel");
            host.unmap_buffer(mapped);
            assert!(
                zeros.iter().all(|&b| b == 0),
                "68 KiB zero_sentinel was polluted during 3-stage BVH E2E!"
            );
        }

        // Verify telemetry strictly counted Pass 2 under `bvh_software_ok` (NEVER `bvh_stub_fallback_ok`).
        let fssm_after = fssm_emit_counters();
        assert!(
            fssm_after.bvh_software_ok >= fssm_before.bvh_software_ok + 1,
            "production default FSSM BVH shader MUST increment bvh_software_ok (before={}, after={})",
            fssm_before.bvh_software_ok,
            fssm_after.bvh_software_ok
        );
        assert_eq!(
            fssm_after.bvh_stub_fallback_ok, fssm_before.bvh_stub_fallback_ok,
            "production default FSSM BVH shader MUST NOT increment bvh_stub_fallback_ok"
        );

        dev.state.buffer_addrs.remove_by_id(verts_buf_id);
        dev.state.buffer_addrs.remove_by_id(blas_buf_id);
        dev.state.buffer_addrs.remove_by_id(tlas_buf_id);
        for ptr in [
            pso_pass2, pso_pass1, rs_ptr, tlas_uav, blas_uav, verts_uav, verts_up, ctrl_rb,
            ctrl_uav, ctrl_up, fence_ptr, cl_ptr, alloc_ptr, queue_ptr, dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "vk_bridge_bvh_va_table_e2e PASS: adapter={adapter_name} | stages=3(Static+DynamicTransform+BlasRefit) | lanes=64x3 | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Live GPU E2E proof for `#937` Slice 1:
/// 1. Structural classification (`uses_bvh_software_traversal == false` for DXIL VA builder,
///    `true` for FSSM software BVH traverser).
/// 2. Stage `0` (`RtStage::Off`) skips BOTH builder & traversal before VA-table sync and allocates
///    ZERO timestamp query heaps.
/// 3. Stage `1` (`RtStage::BuildersOnly`) executes the DXIL VA builder and skips FSSM traversal.
/// 4. PSO deny-prefix bisection cleanly gates an individual RT shader by BLAKE3 hex prefix.
/// 5. Stage `all` + `timestamps_enabled: true` executes both passes and harvests valid non-negative
///    per-pass GPU timestamps (`builder_dispatches >= 1`, `traversal_dispatches >= 1`,
///    `dropped_samples == 0`) with zero Vulkan validation errors on BOTH AMD Radeon RX 7900 XTX
///    and Lavapipe CI!
#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn vk_bridge_rt_stage_gate_and_timestamps_e2e() {
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::rt_control::{RtControlConfig, RtStage, format_pso_hash_prefix};
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    const CTRL_BYTES: u64 = 4608;
    const VERTS_BYTES: u64 = 256;
    const BLAS_BYTES: u64 = 512;
    const TLAS_BYTES: u64 = 256;
    const XFORM_BYTES: u64 = 128;

    const SYNTH_VERTS_VA: u64 = 0x7_1010_0000;
    const SYNTH_BLAS_VA: u64 = 0x7_1020_0000;
    const SYNTH_TLAS_VA: u64 = 0x7_1030_0000;
    const SYNTH_XFORM_VA: u64 = 0x7_1040_0000;
    const UNMAPPED_BVH_VA: u64 = 0xDEAD_0000_0000;

    const RAY_BASE: usize = 64;
    const IMG_BASE: usize = 3200;
    const DIAG_BASE: usize = 3456;

    let make_bvh_tsharp = |base: u64, size_42: u64| -> [u32; 4] {
        let base_40 = base >> 8;
        [
            base_40 as u32,
            (((base_40 >> 32) as u32) & 0xFF) | (1u32 << 31),
            size_42 as u32,
            (((size_42 >> 32) as u32) & 0x3FF) | (8u32 << 28),
        ]
    };

    let tris: [[[f32; 3]; 3]; 4] = [
        [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 2.0]],
        [[0.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0]],
        [[0.25, 0.25, 1.0], [1.25, 0.25, 1.0], [0.25, 1.25, 1.0]],
        [[-1.5, 0.0, 3.0], [-0.25, 0.0, 3.0], [-0.25, 1.5, 3.0]],
    ];
    let mut rays = Vec::with_capacity(64);
    for row in 0..7usize {
        let y = -0.25 + (row as f32) * 0.375;
        for col in 0..8usize {
            let x = -1.75 + (col as f32) * 0.5;
            rays.push((10.0f32, [x, y, 0.0f32], [0.0f32, 0.0, 1.0], 0u32));
        }
    }
    rays.push((10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0)); // lane 56: watertight diagonal
    rays.push((10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0)); // lane 57: Tri 2 occluder
    rays.push((0.5, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0)); // lane 58: short miss
    rays.push((10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 1)); // lane 59: unmapped VA safety
    for _ in 60..64 {
        rays.push((10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0));
    }

    let mut verts_bytes = vec![0u8; VERTS_BYTES as usize];
    let mut off = 0usize;
    for tri in &tris {
        for v in tri {
            for c in v {
                verts_bytes[off..off + 4].copy_from_slice(&c.to_bits().to_le_bytes());
                off += 4;
            }
        }
    }
    let mut xform_words = vec![0u32; (XFORM_BYTES / 4) as usize];
    xform_words[4..8].copy_from_slice(&make_bvh_tsharp(SYNTH_TLAS_VA, 7));
    xform_words[8..12].copy_from_slice(&make_bvh_tsharp(SYNTH_BLAS_VA, 7));
    xform_words[12..16].copy_from_slice(&make_bvh_tsharp(UNMAPPED_BVH_VA, 7));
    xform_words[16] = SYNTH_BLAS_VA as u32;
    xform_words[17] = (SYNTH_BLAS_VA >> 32) as u32;
    let xform_bytes: Vec<u8> = xform_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut ctrl_words = vec![0u32; (CTRL_BYTES / 4) as usize];
    for (i, &va) in [
        SYNTH_VERTS_VA,
        SYNTH_BLAS_VA,
        SYNTH_TLAS_VA,
        SYNTH_XFORM_VA,
        UNMAPPED_BVH_VA,
    ]
    .iter()
    .enumerate()
    {
        ctrl_words[i * 2] = va as u32;
        ctrl_words[i * 2 + 1] = (va >> 32) as u32;
    }
    for (lane, &(extent, orig, dir, flags)) in rays.iter().enumerate() {
        let base = (RAY_BASE / 4) + lane * 12;
        ctrl_words[base] = extent.to_bits();
        ctrl_words[base + 1] = orig[0].to_bits();
        ctrl_words[base + 2] = orig[1].to_bits();
        ctrl_words[base + 3] = orig[2].to_bits();
        ctrl_words[base + 4] = dir[0].to_bits();
        ctrl_words[base + 5] = dir[1].to_bits();
        ctrl_words[base + 6] = dir[2].to_bits();
        ctrl_words[base + 7] = (1.0 / dir[0]).to_bits();
        ctrl_words[base + 8] = (1.0 / dir[1]).to_bits();
        ctrl_words[base + 9] = (1.0 / dir[2]).to_bits();
        ctrl_words[base + 10] = flags;
    }
    let ctrl_bytes: Vec<u8> = ctrl_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let zero_blas_bytes = vec![0u8; BLAS_BYTES as usize];

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let host_timestamps_supported =
        host.features().timestamps && host.features().timestamp_frequency > 0;

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let pass1_dxbc = build_dxil_bvh_builder_dxbc();
    let pass2_dxbc = build_fssm_bvh_traverser_dxbc();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let nyrs = rs.encode();

    let final_ts_summary;
    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let create_buf =
            |hp: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: u32, state: u32| -> *mut c_void {
                let mut out: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dev_ptr,
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                        state,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut out,
                    ),
                    S_OK
                );
                out
            };
        let upload_bytes = |res_ptr: *mut c_void, data: &[u8]| {
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
            (vt.unmap)(res_ptr, 0, std::ptr::null());
        };
        let read_u32s = |res_ptr: *mut c_void, bytes: u64| -> Vec<u32> {
            let mut raw = vec![0u32; (bytes / 4) as usize];
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                raw.as_mut_ptr() as *mut u8,
                bytes as usize,
            );
            (vt.unmap)(res_ptr, 0, std::ptr::null());
            raw
        };
        let buf_id_of = |res_ptr: *mut c_void| -> gantry_host_api::handle::BufferId {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            match r.state.inner.handle {
                nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
                _ => panic!("expected buffer"),
            }
        };
        let host_va_of = |res_ptr: *mut c_void| -> u64 {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            ((*r.vtbl).get_gpu_virtual_address)(res_ptr)
        };

        let ctrl_up = create_buf(&upload_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_GENERIC_READ);
        let ctrl_uav = create_buf(
            &default_hp,
            CTRL_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let ctrl_rb = create_buf(&readback_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_COPY_DEST);

        let verts_up = create_buf(
            &upload_hp,
            VERTS_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let verts_uav = create_buf(
            &default_hp,
            VERTS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let blas_zero_up = create_buf(&upload_hp, BLAS_BYTES, 0, D3D12_RESOURCE_STATE_GENERIC_READ);
        let blas_uav = create_buf(
            &default_hp,
            BLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let blas_rb = create_buf(&readback_hp, BLAS_BYTES, 0, D3D12_RESOURCE_STATE_COPY_DEST);
        let tlas_uav = create_buf(
            &default_hp,
            TLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let xform_up = create_buf(
            &upload_hp,
            XFORM_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let xform_uav = create_buf(
            &default_hp,
            XFORM_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        upload_bytes(verts_up, &verts_bytes);
        upload_bytes(xform_up, &xform_bytes);
        upload_bytes(ctrl_up, &ctrl_bytes);
        upload_bytes(blas_zero_up, &zero_blas_bytes);

        let ctrl_va = host_va_of(ctrl_uav);
        let verts_buf_id = buf_id_of(verts_uav);
        let blas_buf_id = buf_id_of(blas_uav);
        let tlas_buf_id = buf_id_of(tlas_uav);
        let xform_buf_id = buf_id_of(xform_uav);
        dev.state
            .buffer_addrs
            .insert(SYNTH_VERTS_VA, VERTS_BYTES, verts_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_BLAS_VA, BLAS_BYTES, blas_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_TLAS_VA, TLAS_BYTES, tlas_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_XFORM_VA, XFORM_BYTES, xform_buf_id);

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let create_pso = |dxbc: &[u8]| -> *mut c_void {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: dxbc.as_ptr() as *const c_void,
                    byte_length: dxbc.len(),
                },
                node_mask: 0,
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                flags: 0,
            };
            let mut pso: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso,
                ),
                S_OK
            );
            pso
        };
        let pso_builder = create_pso(&pass1_dxbc);
        let pso_traverser = create_pso(&pass2_dxbc);

        let builder_hash = format_pso_hash_prefix(
            (*(pso_builder as *const nyxia_d3d12::pipeline::ID3D12PipelineState))
                .state
                .compute_shader_digest()
                .expect("builder digest"),
        );
        let traverser_hash = format_pso_hash_prefix(
            (*(pso_traverser as *const nyxia_d3d12::pipeline::ID3D12PipelineState))
                .state
                .compute_shader_digest()
                .expect("traverser digest"),
        );
        assert_ne!(builder_hash, traverser_hash);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;

        let run_round = |round_idx: u64, cfg: RtControlConfig| -> (Vec<u32>, Vec<u32>, u64) {
            dev.state.set_rt_control(cfg);
            if round_idx > 1 {
                assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
            }
            let prev_ctrl = if round_idx == 1 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_COPY_SOURCE
            };
            let prev_blas = if round_idx == 1 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_COPY_SOURCE
            };
            let mut b_up = vec![
                D3D12_RESOURCE_BARRIER::transition(
                    ctrl_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    prev_ctrl,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    blas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    prev_blas,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ];
            if round_idx == 1 {
                b_up.push(D3D12_RESOURCE_BARRIER::transition(
                    verts_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                b_up.push(D3D12_RESOURCE_BARRIER::transition(
                    xform_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                b_up.push(D3D12_RESOURCE_BARRIER::transition(
                    tlas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            (xvt.resource_barrier)(cl_ptr, b_up.len() as u32, b_up.as_ptr());
            (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
            (xvt.copy_buffer_region)(cl_ptr, blas_uav, 0, blas_zero_up, 0, BLAS_BYTES);
            if round_idx == 1 {
                (xvt.copy_buffer_region)(cl_ptr, verts_uav, 0, verts_up, 0, VERTS_BYTES);
                (xvt.copy_buffer_region)(cl_ptr, xform_uav, 0, xform_up, 0, XFORM_BYTES);
            }

            let mut b_uav = vec![
                D3D12_RESOURCE_BARRIER::transition(
                    ctrl_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    blas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ];
            if round_idx == 1 {
                b_uav.push(D3D12_RESOURCE_BARRIER::transition(
                    verts_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                b_uav.push(D3D12_RESOURCE_BARRIER::transition(
                    xform_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            (xvt.resource_barrier)(cl_ptr, b_uav.len() as u32, b_uav.as_ptr());

            let ms_before = nyxia_d3d12::trace::snapshot_gpu_execution_milestones();
            (xvt.set_pipeline_state)(cl_ptr, pso_builder);
            (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
            (xvt.dispatch)(cl_ptr, 1, 1, 1);

            let global_uav = D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
            (xvt.resource_barrier)(cl_ptr, 1, &global_uav);

            (xvt.set_pipeline_state)(cl_ptr, pso_traverser);
            (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
            (xvt.dispatch)(cl_ptr, 1, 1, 1);
            let ms_delta =
                nyxia_d3d12::trace::snapshot_gpu_execution_milestones().saturating_sub(ms_before);

            let b_rb = [
                D3D12_RESOURCE_BARRIER::transition(
                    ctrl_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                D3D12_RESOURCE_BARRIER::transition(
                    blas_uav,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ];
            (xvt.resource_barrier)(cl_ptr, b_rb.len() as u32, b_rb.as_ptr());
            (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
            (xvt.copy_buffer_region)(cl_ptr, blas_rb, 0, blas_uav, 0, BLAS_BYTES);
            assert_eq!((xvt.close)(cl_ptr), S_OK);

            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, round_idx), S_OK);
            assert_eq!(
                (f_vt.set_event_on_completion)(fence_ptr, round_idx, std::ptr::null_mut()),
                S_OK
            );

            let ctrl_out = read_u32s(ctrl_rb, CTRL_BYTES);
            let blas_out = read_u32s(blas_rb, BLAS_BYTES);
            (
                ctrl_out,
                blas_out,
                ms_delta.rt_stage_gated_dispatches_skipped,
            )
        };

        // Round 1 — Stage 0 (Off), timestamps disabled: BOTH builder & traverser skipped, zero query heaps!
        let (ctrl_r1, blas_r1, skipped_r1) = run_round(
            1,
            RtControlConfig {
                stage: RtStage::Off,
                allow_pso: None,
                deny_pso: Vec::new(),
                timestamps_enabled: false,
                bvh_telemetry_enabled: false,
                diag_validate_enabled: false,
            },
        );
        assert!(
            skipped_r1 >= 2,
            "Stage 0 must skip both builder & traverser (skipped={skipped_r1})"
        );
        assert!(
            blas_r1.iter().all(|&w| w == 0),
            "Stage 0 must NOT execute DXIL VA builder"
        );
        assert!(
            ctrl_r1[IMG_BASE / 4..IMG_BASE / 4 + 64]
                .iter()
                .all(|&w| w == 0),
            "Stage 0 must NOT execute FSSM BVH traverser"
        );
        assert!(
            !dev.state.rt_timestamps.has_allocated_host_resources(),
            "disabled RT timestamps must allocate ZERO query heaps"
        );
        let builder_meta = (*(pso_builder as *const nyxia_d3d12::pipeline::ID3D12PipelineState))
            .state
            .compute_meta();
        let trav_meta = (*(pso_traverser as *const nyxia_d3d12::pipeline::ID3D12PipelineState))
            .state
            .compute_meta();
        assert!(
            builder_meta.uses_va_translated_bda && !builder_meta.uses_bvh_software_traversal,
            "DXIL VA builder must classify as VA builder, not BVH traversal: {builder_meta:?}"
        );
        assert!(
            trav_meta.uses_va_translated_bda && trav_meta.uses_bvh_software_traversal,
            "FSSM BVH traverser must classify as software BVH traversal: {trav_meta:?}"
        );

        // Round 2 — Stage 1 (BuildersOnly), timestamps disabled: builder runs, traverser skipped!
        let (ctrl_r2, blas_r2, skipped_r2) = run_round(
            2,
            RtControlConfig {
                stage: RtStage::BuildersOnly,
                allow_pso: None,
                deny_pso: Vec::new(),
                timestamps_enabled: false,
                bvh_telemetry_enabled: false,
                diag_validate_enabled: false,
            },
        );
        assert!(
            skipped_r2 >= 1,
            "Stage 1 must skip FSSM BVH traverser (skipped={skipped_r2})"
        );
        assert!(
            blas_r2.iter().any(|&w| w != 0),
            "Stage 1 MUST execute DXIL VA builder into BLAS"
        );
        assert!(
            ctrl_r2[IMG_BASE / 4..IMG_BASE / 4 + 64]
                .iter()
                .all(|&w| w == 0),
            "Stage 1 must NOT execute FSSM BVH traverser"
        );
        assert!(
            !dev.state.rt_timestamps.has_allocated_host_resources(),
            "disabled RT timestamps must still allocate ZERO query heaps"
        );

        // Round 3 — Stage All + PSO deny prefix on traverser: builder runs, traverser skipped!
        let (ctrl_r3, blas_r3, skipped_r3) = run_round(
            3,
            RtControlConfig {
                stage: RtStage::All,
                allow_pso: None,
                deny_pso: vec![traverser_hash[..8].to_string()],
                timestamps_enabled: false,
                bvh_telemetry_enabled: false,
                diag_validate_enabled: false,
            },
        );
        assert!(skipped_r3 >= 1, "PSO deny prefix must skip traverser");
        assert!(blas_r3.iter().any(|&w| w != 0), "builder must still run");
        assert!(
            ctrl_r3[IMG_BASE / 4..IMG_BASE / 4 + 64]
                .iter()
                .all(|&w| w == 0),
            "denied traverser must NOT write ray outputs"
        );

        // Round 4 — Stage All + timestamps enabled: BOTH run and harvest valid GPU timestamps!
        nyxia_d3d12::begin_rt_timestamps_session();
        let (ctrl_r4, blas_r4, skipped_r4) = run_round(
            4,
            RtControlConfig {
                stage: RtStage::All,
                allow_pso: None,
                deny_pso: Vec::new(),
                timestamps_enabled: true,
                bvh_telemetry_enabled: false,
                diag_validate_enabled: false,
            },
        );
        assert_eq!(skipped_r4, 0, "Stage All must skip zero RT dispatches");
        assert!(blas_r4.iter().any(|&w| w != 0), "Stage All builder ran");
        let diag56 = [
            ctrl_r4[DIAG_BASE / 4 + 56 * 4],
            ctrl_r4[DIAG_BASE / 4 + 56 * 4 + 1],
            ctrl_r4[DIAG_BASE / 4 + 56 * 4 + 2],
            ctrl_r4[DIAG_BASE / 4 + 56 * 4 + 3],
        ];
        let diag57 = [
            ctrl_r4[DIAG_BASE / 4 + 57 * 4],
            ctrl_r4[DIAG_BASE / 4 + 57 * 4 + 1],
            ctrl_r4[DIAG_BASE / 4 + 57 * 4 + 2],
            ctrl_r4[DIAG_BASE / 4 + 57 * 4 + 3],
        ];
        let diag59 = [
            ctrl_r4[DIAG_BASE / 4 + 59 * 4],
            ctrl_r4[DIAG_BASE / 4 + 59 * 4 + 1],
            ctrl_r4[DIAG_BASE / 4 + 59 * 4 + 2],
            ctrl_r4[DIAG_BASE / 4 + 59 * 4 + 3],
        ];
        assert_eq!(diag56[2] & 1, 1, "lane 56 watertight diagonal hit");
        assert_eq!(diag57[2], 0x0301, "lane 57 occluded Tri 2 hit");
        assert_eq!(diag59, [u32::MAX; 4], "lane 59 unmapped VA safety");

        // Harvest completed RT timestamps strictly non-blockingly via the global live-collector
        // registry FIRST (proving the sole/final batch is harvested with zero extra submits!).
        let global_ts = nyxia_d3d12::snapshot_global_rt_timestamps();
        let ts = dev.state.rt_timestamps_snapshot();
        if host_timestamps_supported {
            assert_eq!(
                global_ts.builder_dispatches, ts.builder_dispatches,
                "global live-collector harvest must match device snapshot for sole/final batch"
            );
            assert_eq!(
                global_ts.traversal_dispatches, ts.traversal_dispatches,
                "global live-collector harvest must match device snapshot for sole/final batch"
            );
            assert!(
                dev.state.rt_timestamps.has_allocated_host_resources(),
                "enabled RT timestamps must allocate ring on supported host"
            );
            assert!(
                ts.builder_dispatches >= 1,
                "expected builder_dispatches >= 1, got {}",
                ts.builder_dispatches
            );
            assert!(
                ts.traversal_dispatches >= 1,
                "expected traversal_dispatches >= 1, got {}",
                ts.traversal_dispatches
            );
            assert_eq!(
                ts.dropped_samples, 0,
                "expected 0 dropped timestamp samples"
            );
            assert!(
                ts.builder_gpu_ms_total >= 0.0 && ts.builder_gpu_ms_total.is_finite(),
                "invalid builder_gpu_ms_total: {}",
                ts.builder_gpu_ms_total
            );
            assert!(
                ts.traversal_gpu_ms_total >= 0.0 && ts.traversal_gpu_ms_total.is_finite(),
                "invalid traversal_gpu_ms_total: {}",
                ts.traversal_gpu_ms_total
            );
            assert!(
                ts.top_psos
                    .iter()
                    .any(|p| p.pso_hash == builder_hash && p.kind == "rt_va_builder"),
                "top_psos must contain builder {builder_hash}: {:?}",
                ts.top_psos
            );
            assert!(
                ts.top_psos
                    .iter()
                    .any(|p| p.pso_hash == traverser_hash && p.kind == "rt_bvh_traversal"),
                "top_psos must contain traverser {traverser_hash}: {:?}",
                ts.top_psos
            );
        }
        final_ts_summary = Some(ts);

        dev.state.buffer_addrs.remove_by_id(verts_buf_id);
        dev.state.buffer_addrs.remove_by_id(blas_buf_id);
        dev.state.buffer_addrs.remove_by_id(tlas_buf_id);
        dev.state.buffer_addrs.remove_by_id(xform_buf_id);
        for ptr in [
            pso_traverser,
            pso_builder,
            rs_ptr,
            xform_uav,
            xform_up,
            tlas_uav,
            blas_rb,
            blas_uav,
            blas_zero_up,
            verts_uav,
            verts_up,
            ctrl_rb,
            ctrl_uav,
            ctrl_up,
            fence_ptr,
            cl_ptr,
            alloc_ptr,
            queue_ptr,
            dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    let ts = final_ts_summary.unwrap_or_default();
    println!(
        "vk_bridge_rt_stage_gate_and_timestamps_e2e PASS: adapter={adapter_name} | timestamps_supported={host_timestamps_supported} | builder_dispatches={} builder_ms={:.4} | traversal_dispatches={} traversal_ms={:.4} | dropped={} | validation_errors={errs}",
        ts.builder_dispatches,
        ts.builder_gpu_ms_total,
        ts.traversal_dispatches,
        ts.traversal_gpu_ms_total,
        ts.dropped_samples,
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a real `gfx10-spv`-compiled FSSM compute shader combining:
/// 1. Rooted 2-level `rt_load_helper` (`buffer_load_format_xyzw` using host root UAV BDA),
/// 2. Unrooted synthetic-VA 2-level `rt_load_helper` (`8_8_8_8_UINT` via `guarded_load_helper_va`),
/// 3. Unrooted synthetic-VA 16-bit straddling `rt_load_helper` (`16_UINT` at byte offset 7 via
///    `subword_load_helper_va` 2x `OpAtomicLoad`),
/// 4. Unmapped synthetic-VA `rt_load_helper` (OOB zero-sentinel safety), AND
/// 5. Real `image_bvh64_intersect_ray` (`BvhMode::Software` + `GuestVaHook`) over TLAS + BLAS!
fn build_fssm_multilevel_rt_load_and_bvh_dxbc() -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use nyxia_d3d12::nobc_fssm::{
        FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC, XBCH_VERSION,
    };

    const RAY_BASE: u32 = 64;
    const OUT_ROOTED_RT: u32 = 512;
    const OUT_UNROOTED_RT4: u32 = 528;
    const OUT_UNROOTED_RT16: u32 = 544;
    const OUT_UNMAPPED_RT: u32 = 560;
    const OUT_BVH_BASE: u32 = 640;

    let enc_s_buf_ldx2 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF424_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    let enc_s_buf_ldx4 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF428_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    let enc_s_ldx4 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF408_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    let enc_mubuf_ld = |vdst: u32, voff: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x0C << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | (vdst << 8) | voff,
        ]
    };
    let enc_mubuf_st = |vdata: u32, voff: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x1C << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | (vdata << 8) | voff,
        ]
    };
    let enc_mubuf_ld_fmt_xyzw = |vdst: u32, voff: u32, srsrc: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x03 << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | ((srsrc >> 2) << 16) | (vdst << 8) | voff,
        ]
    };
    let enc_bvh64 = |vdst: u32, vaddr: u32, srsrc: u32| -> [u32; 2] {
        [0xF19C_9F01, ((srsrc >> 2) << 16) | (vdst << 8) | vaddr]
    };
    let s_mov_s = |sdst: u32, ssrc: u32| -> u32 { 0xBE80_0300 | (sdst << 16) | ssrc };
    let s_mov_lit = |sdst: u32, lit: u32| -> [u32; 2] { [0xBE80_03FF | (sdst << 16), lit] };
    let s_and_lit = |sdst: u32, ssrc1: u32, lit: u32| -> [u32; 2] {
        [0x8700_00FF | (sdst << 16) | (ssrc1 << 8), lit]
    };
    let v_mov_imm = |vdst: u32, imm: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | (128 + imm) };
    let v_mov_v = |vdst: u32, vsrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | (256 + vsrc) };
    let v_lshlrev_imm = |vdst: u32, sh: u32, vsrc1: u32| -> u32 {
        0x3400_0000 | (vdst << 17) | (vsrc1 << 9) | (128 + sh)
    };
    let v_add_nc = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x4A00_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_or_vv = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x3800_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_cndmask = |vdst: u32, vsrc0: u32, vsrc1: u32| -> u32 {
        0x0200_0000 | (vdst << 17) | (vsrc1 << 9) | (256 + vsrc0)
    };
    let v_cmp_eq_imm = |imm: u32, vsrc1: u32| -> u32 { 0x7D84_0000 | (vsrc1 << 9) | (128 + imm) };
    let s_mov_vcc = |sdst: u32| -> u32 { 0xBE80_036A | (sdst << 16) };
    let s_and_vcc = |ssrc1: u32| -> u32 { 0x876A_006A | (ssrc1 << 8) };

    let mut isa: Vec<u32> = Vec::new();
    // 1. Load xform_va from ctrl_uav[24..32] into s[4:5], then load TLAS (s[8:11]),
    //    BLAS (s[12:15]), and unmapped OOB BVH T# (s[16:19]).
    isa.extend_from_slice(&enc_s_buf_ldx2(4, 0, 24));
    isa.extend_from_slice(&enc_s_ldx4(8, 4, 16)); // tlas_tsharp
    isa.extend_from_slice(&enc_s_ldx4(12, 4, 32)); // blas_tsharp
    isa.extend_from_slice(&enc_s_ldx4(16, 4, 48)); // oob_tsharp

    // 2. Build a ROOTED runtime-format V# in s[20:23] from root UAV s[0:3] (direct host BDA!):
    //    format 60 = 8_8_8_8_UINT, dst_sel = 0xFAC (R,G,B,A), stride = 0, records = 1024.
    isa.push(s_mov_s(20, 0));
    isa.extend_from_slice(&s_and_lit(21, 1, 0xFFFF));
    isa.extend_from_slice(&s_mov_lit(22, 1024));
    isa.extend_from_slice(&s_mov_lit(23, (60 << 12) | 0xFAC));

    // 3. Load 3 UNROOTED synthetic-VA V#s from ctrl_uav[256..304]:
    //    - s[24:27]: SYNTH_TYPED_VA, format 60 (8_8_8_8_UINT)
    //    - s[28:31]: SYNTH_TYPED_VA, format 11 (16_UINT, 2-byte subword)
    //    - s[32:35]: UNMAPPED_TYPED_VA (0xDEAD_1000_0000), format 60
    isa.extend_from_slice(&enc_s_buf_ldx4(24, 0, 256));
    isa.extend_from_slice(&enc_s_buf_ldx4(28, 0, 272));
    isa.extend_from_slice(&enc_s_buf_ldx4(32, 0, 288));
    // Clear bit 23 (`ADD_TID_ENABLE`) on the dynamically loaded V# word3 registers so `gfx10-spv`
    // proves `program_uses_runtime_add_tid == false` and keeps `required_subgroup_size == None`
    // (portable across both RDNA Wave32 and Mesa `llvmpipe` SubgroupSize=8 without skipping the
    // Xbox-origin compute PSO on Lavapipe!).
    isa.extend_from_slice(&s_and_lit(27, 27, 0xFF7F_FFFF));
    isa.extend_from_slice(&s_and_lit(31, 31, 0xFF7F_FFFF));
    isa.extend_from_slice(&s_and_lit(35, 35, 0xFF7F_FFFF));

    // 4. Execute ALL FOUR 2-level `rt_load_helper` calls (mixed rooted + unrooted)!
    isa.push(v_mov_imm(38, 0)); // v38 = 0
    // Rooted `rt_load_helper` (reads ctrl_uav[48..52] = [0x11, 0x22, 0x33, 0x44]) -> v[40:43]
    isa.extend_from_slice(&enc_mubuf_ld_fmt_xyzw(40, 38, 20, 48));
    // Unrooted 4B `rt_load_helper_va` (reads synth_typed[0..4] = [0x55, 0x66, 0x77, 0x88]) -> v[44:47]
    isa.extend_from_slice(&enc_mubuf_ld_fmt_xyzw(44, 38, 24, 0));
    // Unrooted 16-bit straddling `rt_load_helper_va` at byte offset 7 (reads [0xAB, 0xCD] -> 0xCDAB) -> v[48:51]
    isa.extend_from_slice(&enc_mubuf_ld_fmt_xyzw(48, 38, 28, 7));
    // Unmapped `rt_load_helper_va` (returns [0, 0, 0, 0]) -> v[52:55]
    isa.extend_from_slice(&enc_mubuf_ld_fmt_xyzw(52, 38, 32, 0));

    // Store typed-load outputs from lane 0 into ctrl_uav[512..576].
    isa.push(0xBEA4_037E); // s_mov_b32 s36, exec_lo
    isa.push(0x7DA4_0080); // v_cmpx_eq_u32 0, v0 (only lane 0!)
    for i in 0..4u32 {
        isa.extend_from_slice(&enc_mubuf_st(40 + i, 38, OUT_ROOTED_RT + i * 4));
        isa.extend_from_slice(&enc_mubuf_st(44 + i, 38, OUT_UNROOTED_RT4 + i * 4));
        isa.extend_from_slice(&enc_mubuf_st(48 + i, 38, OUT_UNROOTED_RT16 + i * 4));
        isa.extend_from_slice(&enc_mubuf_st(52 + i, 38, OUT_UNMAPPED_RT + i * 4));
    }
    isa.push(0xBEFE_0324); // s_mov_b32 exec_lo, s36

    // 5. Per-lane ray load & BVH64 traversal for lanes 0..4 (`v0 < 4`):
    //    v1 = v0 * 48 = (v0 << 5) + (v0 << 4)
    isa.push(v_lshlrev_imm(1, 5, 0));
    isa.push(v_lshlrev_imm(2, 4, 0));
    isa.push(v_add_nc(1, 1, 2));
    isa.extend_from_slice(&enc_mubuf_ld(12, 1, RAY_BASE)); // extent
    isa.extend_from_slice(&enc_mubuf_ld(13, 1, RAY_BASE + 4)); // orig.x
    isa.extend_from_slice(&enc_mubuf_ld(14, 1, RAY_BASE + 8)); // orig.y
    isa.extend_from_slice(&enc_mubuf_ld(15, 1, RAY_BASE + 12)); // orig.z
    isa.extend_from_slice(&enc_mubuf_ld(16, 1, RAY_BASE + 16)); // dir.x
    isa.extend_from_slice(&enc_mubuf_ld(17, 1, RAY_BASE + 20)); // dir.y
    isa.extend_from_slice(&enc_mubuf_ld(18, 1, RAY_BASE + 24)); // dir.z
    isa.extend_from_slice(&enc_mubuf_ld(19, 1, RAY_BASE + 28)); // inv_dir.x
    isa.extend_from_slice(&enc_mubuf_ld(20, 1, RAY_BASE + 32)); // inv_dir.y
    isa.extend_from_slice(&enc_mubuf_ld(21, 1, RAY_BASE + 36)); // inv_dir.z
    isa.extend_from_slice(&enc_mubuf_ld(3, 1, RAY_BASE + 40)); // flags

    // Narrow EXEC to lanes 0..3 (`3 > v0`):
    isa.push(0xBEA4_037E); // s_mov_b32 s36, exec_lo
    isa.push(0x7DA8_0083); // v_cmpx_gt_u32 3, v0 (lanes 0, 1, 2 active)

    // TLAS box32 traversal (ptr = 5) -> v[24:27]
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.extend_from_slice(&enc_bvh64(24, 10, 8));
    isa.push(v_cmp_eq_imm(0x1E, 24));
    isa.push(s_mov_vcc(37));

    // BLAS root box32 traversal (ptr = 5) -> v[28:31]
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.extend_from_slice(&enc_bvh64(28, 10, 12));

    // Intersect closest sorted candidate child v28 (Tri 2 at z=1.0 is sorted first!)
    isa.push(v_mov_v(10, 28));
    isa.push(v_mov_imm(11, 0));
    isa.extend_from_slice(&enc_bvh64(32, 10, 12)); // v[32:35] = (t_num, t_den, tri_id, hit)
    isa.push(v_cmp_eq_imm(1, 35));
    isa.push(s_and_vcc(37));
    isa.push(v_mov_imm(56, 0));
    isa.push(v_mov_imm(57, 1));
    isa.push(v_cndmask(56, 56, 57)); // hit_bit = (v35 == 1 && tlas_ok) ? 1 : 0
    isa.push(v_mov_imm(57, 0));
    isa.push(v_cndmask(58, 57, 34)); // tri_id if hit else 0
    isa.push(v_or_vv(34, 58, 56)); // v34 = tri_id | hit_bit

    // Unmapped OOB BVH check for flags == 1 (lane 2)
    isa.push(v_mov_imm(10, 5));
    isa.push(v_mov_imm(11, 0));
    isa.extend_from_slice(&enc_bvh64(56, 10, 16)); // oob_tsharp -> [u32::MAX; 4]
    isa.push(v_cmp_eq_imm(1, 3));
    isa.push(v_cndmask(32, 32, 56));
    isa.push(v_cndmask(33, 33, 57));
    isa.push(v_cndmask(34, 34, 58));
    isa.push(v_cndmask(35, 35, 59));

    // Store per-lane BVH outputs at ctrl_uav[OUT_BVH_BASE + lane * 16]
    isa.push(v_lshlrev_imm(2, 4, 0));
    isa.extend_from_slice(&enc_mubuf_st(32, 2, OUT_BVH_BASE));
    isa.extend_from_slice(&enc_mubuf_st(33, 2, OUT_BVH_BASE + 4));
    isa.extend_from_slice(&enc_mubuf_st(34, 2, OUT_BVH_BASE + 8));
    isa.extend_from_slice(&enc_mubuf_st(35, 2, OUT_BVH_BASE + 12));
    isa.push(0xBEFE_0324); // s_mov_b32 exec_lo, s36
    isa.push(S_ENDPGM);

    let isa_bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_off = 0x140usize;
    let code_size = isa_bytes.len();
    let code_end = code_off + code_size;
    let ud_off = code_end;
    let total_len = ud_off + 20;
    let mut fssm = vec![0u8; total_len];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    fssm[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    fssm[0x138..0x13C].copy_from_slice(&(4u32 << 1).to_le_bytes()); // USER_SGPR = 4
    fssm[0x13C..0x140].copy_from_slice(&32u32.to_le_bytes()); // local_size.x = 32
    fssm[code_off..code_end].copy_from_slice(&isa_bytes);
    fssm[ud_off..ud_off + 4].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 4..ud_off + 8].copy_from_slice(&4u32.to_le_bytes());
    fssm[ud_off + 8..ud_off + 12].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 12..ud_off + 16].copy_from_slice(&0u32.to_le_bytes());
    fssm[ud_off + 16..ud_off + 20].copy_from_slice(&0u32.to_le_bytes());

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (5u32 << 16) | (6u32 << 4);
    let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total_dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&NOBC_MAGIC);
    dxil.extend_from_slice(&xbch);

    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

/// Live GPU E2E proof for `#969`: executes a real `gfx10-spv`-compiled FSSM compute shader
/// combining multi-level `DontInline` `rt_load_helper` (BOTH rooted host buffer AND synthetic-VA
/// unrooted 4-byte + 16-bit dword-straddling + unmapped buffers) AND `image_bvh64_intersect_ray`
/// (`BvhMode::Software` + `GuestVaHook`), verifying `uses_bvh_software_traversal == true`, exact
/// GPU readback results, `rt_timestamps.traversal_dispatches >= 1`, and `validation_errors == 0`.
#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn fssm_multilevel_rt_load_and_bvh_e2e() {
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::rt_control::{RtControlConfig, RtStage};
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    const CTRL_BYTES: u64 = 1024;
    const VERTS_BYTES: u64 = 256;
    const BLAS_BYTES: u64 = 512;
    const TLAS_BYTES: u64 = 256;
    const XFORM_BYTES: u64 = 128;
    const TYPED_BYTES: u64 = 256;

    const SYNTH_VERTS_VA: u64 = 0x7_2010_0000;
    const SYNTH_BLAS_VA: u64 = 0x7_2020_0000;
    const SYNTH_TLAS_VA: u64 = 0x7_2030_0000;
    const SYNTH_XFORM_VA: u64 = 0x7_2040_0000;
    const SYNTH_TYPED_VA: u64 = 0x7_2050_0000;
    const UNMAPPED_BVH_VA: u64 = 0xDEAD_0000_0000;
    const UNMAPPED_TYPED_VA: u64 = 0xDEAD_1000_0000;

    const RAY_BASE: usize = 64;
    const OUT_ROOTED_RT: usize = 512;
    const OUT_UNROOTED_RT4: usize = 528;
    const OUT_UNROOTED_RT16: usize = 544;
    const OUT_UNMAPPED_RT: usize = 560;
    const OUT_BVH_BASE: usize = 640;

    let make_bvh_tsharp = |base: u64, size_42: u64| -> [u32; 4] {
        let base_40 = base >> 8;
        [
            base_40 as u32,
            (((base_40 >> 32) as u32) & 0xFF) | (1u32 << 31),
            size_42 as u32,
            (((size_42 >> 32) as u32) & 0x3FF) | (8u32 << 28),
        ]
    };
    let make_typed_vsharp = |base: u64, size_bytes: u32, fmt_code: u32| -> [u32; 4] {
        [
            base as u32,
            ((base >> 32) as u32) & 0xFFFF,
            size_bytes,
            (fmt_code << 12) | 0xFAC,
        ]
    };

    let tris: [[[f32; 3]; 3]; 4] = [
        [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 2.0]],
        [[0.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0]],
        [[0.25, 0.25, 1.0], [1.25, 0.25, 1.0], [0.25, 1.25, 1.0]],
        [[-1.5, 0.0, 3.0], [-0.25, 0.0, 3.0], [-0.25, 1.5, 3.0]],
    ];
    let mut verts_bytes = vec![0u8; VERTS_BYTES as usize];
    let mut off = 0usize;
    for tri in &tris {
        for v in tri {
            for c in v {
                verts_bytes[off..off + 4].copy_from_slice(&c.to_bits().to_le_bytes());
                off += 4;
            }
        }
    }

    let mut xform_words = vec![0u32; (XFORM_BYTES / 4) as usize];
    xform_words[4..8].copy_from_slice(&make_bvh_tsharp(SYNTH_TLAS_VA, 7));
    xform_words[8..12].copy_from_slice(&make_bvh_tsharp(SYNTH_BLAS_VA, 7));
    xform_words[12..16].copy_from_slice(&make_bvh_tsharp(UNMAPPED_BVH_VA, 7));
    xform_words[16] = SYNTH_BLAS_VA as u32;
    xform_words[17] = (SYNTH_BLAS_VA >> 32) as u32;
    let xform_bytes: Vec<u8> = xform_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    // Synthetic-VA typed buffer payload:
    // - bytes[0..4] = [0x55, 0x66, 0x77, 0x88] (8_8_8_8_UINT -> guarded_load_helper_va)
    // - bytes[7..9] = [0xAB, 0xCD] (16_UINT straddling dword boundary -> subword_load_helper_va 2x OpAtomicLoad)
    let mut typed_bytes = vec![0u8; TYPED_BYTES as usize];
    typed_bytes[0] = 0x55;
    typed_bytes[1] = 0x66;
    typed_bytes[2] = 0x77;
    typed_bytes[3] = 0x88;
    typed_bytes[7] = 0xAB;
    typed_bytes[8] = 0xCD;

    let mut ctrl_words = vec![0u32; (CTRL_BYTES / 4) as usize];
    for (i, &va) in [
        SYNTH_VERTS_VA,
        SYNTH_BLAS_VA,
        SYNTH_TLAS_VA,
        SYNTH_XFORM_VA,
        UNMAPPED_BVH_VA,
    ]
    .iter()
    .enumerate()
    {
        ctrl_words[i * 2] = va as u32;
        ctrl_words[i * 2 + 1] = (va >> 32) as u32;
    }
    // Rooted typed load payload at ctrl_uav[48..52] = [0x11, 0x22, 0x33, 0x44].
    ctrl_words[48 / 4] = 0x4433_2211;
    // 3 rays for lanes 0, 1, 2:
    let rays: [(f32, [f32; 3], [f32; 3], u32); 3] = [
        (10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0), // lane 0: hits Tri 2 (0x0301)
        (0.5, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 0),  // lane 1: short miss (0)
        (10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], 1), // lane 2: unmapped BVH VA ([u32::MAX; 4])
    ];
    for (lane, &(extent, orig, dir, flags)) in rays.iter().enumerate() {
        let base = (RAY_BASE / 4) + lane * 12;
        ctrl_words[base] = extent.to_bits();
        ctrl_words[base + 1] = orig[0].to_bits();
        ctrl_words[base + 2] = orig[1].to_bits();
        ctrl_words[base + 3] = orig[2].to_bits();
        ctrl_words[base + 4] = dir[0].to_bits();
        ctrl_words[base + 5] = dir[1].to_bits();
        ctrl_words[base + 6] = dir[2].to_bits();
        ctrl_words[base + 7] = (1.0 / dir[0]).to_bits();
        ctrl_words[base + 8] = (1.0 / dir[1]).to_bits();
        ctrl_words[base + 9] = (1.0 / dir[2]).to_bits();
        ctrl_words[base + 10] = flags;
    }
    ctrl_words[256 / 4..272 / 4].copy_from_slice(&make_typed_vsharp(
        SYNTH_TYPED_VA,
        TYPED_BYTES as u32,
        60, // 8_8_8_8_UINT
    ));
    ctrl_words[272 / 4..288 / 4].copy_from_slice(&make_typed_vsharp(
        SYNTH_TYPED_VA,
        TYPED_BYTES as u32,
        11, // 16_UINT
    ));
    ctrl_words[288 / 4..304 / 4].copy_from_slice(&make_typed_vsharp(
        UNMAPPED_TYPED_VA,
        TYPED_BYTES as u32,
        60, // 8_8_8_8_UINT
    ));
    let ctrl_bytes: Vec<u8> = ctrl_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let host_timestamps_supported =
        host.features().timestamps && host.features().timestamp_frequency > 0;

    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let pass1_dxbc = build_dxil_bvh_builder_dxbc();
    let pass2_dxbc = build_fssm_multilevel_rt_load_and_bvh_dxbc();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    // Structural pre-flight proof on the compiled SPIR-V of `pass2_dxbc`:
    // 1. `required_subgroup_size == None` (so Mesa `llvmpipe` SubgroupSize=8 materializes & runs it).
    // 2. Multi-level specialization kept untouched original `rt_load_helper` (for rooted `s[20:23]`)
    //    AND cloned `rt_load_helper_va` (for the 3 unrooted synthetic-VA calls `s[24:35]`), with
    //    `main` calling BOTH!
    {
        const OP_NAME: u32 = 5;
        const OP_ENTRY_POINT: u32 = 15;
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_PARAMETER: u32 = 55;
        const OP_FUNCTION_END: u32 = 56;
        const OP_FUNCTION_CALL: u32 = 57;
        const FUNC_CONTROL_DONT_INLINE: u32 = 0x2;

        let container = nyxia_d3d12::dxbc::parse_dxbc_container(&pass2_dxbc).expect("parse dxbc");
        let dxil = container.dxil_bytes.expect("dxil");
        let compiled = nyxia_d3d12::nobc_fssm::compile_nobc_fssm_to_spirv_with_meta(
            &container,
            dxil,
            gantry_host_api::pipeline::ShaderStage::Compute,
            Some(&rs),
        )
        .expect("compile pass2_dxbc");
        assert_eq!(
            compiled.required_subgroup_size, None,
            "pass2_dxbc must not require a fixed subgroup size (portable to Lavapipe SubgroupSize=8)"
        );

        let words = &compiled.words;
        let mut entry_id = 0u32;
        let mut bvh_hook_id = 0u32;
        let mut fn_params: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut fn_dont_inline: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut fn_calls: std::collections::HashMap<u32, Vec<u32>> =
            std::collections::HashMap::new();
        let mut cur_fn: Option<u32> = None;
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = words[pos] & 0xFFFF;
            match op {
                OP_NAME if wc >= 3 => {
                    let bytes: Vec<u8> = words[pos + 2..pos + wc]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .take_while(|&b| b != 0)
                        .collect();
                    if bytes.as_slice() == b"gantry_bvh_translate_va" {
                        bvh_hook_id = words[pos + 1];
                    }
                }
                OP_ENTRY_POINT if wc >= 4 => entry_id = words[pos + 2],
                OP_FUNCTION if wc == 5 => {
                    let fid = words[pos + 2];
                    let ctrl = words[pos + 3];
                    cur_fn = Some(fid);
                    fn_params.insert(fid, 0);
                    fn_calls.entry(fid).or_default();
                    if (ctrl & FUNC_CONTROL_DONT_INLINE) != 0 {
                        fn_dont_inline.insert(fid);
                    }
                }
                OP_FUNCTION_PARAMETER => {
                    if let Some(fid) = cur_fn {
                        *fn_params.entry(fid).or_default() += 1;
                    }
                }
                OP_FUNCTION_CALL if wc >= 4 => {
                    if let Some(fid) = cur_fn {
                        fn_calls.entry(fid).or_default().push(words[pos + 3]);
                    }
                }
                OP_FUNCTION_END => cur_fn = None,
                _ => {}
            }
            pos += wc;
        }
        assert_ne!(entry_id, 0, "locate entry point in pass2 SPIR-V");
        assert_ne!(
            bvh_hook_id, 0,
            "locate gantry_bvh_translate_va in pass2 SPIR-V"
        );
        // `gantry_bvh_translate_va` calls `F_va` directly (uniquely identifying `F_va` among
        // other 3-param leaf helpers such as `guarded_store_helper` and `subword_load_helper`).
        let va_fn_id = *fn_calls
            .get(&bvh_hook_id)
            .and_then(|cs| cs.first())
            .expect("gantry_bvh_translate_va must call F_va");
        assert!(
            fn_dont_inline.contains(&va_fn_id) && fn_params.get(&va_fn_id) == Some(&3),
            "expected F_va to be a 3-param DontInline helper"
        );

        // Any 9-param `DontInline` helper is `rt_load_helper` (original or cloned `_va`).
        // Classify by whether any callee it invokes directly calls `F_va`.
        let leaf_calls_va = |callee: u32| -> bool {
            fn_calls
                .get(&callee)
                .is_some_and(|cs| cs.contains(&va_fn_id))
        };
        let mut orig_rt_load = 0u32;
        let mut va_rt_load = 0u32;
        for (&fid, &pcount) in &fn_params {
            if fn_dont_inline.contains(&fid) && pcount == 9 {
                let transitive_va = fn_calls
                    .get(&fid)
                    .is_some_and(|cs| cs.iter().any(|&c| leaf_calls_va(c)));
                if transitive_va {
                    va_rt_load = fid;
                } else {
                    orig_rt_load = fid;
                }
            }
        }
        assert_ne!(
            orig_rt_load, 0,
            "pass2 SPIR-V must retain untouched original rt_load_helper for rooted s[20:23]"
        );
        assert_ne!(
            va_rt_load, 0,
            "pass2 SPIR-V must emit cloned rt_load_helper_va for unrooted s[24:35]"
        );
        let main_calls = fn_calls.get(&entry_id).expect("main calls");
        let orig_calls = main_calls.iter().filter(|&&c| c == orig_rt_load).count();
        let va_calls = main_calls.iter().filter(|&&c| c == va_rt_load).count();
        assert_eq!(
            orig_calls, 1,
            "main must call untouched original rt_load_helper once for rooted s[20:23], got {orig_calls}"
        );
        assert_eq!(
            va_calls, 3,
            "main must call cloned rt_load_helper_va 3 times for unrooted s[24:35], got {va_calls}"
        );
    }
    let nyrs = rs.encode();

    let ts_summary;
    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;
        dev.state.set_rt_control(RtControlConfig {
            stage: RtStage::All,
            allow_pso: None,
            deny_pso: Vec::new(),
            timestamps_enabled: true,
            bvh_telemetry_enabled: false,
            diag_validate_enabled: false,
        });

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let create_buf =
            |hp: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: u32, state: u32| -> *mut c_void {
                let mut out: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dev_ptr,
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                        state,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut out,
                    ),
                    S_OK
                );
                out
            };
        let upload_bytes = |res_ptr: *mut c_void, data: &[u8]| {
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
            (vt.unmap)(res_ptr, 0, std::ptr::null());
        };
        let read_u32s = |res_ptr: *mut c_void, bytes: u64| -> Vec<u32> {
            let mut raw = vec![0u32; (bytes / 4) as usize];
            let vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
            let mut mapped: *mut c_void = std::ptr::null_mut();
            assert_eq!((vt.map)(res_ptr, 0, std::ptr::null(), &mut mapped), S_OK);
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                raw.as_mut_ptr() as *mut u8,
                bytes as usize,
            );
            (vt.unmap)(res_ptr, 0, std::ptr::null());
            raw
        };
        let buf_id_of = |res_ptr: *mut c_void| -> gantry_host_api::handle::BufferId {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            match r.state.inner.handle {
                nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
                _ => panic!("expected buffer"),
            }
        };
        let host_va_of = |res_ptr: *mut c_void| -> u64 {
            let r = &*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource);
            ((*r.vtbl).get_gpu_virtual_address)(res_ptr)
        };

        let ctrl_up = create_buf(&upload_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_GENERIC_READ);
        let ctrl_uav = create_buf(
            &default_hp,
            CTRL_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let ctrl_rb = create_buf(&readback_hp, CTRL_BYTES, 0, D3D12_RESOURCE_STATE_COPY_DEST);

        let verts_up = create_buf(
            &upload_hp,
            VERTS_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let verts_uav = create_buf(
            &default_hp,
            VERTS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let blas_uav = create_buf(
            &default_hp,
            BLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let tlas_uav = create_buf(
            &default_hp,
            TLAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let xform_up = create_buf(
            &upload_hp,
            XFORM_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let xform_uav = create_buf(
            &default_hp,
            XFORM_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let typed_up = create_buf(
            &upload_hp,
            TYPED_BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let typed_uav = create_buf(
            &default_hp,
            TYPED_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        upload_bytes(ctrl_up, &ctrl_bytes);
        upload_bytes(verts_up, &verts_bytes);
        upload_bytes(xform_up, &xform_bytes);
        upload_bytes(typed_up, &typed_bytes);

        let ctrl_va = host_va_of(ctrl_uav);
        let verts_buf_id = buf_id_of(verts_uav);
        let blas_buf_id = buf_id_of(blas_uav);
        let tlas_buf_id = buf_id_of(tlas_uav);
        let xform_buf_id = buf_id_of(xform_uav);
        let typed_buf_id = buf_id_of(typed_uav);
        dev.state
            .buffer_addrs
            .insert(SYNTH_VERTS_VA, VERTS_BYTES, verts_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_BLAS_VA, BLAS_BYTES, blas_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_TLAS_VA, TLAS_BYTES, tlas_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_XFORM_VA, XFORM_BYTES, xform_buf_id);
        dev.state
            .buffer_addrs
            .insert(SYNTH_TYPED_VA, TYPED_BYTES, typed_buf_id);

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let create_pso = |dxbc: &[u8]| -> *mut c_void {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: dxbc.as_ptr() as *const c_void,
                    byte_length: dxbc.len(),
                },
                node_mask: 0,
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                flags: 0,
            };
            let mut pso: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso,
                ),
                S_OK
            );
            pso
        };
        let pso_builder = create_pso(&pass1_dxbc);
        let pso_multilevel = create_pso(&pass2_dxbc);

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;

        let b_up = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                verts_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                xform_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                typed_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                blas_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                tlas_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, b_up.len() as u32, b_up.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_uav, 0, ctrl_up, 0, CTRL_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, verts_uav, 0, verts_up, 0, VERTS_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, xform_uav, 0, xform_up, 0, XFORM_BYTES);
        (xvt.copy_buffer_region)(cl_ptr, typed_uav, 0, typed_up, 0, TYPED_BYTES);

        let b_uav = [
            D3D12_RESOURCE_BARRIER::transition(
                ctrl_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                verts_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                xform_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                typed_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, b_uav.len() as u32, b_uav.as_ptr());

        // Pass 1: Build BLAS + TLAS into synthetic guest VAs.
        (xvt.set_pipeline_state)(cl_ptr, pso_builder);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let global_uav = D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
        (xvt.resource_barrier)(cl_ptr, 1, &global_uav);

        // Pass 2: Multi-level `rt_load_helper` (rooted + unrooted + 16-bit straddling + unmapped)
        // + `image_bvh64_intersect_ray`!
        (xvt.set_pipeline_state)(cl_ptr, pso_multilevel);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 0, ctrl_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_rb = [D3D12_RESOURCE_BARRIER::transition(
            ctrl_uav,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (xvt.resource_barrier)(cl_ptr, b_rb.len() as u32, b_rb.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, ctrl_rb, 0, ctrl_uav, 0, CTRL_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        // Verify structural classification after lazy materialization!
        let ml_meta = (*(pso_multilevel as *const nyxia_d3d12::pipeline::ID3D12PipelineState))
            .state
            .compute_meta();
        assert!(
            !ml_meta.uses_unrooted_bda
                && !ml_meta.uses_unguarded_psb_bitcast
                && ml_meta.uses_va_translated_bda
                && ml_meta.uses_bvh_software_traversal,
            "multi-level rt_load + BVH shader must classify as verified software BVH traversal: {ml_meta:?}"
        );

        let out = read_u32s(ctrl_rb, CTRL_BYTES);
        assert_eq!(
            &out[OUT_ROOTED_RT / 4..OUT_ROOTED_RT / 4 + 4],
            &[0x11, 0x22, 0x33, 0x44],
            "rooted rt_load_helper must read direct host BDA without VA translation"
        );
        assert_eq!(
            &out[OUT_UNROOTED_RT4 / 4..OUT_UNROOTED_RT4 / 4 + 4],
            &[0x55, 0x66, 0x77, 0x88],
            "unrooted synthetic-VA rt_load_helper_va must translate through guarded_load_helper_va"
        );
        assert_eq!(
            &out[OUT_UNROOTED_RT16 / 4..OUT_UNROOTED_RT16 / 4 + 4],
            &[0xCDAB, 0, 0, 0],
            "unrooted synthetic-VA 16-bit straddling rt_load_helper_va must translate through subword_load_helper_va"
        );
        assert_eq!(
            &out[OUT_UNMAPPED_RT / 4..OUT_UNMAPPED_RT / 4 + 4],
            &[0, 0, 0, 0],
            "unmapped synthetic-VA rt_load_helper_va must safely return zero sentinel"
        );
        let bvh_lane0 = &out[OUT_BVH_BASE / 4..OUT_BVH_BASE / 4 + 4];
        let bvh_lane1 = &out[OUT_BVH_BASE / 4 + 4..OUT_BVH_BASE / 4 + 8];
        let bvh_lane2 = &out[OUT_BVH_BASE / 4 + 8..OUT_BVH_BASE / 4 + 12];
        assert_eq!(
            bvh_lane0[2], 0x0301,
            "lane 0 must hit front occluder Tri 2 (0x0301), got {bvh_lane0:#x?}"
        );
        assert_eq!(
            bvh_lane1[2], 0,
            "lane 1 short ray must miss (0), got {bvh_lane1:#x?}"
        );
        assert_eq!(
            bvh_lane2,
            &[u32::MAX; 4],
            "lane 2 unmapped BVH VA must safely yield [u32::MAX; 4], got {bvh_lane2:#x?}"
        );

        let ts = dev.state.rt_timestamps_snapshot();
        if host_timestamps_supported {
            assert!(
                ts.traversal_dispatches >= 1,
                "expected rt_timestamps.traversal_dispatches >= 1, got {}",
                ts.traversal_dispatches
            );
            assert_eq!(ts.dropped_samples, 0);
        }
        ts_summary = ts;

        dev.state.buffer_addrs.remove_by_id(verts_buf_id);
        dev.state.buffer_addrs.remove_by_id(blas_buf_id);
        dev.state.buffer_addrs.remove_by_id(tlas_buf_id);
        dev.state.buffer_addrs.remove_by_id(xform_buf_id);
        dev.state.buffer_addrs.remove_by_id(typed_buf_id);
        for ptr in [
            pso_multilevel,
            pso_builder,
            rs_ptr,
            typed_uav,
            typed_up,
            xform_uav,
            xform_up,
            tlas_uav,
            blas_uav,
            verts_uav,
            verts_up,
            ctrl_rb,
            ctrl_uav,
            ctrl_up,
            fence_ptr,
            cl_ptr,
            alloc_ptr,
            queue_ptr,
            dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "fssm_multilevel_rt_load_and_bvh_e2e PASS: adapter={adapter_name} | traversal_dispatches={} | validation_errors={errs}",
        ts_summary.traversal_dispatches,
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a clean-room `NOBC` + `XBCH` v3 + `FSSM` v0x101 compute DXBC container for `#972`:
/// - `local_size = [1, 1, 1]` (zero wave-size ops -> `required_subgroup_size == None`, portable to
///   Mesa Lavapipe `SubgroupSize=8`).
/// - Param 0 (`s[0:1]`): descriptor table (2 SRV slots at byte offsets `0` and `32`).
/// - Param 1 (`s[4:7]`): root UAV `u0` (output buffer).
/// - For BOTH slot 0 (valid `CreateShaderResourceView(NULL, dim=11, Location=guest_va)`) and
///   slot 1 (zeroed `[0, 0, 0, 0]` descriptor slot), loads `[w0, w1]`, computes the shifted
///   40-bit pointer `((addr >> 8) << 8) | 0x30`, dereferences via `s_load_dword`, and stores
///   the results (plus a non-zero execution marker) into `u0`.
fn build_fssm_rtas_srv_shifted_va_dxbc() -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use nyxia_d3d12::nobc_fssm::{
        FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC, XBCH_VERSION,
    };

    // SMEM `s_load_dwordx2 s[sdst:sdst+1], s[sbase:sbase+1], offset` (op=0x01, soffset=NULL/125)
    let enc_s_ldx2 = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF404_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    // SMEM `s_load_dword sdst, s[sbase:sbase+1], offset` (op=0x00, soffset=NULL/125)
    let enc_s_ld = |sdst: u32, sbase: u32, off: u32| -> [u32; 2] {
        [
            0xF400_0000 | (sdst << 6) | (sbase >> 1),
            (125 << 25) | (off & 0x1F_FFFF),
        ]
    };
    // SOP2 `op sdst, ssrc0, ssrc1`: `0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0`
    let enc_sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| -> u32 {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let s_or_b64 = |sdst: u32, ssrc0: u32, ssrc1: u32| enc_sop2(0x11, sdst, ssrc0, ssrc1);
    let s_lshl_b64 = |sdst: u32, ssrc0: u32, ssrc1: u32| enc_sop2(0x1F, sdst, ssrc0, ssrc1);
    let s_lshr_b64 = |sdst: u32, ssrc0: u32, ssrc1: u32| enc_sop2(0x21, sdst, ssrc0, ssrc1);
    // VOP1 `v_mov_b32 vdst, src0` (op=0x01)
    let v_mov_imm = |vdst: u32, imm: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | (128 + imm) };
    let v_mov_s = |vdst: u32, ssrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | ssrc };
    let v_mov_lit = |vdst: u32, lit: u32| -> [u32; 2] { [0x7E00_02FF | (vdst << 17), lit] };
    // MUBUF `buffer_store_dword vdata, voffset, s[srsrc:srsrc+3], null offen offset:off` (op=0x1C)
    let enc_mubuf_st = |vdata: u32, voff: u32, srsrc: u32, off: u32| -> [u32; 2] {
        [
            0xE000_0000 | (0x1C << 18) | (1 << 12) | (off & 0xFFF),
            (125 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | voff,
        ]
    };

    let mut isa: Vec<u32> = Vec::new();
    // Slot 0 (offset 0): valid RTAS SRV `[lo, hi]` -> `((addr >> 8) << 8) | 0x30` -> load dword -> s12
    isa.extend_from_slice(&enc_s_ldx2(8, 0, 0x00));
    isa.push(s_lshr_b64(8, 8, 128 + 8));
    isa.push(s_lshl_b64(8, 8, 128 + 8));
    isa.push(s_or_b64(8, 8, 128 + 0x30));
    isa.extend_from_slice(&enc_s_ld(12, 8, 0x00));

    // Slot 1 (offset 0x20): zeroed `[0, 0, 0, 0]` SRV -> `((0 >> 8) << 8) | 0x30` -> load dword -> s13
    isa.extend_from_slice(&enc_s_ldx2(10, 0, 0x20));
    isa.push(s_lshr_b64(10, 10, 128 + 8));
    isa.push(s_lshl_b64(10, 10, 128 + 8));
    isa.push(s_or_b64(10, 10, 128 + 0x30));
    isa.extend_from_slice(&enc_s_ld(13, 10, 0x00));

    // Write `[s12, s13, 0xA5A5_5A5A]` into root UAV `s[4:7]` at byte offsets 0, 4, 8.
    isa.push(v_mov_imm(0, 0));
    isa.push(v_mov_s(1, 12));
    isa.extend_from_slice(&enc_mubuf_st(1, 0, 4, 0));
    isa.push(v_mov_s(1, 13));
    isa.extend_from_slice(&enc_mubuf_st(1, 0, 4, 4));
    isa.extend_from_slice(&v_mov_lit(1, 0xA5A5_5A5A));
    isa.extend_from_slice(&enc_mubuf_st(1, 0, 4, 8));
    isa.push(S_ENDPGM);

    let isa_bytes: Vec<u8> = isa.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code_off = 0x140usize;
    let code_size = isa_bytes.len();
    let code_end = code_off + code_size;
    let ud_off = code_end;
    let user_data: [(u32, u32, u32, u32); 2] = [
        (0, 2, 0, 0), // param 0: descriptor table (uvec2) -> s[0:1]
        (1, 4, 0, 4), // param 1: root UAV u0 (uvec4) -> s[4:7]
    ];
    let total_len = ud_off + user_data.len() * 20;
    let mut fssm = vec![0u8; total_len];
    fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    fssm[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    fssm[0xFC..0x100].copy_from_slice(&(user_data.len() as u32).to_le_bytes());
    fssm[0x138..0x13C].copy_from_slice(&(8u32 << 1).to_le_bytes()); // USER_SGPR = 8
    fssm[0x13C..0x140].copy_from_slice(&1u32.to_le_bytes()); // local_size.x = 1
    fssm[code_off..code_end].copy_from_slice(&isa_bytes);
    for (idx, &(param_index, dword_count, root_dword_offset, sgpr_start)) in
        user_data.iter().enumerate()
    {
        let off = ud_off + idx * 20;
        fssm[off..off + 4].copy_from_slice(&param_index.to_le_bytes());
        fssm[off + 4..off + 8].copy_from_slice(&dword_count.to_le_bytes());
        fssm[off + 8..off + 12].copy_from_slice(&root_dword_offset.to_le_bytes());
        fssm[off + 12..off + 16].copy_from_slice(&sgpr_start.to_le_bytes());
        fssm[off + 16..off + 20].copy_from_slice(&0u32.to_le_bytes());
    }

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
    xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

    let program_version = (5u32 << 16) | (6u32 << 4);
    let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
    let mut dxil = Vec::with_capacity(total_dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&NOBC_MAGIC);
    dxil.extend_from_slice(&xbch);

    build_dxbc_blob(&[(b"DXIL", &dxil)])
}

/// Live GPU E2E proof for `#972`: executes a real `gfx10-spv`-compiled FSSM compute shader that
/// loads descriptor-table SRV slots created via `CreateShaderResourceView(NULL, dim=11, ...)`
/// and dereferences the shifted 40-bit pointer `((addr >> 8) << 8) | 0x30` through `#935`'s
/// `GpuVaTable` translation pass for BOTH:
/// - slot 0: a valid mapped guest VA -> reads expected non-zero sentinel dword at `guest_va + 0x30`,
/// - slot 1: a zeroed `[0, 0, 0, 0]` slot -> safely reads `0` from `zero_sentinel_bda` with 0 faults.
#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn fssm_rtas_srv_shifted_va_table_and_null_slot_e2e() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;
    use nyxia_d3d12::com::IID_ID3D12DEVICE;
    use nyxia_d3d12::heap::{DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
    use nyxia_d3d12::types::{
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, DXGI_FORMAT_UNKNOWN,
    };
    use nyxia_d3d12::{
        D3D12RuntimeContext, FrameSink, ID3D12Device, win64_d3d12_xbox_create_device,
    };

    const RTAS_BYTES: u64 = 256;
    const OUT_BYTES: u64 = 64;
    const SYNTH_RTAS_VA: u64 = 0x7_3010_0000;
    const EXPECTED_SENTINEL: u32 = 0xC0DE_9720;

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    };
    let dxbc = build_fssm_rtas_srv_shifted_va_dxbc();

    // Structural pre-flight proof: Lavapipe-portable (`required_subgroup_size == None`) and
    // rewritten cleanly to VA-translated BDA (`uses_va_translated_bda == true`, `uses_unrooted_bda == false`).
    {
        let container = nyxia_d3d12::dxbc::parse_dxbc_container(&dxbc).expect("parse dxbc");
        let dxil = container.dxil_bytes.expect("dxil");
        let compiled = nyxia_d3d12::nobc_fssm::compile_nobc_fssm_to_spirv_with_meta(
            &container,
            dxil,
            gantry_host_api::pipeline::ShaderStage::Compute,
            Some(&rs),
        )
        .expect("compile #972 fssm dxbc");
        assert_eq!(
            compiled.required_subgroup_size, None,
            "#972 E2E shader must not require a fixed subgroup size (portable to Lavapipe SubgroupSize=8)"
        );
        let meta = nyxia_d3d12::pipeline::parse_compute_spirv_meta_with_roots(
            &compiled.words,
            Some(&rs.parameters),
        );
        assert!(
            meta.uses_va_translated_bda
                && !meta.uses_unrooted_bda
                && !meta.uses_unguarded_psb_bitcast,
            "#972 E2E shader must rewrite shifted table-loaded pointer cleanly via F_va: {meta:?}"
        );
    }

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let rt_ctx = D3D12RuntimeContext::new(Arc::clone(&host), Arc::new(FrameSink::new()), None);
    let _rt_guard = rt_ctx.enter();

    let mut riid_bytes = [0u8; 16];
    riid_bytes[0..4].copy_from_slice(&IID_ID3D12DEVICE.data1.to_le_bytes());
    riid_bytes[4..6].copy_from_slice(&IID_ID3D12DEVICE.data2.to_le_bytes());
    riid_bytes[6..8].copy_from_slice(&IID_ID3D12DEVICE.data3.to_le_bytes());
    riid_bytes[8..16].copy_from_slice(&IID_ID3D12DEVICE.data4);

    let nyrs = rs.encode();

    unsafe {
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid_bytes,
                &mut dev_ptr,
            ),
            S_OK
        );
        let dev = &*(dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dev_ptr,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dev_ptr,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            ),
            S_OK
        );

        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let create_buf =
            |hp: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: u32, state: u32| -> *mut c_void {
                let desc = D3D12_RESOURCE_DESC::buffer(bytes, flags);
                let mut ptr: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    (dvt.create_committed_resource)(
                        dev_ptr,
                        hp,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut ptr,
                    ),
                    S_OK
                );
                ptr
            };

        let rtas_up = create_buf(&upload_hp, RTAS_BYTES, 0, D3D12_RESOURCE_STATE_GENERIC_READ);
        let rtas_uav = create_buf(
            &default_hp,
            RTAS_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let out_uav = create_buf(
            &default_hp,
            OUT_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let out_rb = create_buf(&readback_hp, OUT_BYTES, 0, D3D12_RESOURCE_STATE_COPY_DEST);

        // Write sentinel dword at offset 0x30 in rtas_up.
        let mut rtas_payload = vec![0u8; RTAS_BYTES as usize];
        rtas_payload[0x30..0x34].copy_from_slice(&EXPECTED_SENTINEL.to_le_bytes());
        let rtas_up_vt = &*(*(rtas_up as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rtas_up_vt.map)(rtas_up, 0, std::ptr::null(), &mut mapped),
            S_OK
        );
        std::ptr::copy_nonoverlapping(rtas_payload.as_ptr(), mapped as *mut u8, rtas_payload.len());
        (rtas_up_vt.unmap)(rtas_up, 0, std::ptr::null());

        // Map `SYNTH_RTAS_VA` in the device VA table to `rtas_uav`'s host buffer.
        let rtas_res = &*(rtas_uav as *const nyxia_d3d12::resource::ID3D12Resource);
        let rtas_buf_id = match rtas_res.state.inner.handle {
            nyxia_d3d12::resource::ResourceHandle::Buffer(id) => id,
            _ => panic!("expected buffer handle"),
        };
        dev.state
            .buffer_addrs
            .insert(SYNTH_RTAS_VA, RTAS_BYTES, rtas_buf_id);

        // Create shader-visible CBV_SRV_UAV heap with 2 slots:
        // - slot 0: valid `CreateShaderResourceView(NULL, dim=11, Location=SYNTH_RTAS_VA)`
        // - slot 1: zeroed `CreateShaderResourceView(NULL, dim=11, Location=0)` -> `[0, 0, 0, 0]`
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 2,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dev_ptr,
                &heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            ),
            S_OK
        );
        let hvt = &*(*(heap_ptr as *const ID3D12DescriptorHeap)).vtbl;
        let cpu0 = (hvt.get_cpu_handle)(heap_ptr);
        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu0.ptr + DESCRIPTOR_HANDLE_INCREMENT,
        };
        let gpu0 = (hvt.get_gpu_handle)(heap_ptr);

        let srv_valid = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: SYNTH_RTAS_VA,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        let srv_zero = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        (dvt.create_shader_resource_view)(dev_ptr, std::ptr::null_mut(), &srv_valid, cpu0);
        (dvt.create_shader_resource_view)(dev_ptr, std::ptr::null_mut(), &srv_zero, cpu1);

        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            ),
            S_OK
        );
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: dxbc.as_ptr() as *const c_void,
                byte_length: dxbc.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dev_ptr,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let out_vt = &*(*(out_uav as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let out_va = (out_vt.get_gpu_virtual_address)(out_uav);
        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let xvt =
            &*(cl_vt as *const _ as *const nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;

        let b_up = [
            D3D12_RESOURCE_BARRIER::transition(
                rtas_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                out_uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        (xvt.resource_barrier)(cl_ptr, b_up.len() as u32, b_up.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, rtas_uav, 0, rtas_up, 0, RTAS_BYTES);

        let b_ready = [D3D12_RESOURCE_BARRIER::transition(
            rtas_uav,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        (xvt.resource_barrier)(cl_ptr, b_ready.len() as u32, b_ready.as_ptr());

        let heaps = [heap_ptr];
        (xvt.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
        (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (xvt.set_compute_root_descriptor_table)(cl_ptr, 0, gpu0);
        (xvt.set_compute_root_unordered_access_view)(cl_ptr, 1, out_va);
        (xvt.dispatch)(cl_ptr, 1, 1, 1);

        let b_rb = [D3D12_RESOURCE_BARRIER::transition(
            out_uav,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (xvt.resource_barrier)(cl_ptr, b_rb.len() as u32, b_rb.as_ptr());
        (xvt.copy_buffer_region)(cl_ptr, out_rb, 0, out_uav, 0, OUT_BYTES);
        assert_eq!((xvt.close)(cl_ptr), S_OK);

        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let out_rb_vt = &*(*(out_rb as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (out_rb_vt.map)(out_rb, 0, std::ptr::null(), &mut rb_ptr),
            S_OK
        );
        let mut out_words = [0u32; 4];
        std::ptr::copy_nonoverlapping(
            rb_ptr as *const u32,
            out_words.as_mut_ptr(),
            out_words.len(),
        );
        (out_rb_vt.unmap)(out_rb, 0, std::ptr::null());

        assert_eq!(
            out_words[2], 0xA5A5_5A5A,
            "compute shader execution marker must match, got {out_words:#x?}"
        );
        assert_eq!(
            out_words[0], EXPECTED_SENTINEL,
            "slot 0 (valid dim=11 RTAS SRV) must read sentinel at guest_va + 0x30, got {out_words:#x?}"
        );
        assert_eq!(
            out_words[1], 0,
            "slot 1 (zeroed [0,0,0,0] RTAS SRV) must safely read 0 from zero_sentinel_bda, got {out_words:#x?}"
        );

        dev.state.buffer_addrs.remove_by_id(rtas_buf_id);
        for ptr in [
            pso_ptr, rs_ptr, heap_ptr, out_rb, out_uav, rtas_uav, rtas_up, fence_ptr, cl_ptr,
            alloc_ptr, queue_ptr, dev_ptr,
        ] {
            com_release(ptr);
        }
    }

    let _ = host.wait_idle();
    drop(_rt_guard);
    drop(rt_ctx);
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "fssm_rtas_srv_shifted_va_table_and_null_slot_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build a SPIR-V 1.5 compute shader that performs guarded device-scope relaxed `OpAtomicIAdd`
/// into the 8 `u32` slots of a `PhysicalStorageBuffer` counter block passed via push constants:
/// `{ u32 bda_lo; u32 bda_hi; u32 active_mask; u32 inc_base; }`.
///
/// Workgroup size is `(64, 1, 1)`; thread `gid.x` targets `slot = gid.x & 7` and adds
/// `inc_base + slot` when `bda != 0 && ((active_mask >> slot) & 1) != 0`.
fn build_bvh_telemetry_atomic_stress_spirv() -> Vec<u32> {
    struct Spv {
        next_id: u32,
        caps: Vec<u32>,
        exts: Vec<u32>,
        entry: Vec<u32>,
        exec: Vec<u32>,
        decos: Vec<u32>,
        types: Vec<u32>,
        body: Vec<u32>,
    }
    impl Spv {
        fn new() -> Self {
            Self {
                next_id: 1,
                caps: Vec::new(),
                exts: Vec::new(),
                entry: Vec::new(),
                exec: Vec::new(),
                decos: Vec::new(),
                types: Vec::new(),
                body: Vec::new(),
            }
        }
        fn id(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }
        fn push_op(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
            let len = (operands.len() + 1) as u32;
            dst.push((len << 16) | u32::from(opcode));
            dst.extend_from_slice(operands);
        }
        fn push_str_words(dst: &mut Vec<u32>, s: &str) {
            let bytes = s.as_bytes();
            let mut word = 0u32;
            let mut shift = 0u32;
            for &b in bytes {
                word |= u32::from(b) << shift;
                shift += 8;
                if shift == 32 {
                    dst.push(word);
                    word = 0;
                    shift = 0;
                }
            }
            dst.push(word);
        }
        fn finish(self) -> Vec<u32> {
            let mut out = Vec::new();
            out.push(0x0723_0203); // Magic
            out.push(0x0001_0500); // SPIR-V 1.5
            out.push(0); // Generator
            out.push(self.next_id); // Bound
            out.push(0); // Schema
            out.extend(self.caps);
            out.extend(self.exts);
            Self::push_op(&mut out, 14, &[5348, 1]); // OpMemoryModel PhysicalStorageBuffer64 GLSL450
            out.extend(self.entry);
            out.extend(self.exec);
            out.extend(self.decos);
            out.extend(self.types);
            out.extend(self.body);
            out
        }
    }

    let mut spv = Spv::new();
    // Capabilities: Shader (1), Int64 (11), PhysicalStorageBufferAddresses (5347)
    Spv::push_op(&mut spv.caps, 17, &[1]);
    Spv::push_op(&mut spv.caps, 17, &[11]);
    Spv::push_op(&mut spv.caps, 17, &[5347]);
    // Extension: SPV_KHR_physical_storage_buffer
    {
        let mut ops = Vec::new();
        Spv::push_str_words(&mut ops, "SPV_KHR_physical_storage_buffer");
        Spv::push_op(&mut spv.exts, 10, &ops);
    }

    // Core types
    let t_void = spv.id();
    let t_bool = spv.id();
    let t_u32 = spv.id();
    let t_u64 = spv.id();
    let t_v3u32 = spv.id();
    let t_fn = spv.id();
    let t_push_struct = spv.id();
    let t_ptr_push = spv.id();
    let t_ptr_push_u32 = spv.id();
    let t_ptr_in_v3u32 = spv.id();
    let t_ptr_in_u32 = spv.id();
    let t_psb_struct = spv.id();
    let t_ptr_psb_struct = spv.id();
    let t_ptr_psb_u32 = spv.id();

    Spv::push_op(&mut spv.types, 19, &[t_void]); // OpTypeVoid
    Spv::push_op(&mut spv.types, 20, &[t_bool]); // OpTypeBool
    Spv::push_op(&mut spv.types, 21, &[t_u32, 32, 0]); // OpTypeInt u32
    Spv::push_op(&mut spv.types, 21, &[t_u64, 64, 0]); // OpTypeInt u64
    Spv::push_op(&mut spv.types, 23, &[t_v3u32, t_u32, 3]); // OpTypeVector v3u32
    Spv::push_op(&mut spv.types, 33, &[t_fn, t_void]); // OpTypeFunction void()
    Spv::push_op(
        &mut spv.types,
        30,
        &[t_push_struct, t_u32, t_u32, t_u32, t_u32],
    ); // PushConstants { bda_lo, bda_hi, active_mask, inc_base }
    Spv::push_op(&mut spv.types, 32, &[t_ptr_push, 9, t_push_struct]); // PushConstant*
    Spv::push_op(&mut spv.types, 32, &[t_ptr_push_u32, 9, t_u32]);
    Spv::push_op(&mut spv.types, 32, &[t_ptr_in_v3u32, 1, t_v3u32]); // Input*
    Spv::push_op(&mut spv.types, 32, &[t_ptr_in_u32, 1, t_u32]);
    Spv::push_op(&mut spv.types, 30, &[t_psb_struct, t_u32]); // CounterCell { u32 val; }
    Spv::push_op(&mut spv.types, 32, &[t_ptr_psb_struct, 5349, t_psb_struct]); // PSB*
    Spv::push_op(&mut spv.types, 32, &[t_ptr_psb_u32, 5349, t_u32]);

    // Constants
    let c_u32_0 = spv.id();
    let c_u32_1 = spv.id();
    let c_u32_2 = spv.id();
    let c_u32_3 = spv.id();
    let c_u32_7 = spv.id();
    let c_u32_32 = spv.id();
    let c_u64_0 = spv.id();
    let c_u64_4 = spv.id();
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_0, 0]);
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_1, 1]);
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_2, 2]);
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_3, 3]);
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_7, 7]);
    Spv::push_op(&mut spv.types, 43, &[t_u32, c_u32_32, 32]);
    Spv::push_op(&mut spv.types, 43, &[t_u64, c_u64_0, 0, 0]);
    Spv::push_op(&mut spv.types, 43, &[t_u64, c_u64_4, 4, 0]);

    // Module variables
    let v_push = spv.id();
    let v_gid = spv.id();
    Spv::push_op(&mut spv.types, 59, &[t_ptr_push, v_push, 9]); // PushConstant
    Spv::push_op(&mut spv.types, 59, &[t_ptr_in_v3u32, v_gid, 1]); // Input

    // Entry point & execution mode
    let fn_main = spv.id();
    {
        let mut ops = vec![5, fn_main]; // GLCompute
        Spv::push_str_words(&mut ops, "main");
        ops.push(v_push);
        ops.push(v_gid);
        Spv::push_op(&mut spv.entry, 15, &ops);
    }
    Spv::push_op(&mut spv.exec, 16, &[fn_main, 17, 64, 1, 1]); // LocalSize 64 1 1

    // Decorations
    Spv::push_op(&mut spv.decos, 71, &[t_push_struct, 2]); // Block
    Spv::push_op(&mut spv.decos, 72, &[t_push_struct, 0, 35, 0]); // bda_lo @ 0
    Spv::push_op(&mut spv.decos, 72, &[t_push_struct, 1, 35, 4]); // bda_hi @ 4
    Spv::push_op(&mut spv.decos, 72, &[t_push_struct, 2, 35, 8]); // active_mask @ 8
    Spv::push_op(&mut spv.decos, 72, &[t_push_struct, 3, 35, 12]); // inc_base @ 12
    Spv::push_op(&mut spv.decos, 71, &[t_psb_struct, 2]); // Block
    Spv::push_op(&mut spv.decos, 72, &[t_psb_struct, 0, 35, 0]); // val @ 0
    Spv::push_op(&mut spv.decos, 71, &[v_gid, 11, 28]); // BuiltIn GlobalInvocationId

    // Function body
    let lbl_entry = spv.id();
    let lbl_then = spv.id();
    let lbl_merge = spv.id();

    let p_bda_lo = spv.id();
    let bda_lo = spv.id();
    let p_bda_hi = spv.id();
    let bda_hi = spv.id();
    let bda_lo_64 = spv.id();
    let bda_hi_64 = spv.id();
    let bda_hi_shifted = spv.id();
    let bda = spv.id();
    let p_mask = spv.id();
    let mask = spv.id();
    let p_inc = spv.id();
    let inc_base = spv.id();
    let p_gid_x = spv.id();
    let gid_x = spv.id();
    let slot = spv.id();
    let shifted_mask = spv.id();
    let masked_bit = spv.id();
    let bda_ok = spv.id();
    let bit_ok = spv.id();
    let guard = spv.id();
    let slot_u64 = spv.id();
    let byte_off = spv.id();
    let addr = spv.id();
    let cell_ptr = spv.id();
    let val_ptr = spv.id();
    let inc_val = spv.id();
    let _old_val = spv.id();

    Spv::push_op(&mut spv.body, 54, &[t_void, fn_main, 0, t_fn]);
    Spv::push_op(&mut spv.body, 248, &[lbl_entry]);
    Spv::push_op(
        &mut spv.body,
        65,
        &[t_ptr_push_u32, p_bda_lo, v_push, c_u32_0],
    );
    Spv::push_op(&mut spv.body, 61, &[t_u32, bda_lo, p_bda_lo]);
    Spv::push_op(
        &mut spv.body,
        65,
        &[t_ptr_push_u32, p_bda_hi, v_push, c_u32_1],
    );
    Spv::push_op(&mut spv.body, 61, &[t_u32, bda_hi, p_bda_hi]);
    Spv::push_op(&mut spv.body, 113, &[t_u64, bda_lo_64, bda_lo]);
    Spv::push_op(&mut spv.body, 113, &[t_u64, bda_hi_64, bda_hi]);
    Spv::push_op(
        &mut spv.body,
        196,
        &[t_u64, bda_hi_shifted, bda_hi_64, c_u32_32],
    );
    Spv::push_op(&mut spv.body, 197, &[t_u64, bda, bda_lo_64, bda_hi_shifted]);
    Spv::push_op(
        &mut spv.body,
        65,
        &[t_ptr_push_u32, p_mask, v_push, c_u32_2],
    );
    Spv::push_op(&mut spv.body, 61, &[t_u32, mask, p_mask]);
    Spv::push_op(&mut spv.body, 65, &[t_ptr_push_u32, p_inc, v_push, c_u32_3]);
    Spv::push_op(&mut spv.body, 61, &[t_u32, inc_base, p_inc]);
    Spv::push_op(&mut spv.body, 65, &[t_ptr_in_u32, p_gid_x, v_gid, c_u32_0]);
    Spv::push_op(&mut spv.body, 61, &[t_u32, gid_x, p_gid_x]);
    Spv::push_op(&mut spv.body, 199, &[t_u32, slot, gid_x, c_u32_7]); // slot = gid_x & 7
    Spv::push_op(&mut spv.body, 194, &[t_u32, shifted_mask, mask, slot]); // mask >> slot
    Spv::push_op(
        &mut spv.body,
        199,
        &[t_u32, masked_bit, shifted_mask, c_u32_1],
    ); // & 1
    Spv::push_op(&mut spv.body, 171, &[t_bool, bda_ok, bda, c_u64_0]); // bda != 0
    Spv::push_op(&mut spv.body, 171, &[t_bool, bit_ok, masked_bit, c_u32_0]); // bit != 0
    Spv::push_op(&mut spv.body, 167, &[t_bool, guard, bda_ok, bit_ok]); // bda_ok && bit_ok
    Spv::push_op(&mut spv.body, 247, &[lbl_merge, 0]); // OpSelectionMerge
    Spv::push_op(&mut spv.body, 250, &[guard, lbl_then, lbl_merge]); // OpBranchConditional

    Spv::push_op(&mut spv.body, 248, &[lbl_then]);
    Spv::push_op(&mut spv.body, 113, &[t_u64, slot_u64, slot]); // OpUConvert u64
    Spv::push_op(&mut spv.body, 132, &[t_u64, byte_off, slot_u64, c_u64_4]); // OpIMul slot * 4
    Spv::push_op(&mut spv.body, 128, &[t_u64, addr, bda, byte_off]); // bda + byte_off
    Spv::push_op(&mut spv.body, 120, &[t_ptr_psb_struct, cell_ptr, addr]); // OpConvertUToPtr
    Spv::push_op(
        &mut spv.body,
        65,
        &[t_ptr_psb_u32, val_ptr, cell_ptr, c_u32_0],
    );
    Spv::push_op(&mut spv.body, 128, &[t_u32, inc_val, inc_base, slot]); // inc_base + slot
    // OpAtomicIAdd(ptr, Device(1), Relaxed(0), inc_val)
    Spv::push_op(
        &mut spv.body,
        234,
        &[t_u32, _old_val, val_ptr, c_u32_1, c_u32_0, inc_val],
    );
    Spv::push_op(&mut spv.body, 249, &[lbl_merge]);

    Spv::push_op(&mut spv.body, 248, &[lbl_merge]);
    Spv::push_op(&mut spv.body, 253, &[]); // OpReturn
    Spv::push_op(&mut spv.body, 56, &[]); // OpFunctionEnd

    spv.finish()
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]
fn bvh_telemetry_init_atomic_dispatch_readback_stress() {
    use gantry_host_api::command::{CommandListKind, DispatchArgs, RootConstants, SubmitDesc};
    use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    };
    use nyxia_d3d12::rt_control::{BvhTelemetrySnapshot, RtControlConfig};

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation + syncval");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    // Default-off: zero allocation before enabling telemetry.
    assert!(!dev.state.bvh_telemetry.has_allocated_host_resources());
    assert_eq!(dev.state.bvh_telemetry.bda_if_allocated(), 0);

    // Enable telemetry via `DeviceState::set_rt_control` (eager init + COPY -> COMPUTE_SHADING barrier).
    dev.state.set_rt_control(RtControlConfig {
        bvh_telemetry_enabled: true,
        ..Default::default()
    });
    assert!(dev.state.bvh_telemetry.has_allocated_host_resources());
    let bda = dev.state.bvh_telemetry.bda_if_allocated();
    assert_ne!(
        bda, 0,
        "BvhTelemetryBuffer must expose a non-zero BDA after enable"
    );

    let rs = host
        .create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }]))
        .expect("create root signature");
    let spirv = build_bvh_telemetry_atomic_stress_spirv();
    let pso = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .expect("create bvh telemetry atomic stress compute pipeline");

    let cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("create compute cmdlist");
    let fence = host.create_fence(0).expect("create fence");

    let mut expected = [0u32; 20];
    let mut fence_val = 0u64;
    let mut total_dispatches = 0usize;

    // 16 submissions * 5 dispatches = 80 dispatches across mixed active/partial/inactive/zero-BDA passes.
    const SUBMISSIONS: u32 = 16;
    let compute_barrier = [GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
    )];

    for sub in 0..SUBMISSIONS {
        if sub > 0 {
            host.reset_command_list(cmd).expect("reset cmdlist");
        }
        host.begin_command_list(cmd).expect("begin cmdlist");
        host.bind_compute_pipeline(cmd, pso).expect("bind pso");

        let passes: [(u64, u32, u32, u32); 5] = [
            // (bda, active_mask, inc_base, groups_x)
            (bda, 0xFF, 1 + sub, 2), // active full mask (16 atomics/slot)
            (0, 0xFF, 99, 1),        // zero-BDA guarded no-op
            (bda, 0x55, 3 + sub, 1), // even slots only (8 atomics/slot)
            (bda, 0x00, 77, 1),      // inactive mask guarded no-op
            (bda, 0xAA, 5 + sub, 3), // odd slots only (24 atomics/slot)
        ];

        for (i, &(pass_bda, mask, inc_base, groups_x)) in passes.iter().enumerate() {
            if i > 0 {
                host.global_barriers(cmd, &compute_barrier)
                    .expect("compute-to-compute barrier");
            }
            let dwords = [pass_bda as u32, (pass_bda >> 32) as u32, mask, inc_base];
            host.set_root_constants(cmd, RootConstants::new(0, &dwords))
                .expect("push constants");
            host.dispatch(cmd, DispatchArgs::new(groups_x, 1, 1))
                .expect("dispatch");
            total_dispatches += 1;

            if pass_bda != 0 {
                let hits_per_slot = groups_x * 8; // 64 threads / 8 slots = 8 hits/slot/group
                for (slot, total) in expected[..8].iter_mut().enumerate() {
                    if ((mask >> slot) & 1) != 0 {
                        *total = total.wrapping_add(hits_per_slot * (inc_base + slot as u32));
                    }
                }
            }
        }

        host.end_command_list(cmd).expect("end cmdlist");
        fence_val += 1;
        let cmds = [cmd];
        let submit = SubmitDesc::new(&cmds).signalling(fence, fence_val);
        host.submit(&submit).expect("submit");
        host.wait_fence(fence, fence_val, None).expect("wait fence");

        // Mid-run barrier-synchronized readbacks asserting exact cumulative totals.
        if matches!(sub + 1, 1 | 4 | 8 | 12) {
            let snap = dev
                .state
                .bvh_telemetry_snapshot()
                .expect("mid-run telemetry readback");
            assert_eq!(
                snap,
                BvhTelemetrySnapshot::from_words(expected),
                "mid-run mismatch after submission {}",
                sub + 1
            );
        }
    }

    host.wait_idle().expect("wait idle");
    let final_snap = dev
        .state
        .bvh_telemetry_snapshot()
        .expect("final telemetry readback");
    assert_eq!(
        final_snap,
        BvhTelemetrySnapshot::from_words(expected),
        "final telemetry total mismatch"
    );
    assert!(total_dispatches >= 64);
    assert!(expected[..8].iter().all(|&v| v > 0));

    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_compute_pipeline(pso);
    host.destroy_root_signature(rs);
    drop(dev);
    let _ = host.wait_idle();
    drop(host);

    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "bvh_telemetry_init_atomic_dispatch_readback_stress PASS: adapter={adapter_name} | dispatches={total_dispatches} | totals={expected:?} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}
