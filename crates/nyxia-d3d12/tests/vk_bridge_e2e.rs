//! Real Vulkan 1.3 end-to-end validation tests for `nyxia-d3d12` over `gantry_host::vkhost::VkHost`.
//!
//! Run explicitly with:
//! `cargo test --release -p nyxia-d3d12 --test vk_bridge_e2e -- --ignored --nocapture`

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
    D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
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
