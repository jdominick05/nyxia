//! Unconditional unit and integration tests for `nyxia-d3d12` against `MockHost`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gantry_host_api::HostGpu;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use nyxia_d3d12::com::{
    E_INVALIDARG, E_NOINTERFACE, E_POINTER, GUID, IID_ID3D12COMMAND_ALLOCATOR,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE, IID_ID3D12FENCE,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IID_IUNKNOWN, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage, SPIRV_MAGIC,
    ShaderCache,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CONSTANT_BUFFER_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FENCE_FLAG_NONE, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_INDEX_BUFFER_VIEW, D3D12_INPUT_ELEMENT_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN,
};
use nyxia_d3d12::{
    ID3D12Device, create_device, create_device_with_event_signaler, d3d12_create_device,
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

fn build_test_compute_nyxs() -> Vec<u8> {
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

fn minimal_spirv_words() -> Vec<u8> {
    // Minimal valid SPIR-V header magic + placeholder words (MockHost does not parse SPIR-V).
    [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

#[test]
fn com_refcounting_and_query_interface() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    assert_eq!(dev.ref_count(), 1);

    unsafe {
        let vtbl = &*dev.vtbl;
        assert_eq!((vtbl.unknown.add_ref)(dev.as_void_ptr()), 2);
        assert_eq!(dev.ref_count(), 2);

        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vtbl.unknown.query_interface)(dev.as_void_ptr(), &IID_ID3D12DEVICE, &mut out),
            S_OK
        );
        assert_eq!(out, dev.as_void_ptr());
        assert_eq!(dev.ref_count(), 3);

        let mut unk: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (vtbl.unknown.query_interface)(dev.as_void_ptr(), &IID_IUNKNOWN, &mut unk),
            S_OK
        );
        assert_eq!(dev.ref_count(), 4);

        let bogus = GUID::new(0x1111_2222, 0x3333, 0x4444, [0; 8]);
        let mut bad_out: *mut c_void = 1usize as *mut c_void;
        assert_eq!(
            (vtbl.unknown.query_interface)(dev.as_void_ptr(), &bogus, &mut bad_out),
            E_NOINTERFACE
        );
        assert!(bad_out.is_null());

        assert_eq!(
            (vtbl.unknown.query_interface)(
                dev.as_void_ptr(),
                &IID_ID3D12DEVICE,
                std::ptr::null_mut()
            ),
            E_POINTER
        );

        assert_eq!((vtbl.unknown.release)(out), 3);
        assert_eq!((vtbl.unknown.release)(unk), 2);
        assert_eq!((vtbl.unknown.release)(dev.as_void_ptr()), 1);
    }
    drop(dev);
}

#[test]
fn d3d12_create_device_abi_helper() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            d3d12_create_device(&host, 0xB000, &IID_ID3D12DEVICE, &mut dev_ptr),
            S_OK
        );
        assert!(!dev_ptr.is_null());
        let dev = &*(dev_ptr as *const ID3D12Device);
        assert_eq!(((*dev.vtbl).get_node_count)(dev_ptr), 1);
        assert_eq!(((*dev.vtbl).unknown.release)(dev_ptr), 0);
    }
}

#[test]
fn shader_cache_nyxs_compile_and_blake3_hit() {
    let nyxs = build_test_compute_nyxs();
    let cache = ShaderCache::new();
    assert!(cache.is_empty());

    let words1 = cache
        .get_or_compile(&nyxs, ShaderStage::Compute)
        .expect("NYXS compile");
    assert_eq!(words1[0], SPIRV_MAGIC);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);

    let words2 = cache
        .get_or_compile(&nyxs, ShaderStage::Compute)
        .expect("NYXS cache hit");
    assert!(Arc::ptr_eq(&words1, &words2));
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 1);

    let raw_spv = minimal_spirv_words();
    let raw_words = cache
        .get_or_compile(&raw_spv, ShaderStage::Vertex)
        .expect("raw SPIR-V passthrough");
    assert_eq!(raw_words[0], SPIRV_MAGIC);
    assert_eq!(cache.len(), 2);
}

#[test]
fn mock_bridge_compute_copy_map_and_fence() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let event_fired = Arc::new(AtomicBool::new(false));
    let event_flag = Arc::clone(&event_fired);
    let dev = create_device_with_event_signaler(
        Arc::clone(&host),
        Some(Arc::new(move |_| {
            event_flag.store(true, Ordering::SeqCst);
        })),
    );

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        // Queue, allocator, cmdlist, fence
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

        // Buffers: Upload, Default (device), Readback
        let mut upload_ptr: *mut c_void = std::ptr::null_mut();
        let mut default_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();

        let buf_desc = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let default_buf_desc =
            D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &upload_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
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
                &default_buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut default_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(256, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );
        let _ = buf_desc;

        // Default resource cannot be mapped
        let default_vt = &*(*(default_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut bad_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (default_vt.map)(default_ptr, 0, std::ptr::null(), &mut bad_map),
            E_INVALIDARG
        );
        assert_ne!((default_vt.get_gpu_virtual_address)(default_ptr), 0);

        // Persistently map Upload buffer (no Unmap before ExecuteCommandLists!)
        let upload_vt = &*(*(upload_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (upload_vt.map)(upload_ptr, 0, std::ptr::null(), &mut mapped_ptr),
            S_OK
        );
        let payload: [u32; 64] = std::array::from_fn(|i| (i as u32) * 3 + 7);
        std::ptr::copy_nonoverlapping(payload.as_ptr() as *const u8, mapped_ptr as *mut u8, 256);

        // Root signature + Compute PSO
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

        let nyxs = build_test_compute_nyxs();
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

        // Record compute + copy
        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        let b1 = [D3D12_RESOURCE_BARRIER::transition(
            default_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b1.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, default_ptr, 0, upload_ptr, 0, 256);

        let b2 = [D3D12_RESOURCE_BARRIER::transition(
            default_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b2.as_ptr());

        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        let consts = [0x10u32, 0x20u32];
        (cl_vt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, consts.as_ptr() as *const c_void, 0);
        let default_va = (default_vt.get_gpu_virtual_address)(default_ptr);
        (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, default_va);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, default_va);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        let b3 = [
            D3D12_RESOURCE_BARRIER::uav(default_ptr),
            D3D12_RESOURCE_BARRIER::transition(
                default_ptr,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ];
        (cl_vt.resource_barrier)(cl_ptr, 2, b3.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, default_ptr, 0, 256);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        // Submit + signal + wait
        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);

        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );
        assert!(event_fired.load(Ordering::SeqCst));
        assert_eq!((f_vt.get_completed_value)(fence_ptr), 1);

        // Readback matches Upload -> Default -> Readback copy
        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_ptr),
            S_OK
        );
        let mut got = [0u32; 64];
        std::ptr::copy_nonoverlapping(rb_ptr as *const u8, got.as_mut_ptr() as *mut u8, 256);
        assert_eq!(got, payload);
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());
        (upload_vt.unmap)(upload_ptr, 0, std::ptr::null());

        // CPU-side Fence::Signal
        assert_eq!((f_vt.signal)(fence_ptr, 42), S_OK);
        assert_eq!((f_vt.get_completed_value)(fence_ptr), 42);

        // Release all
        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(default_ptr);
        com_release(upload_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }
}

#[test]
fn mock_bridge_descriptors_graphics_pso_and_draw() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        // Heaps: CBV_SRV_UAV (shader-visible), SAMPLER, RTV, DSV
        let mut srv_heap: *mut c_void = std::ptr::null_mut();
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
                &mut srv_heap
            ),
            S_OK
        );

        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap
            ),
            S_OK
        );

        let mut dsv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut dsv_heap
            ),
            S_OK
        );

        let mut samp_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut samp_heap
            ),
            S_OK
        );

        let inc =
            (dvt.get_descriptor_handle_increment_size)(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        assert_eq!(inc, 32);

        let srv_vt = &*(*(srv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_vt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let dsv_vt = &*(*(dsv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;

        assert_ne!((srv_vt.get_gpu_handle)(srv_heap).ptr, 0);
        assert_eq!((rtv_vt.get_gpu_handle)(rtv_heap).ptr, 0);

        // Textures: RT + Depth + Buffer for VB/IB/CBV/SRV/UAV
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    64,
                    64,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                ),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex
            ),
            S_OK
        );
        let mut ds_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_D32_FLOAT,
                    64,
                    64,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                ),
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut ds_tex
            ),
            S_OK
        );
        let mut buf: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut buf
            ),
            S_OK
        );
        let buf_va = ((*(*(buf as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl)
            .get_gpu_virtual_address)(buf);

        // Create Views
        let rtv_h = (rtv_vt.get_cpu_handle)(rtv_heap);
        let dsv_h = (dsv_vt.get_cpu_handle)(dsv_heap);
        let srv_h0 = (srv_vt.get_cpu_handle)(srv_heap);
        let srv_h1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_h0.ptr + inc as usize,
        };
        let srv_h2 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_h0.ptr + 2 * inc as usize,
        };

        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_h);
        (dvt.create_depth_stencil_view)(dp, ds_tex, std::ptr::null(), dsv_h);
        (dvt.create_constant_buffer_view)(
            dp,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: buf_va,
                size_in_bytes: 256,
            },
            srv_h0,
        );
        (dvt.create_shader_resource_view)(
            dp,
            buf,
            &D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: 1,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 0,
                num_elements_or_mips: 64,
                structure_byte_stride: 0,
            },
            srv_h1,
        );
        (dvt.create_unordered_access_view)(
            dp,
            buf,
            std::ptr::null_mut(),
            &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: 1,
                first_element_or_mip: 0,
                num_elements_or_plane: 64,
                structure_byte_stride: 0,
            },
            srv_h2,
        );

        // Root signature + Graphics PSO
        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 3)],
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

        let spv = minimal_spirv_words();
        let input_elems = [D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr() as *const u8,
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }];
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output: Default::default(),
            ib_strip_cut_value: 0,
            cached_pso: Default::default(),
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spv.as_ptr() as *const c_void,
                byte_length: spv.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: spv.as_ptr() as *const c_void,
                byte_length: spv.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: input_elems.as_ptr(),
                num_elements: 1,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_UNKNOWN; 8],
            dsv_format: DXGI_FORMAT_D32_FLOAT,
            sample_desc: Default::default(),
            node_mask: 0,
            flags: 0,
        };
        pso_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr
            ),
            S_OK
        );

        // Command list: barriers, clear, OMSetRenderTargets, DrawInstanced, CopyTextureRegion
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
        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;

        let b_rt = [D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_rt.as_ptr());
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_h, 1, &dsv_h);
        let clear = [0.25f32, 0.5, 0.75, 1.0];
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_h, &clear, 0, std::ptr::null());
        (cl_vt.clear_depth_stencil_view)(cl_ptr, dsv_h, 1, 1.0, 0, 0, std::ptr::null());

        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        let gpu_start = (srv_vt.get_gpu_handle)(srv_heap);
        (cl_vt.set_graphics_root_descriptor_table)(cl_ptr, 0, gpu_start);
        (cl_vt.ia_set_vertex_buffers)(
            cl_ptr,
            0,
            1,
            &D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: buf_va,
                size_in_bytes: 256,
                stride_in_bytes: 12,
            },
        );
        (cl_vt.ia_set_index_buffer)(
            cl_ptr,
            &D3D12_INDEX_BUFFER_VIEW {
                buffer_location: buf_va + 256,
                size_in_bytes: 128,
                format: DXGI_FORMAT_R32_UINT,
            },
        );
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (cl_vt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);

        let b_copy = [D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_copy.as_ptr());
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(rt_tex, 0);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
            buf,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
        );
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        // Release
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(buf);
        com_release(ds_tex);
        com_release(rt_tex);
        com_release(samp_heap);
        com_release(dsv_heap);
        com_release(rtv_heap);
        com_release(srv_heap);
    }
}

#[test]
fn shader_cache_checks_stage_and_sampler_roundtrips() {
    use gantry_host_api::descriptor::{AddressMode, BorderColor, CompareOp, Filter, SamplerDesc};
    use gantry_host_api::pipeline::StaticSampler;
    use nyxia_d3d12::types::{D3D12_SAMPLER_DESC, d3d12_sampler_to_gantry};

    let nyxs = build_test_compute_nyxs();
    let cache = ShaderCache::new();
    assert!(cache.get_or_compile(&nyxs, ShaderStage::Compute).is_ok());
    // Same blob requested for a different stage must NOT hit the compute entry.
    assert!(cache.get_or_compile(&nyxs, ShaderStage::Vertex).is_err());

    let sd = D3D12_SAMPLER_DESC {
        filter: 0x80, // comparison, point
        address_u: 3, // Clamp
        address_v: 2, // Mirror
        address_w: 4, // Border
        mip_lod_bias: -0.5,
        max_anisotropy: 4,
        comparison_func: 4, // LessEqual
        border_color: [1.0, 1.0, 1.0, 1.0],
        min_lod: 0.0,
        max_lod: 8.0,
    };
    let gantry_sd = d3d12_sampler_to_gantry(&sd);
    assert_eq!(gantry_sd.filter, Filter::Nearest);
    assert_eq!(gantry_sd.address_u, AddressMode::Clamp);
    assert_eq!(gantry_sd.address_v, AddressMode::Mirror);
    assert_eq!(gantry_sd.address_w, AddressMode::Border);
    assert_eq!(gantry_sd.compare, Some(CompareOp::LessEqual));
    assert_eq!(gantry_sd.border_color, BorderColor::OpaqueWhite);

    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: vec![StaticSampler {
            shader_register: 2,
            register_space: 1,
            desc: SamplerDesc {
                filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                compare: Some(CompareOp::LessEqual),
                ..gantry_sd
            },
        }],
    };
    let encoded = nyrs.encode();
    let decoded = NyrsRootSignature::decode(&encoded).expect("decode NYRS");
    assert_eq!(decoded.static_samplers.len(), 1);
    assert_eq!(decoded.static_samplers[0].desc.filter, Filter::Nearest);
    assert_eq!(
        decoded.static_samplers[0].desc.address_u,
        AddressMode::Clamp
    );
    assert_eq!(
        decoded.static_samplers[0].desc.compare,
        Some(CompareOp::LessEqual)
    );
}

#[test]
fn direct_list_preserves_root_state_across_segment_switches_and_topology() {
    use nyxia_d3d12::types::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let nyrs = NyrsRootSignature {
            parameters: vec![RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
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

        let nyxs_cs = build_test_compute_nyxs();
        let mut cs_pso: *mut c_void = std::ptr::null_mut();
        // Need a compute RS with 2 descriptors for nyxs_cs? MockHost doesn't inspect SPIR-V!
        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs_cs.as_ptr() as *const c_void,
                byte_length: nyxs_cs.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &cs_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut cs_pso
            ),
            S_OK
        );

        let spv = minimal_spirv_words();
        let mut gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output: Default::default(),
            ib_strip_cut_value: 0,
            cached_pso: Default::default(),
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spv.as_ptr() as *const c_void,
                byte_length: spv.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: spv.as_ptr() as *const c_void,
                byte_length: spv.len(),
            },
            blend_state: Default::default(),
            sample_mask: u32::MAX,
            rasterizer_state: Default::default(),
            depth_stencil_state: Default::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC::default(),
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: 1,
            rtv_formats: [DXGI_FORMAT_UNKNOWN; 8],
            dsv_format: DXGI_FORMAT_UNKNOWN,
            sample_desc: Default::default(),
            node_mask: 0,
            flags: 0,
        };
        gfx_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut gfx_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_graphics_pipeline_state)(
                dp,
                &gfx_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut gfx_pso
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
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
            ),
            S_OK
        );
        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;

        // Create an RTV so `MockHost` has an active render pass for `DrawInstanced`.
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
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    16,
                    16,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                ),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex
            ),
            S_OK
        );
        let rtv_vt = &*(*(rtv_heap as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_h = (rtv_vt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_h);

        // Set graphics root & compute root BEFORE switching segments, then dispatch, then draw with TRIANGLESTRIP.
        let consts = [1u32, 2u32];
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_graphics_root_32bit_constants)(
            cl_ptr,
            0,
            2,
            consts.as_ptr() as *const c_void,
            0,
        );
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, consts.as_ptr() as *const c_void, 0);

        (cl_vt.set_pipeline_state)(cl_ptr, cs_pso);
        (cl_vt.dispatch)(cl_ptr, 1, 1, 1);

        (cl_vt.set_pipeline_state)(cl_ptr, gfx_pso);
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_h, 1, std::ptr::null());
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        (cl_vt.draw_instanced)(cl_ptr, 4, 1, 0, 0);

        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        com_release(rt_tex);
        com_release(rtv_heap);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(gfx_pso);
        com_release(cs_pso);
        com_release(rs_ptr);
    }
}

#[test]
fn d3d12_blob_serialize_root_sig_and_placed_fallback_on_mock() {
    use nyxia_d3d12::blob::ID3DBlob;
    use nyxia_d3d12::com::{E_NOTIMPL, IID_ID3DBLOB};
    use nyxia_d3d12::types::{
        D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_DESCRIPTOR_RANGE,
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_HEAP_DESC, D3D12_ROOT_CONSTANTS,
        D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_CBV,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_UNION,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        D3D12_SHADER_VISIBILITY_ALL, D3D12_STATIC_SAMPLER_DESC,
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
    };
    use nyxia_d3d12::{
        win64_d3d12_get_debug_interface, win64_d3d12_serialize_root_signature,
        win64_d3d12_serialize_versioned_root_signature,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(Arc::clone(&host));

    unsafe {
        // 1. D3D12GetDebugInterface returns E_NOINTERFACE cleanly
        let mut dbg_ptr: *mut c_void = 1usize as *mut c_void;
        assert_eq!(
            win64_d3d12_get_debug_interface(&IID_ID3D12DEVICE, &mut dbg_ptr),
            E_NOINTERFACE
        );
        assert!(dbg_ptr.is_null());

        // 2. D3D12SerializeRootSignature + ID3DBlob + CreateRootSignature
        let range = D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            num_descriptors: 1,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                u: D3D12_ROOT_PARAMETER_UNION {
                    constants: D3D12_ROOT_CONSTANTS {
                        shader_register: 0,
                        register_space: 0,
                        num_32bit_values: 4,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 1,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                        num_descriptor_ranges: 1,
                        p_descriptor_ranges: &range,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let static_sampler = D3D12_STATIC_SAMPLER_DESC {
            shader_register: 0,
            max_lod: f32::MAX,
            ..Default::default()
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: params.len() as u32,
            p_parameters: params.as_ptr(),
            num_static_samplers: 1,
            p_static_samplers: &static_sampler,
            flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut blob_ptr: *mut c_void = std::ptr::null_mut();
        let mut err_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob_ptr,
                &mut err_ptr
            ),
            S_OK
        );
        assert!(err_ptr.is_null());
        assert!(!blob_ptr.is_null());

        let blob_vt = &*(*(blob_ptr as *const ID3DBlob)).vtbl;
        let mut qi_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (blob_vt.unknown.query_interface)(blob_ptr, &IID_ID3DBLOB, &mut qi_blob),
            S_OK
        );
        com_release(qi_blob);

        let data_ptr = (blob_vt.get_buffer_pointer)(blob_ptr);
        let data_len = (blob_vt.get_buffer_size)(blob_ptr);
        assert!(data_len > 8);

        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                data_ptr,
                data_len,
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );
        com_release(rs_ptr);
        com_release(blob_ptr);

        // 3. Versioned root signature (V1_0 and V1_1)
        let v_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_0,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION { desc_1_0: rs_desc },
        };
        let mut v_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_versioned_root_signature(
                &v_desc,
                &mut v_blob,
                std::ptr::null_mut()
            ),
            S_OK
        );
        com_release(v_blob);

        let v11_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                desc_1_1: nyxia_d3d12::types::D3D12_ROOT_SIGNATURE_DESC1 {
                    num_parameters: 0,
                    p_parameters: std::ptr::null(),
                    num_static_samplers: 0,
                    p_static_samplers: std::ptr::null(),
                    flags: 0,
                },
            },
        };
        let mut v11_blob: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_serialize_versioned_root_signature(
                &v11_desc,
                &mut v11_blob,
                std::ptr::null_mut()
            ),
            S_OK
        );
        com_release(v11_blob);

        // 4. Placed resources on MockHost (placed_resources == false): CreateHeap -> E_NOTIMPL,
        // GetResourceAllocationInfo -> sensible fallback
        let heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 64 * 1024,
            properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            alignment: 0,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(
                dp,
                &heap_desc,
                &nyxia_d3d12::com::IID_ID3D12HEAP,
                &mut heap_ptr
            ),
            E_NOTIMPL
        );
        assert!(heap_ptr.is_null());

        let rt_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let mut alloc_info = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let alloc_ret = (dvt.get_resource_allocation_info)(
            dp,
            std::ptr::from_mut(&mut alloc_info).cast(),
            0,
            1,
            &rt_desc,
        );
        assert_eq!(alloc_ret, &raw mut alloc_info);
        assert!(alloc_info.size_in_bytes >= 64 * 64 * 4);
        assert!(alloc_info.alignment >= 64 * 1024);
    }
}

#[test]
fn get_copyable_footprints_computes_buffer_2d_and_3d_mips() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        // 1) 2D texture 100x50 RGBA8 with 2 mip levels
        let mut tex2d = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 100, 50, 0);
        tex2d.mip_levels = 2;
        let mut layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut num_rows = [0u32; 2];
        let mut row_sizes = [0u64; 2];
        let mut total_bytes = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &tex2d,
            0,
            2,
            0,
            layouts.as_mut_ptr(),
            num_rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total_bytes,
        );
        // Mip 0: 100*4 = 400 bytes -> row_pitch = 512, 50 rows
        assert_eq!(layouts[0].offset, 0);
        assert_eq!(layouts[0].width, 100);
        assert_eq!(layouts[0].height, 50);
        assert_eq!(layouts[0].depth, 1);
        assert_eq!(layouts[0].row_pitch, 512);
        assert_eq!(num_rows[0], 50);
        assert_eq!(row_sizes[0], 400);
        // Mip 1: offset aligned to 512 -> 512*50 = 25600 (already 512-aligned); 50*4 = 200 -> row_pitch = 256, 25 rows
        assert_eq!(layouts[1].offset, 25600);
        assert_eq!(layouts[1].width, 50);
        assert_eq!(layouts[1].height, 25);
        assert_eq!(layouts[1].row_pitch, 256);
        assert_eq!(num_rows[1], 25);
        assert_eq!(row_sizes[1], 200);
        assert_eq!(total_bytes, 25600 + 24 * 256 + 200);

        // 2) Buffer 300 bytes
        let buf = D3D12_RESOURCE_DESC::buffer(300, 0);
        let mut buf_layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut buf_rows = 0u32;
        let mut buf_row_size = 0u64;
        let mut buf_total = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &buf,
            0,
            1,
            64,
            &mut buf_layout,
            &mut buf_rows,
            &mut buf_row_size,
            &mut buf_total,
        );
        assert_eq!(buf_layout.offset, 64);
        assert_eq!(buf_layout.width, 300);
        assert_eq!(buf_layout.row_pitch, 512);
        assert_eq!(buf_rows, 1);
        assert_eq!(buf_row_size, 300);
        assert_eq!(buf_total, 300);

        // 3) MipLevels == 0 auto-computes max mips (16x16 -> 5 mips), and out-of-range subresource returns u64::MAX
        let mut auto_mip_tex =
            D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 16, 16, 0);
        auto_mip_tex.mip_levels = 0;
        let mut auto_layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut auto_total = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &auto_mip_tex,
            0,
            2,
            0,
            auto_layouts.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut auto_total,
        );
        assert_eq!(auto_layouts[0].width, 16);
        assert_eq!(auto_layouts[1].width, 8);
        assert_ne!(auto_total, u64::MAX);

        let mut oob_total = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &auto_mip_tex,
            5,
            1,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut oob_total,
        );
        assert_eq!(oob_total, u64::MAX);

        // 4) BC1 5x5 aligns footprint width/height to 8x8, and BC7_TYPELESS (97) is supported
        let mut bc1_tex = D3D12_RESOURCE_DESC::texture_2d(71 /* BC1_UNORM */, 5, 5, 0);
        bc1_tex.mip_levels = 1;
        let mut bc1_layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bc1_total = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &bc1_tex,
            0,
            1,
            0,
            &mut bc1_layout,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut bc1_total,
        );
        assert_eq!(bc1_layout.width, 8);
        assert_eq!(bc1_layout.height, 8);
        assert_eq!(bc1_total, 256 + 16);

        let mut bc7_typeless = D3D12_RESOURCE_DESC::texture_2d(97 /* BC7_TYPELESS */, 4, 4, 0);
        bc7_typeless.mip_levels = 1;
        let mut bc7_total = 0u64;
        (dvt.get_copyable_footprints)(
            dp,
            &bc7_typeless,
            0,
            1,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut bc7_total,
        );
        assert_eq!(bc7_total, 16);
    }
}

#[test]
fn check_feature_support_queries_and_validation() {
    use nyxia_d3d12::com::E_INVALIDARG;
    use nyxia_d3d12::types::{
        D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_2, D3D_ROOT_SIGNATURE_VERSION_1_1,
        D3D_SHADER_MODEL_6_6, D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_ARCHITECTURE1,
        D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_D3D12_OPTIONS5,
        D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_D3D12_OPTIONS12,
        D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE1,
        D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
        D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
        D3D12_FEATURE_DATA_D3D12_OPTIONS12, D3D12_FEATURE_DATA_FEATURE_LEVELS,
        D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT,
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_DATA_ROOT_SIGNATURE,
        D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_FEATURE_LEVELS,
        D3D12_FEATURE_FORMAT_SUPPORT, D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT,
        D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, D3D12_FEATURE_ROOT_SIGNATURE,
        D3D12_FEATURE_SHADER_MODEL, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
        D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device(host);
    let dp = dev.as_void_ptr();

    unsafe {
        let dvt = &*dev.vtbl;

        // Bad pointer / bad size -> E_INVALIDARG
        assert_eq!(
            (dvt.check_feature_support)(dp, D3D12_FEATURE_D3D12_OPTIONS, std::ptr::null_mut(), 60),
            E_INVALIDARG
        );
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        assert_eq!(
            (dvt.check_feature_support)(dp, D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), 4),
            E_INVALIDARG
        );

        // OPTIONS
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32
            ),
            S_OK
        );
        assert_eq!(opts.resource_binding_tier, 3);
        assert_eq!(opts.tiled_resources_tier, 0);
        assert_eq!(opts.resource_heap_tier, 2);
        assert_eq!(opts.conservative_rasterization_tier, 0);

        // ARCHITECTURE / ARCHITECTURE1
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_ARCHITECTURE,
                (&raw mut arch).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32
            ),
            S_OK
        );
        let mut arch1 = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_ARCHITECTURE1,
                (&raw mut arch1).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE1>() as u32
            ),
            S_OK
        );

        // FEATURE_LEVELS
        let levels = [D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_2, 0xd000];
        let mut fl = D3D12_FEATURE_DATA_FEATURE_LEVELS {
            num_feature_levels: levels.len() as u32,
            p_feature_levels_requested: levels.as_ptr(),
            max_supported_feature_level: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FEATURE_LEVELS,
                (&raw mut fl).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() as u32
            ),
            S_OK
        );
        assert_eq!(fl.max_supported_feature_level, D3D_FEATURE_LEVEL_12_2);

        // FORMAT_SUPPORT
        let mut fmt = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            format: DXGI_FORMAT_R32_UINT,
            support1: 0,
            support2: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut fmt).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32
            ),
            S_OK
        );
        assert_ne!(fmt.support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET, 0);
        assert_ne!(fmt.support2 & D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD, 0);

        // MULTISAMPLE_QUALITY_LEVELS
        let mut ms = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_count: 4,
            flags: 0,
            num_quality_levels: 0,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                (&raw mut ms).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS>() as u32
            ),
            S_OK
        );
        assert_eq!(ms.num_quality_levels, 1);

        // GPU_VIRTUAL_ADDRESS_SUPPORT
        let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT,
                (&raw mut va).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>() as u32
            ),
            S_OK
        );
        assert_eq!(va.max_gpu_virtual_address_bits_per_resource, 40);
        assert_eq!(va.max_gpu_virtual_address_bits_per_process, 48);

        // SHADER_MODEL
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            highest_shader_model: 0x68,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut sm).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32
            ),
            S_OK
        );
        assert_eq!(sm.highest_shader_model, D3D_SHADER_MODEL_6_6);

        // OPTIONS1
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut o1).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32
            ),
            S_OK
        );
        assert_eq!(o1.wave_ops, 0);
        assert_eq!(o1.wave_lane_count_min, 0);
        assert_eq!(o1.wave_lane_count_max, 0);
        assert_eq!(o1.int64_shader_ops, 0);

        // ROOT_SIGNATURE
        let mut rs = D3D12_FEATURE_DATA_ROOT_SIGNATURE {
            highest_version: 0x10,
        };
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_ROOT_SIGNATURE,
                (&raw mut rs).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_ROOT_SIGNATURE>() as u32
            ),
            S_OK
        );
        assert_eq!(rs.highest_version, D3D_ROOT_SIGNATURE_VERSION_1_1);

        // OPTIONS5 / OPTIONS7 / OPTIONS12
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut o5).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32
            ),
            S_OK
        );
        let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut o7).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32
            ),
            S_OK
        );
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        assert_eq!(
            (dvt.check_feature_support)(
                dp,
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o12).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32
            ),
            S_OK
        );
        assert_eq!(o12.enhanced_barriers_supported, 0);
        assert_eq!(o12.relaxed_format_casting_supported, 0);
    }
}

#[test]
fn d3d12_xbox_create_device_probe_create_and_validation() {
    use nyxia_d3d12::com::S_FALSE;
    use nyxia_d3d12::types::{D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS};
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    fn guid_bytes(guid: &GUID) -> [u8; 16] {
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

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let sink = Arc::new(FrameSink::new());
    let ctx = D3D12RuntimeContext::new(host, sink, None);
    let _guard = ctx.enter();

    let dev_iid = guid_bytes(&IID_ID3D12DEVICE);
    let unk_iid = guid_bytes(&IID_IUNKNOWN);
    let bogus_iid = [0xFFu8; 16];

    unsafe {
        // Null riid -> E_INVALIDARG and zeroes *ppv_device when non-null.
        let mut dev_ptr: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                &mut dev_ptr
            ),
            E_INVALIDARG
        );
        assert!(dev_ptr.is_null());

        // Probe mode (ppv_device == null) -> S_FALSE for supported IIDs, E_NOINTERFACE otherwise.
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &dev_iid,
                std::ptr::null_mut()
            ),
            S_FALSE
        );
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &unk_iid,
                std::ptr::null_mut()
            ),
            S_FALSE
        );
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &bogus_iid,
                std::ptr::null_mut()
            ),
            E_NOINTERFACE
        );

        // Live device creation with IID_ID3D12Device and non-null opaque params pointer.
        let opaque_params = [0u64; 4];
        let mut xbox_dev_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                opaque_params.as_ptr().cast(),
                &dev_iid,
                &mut xbox_dev_ptr
            ),
            S_OK
        );
        assert!(!xbox_dev_ptr.is_null());

        let dev = &*(xbox_dev_ptr as *const ID3D12Device);
        let dvt = &*dev.vtbl;
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        assert_eq!(
            (dvt.check_feature_support)(
                xbox_dev_ptr,
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
            ),
            S_OK
        );
        assert_eq!(opts.resource_binding_tier, 3);
        assert_eq!((dvt.unknown.release)(xbox_dev_ptr), 0);

        // Also accepts IID_IUnknown.
        let mut unk_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &unk_iid,
                &mut unk_ptr
            ),
            S_OK
        );
        assert!(!unk_ptr.is_null());
        let unk = &*(unk_ptr as *const ID3D12Device);
        assert_eq!(((*unk.vtbl).unknown.release)(unk_ptr), 0);
    }
}
