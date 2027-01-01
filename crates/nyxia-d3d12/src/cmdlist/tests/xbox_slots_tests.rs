use super::*;
use crate::cmdlist::draws::{XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS, convert_dispatch_dimensions};
use crate::cmdlist::xbox_slots::{
    DEFAULT_INLINE_UPLOAD_CHUNK_BYTES, MAX_INLINE_UPLOAD_ALIGNMENT, MAX_INLINE_UPLOAD_ALLOC_BYTES,
    xbox_cmdlist_ext_slot_70, xbox_cmdlist_ext_slot_75, xbox_cmdlist_ext_slot_80,
    xbox_cmdlist_ext_slot_85, xbox_cmdlist_ext_slot_86, xbox_cmdlist_ext_slot_101,
    xbox_cmdlist_ext_slot_126, xbox_cmdlist_ext_slot_142, xbox_cmdlist_ext_slot_148,
};
use crate::exports::{GuestAllocationOutcome, GuestResourceAllocator};
use crate::pipeline::{
    ComputeSpirvMeta, UnavailablePsoInfo, new_compute_pipeline, new_compute_pipeline_with_meta,
    new_unavailable_pipeline,
};
use crate::resource::{UploadTracker, new_resource};
use crate::root_sig::new_root_signature;
use crate::trace::{PsoTraceStage, snapshot_gpu_execution_milestones};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_COPY_LOCATION_UNION,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_SAMPLE_DESC,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension};

type OmSetDepthBoundsFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32, f32));
type DispatchXFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32, u32, u32));
type InlineUploadAllocFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64, u64) -> *mut u8);
type CopyTextureRegionXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_TEXTURE_COPY_LOCATION,
        u32,
        u32,
        u32,
        *const D3D12_TEXTURE_COPY_LOCATION,
        *const D3D12_BOX,
        u32,
    )
);
type CopyResourceXFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, u32));
type VoidHintFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize));

fn make_rgba8_texture(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    width: u32,
    height: u32,
    usage: TextureUsage,
    initial_state: ResourceState,
) -> (TextureId, ComPtr<crate::resource::ID3D12Resource>) {
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(width, height, Format::R8G8B8A8Unorm, usage)
                .starting_in(initial_state),
        )
        .expect("create rgba8 texture");
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: 0,
    };
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        0,
        MemoryClass::Device,
        0,
        tracker,
    );
    (tex_id, res)
}

fn make_buffer_resource(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
    heap_ty: u32,
) -> (BufferId, ComPtr<crate::resource::ID3D12Resource>) {
    let buf_id = host
        .create_buffer(&BufferDesc::new(size, usage).in_memory(memory))
        .expect("create buffer");
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Buffer(buf_id),
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: heap_ty,
            ..Default::default()
        },
        0,
        memory,
        0,
        tracker,
    );
    (buf_id, res)
}

#[test]
fn xbox_slot_85_copy_texture_region_x_executes_tex_and_buf_copies_and_handles_nulls() {
    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify Xbox vtable slot 85 (offset 0x2a8) routes to `xbox_cmdlist_ext_slot_85`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot85_raw = unsafe { *vtbl_words.add(85) };
    assert_eq!(slot85_raw, xbox_cmdlist_ext_slot_85 as *const () as usize);
    let slot85: CopyTextureRegionXFn = unsafe { std::mem::transmute(slot85_raw) };

    // 1. Texture-to-texture copy through HostGpu, ignoring non-zero trailing `flags`.
    let (src_tex_id, src_tex) = make_rgba8_texture(
        &dyn_host,
        &tracker,
        4,
        4,
        TextureUsage {
            copy_source: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopySource,
    );
    let (dst_tex_id, dst_tex) = make_rgba8_texture(
        &dyn_host,
        &tracker,
        4,
        4,
        TextureUsage {
            copy_dest: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopyDest,
    );
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: dst_tex.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: src_tex.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    let src_box = D3D12_BOX {
        left: 1,
        top: 1,
        front: 0,
        right: 3,
        bottom: 3,
        back: 1,
    };
    unsafe {
        slot85(cl_ptr, &dst_loc, 1, 2, 0, &src_loc, &src_box, 0xDEAD_BEEF);
    }
    let tex_copies = host.captured_texture_copies.lock().unwrap().clone();
    assert_eq!(tex_copies.len(), 1);
    assert_eq!(tex_copies[0].src.texture, src_tex_id);
    assert_eq!(tex_copies[0].dst.texture, dst_tex_id);
    assert_eq!(tex_copies[0].src.offset, Offset3::new(1, 1, 0));
    assert_eq!(tex_copies[0].dst.offset, Offset3::new(1, 2, 0));
    assert_eq!(tex_copies[0].extent, Extent3::new(2, 2, 1));

    // 2. Buffer-to-texture copy through HostGpu, ignoring non-zero trailing `flags`.
    let buf_size = 512u64;
    let (upload_buf_id, upload_buf) = make_buffer_resource(
        &dyn_host,
        &tracker,
        buf_size,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
        D3D12_HEAP_TYPE_UPLOAD,
    );
    let row0 = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let row1 = [0x99u8, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01];
    {
        let mut mapped = dyn_host.map_buffer(upload_buf_id, 0, buf_size).unwrap();
        mapped.write(0, &row0).unwrap();
        mapped.write(256, &row1).unwrap();
        dyn_host.unmap_buffer(mapped);
    }
    let buf_src_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: upload_buf.as_void_ptr(),
        ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 2,
                height: 2,
                depth: 1,
                row_pitch: 256,
            },
        },
    };
    unsafe {
        slot85(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &buf_src_loc,
            std::ptr::null(),
            0x1234_5678,
        );
    }
    let buf_copies = host.captured_copies.lock().unwrap().clone();
    assert_eq!(buf_copies.len(), 1);
    assert_eq!(buf_copies[0].0.buffer, upload_buf_id);
    assert_eq!(buf_copies[0].0.texture.texture, dst_tex_id);
    assert_eq!(buf_copies[0].0.row_pitch, 256);
    assert_eq!(buf_copies[0].0.extent, Extent3::new(2, 2, 1));
    assert_eq!(&buf_copies[0].1[..8], &row0);
    assert_eq!(&buf_copies[0].1[256..264], &row1);

    // 3. Null and unregistered pointers are rejected safely without faulting or mutating state.
    let null_res_loc = D3D12_TEXTURE_COPY_LOCATION {
        resource: std::ptr::null_mut(),
        ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3D12_TEXTURE_COPY_LOCATION_UNION {
            subresource_index: 0,
        },
    };
    unsafe {
        slot85(
            std::ptr::null_mut(),
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
            0,
        );
        slot85(
            0xDEAD_BEEFusize as *mut c_void,
            &dst_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
            0,
        );
        slot85(
            cl_ptr,
            std::ptr::null(),
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
            1,
        );
        slot85(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
            2,
        );
        slot85(
            cl_ptr,
            &null_res_loc,
            0,
            0,
            0,
            &src_loc,
            std::ptr::null(),
            3,
        );
        slot85(
            cl_ptr,
            &dst_loc,
            0,
            0,
            0,
            &null_res_loc,
            std::ptr::null(),
            4,
        );
    }
    assert_eq!(host.captured_texture_copies.lock().unwrap().len(), 1);
    assert_eq!(host.captured_copies.lock().unwrap().len(), 1);
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn xbox_slot_86_copy_resource_x_executes_copies_and_ignores_flags() {
    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify Xbox vtable slot 86 (offset 0x2b0) routes to `xbox_cmdlist_ext_slot_86`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot86_raw = unsafe { *vtbl_words.add(86) };
    assert_eq!(slot86_raw, xbox_cmdlist_ext_slot_86 as *const () as usize);
    let slot86: CopyResourceXFn = unsafe { std::mem::transmute(slot86_raw) };

    // Texture-to-texture CopyResourceX with non-zero flags.
    let (src_tex_id, src_tex) = make_rgba8_texture(
        &dyn_host,
        &tracker,
        4,
        4,
        TextureUsage {
            copy_source: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopySource,
    );
    let (dst_tex_id, dst_tex) = make_rgba8_texture(
        &dyn_host,
        &tracker,
        4,
        4,
        TextureUsage {
            copy_dest: true,
            ..TextureUsage::NONE
        },
        ResourceState::CopyDest,
    );
    unsafe {
        slot86(
            cl_ptr,
            dst_tex.as_void_ptr(),
            src_tex.as_void_ptr(),
            0xCAFE_BABE,
        );
    }
    let tex_copies = host.captured_texture_copies.lock().unwrap().clone();
    assert_eq!(tex_copies.len(), 1);
    assert_eq!(tex_copies[0].src.texture, src_tex_id);
    assert_eq!(tex_copies[0].dst.texture, dst_tex_id);
    assert_eq!(tex_copies[0].extent, Extent3::new(4, 4, 1));

    // Buffer-to-buffer CopyResourceX with non-zero flags.
    let (src_buf_id, src_buf) = make_buffer_resource(
        &dyn_host,
        &tracker,
        256,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Upload,
        D3D12_HEAP_TYPE_UPLOAD,
    );
    let (dst_buf_id, dst_buf) = make_buffer_resource(
        &dyn_host,
        &tracker,
        256,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::NONE
        },
        MemoryClass::Device,
        D3D12_HEAP_TYPE_DEFAULT,
    );
    unsafe {
        slot86(
            cl_ptr,
            dst_buf.as_void_ptr(),
            src_buf.as_void_ptr(),
            u32::MAX,
        );
    }
    let buf_copies = host.captured_buffer_copies.lock().unwrap().clone();
    assert_eq!(buf_copies.len(), 1);
    assert_eq!(buf_copies[0].src.buffer, src_buf_id);
    assert_eq!(buf_copies[0].dst().buffer, dst_buf_id);
    assert_eq!(buf_copies[0].src.size, 256);

    // Null / unregistered safety.
    unsafe {
        slot86(
            std::ptr::null_mut(),
            dst_tex.as_void_ptr(),
            src_tex.as_void_ptr(),
            0,
        );
        slot86(
            0xDEAD_BEEFusize as *mut c_void,
            dst_tex.as_void_ptr(),
            src_tex.as_void_ptr(),
            0,
        );
        slot86(cl_ptr, std::ptr::null_mut(), src_tex.as_void_ptr(), 1);
        slot86(cl_ptr, dst_tex.as_void_ptr(), std::ptr::null_mut(), 2);
    }
    assert_eq!(host.captured_texture_copies.lock().unwrap().len(), 1);
    assert_eq!(host.captured_buffer_copies.lock().unwrap().len(), 1);
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn xbox_slot_70_om_set_depth_bounds_validates_forwards_persists_replays_and_clears() {
    let host = Arc::new(ReplayTestHost::new().with_dynamic_om_features());
    let dyn_host: Arc<dyn HostGpu> = host.clone();

    // Start on a Compute list to verify persistence across Compute -> Graphics segment switch.
    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        std::ptr::null_mut(),
    )
    .expect("xbox compute cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify Xbox vtable slot 70 (offset 0x230) routes to `xbox_cmdlist_ext_slot_70`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot70_raw = unsafe { *vtbl_words.add(70) };
    assert_eq!(slot70_raw, xbox_cmdlist_ext_slot_70 as *const () as usize);
    let slot70: OmSetDepthBoundsFn = unsafe { std::mem::transmute(slot70_raw) };

    // Valid call on Compute segment: persists in Recording, does not call host yet.
    unsafe {
        slot70(cl_ptr, 0.25, 0.75);
    }
    assert!(host.captured_depth_bounds.lock().unwrap().is_empty());

    let gfx_cmd = {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, Some((0.25, 0.75)));
        rec.ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics segment")
    };
    assert_eq!(
        *host.captured_depth_bounds.lock().unwrap(),
        vec![(gfx_cmd, 0.25, 0.75)]
    );

    // Direct valid calls on active Graphics segment forward immediately (including equal bounds).
    unsafe {
        slot70(cl_ptr, 0.1, 0.9);
        slot70(cl_ptr, 0.5, 0.5);
    }
    assert_eq!(
        *host.captured_depth_bounds.lock().unwrap(),
        vec![
            (gfx_cmd, 0.25, 0.75),
            (gfx_cmd, 0.1, 0.9),
            (gfx_cmd, 0.5, 0.5),
        ]
    );

    // Non-NaN out-of-range inputs (including infinities) and null/unregistered `this`
    // are ignored cleanly without mutating state, calling host, or latching `last_error`.
    let before_invalid = host.captured_depth_bounds.lock().unwrap().len();
    unsafe {
        slot70(std::ptr::null_mut(), 0.0, 1.0);
        slot70(0xDEAD_BEEFusize as *mut c_void, 0.0, 1.0);
        slot70(cl_ptr, -0.01, 0.5);
        slot70(cl_ptr, 0.0, 1.01);
        slot70(cl_ptr, f32::NEG_INFINITY, 1.0);
        slot70(cl_ptr, 0.0, f32::INFINITY);
    }
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().len(),
        before_invalid
    );
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, Some((0.5, 0.5)));
        assert!(rec.last_error.is_none());
    }

    // Opening a render pass on the Graphics segment replays the persisted depth bounds.
    let rt = dyn_host
        .create_texture(
            &TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(ResourceState::RenderTarget),
        )
        .expect("rt");
    let rtv = dyn_host
        .create_texture_view(&TextureViewDesc {
            texture: rt,
            dimension: TextureViewDimension::D2,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.bound_rtvs.push(rtv);
        let pass_cmd = rec.ensure_pass_open(&*dyn_host).expect("pass open");
        assert_eq!(pass_cmd, gfx_cmd);
    }
    assert_eq!(
        *host.captured_depth_bounds.lock().unwrap(),
        vec![
            (gfx_cmd, 0.25, 0.75),
            (gfx_cmd, 0.1, 0.9),
            (gfx_cmd, 0.5, 0.5),
            (gfx_cmd, 0.5, 0.5),
        ]
    );

    // Close succeeds (no latched errors), and calls while closed are no-ops.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    let count_at_close = host.captured_depth_bounds.lock().unwrap().len();
    unsafe {
        slot70(cl_ptr, 0.0, 1.0);
    }
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().len(),
        count_at_close
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().depth_bounds,
        Some((0.5, 0.5))
    );

    // Closed resubmission materialization replays `ReplayOp::SetDepthBounds`.
    let replayed = cl
        .state
        .materialize_replay_segments()
        .expect("materialize replay segments");
    assert_eq!(replayed.len(), 1);
    let replay_cmd = replayed[0];
    let replayed_bounds: Vec<(f32, f32)> = host
        .captured_depth_bounds
        .lock()
        .unwrap()
        .iter()
        .filter(|(cmd, _, _)| *cmd == replay_cmd)
        .map(|(_, min, max)| (*min, *max))
        .collect();
    assert_eq!(
        replayed_bounds,
        vec![(0.25, 0.75), (0.1, 0.9), (0.5, 0.5), (0.5, 0.5)]
    );
    for id in replayed {
        dyn_host.destroy_command_list(id);
    }

    // Reset clears persisted depth bounds so subsequent Graphics segments do not replay stale bounds.
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, None);
        let gfx_after_reset = rec
            .ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics after reset");
        assert!(!host.ops_for(gfx_after_reset).contains(&"set_depth_bounds"));
    }

    // ClearState also clears persisted depth bounds.
    unsafe {
        slot70(cl_ptr, 0.2, 0.8);
        cmd_clear_state(cl_ptr, std::ptr::null_mut());
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, None);
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Compute);
        let gfx_after_clear = rec
            .ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics after clear");
        assert!(!host.ops_for(gfx_after_clear).contains(&"set_depth_bounds"));
    }
}

#[test]
fn xbox_slot_70_om_set_depth_bounds_converts_nan_to_zero_and_clears_inverted_ranges() {
    let host = Arc::new(ReplayTestHost::new().with_dynamic_om_features());
    let dyn_host: Arc<dyn HostGpu> = host.clone();

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot70: OmSetDepthBoundsFn = unsafe { std::mem::transmute(*vtbl_words.add(70)) };
    let gfx_cmd = cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .unwrap()
        .id
        .expect("segment id");

    // 1. D3D12 NaN-to-0 conversion replaces any prior restrictive range, forwards, and replays.
    unsafe {
        slot70(cl_ptr, 0.4, 0.6);
        slot70(cl_ptr, f32::NAN, 1.0);
        slot70(cl_ptr, f32::NAN, f32::NAN);
        slot70(cl_ptr, 0.0, f32::NAN);
    }
    assert_eq!(
        *host.captured_depth_bounds.lock().unwrap(),
        vec![
            (gfx_cmd, 0.4, 0.6),
            (gfx_cmd, 0.0, 1.0),
            (gfx_cmd, 0.0, 0.0),
            (gfx_cmd, 0.0, 0.0),
        ]
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().depth_bounds,
        Some((0.0, 0.0))
    );

    // NaN paired with an out-of-range finite bound (`(NaN, 1.5)` -> `(0.0, 1.5)`) is ignored
    // without mutating persisted state or calling the host.
    let count_before_oob = host.captured_depth_bounds.lock().unwrap().len();
    unsafe {
        slot70(cl_ptr, f32::NAN, 1.5);
    }
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().len(),
        count_before_oob
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().depth_bounds,
        Some((0.0, 0.0))
    );

    // Converted NaN range `(0.0, 0.0)` persists and replays across Compute -> Graphics switches.
    let gfx_cmd2 = {
        let mut rec = cl.state.recording.lock().unwrap();
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Compute);
        rec.ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics segment 2")
    };
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().last().copied(),
        Some((gfx_cmd2, 0.0, 0.0))
    );

    // 2. Inverted post-conversion ranges (`(0.8, 0.2)` and `(0.5, NaN)` -> `(0.5, 0.0)`) clear
    // stale persisted bounds rather than retaining them, without calling host or latching errors.
    unsafe {
        slot70(cl_ptr, 0.2, 0.8);
    }
    let count_before_inverted = host.captured_depth_bounds.lock().unwrap().len();
    unsafe {
        slot70(cl_ptr, 0.8, 0.2);
    }
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().len(),
        count_before_inverted
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, None);
        assert!(rec.last_error.is_none());
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Compute);
        let gfx_cmd3 = rec
            .ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics segment 3");
        assert!(!host.ops_for(gfx_cmd3).contains(&"set_depth_bounds"));
    }

    // `(min > 0, NaN)` converts to inverted `(min, 0.0)` and likewise clears stale bounds.
    unsafe {
        slot70(cl_ptr, 0.3, 0.7);
    }
    let count_before_min_nan = host.captured_depth_bounds.lock().unwrap().len();
    unsafe {
        slot70(cl_ptr, 0.5, f32::NAN);
    }
    assert_eq!(
        host.captured_depth_bounds.lock().unwrap().len(),
        count_before_min_nan
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.depth_bounds, None);
        assert!(rec.last_error.is_none());
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Compute);
        let gfx_cmd4 = rec
            .ensure_segment_kind(&*dyn_host, CommandListKind::Graphics)
            .expect("graphics segment 4");
        assert!(!host.ops_for(gfx_cmd4).contains(&"set_depth_bounds"));
    }
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn xbox_slot_70_om_set_depth_bounds_is_noop_when_feature_disabled() {
    let host = Arc::new(ReplayTestHost::new().with_depth_bounds_feature(false));
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    assert!(!dyn_host.features().depth_bounds);

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot70: OmSetDepthBoundsFn = unsafe { std::mem::transmute(*vtbl_words.add(70)) };

    unsafe {
        slot70(cl_ptr, 0.25, 0.75);
    }
    {
        let mut rec = cl.state.recording.lock().unwrap();
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Compute);
        let _ = rec.ensure_segment_kind(&*dyn_host, CommandListKind::Graphics);
    }
    assert!(host.captured_depth_bounds.lock().unwrap().is_empty());
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn xbox_state_hint_slots_75_101_126_142_execute_safely_and_increment_counters() {
    let host: Arc<dyn HostGpu> = Arc::new(ReplayTestHost::new());
    let cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };

    let expected: [(u32, usize); 4] = [
        (75, xbox_cmdlist_ext_slot_75 as *const () as usize),
        (101, xbox_cmdlist_ext_slot_101 as *const () as usize),
        (126, xbox_cmdlist_ext_slot_126 as *const () as usize),
        (142, xbox_cmdlist_ext_slot_142 as *const () as usize),
    ];

    let count_for = |slot: u32| -> u64 {
        snapshot_xbox_cmdlist_ext_slot_stats()
            .into_iter()
            .find(|s| s.slot == slot)
            .map_or(0, |s| s.calls)
    };
    let before: Vec<(u32, u64)> = expected.iter().map(|&(s, _)| (s, count_for(s))).collect();

    for &(slot, expected_fn) in &expected {
        let raw = unsafe { *vtbl_words.add(slot as usize) };
        assert_eq!(
            raw, expected_fn,
            "Xbox vtable slot {slot} must match hint handler"
        );
        let f: VoidHintFn = unsafe { std::mem::transmute(raw) };
        for this in [
            cl_ptr,
            std::ptr::null_mut(),
            0xDEAD_BEEFusize as *mut c_void,
        ] {
            unsafe {
                f(this, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF);
            }
        }
    }

    for (slot, before_count) in before {
        let after_count = count_for(slot);
        assert!(
            after_count >= before_count + 3,
            "state hint slot {slot} counter must advance by at least 3 (before={before_count}, after={after_count})"
        );
    }
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn xbox_slot_80_dispatch_x_routes_dispatch_honors_unavailable_pso_and_ignores_flags() {
    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify Xbox vtable slot 80 (offset 0x280) routes to `xbox_cmdlist_ext_slot_80`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot80_raw = unsafe { *vtbl_words.add(80) };
    assert_eq!(slot80_raw, xbox_cmdlist_ext_slot_80 as *const () as usize);
    let slot80: DispatchXFn = unsafe { std::mem::transmute(slot80_raw) };

    let slot80_discovery_before = snapshot_xbox_cmdlist_ext_slot_stats()
        .into_iter()
        .find(|s| s.slot == 80)
        .map_or(0, |s| s.calls);

    // Null and unregistered `this` are safe no-ops.
    unsafe {
        slot80(std::ptr::null_mut(), 1, 1, 1, 0);
        slot80(0xDEAD_BEEFusize as *mut c_void, 2, 3, 4, 0xFFFF_FFFF);
    }

    // Real compute pipeline + root CBV: DispatchX switches to compute, flushes roots, and dispatches.
    let rs_params = [RootParameter::Cbv {
        shader_register: 0,
        register_space: 0,
    }];
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&rs_params))
        .expect("root sig");
    let rs_com = new_root_signature(
        Arc::clone(&dyn_host),
        rs_id,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
        Vec::new(),
    );
    let cs_id = dyn_host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pso");
    let pso_com = new_compute_pipeline(Arc::clone(&dyn_host), cs_id);

    let slot148: InlineUploadAllocFn = unsafe { std::mem::transmute(*vtbl_words.add(148)) };
    let cbv_ptr = unsafe { slot148(cl_ptr, 64, 256) };
    assert!(!cbv_ptr.is_null());
    assert_eq!(cbv_ptr as usize % 256, 0);

    unsafe {
        super::roots::cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, cbv_ptr as u64);
        slot80(cl_ptr, 4, 2, 1, 0xCAFE_BABE);
    }

    let compute_cmd = cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .expect("compute segment")
        .id
        .expect("segment id");
    let ops = host.ops_for(compute_cmd);
    assert!(ops.contains(&"set_root_descriptor"));
    assert_eq!(ops.iter().filter(|&&op| op == "dispatch").count(), 1);
    let root_descs = host.root_descriptor_calls.lock().unwrap().clone();
    assert_eq!(root_descs.len(), 1);
    assert_eq!(root_descs[0].parameter, 0);
    assert_eq!(root_descs[0].address % 4, 0);

    // Unavailable compute PSO skips cleanly without recording another host dispatch or latching error.
    let unavail = new_unavailable_pipeline(
        Arc::clone(&dyn_host),
        UnavailablePsoInfo {
            ordinal: Some(7),
            stage: PsoTraceStage::Compute,
            reason: "synthetic_unavailable",
        },
    );
    unsafe {
        cmd_set_pipeline_state(cl_ptr, unavail.as_void_ptr());
        slot80(cl_ptr, 8, 4, 2, 0x1234_5678);
    }
    assert_eq!(
        host.ops_for(compute_cmd)
            .iter()
            .filter(|&&op| op == "dispatch")
            .count(),
        1
    );
    assert!(cl.state.last_recorded_error_op().is_none());

    // Close succeeds and subsequent DispatchX on closed list is rejected without dispatching.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    unsafe {
        slot80(cl_ptr, 1, 1, 1, 0);
    }
    assert_eq!(
        host.ops_for(compute_cmd)
            .iter()
            .filter(|&&op| op == "dispatch")
            .count(),
        1
    );

    // Closed resubmission materialization replays Dispatch from DispatchX.
    let replayed = cl
        .state
        .materialize_replay_segments()
        .expect("materialize replay segments");
    assert_eq!(replayed.len(), 1);
    assert!(host.ops_for(replayed[0]).contains(&"dispatch"));
    for id in replayed {
        dyn_host.destroy_command_list(id);
    }

    // Slot 80 is no longer counted in discovery stats.
    let slot80_discovery_after = snapshot_xbox_cmdlist_ext_slot_stats()
        .into_iter()
        .find(|s| s.slot == 80)
        .map_or(0, |s| s.calls);
    assert_eq!(slot80_discovery_after, slot80_discovery_before);
}

#[test]
fn xbox_slot_148_inline_upload_validates_aligns_grows_zeros_and_cleans_up() {
    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    // Verify Xbox vtable slot 148 (offset 0x4a0) routes to `xbox_cmdlist_ext_slot_148`.
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot148_raw = unsafe { *vtbl_words.add(148) };
    assert_eq!(slot148_raw, xbox_cmdlist_ext_slot_148 as *const () as usize);
    let slot148: InlineUploadAllocFn = unsafe { std::mem::transmute(slot148_raw) };

    let slot148_discovery_before = snapshot_xbox_cmdlist_ext_slot_stats()
        .into_iter()
        .find(|s| s.slot == 148)
        .map_or(0, |s| s.calls);

    // Invalid inputs return null and create zero host buffers.
    unsafe {
        assert!(slot148(std::ptr::null_mut(), 64, 16).is_null());
        assert!(slot148(0xDEAD_BEEFusize as *mut c_void, 64, 16).is_null());
        assert!(slot148(cl_ptr, 0, 16).is_null());
        assert!(slot148(cl_ptr, MAX_INLINE_UPLOAD_ALLOC_BYTES + 1, 16).is_null());
        assert!(slot148(cl_ptr, u64::MAX, 16).is_null());
        assert!(slot148(cl_ptr, 64, 3).is_null());
        assert!(slot148(cl_ptr, 64, 5).is_null());
        assert!(slot148(cl_ptr, 64, 24).is_null());
        assert!(slot148(cl_ptr, 64, MAX_INLINE_UPLOAD_ALIGNMENT * 2).is_null());
        assert!(slot148(cl_ptr, 64, u64::MAX).is_null());
    }
    assert_eq!(host.created_buffers.load(Ordering::Relaxed), 0);

    // Alignment matrix: 0 (->16), 1 (->4), 2 (->4), 4, 16, 256, 4096, 65536.
    let cases: [(u64, u64, usize); 8] = [
        (32, 0, 16),
        (13, 1, 4),
        (17, 2, 4),
        (20, 4, 4),
        (48, 16, 16),
        (128, 256, 256),
        (512, 4096, 4096),
        (1024, 65536, 65536),
    ];
    let mut allocs: Vec<(*mut u8, usize, u8)> = Vec::new();
    for (idx, &(sz, req_align, min_align)) in cases.iter().enumerate() {
        let ptr = unsafe { slot148(cl_ptr, sz, req_align) };
        assert!(
            !ptr.is_null(),
            "slot 148 alloc failed for size={sz}, align={req_align}"
        );
        assert_eq!(
            (ptr as usize) % min_align,
            0,
            "pointer {:p} not aligned to {min_align} (req={req_align})",
            ptr
        );
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz as usize) };
        assert!(
            slice.iter().all(|&b| b == 0),
            "slice must be zero-initialized on return"
        );
        let tag = 0xA0u8.wrapping_add(idx as u8);
        slice.fill(tag);
        assert!(
            buffer_addrs.resolve_covering(ptr as u64, 256).is_some(),
            "returned pointer must resolve with >= 256 B covering span in BufferAddressRegistry"
        );
        allocs.push((ptr, sz as usize, tag));
    }

    // Dedicated oversized block (> 256 KiB default chunk) grows cleanly without disturbing prior slices.
    let big_size = DEFAULT_INLINE_UPLOAD_CHUNK_BYTES + 4096;
    let big_ptr = unsafe { slot148(cl_ptr, big_size, 256) };
    assert!(!big_ptr.is_null());
    assert_eq!((big_ptr as usize) % 256, 0);
    assert!(
        buffer_addrs
            .resolve_covering(big_ptr as u64, big_size)
            .is_some()
    );
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .inline_upload_blocks
            .len()
            >= 2
    );
    for &(ptr, sz, tag) in &allocs {
        let slice = unsafe { std::slice::from_raw_parts(ptr, sz) };
        assert!(slice.iter().all(|&b| b == tag));
    }

    // ClearState preserves inline upload blocks so already-recorded commands stay valid.
    unsafe { cmd_clear_state(cl_ptr, std::ptr::null_mut()) };
    assert!(
        !cl.state
            .recording
            .lock()
            .unwrap()
            .inline_upload_blocks
            .is_empty(),
        "ClearState must keep inline_upload_blocks alive"
    );
    assert!(buffer_addrs.resolve(allocs[0].0 as u64).is_some());

    // Close flushes HostUploadFallback contents into the host Upload buffer and rejects new allocs.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    assert!(unsafe { slot148(cl_ptr, 64, 16) }.is_null());

    // Read back the first slice directly from the MockHost Upload buffer after Close().
    let (buf_id, offset, _) = buffer_addrs
        .resolve(allocs[0].0 as u64)
        .expect("resolved after Close");
    let mut mapped = dyn_host
        .map_buffer(buf_id, offset, allocs[0].1 as u64)
        .expect("map host buffer");
    let mut readback = vec![0u8; allocs[0].1];
    mapped.read(0, &mut readback).expect("read back");
    dyn_host.unmap_buffer(mapped);
    assert!(
        readback.iter().all(|&b| b == allocs[0].2),
        "Close() must flush standalone HostUploadFallback bytes into the host Upload buffer"
    );

    // Reset removes BufferAddressRegistry entries and destroys all host buffers cleanly.
    let created_before_reset = host.created_buffers.load(Ordering::Relaxed);
    assert!(created_before_reset >= 2);
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .inline_upload_blocks
            .is_empty()
    );
    assert!(buffer_addrs.resolve(allocs[0].0 as u64).is_none());
    assert!(buffer_addrs.resolve(big_ptr as u64).is_none());
    assert_eq!(
        host.destroyed_buffers.load(Ordering::Relaxed),
        created_before_reset
    );

    // Slot 148 is no longer counted in discovery stats.
    let slot148_discovery_after = snapshot_xbox_cmdlist_ext_slot_stats()
        .into_iter()
        .find(|s| s.slot == 148)
        .map_or(0, |s| s.calls);
    assert_eq!(slot148_discovery_after, slot148_discovery_before);
}

#[test]
fn xbox_slot_148_guest_allocator_misaligned_dirty_imported_and_fail_closed_lifecycle() {
    struct DirtyMisalignedGuestAllocator {
        mode: AtomicUsize, // 0 = Allocated(dirty +16B misaligned), 1 = Failed, 2 = Skipped
        live: Mutex<HashMap<usize, (Vec<u8>, u64)>>,
        alloc_calls: AtomicUsize,
        free_calls: AtomicUsize,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    impl GuestResourceAllocator for DirtyMisalignedGuestAllocator {
        fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
            self.alloc_calls.fetch_add(1, Ordering::Relaxed);
            match self.mode.load(Ordering::Acquire) {
                1 => GuestAllocationOutcome::Failed,
                2 => GuestAllocationOutcome::Skipped,
                _ => {
                    // Fill with non-zero 0xA5 and offset by +16 to prove slot 148 realigns AND zeros.
                    let mut buf = vec![0xA5u8; size + 32];
                    let raw_addr = (buf.as_mut_ptr() as usize) + 16;
                    self.live
                        .lock()
                        .unwrap()
                        .insert(raw_addr, (buf, attributes));
                    GuestAllocationOutcome::Allocated(raw_addr)
                }
            }
        }

        fn free(&self, address: usize, attributes: u64) {
            self.free_calls.fetch_add(1, Ordering::Relaxed);
            self.events.lock().unwrap().push("guest_free");
            let removed = self
                .live
                .lock()
                .unwrap()
                .remove(&address)
                .expect("free must match exact allocated raw_addr");
            assert_eq!(
                removed.1, attributes,
                "free must pass exact matching attributes"
            );
        }
    }

    // 1. Imported zero-copy path: guest allocator returns dirty misaligned backing, slot 148 aligns
    //    for import_align=4096, zeros slice, imports zero-copy, and Reset destroys buffer BEFORE free.
    let host = Arc::new(ReplayTestHost::new());
    *host.import_align.lock().unwrap() = Some(4096);
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let uma = Arc::new(UmaAutoImporter::new(
        Arc::clone(&dyn_host),
        Arc::clone(&buffer_addrs),
        None,
        None,
        true,
    ));
    let allocator = Arc::new(DirtyMisalignedGuestAllocator {
        mode: AtomicUsize::new(0),
        live: Mutex::new(HashMap::new()),
        alloc_calls: AtomicUsize::new(0),
        free_calls: AtomicUsize::new(0),
        events: Arc::new(Mutex::new(Vec::new())),
    });
    let cl = new_xbox_command_list_with_uma_and_allocator(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        Some(Arc::clone(&uma)),
        Some(allocator.clone()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot148: InlineUploadAllocFn = unsafe { std::mem::transmute(*vtbl_words.add(148)) };

    let ptr = unsafe { slot148(cl_ptr, 128, 256) };
    assert!(!ptr.is_null());
    assert_eq!((ptr as usize) % 4096, 0);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 1);
    assert_eq!(allocator.alloc_calls.load(Ordering::Relaxed), 1);
    let slice = unsafe { std::slice::from_raw_parts(ptr, 128) };
    assert!(
        slice.iter().all(|&b| b == 0),
        "dirty guest allocation must be zeroed across [ptr..ptr+size)"
    );

    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert_eq!(allocator.free_calls.load(Ordering::Relaxed), 1);
    assert!(allocator.live.lock().unwrap().is_empty());
    assert!(buffer_addrs.resolve(ptr as u64).is_none());

    // 2. GuestAllocationOutcome::Failed fails closed (returns null, no fallback).
    allocator.mode.store(1, Ordering::Release);
    assert!(unsafe { slot148(cl_ptr, 64, 16) }.is_null());

    // 3. GuestAllocationOutcome::Skipped falls back cleanly to AlignedHeapBlock + import_host_buffer.
    allocator.mode.store(2, Ordering::Release);
    let heap_ptr = unsafe { slot148(cl_ptr, 64, 256) };
    assert!(!heap_ptr.is_null());
    assert_eq!((heap_ptr as usize) % 256, 0);
    assert_eq!(host.import_attempts.load(Ordering::Relaxed), 2);
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.destroyed_buffers.load(Ordering::Relaxed), 2);

    // 4. Fail-closed on wait_idle() failure after raw submission: Reset returns E_FAIL without
    //    destroying/freeing, and Drop skips destroy_buffer and skips guest allocator free.
    allocator.mode.store(0, Ordering::Release);
    let ptr2 = unsafe { slot148(cl_ptr, 64, 16) };
    assert!(!ptr2.is_null());
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    cl.state.mark_submitted();
    host.fail_wait_idle.store(true, Ordering::Release);
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        E_FAIL
    );
    assert_eq!(
        host.destroyed_buffers.load(Ordering::Relaxed),
        2,
        "failed Reset must not destroy in-flight buffer"
    );
    assert_eq!(
        allocator.free_calls.load(Ordering::Relaxed),
        1,
        "failed Reset must not free in-flight guest allocation"
    );
    drop(cl);
    assert_eq!(
        host.destroyed_buffers.load(Ordering::Relaxed),
        2,
        "failed Drop quiesce must skip destroy_buffer (fail-closed)"
    );
    assert_eq!(
        allocator.free_calls.load(Ordering::Relaxed),
        1,
        "failed Drop quiesce must leak guest allocation (fail-closed)"
    );
    assert!(buffer_addrs.resolve(ptr2 as u64).is_none());
}

#[test]
fn xbox_slot_80_dispatch_x_flag_matrix_div_ceil_zero_axes_no_pso_and_replay() {
    // 1. Pure dimension-conversion helper edge cases.
    assert_eq!(
        convert_dispatch_dimensions(45, 51, 96, 0, [64, 8, 16]),
        (45, 51, 96)
    );
    assert_eq!(
        convert_dispatch_dimensions(45, 51, 96, 0x8000, [64, 8, 16]),
        (45, 51, 96)
    );
    assert_eq!(
        convert_dispatch_dimensions(
            45,
            51,
            96,
            XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS,
            [64, 8, 16]
        ),
        (1, 7, 6)
    );
    assert_eq!(
        convert_dispatch_dimensions(65, 17, 33, 0x8020, [64, 8, 16]),
        (2, 3, 3)
    );
    assert_eq!(
        convert_dispatch_dimensions(0, 64, 16, 0x20, [64, 8, 16]),
        (0, 8, 1)
    );
    assert_eq!(
        convert_dispatch_dimensions(64, 0, 16, 0x20, [64, 8, 16]),
        (1, 0, 1)
    );
    assert_eq!(
        convert_dispatch_dimensions(64, 64, 0, 0x20, [64, 8, 16]),
        (1, 8, 0)
    );
    assert_eq!(
        convert_dispatch_dimensions(u32::MAX, u32::MAX, u32::MAX, 0x20, [64, 1, 3]),
        (u32::MAX.div_ceil(64), u32::MAX, u32::MAX.div_ceil(3))
    );
    // Defensive zero workgroup component never panics.
    assert_eq!(
        convert_dispatch_dimensions(7, 9, 11, 0x20, [0, 0, 0]),
        (7, 9, 11)
    );

    // 2. Live DispatchX execution against MockHost/ReplayTestHost.
    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot80: DispatchXFn = unsafe { std::mem::transmute(*vtbl_words.add(80)) };

    // No compute PSO bound with THREAD_DIMENSIONS: rejected cleanly without poisoning Close.
    let before_no_pso = snapshot_gpu_execution_milestones();
    unsafe {
        slot80(cl_ptr, 64, 8, 4, 0x8020);
    }
    let after_no_pso = snapshot_gpu_execution_milestones().saturating_sub(before_no_pso);
    assert!(after_no_pso.compute_dispatches_rejected >= 1);
    assert!(host.captured_dispatches.lock().unwrap().is_empty());
    assert!(cl.state.last_recorded_error_op().is_none());

    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("empty root sig");
    let rs_com = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());
    let cs_id = dyn_host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("compute pso");
    let pso_com = new_compute_pipeline_with_meta(
        Arc::clone(&dyn_host),
        cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 8, 4],
            ..ComputeSpirvMeta::default()
        },
    );

    let before_zero = snapshot_gpu_execution_milestones();
    unsafe {
        super::roots::cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
        // Group counts unchanged when bit 0x20 is clear (0 and 0x8000).
        slot80(cl_ptr, 45, 51, 96, 0x0);
        slot80(cl_ptr, 3, 2, 1, 0x8000);
        // Thread dimensions converted via div_ceil when bit 0x20 is set (0x20 and 0x8020).
        slot80(cl_ptr, 45, 51, 96, 0x20);
        slot80(cl_ptr, 65, 16, 5, 0x8020);
        // Zero axes with THREAD_DIMENSIONS stay zero (rejected cleanly without poisoning Close,
        // preserving attempted == succeeded + rejected + skipped).
        slot80(cl_ptr, 0, 64, 4, 0x20);
        slot80(cl_ptr, 64, 0, 4, 0x8020);
        slot80(cl_ptr, 64, 8, 0, 0x20);
        // Plain Dispatch is unaffected by workgroup_size.
        super::draws::cmd_dispatch(cl_ptr, 45, 51, 96);
    }
    let after_zero = snapshot_gpu_execution_milestones().saturating_sub(before_zero);
    assert!(
        after_zero.compute_dispatches_rejected >= 3,
        "zero-axis THREAD_DIMENSIONS calls must be accounted in compute_dispatches_rejected"
    );

    let compute_cmd = cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .expect("compute segment")
        .id
        .expect("segment id");
    let recorded: Vec<DispatchArgs> = host
        .captured_dispatches
        .lock()
        .unwrap()
        .iter()
        .filter(|(cmd, _)| *cmd == compute_cmd)
        .map(|(_, args)| *args)
        .collect();
    let expected = vec![
        DispatchArgs::new(45, 51, 96),
        DispatchArgs::new(3, 2, 1),
        DispatchArgs::new(1, 7, 24),
        DispatchArgs::new(2, 2, 2),
        DispatchArgs::new(45, 51, 96),
    ];
    assert_eq!(recorded, expected);
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    assert!(cl.state.last_recorded_error_op().is_none());

    // Closed resubmission replays the converted group counts with zero double division.
    let replayed = cl
        .state
        .materialize_replay_segments()
        .expect("materialize replay segments");
    assert_eq!(replayed.len(), 1);
    let replay_cmd = replayed[0];
    let replayed_args: Vec<DispatchArgs> = host
        .captured_dispatches
        .lock()
        .unwrap()
        .iter()
        .filter(|(cmd, _)| *cmd == replay_cmd)
        .map(|(_, args)| *args)
        .collect();
    assert_eq!(replayed_args, expected);
    for id in replayed {
        dyn_host.destroy_command_list(id);
    }

    // Reset and ClearState clear compute_workgroup_size and compute_pso_uses_unrooted_bda back to defaults.
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.compute_workgroup_size, [1, 1, 1]);
        assert!(!rec.compute_pso_uses_unrooted_bda);
    }
    unsafe {
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
        assert_eq!(
            cl.state.recording.lock().unwrap().compute_workgroup_size,
            [64, 8, 4]
        );
        cmd_clear_state(cl_ptr, std::ptr::null_mut());
    }
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.compute_workgroup_size, [1, 1, 1]);
        assert!(!rec.compute_pso_uses_unrooted_bda);
    }

    // Plain Dispatch(0, ..) and flag-less DispatchX(0, .., 0) still reach the host (preserving
    // prior host zero-dispatch rejection, rejected milestone accounting, and E_FAIL on Close).
    unsafe {
        super::roots::cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, pso_com.as_void_ptr());
    }
    let before_plain_zero = snapshot_gpu_execution_milestones();
    unsafe {
        super::draws::cmd_dispatch(cl_ptr, 0, 1, 1);
        slot80(cl_ptr, 0, 1, 1, 0);
    }
    let plain_zero_delta = snapshot_gpu_execution_milestones().saturating_sub(before_plain_zero);
    assert!(plain_zero_delta.compute_dispatches_rejected >= 2);
    assert_eq!(cl.state.last_recorded_error_op(), Some("Dispatch"));
    assert_eq!(unsafe { cmd_close(cl_ptr) }, E_FAIL);
}

#[test]
fn xbox_inline_upload_raw_va_compute_dispatch_guard_matrix() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::heap::{
        CpuDescriptorSlot, HeapCpuBacking, encode_gpu_handle, new_descriptor_heap,
        try_alloc_descriptor_heap_storage,
    };
    use crate::root_sig::NyrsRootSignature;
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    };
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::pipeline::TableRange;

    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());

    let cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let cl_ptr = cl.as_void_ptr();
    let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
    let slot80: DispatchXFn = unsafe { std::mem::transmute(*vtbl_words.add(80)) };
    let slot148: InlineUploadAllocFn = unsafe { std::mem::transmute(*vtbl_words.add(148)) };

    // Root signature: param 0 = root CBV (b0), param 1 = descriptor table (1 SRV at t0).
    let rs_meta = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*dyn_host).expect("root sig");
    let rs_com = new_root_signature(
        Arc::clone(&dyn_host),
        rs_id,
        rs_meta.parameters,
        rs_meta.static_samplers,
    );

    let bda_cs_id = dyn_host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("bda cs");
    let bda_pso = new_compute_pipeline_with_meta(
        Arc::clone(&dyn_host),
        bda_cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: true,
            ..ComputeSpirvMeta::default()
        },
    );
    let non_bda_cs_id = dyn_host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("non-bda cs");
    let non_bda_pso = new_compute_pipeline_with_meta(
        Arc::clone(&dyn_host),
        non_bda_cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            ..ComputeSpirvMeta::default()
        },
    );

    // Pre-existing regular buffer for pre-slot-148 CBV binding.
    let regular_buf = dyn_host
        .create_buffer(
            &BufferDesc::new(
                1024,
                BufferUsage {
                    constant: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("regular cbv buf");
    let regular_va = 0x0000_0010_0000_0000u64;
    buffer_addrs.insert(regular_va, 1024, regular_buf);

    // Shader-visible CBV_SRV_UAV descriptor heap for the descriptor-table case.
    let host_heap = dyn_host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("host heap");
    let (heap_storage, _) = try_alloc_descriptor_heap_storage(4).expect("heap storage");
    let heap_com = new_descriptor_heap(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(heap_storage)),
        vec![CpuDescriptorSlot::Empty; 4],
    )
    .expect("cbv_srv_uav heap");
    let heap_gpu_handle = encode_gpu_handle(heap_com.state.heap_id, 0);

    let before_milestones = snapshot_gpu_execution_milestones();

    // Case 1: Unrooted-BDA compute PSO on Xbox skips even BEFORE slot 148 (empty inline blocks).
    unsafe {
        super::roots::cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, bda_pso.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, regular_va);
        slot80(cl_ptr, 128, 1, 1, 0x8020);
    }
    assert!(
        host.captured_dispatches.lock().unwrap().is_empty(),
        "unrooted-BDA compute dispatch on Xbox must skip even with empty inline_upload_blocks"
    );
    assert!(
        host.root_descriptor_calls.lock().unwrap().is_empty(),
        "guard must skip before flush_compute_root"
    );
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before_milestones)
            .inline_va_dispatches_skipped,
        1
    );

    // Case 2: Allocate slot-148 inline upload block, bind as root CBV with empty tables,
    // dispatch unrooted-BDA pipeline via both DispatchX and plain Dispatch -> BOTH cleanly skipped.
    let inline_ptr = unsafe { slot148(cl_ptr, 128, 256) };
    assert!(!inline_ptr.is_null());
    unsafe {
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, inline_ptr as u64);
        slot80(cl_ptr, 192, 1, 1, 0x8020);
        super::draws::cmd_dispatch(cl_ptr, 3, 1, 1);
    }
    assert!(
        host.captured_dispatches.lock().unwrap().is_empty(),
        "guarded unrooted-BDA dispatches after slot 148 must not reach HostGpu::dispatch"
    );
    assert!(
        host.root_descriptor_calls.lock().unwrap().is_empty(),
        "guard must skip before flush_compute_root so no root descriptor ops are emitted"
    );
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before_milestones)
            .inline_va_dispatches_skipped,
        3
    );
    assert!(cl.state.last_recorded_error_op().is_none());

    // Case 3: Rooted compute pipeline (`uses_unrooted_bda == false`, e.g. 1-hop descriptor-table
    // shader) after slot 148 with empty tables still executes (#697 contract).
    unsafe {
        cmd_set_pipeline_state(cl_ptr, non_bda_pso.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, inline_ptr as u64);
        slot80(cl_ptr, 256, 1, 1, 0x20);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(
        host.captured_dispatches.lock().unwrap()[0].1,
        DispatchArgs::new(4, 1, 1)
    );

    // Case 4: Unrooted-BDA compute pipeline WITH a bound descriptor table MUST STILL BE SKIPPED
    // on Xbox, while a rooted descriptor-table compute pipeline dispatches normally.
    let heaps = [heap_com.as_void_ptr()];
    unsafe {
        super::roots::cmd_set_descriptor_heaps(cl_ptr, 1, heaps.as_ptr());
        cmd_set_pipeline_state(cl_ptr, bda_pso.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, inline_ptr as u64);
        super::roots::cmd_set_compute_root_descriptor_table(cl_ptr, 1, heap_gpu_handle);
        slot80(cl_ptr, 320, 1, 1, 0x20);
        cmd_set_pipeline_state(cl_ptr, non_bda_pso.as_void_ptr());
        slot80(cl_ptr, 320, 1, 1, 0x20);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 2);
    assert_eq!(
        host.captured_dispatches.lock().unwrap()[1].1,
        DispatchArgs::new(5, 1, 1)
    );
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before_milestones)
            .inline_va_dispatches_skipped,
        4
    );

    // Close is not poisoned and resubmission replays only the 2 rooted dispatches.
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
    let replayed = cl
        .state
        .materialize_replay_segments()
        .expect("materialize replay segments");
    assert_eq!(replayed.len(), 1);
    let replay_cmd = replayed[0];
    let replayed_dispatches: Vec<DispatchArgs> = host
        .captured_dispatches
        .lock()
        .unwrap()
        .iter()
        .filter(|(cmd, _)| *cmd == replay_cmd)
        .map(|(_, args)| *args)
        .collect();
    assert_eq!(
        replayed_dispatches,
        vec![DispatchArgs::new(4, 1, 1), DispatchArgs::new(5, 1, 1)]
    );
    for id in replayed {
        dyn_host.destroy_command_list(id);
    }

    // Case 5: After Reset clears inline_upload_blocks, Xbox STILL skips unrooted-BDA compute PSO.
    assert_eq!(
        unsafe { cmd_reset_inner(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    host.captured_dispatches.lock().unwrap().clear();
    unsafe {
        super::roots::cmd_set_compute_root_signature(cl_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(cl_ptr, bda_pso.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(cl_ptr, 0, regular_va);
        slot80(cl_ptr, 64, 1, 1, 0x20);
    }
    assert!(host.captured_dispatches.lock().unwrap().is_empty());
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before_milestones)
            .inline_va_dispatches_skipped,
        5
    );
    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);

    // Case 6: Non-Xbox desktop command list is completely unaffected by the Xbox guard.
    let desktop_cl = new_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop direct cmdlist");
    let desktop_ptr = desktop_cl.as_void_ptr();
    host.captured_dispatches.lock().unwrap().clear();
    unsafe {
        super::roots::cmd_set_compute_root_signature(desktop_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(desktop_ptr, bda_pso.as_void_ptr());
        super::roots::cmd_set_compute_root_constant_buffer_view(desktop_ptr, 0, regular_va);
        super::draws::cmd_dispatch(desktop_ptr, 2, 1, 1);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(
        host.captured_dispatches.lock().unwrap()[0].1,
        DispatchArgs::new(2, 1, 1)
    );
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before_milestones)
            .inline_va_dispatches_skipped,
        5
    );
    assert_eq!(unsafe { cmd_close(desktop_ptr) }, S_OK);

    buffer_addrs.remove_by_id(regular_buf);
    dyn_host.destroy_buffer(regular_buf);
}

#[test]
fn xbox_direct_graphics_unrooted_bda_guard_and_desktop_unaffected() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::pipeline::{GraphicsPipelineTemplate, new_graphics_pipeline};
    use crate::types::{
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_INDEX_BUFFER_VIEW, DXGI_FORMAT_R16_UINT,
    };
    use gantry_host_api::pipeline::{
        DepthState, PrimitiveTopology, RasterState, RenderTargetState,
    };

    fn spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(operands.len() + 1);
        out.push((((operands.len() + 1) as u32) << 16) | (opcode & 0xFFFF));
        out.extend_from_slice(operands);
        out
    }

    fn make_stage_spv(model: u32, unrooted: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 32, 0];
        w.extend(spv_inst(15, &[model, 1, u32::from_le_bytes(*b"main"), 0]));
        w.extend(spv_inst(19, &[4]));
        w.extend(spv_inst(33, &[5, 4]));
        w.extend(spv_inst(21, &[2, 32, 0]));
        w.extend(spv_inst(21, &[6, 64, 0]));
        w.extend(spv_inst(32, &[3, 5349, 2]));
        w.extend(spv_inst(43, &[6, 7, 0x1000, 0]));
        w.extend(spv_inst(54, &[4, 1, 0, 5]));
        w.extend(spv_inst(248, &[8]));
        if unrooted {
            w.extend(spv_inst(120, &[3, 9, 7]));
            w.extend(spv_inst(61, &[2, 10, 9, 2, 4]));
        }
        w.extend(spv_inst(253, &[]));
        w.extend(spv_inst(56, &[]));
        w
    }

    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("empty root sig");
    let rs_com = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let make_gfx_pso = |vs_bad: bool, ps_bad: bool| {
        new_graphics_pipeline(
            Arc::clone(&dyn_host),
            GraphicsPipelineTemplate::new(
                rs_id,
                Arc::new(make_stage_spv(0, vs_bad)),
                Arc::new(make_stage_spv(4, ps_bad)),
                Vec::new(),
                Vec::new(),
                vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
                None,
                DepthState::default(),
                RasterState::default(),
                1,
                PrimitiveTopology::TriangleList,
                None,
                None,
                crate::pipeline::GraphicsVariantCache::new(),
                None,
            ),
        )
    };

    let unrooted_gfx_pso = make_gfx_pso(false, true);
    assert!(unrooted_gfx_pso.state.uses_unrooted_bda);
    let rooted_gfx_pso = make_gfx_pso(false, false);
    assert!(!rooted_gfx_pso.state.uses_unrooted_bda);
    let unavail_gfx_pso = new_unavailable_pipeline(
        Arc::clone(&dyn_host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Pixel,
            ordinal: Some(1),
            reason: "gfx10_spv_error",
        },
    );

    let rtv_tex = dyn_host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("rtv tex");
    let rtv_view = dyn_host
        .create_texture_view(&TextureViewDesc {
            texture: rtv_tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv view");

    let ib_buf = dyn_host
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("index buf");
    let ib_va = 0x0000_0020_0000_0000u64;
    buffer_addrs.insert(ib_va, 64, ib_buf);
    let ibv = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: ib_va,
        size_in_bytes: 12,
        format: DXGI_FORMAT_R16_UINT,
    };

    // Xbox command list: direct DrawInstanced & DrawIndexedInstanced skip under unrooted PSO,
    // without opening a render pass or poisoning Close, while rooted PSO draws normally.
    let xbox_cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox direct cmdlist");
    let xbox_ptr = xbox_cl.as_void_ptr();
    xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        super::roots::cmd_set_graphics_root_signature(xbox_ptr, rs_com.as_void_ptr());
        super::draws::cmd_ia_set_primitive_topology(xbox_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        super::draws::cmd_ia_set_index_buffer(xbox_ptr, &ibv);
        cmd_set_pipeline_state(xbox_ptr, unrooted_gfx_pso.as_void_ptr());
        assert!(
            xbox_cl
                .state
                .recording
                .lock()
                .unwrap()
                .graphics_pso_uses_unrooted_bda
        );
        cmd_draw_instanced(xbox_ptr, 3, 1, 0, 0);
        super::draws::cmd_draw_indexed_instanced(xbox_ptr, 6, 1, 0, 0, 0);
    }
    let seg_id = xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .unwrap()
        .id
        .expect("segment id");
    let ops_after_skip = host
        .ops
        .lock()
        .unwrap()
        .get(&seg_id)
        .cloned()
        .unwrap_or_default();
    assert!(
        !ops_after_skip.contains(&"begin_render_pass")
            && !ops_after_skip.contains(&"draw")
            && !ops_after_skip.contains(&"draw_indexed"),
        "guarded Xbox draws must skip before ensure_pass_open: {ops_after_skip:?}"
    );
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before)
            .inline_va_draws_skipped,
        2
    );

    // Switching to rooted graphics PSO draws normally.
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, rooted_gfx_pso.as_void_ptr());
        assert!(
            !xbox_cl
                .state
                .recording
                .lock()
                .unwrap()
                .graphics_pso_uses_unrooted_bda
        );
        cmd_draw_instanced(xbox_ptr, 3, 1, 0, 0);
        super::draws::cmd_draw_indexed_instanced(xbox_ptr, 6, 1, 0, 0, 0);
    }
    let ops_after_rooted = host
        .ops
        .lock()
        .unwrap()
        .get(&seg_id)
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        ops_after_rooted.iter().filter(|&&op| op == "draw").count(),
        1
    );
    assert_eq!(
        ops_after_rooted
            .iter()
            .filter(|&&op| op == "draw_indexed")
            .count(),
        1
    );
    assert_eq!(unsafe { cmd_close(xbox_ptr) }, S_OK);
    assert!(xbox_cl.state.last_recorded_error_op().is_none());

    // Unavailable graphics PSO, Reset, and ClearState all clear `graphics_pso_uses_unrooted_bda`.
    assert_eq!(
        unsafe {
            cmd_reset_inner(
                xbox_ptr,
                std::ptr::null_mut(),
                unrooted_gfx_pso.as_void_ptr(),
            )
        },
        S_OK
    );
    assert!(
        xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unrooted_bda
    );
    unsafe { cmd_set_pipeline_state(xbox_ptr, unavail_gfx_pso.as_void_ptr()) };
    assert!(
        !xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unrooted_bda
    );
    unsafe { cmd_set_pipeline_state(xbox_ptr, unrooted_gfx_pso.as_void_ptr()) };
    unsafe { cmd_clear_state(xbox_ptr, std::ptr::null_mut()) };
    assert!(
        !xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unrooted_bda
    );
    unsafe { cmd_set_pipeline_state(xbox_ptr, unrooted_gfx_pso.as_void_ptr()) };
    assert_eq!(
        unsafe { cmd_reset_inner(xbox_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert!(
        !xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unrooted_bda
    );

    // Non-Xbox desktop command list is completely unaffected and draws normally even under
    // `unrooted_gfx_pso`.
    let desktop_cl = new_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop direct cmdlist");
    let desktop_ptr = desktop_cl.as_void_ptr();
    desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);
    unsafe {
        super::roots::cmd_set_graphics_root_signature(desktop_ptr, rs_com.as_void_ptr());
        super::draws::cmd_ia_set_primitive_topology(
            desktop_ptr,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        super::draws::cmd_ia_set_index_buffer(desktop_ptr, &ibv);
        cmd_set_pipeline_state(desktop_ptr, unrooted_gfx_pso.as_void_ptr());
        cmd_draw_instanced(desktop_ptr, 3, 1, 0, 0);
        super::draws::cmd_draw_indexed_instanced(desktop_ptr, 6, 1, 0, 0, 0);
    }
    let d_seg = desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .unwrap()
        .id
        .expect("segment id");
    let d_ops = host
        .ops
        .lock()
        .unwrap()
        .get(&d_seg)
        .cloned()
        .unwrap_or_default();
    assert_eq!(d_ops.iter().filter(|&&op| op == "draw").count(), 1);
    assert_eq!(d_ops.iter().filter(|&&op| op == "draw_indexed").count(), 1);
    assert_eq!(
        snapshot_gpu_execution_milestones()
            .saturating_sub(before)
            .inline_va_draws_skipped,
        2
    );
    assert_eq!(unsafe { cmd_close(desktop_ptr) }, S_OK);

    buffer_addrs.remove_by_id(ib_buf);
    dyn_host.destroy_buffer(ib_buf);
    dyn_host.destroy_texture_view(rtv_view);
    dyn_host.destroy_texture(rtv_tex);
}

#[test]
fn xbox_unbounded_psb_bitcast_guard_skips_xbox_and_preserves_desktop() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::pipeline::{
        GraphicsPipelineTemplate, new_graphics_pipeline, new_unavailable_pipeline,
    };
    use crate::trace::PsoTraceStage;
    use crate::types::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, DXGI_FORMAT_R16_UINT};
    use gantry_host_api::pipeline::{DepthState, RasterState, RenderTargetState};
    use gantry_host_api::resource::{
        TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
    };

    fn spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(operands.len() + 1);
        out.push((((operands.len() + 1) as u32) << 16) | (opcode & 0xFFFF));
        out.extend_from_slice(operands);
        out
    }

    fn make_rooted_bitcast_stage_spv(model: u32, with_bitcast: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 48, 0];
        w.extend(spv_inst(
            15,
            &[model, 1, u32::from_le_bytes(*b"main"), 0, 20],
        ));
        w.extend(spv_inst(19, &[4]));
        w.extend(spv_inst(33, &[5, 4]));
        w.extend(spv_inst(21, &[2, 32, 0])); // u32
        w.extend(spv_inst(23, &[3, 2, 2])); // uvec2
        w.extend(spv_inst(30, &[6, 3])); // struct { uvec2 table }
        w.extend(spv_inst(32, &[7, 9, 6])); // ptr PushConstant struct
        w.extend(spv_inst(32, &[8, 9, 3])); // ptr PushConstant uvec2
        w.extend(spv_inst(32, &[9, 5349, 2])); // ptr PSB u32
        w.extend(spv_inst(43, &[2, 10, 0]));
        w.extend(spv_inst(59, &[7, 20, 9]));
        w.extend(spv_inst(54, &[4, 1, 0, 5]));
        w.extend(spv_inst(248, &[11]));
        if with_bitcast {
            w.extend(spv_inst(65, &[8, 30, 20, 10]));
            w.extend(spv_inst(61, &[3, 31, 30]));
            w.extend(spv_inst(124, &[9, 32, 31])); // OpBitcast uvec2 -> PSB u32* (rooted!)
            w.extend(spv_inst(61, &[2, 33, 32, 2, 4]));
        }
        w.extend(spv_inst(253, &[]));
        w.extend(spv_inst(56, &[]));
        w
    }

    let host = Arc::new(ReplayTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let rs_id = dyn_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let rs_com = new_root_signature(Arc::clone(&dyn_host), rs_id, Vec::new(), Vec::new());

    let cs_id = dyn_host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("cs");
    let bitcast_cs_pso = new_compute_pipeline_with_meta(
        Arc::clone(&dyn_host),
        cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: true,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: true,
            ..ComputeSpirvMeta::default()
        },
    );
    let clean_cs_pso =
        new_compute_pipeline_with_meta(Arc::clone(&dyn_host), cs_id, ComputeSpirvMeta::default());
    let bitcast_gfx_pso = new_graphics_pipeline(
        Arc::clone(&dyn_host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(make_rooted_bitcast_stage_spv(0, true)),
            Arc::new(make_rooted_bitcast_stage_spv(4, false)),
            Vec::new(),
            Vec::new(),
            vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        ),
    );
    assert!(!bitcast_gfx_pso.state.uses_unrooted_bda);
    assert!(bitcast_gfx_pso.state.uses_unbounded_psb_bitcast);

    let unavail_cs = new_unavailable_pipeline(
        Arc::clone(&dyn_host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Compute,
            ordinal: Some(1),
            reason: "test",
        },
    );
    let unavail_gfx = new_unavailable_pipeline(
        Arc::clone(&dyn_host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Vertex,
            ordinal: Some(2),
            reason: "test",
        },
    );

    let rtv_tex = dyn_host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("rtv");
    let rtv_view = dyn_host
        .create_texture_view(&TextureViewDesc {
            texture: rtv_tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv view");
    let ib_buf = dyn_host
        .create_buffer(
            &BufferDesc::new(
                64,
                BufferUsage {
                    index: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("ib");
    let ib_va = 0x0000_0025_0000_0000u64;
    buffer_addrs.insert(ib_va, 64, ib_buf);
    let ibv = D3D12_INDEX_BUFFER_VIEW {
        buffer_location: ib_va,
        size_in_bytes: 12,
        format: DXGI_FORMAT_R16_UINT,
    };

    // 1. Xbox command list skips direct Dispatch/DispatchX and Draw/DrawIndexed under rooted
    //    `uses_unbounded_psb_bitcast` PSOs, incrementing only the distinct bitcast counters.
    let xbox_cl = new_xbox_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    let xbox_ptr = xbox_cl.as_void_ptr();
    let vtbl_words = unsafe { *(xbox_ptr as *const *const usize) };
    let slot80: DispatchXFn = unsafe { std::mem::transmute(*vtbl_words.add(80)) };
    xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        super::roots::cmd_set_compute_root_signature(xbox_ptr, rs_com.as_void_ptr());
        super::roots::cmd_set_graphics_root_signature(xbox_ptr, rs_com.as_void_ptr());
        super::draws::cmd_ia_set_primitive_topology(xbox_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        super::draws::cmd_ia_set_index_buffer(xbox_ptr, &ibv);

        cmd_set_pipeline_state(xbox_ptr, bitcast_cs_pso.as_void_ptr());
        super::draws::cmd_dispatch(xbox_ptr, 2, 1, 1);
        slot80(xbox_ptr, 4, 1, 1, 0);

        cmd_set_pipeline_state(xbox_ptr, bitcast_gfx_pso.as_void_ptr());
        cmd_draw_instanced(xbox_ptr, 3, 1, 0, 0);
        super::draws::cmd_draw_indexed_instanced(xbox_ptr, 6, 1, 0, 0, 0);
    }
    let delta_xbox = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_xbox.unbounded_psb_bitcast_dispatches_skipped, 2);
    assert_eq!(delta_xbox.unbounded_psb_bitcast_draws_skipped, 2);
    assert_eq!(delta_xbox.inline_va_dispatches_skipped, 0);
    assert_eq!(delta_xbox.inline_va_draws_skipped, 0);
    assert!(host.captured_dispatches.lock().unwrap().is_empty());
    assert!(
        host.ops
            .lock()
            .unwrap()
            .values()
            .flatten()
            .all(|&op| op != "draw" && op != "draw_indexed" && op != "begin_render_pass")
    );

    // Clean PSO on Xbox dispatches normally.
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, clean_cs_pso.as_void_ptr());
        super::draws::cmd_dispatch(xbox_ptr, 1, 1, 1);
    }
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    assert_eq!(unsafe { cmd_close(xbox_ptr) }, S_OK);

    // Unavailable PSO, ClearState, and Reset clear both `*_uses_unbounded_psb_bitcast` flags.
    assert_eq!(
        unsafe { cmd_reset_inner(xbox_ptr, std::ptr::null_mut(), bitcast_cs_pso.as_void_ptr(),) },
        S_OK
    );
    assert!(
        xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .compute_pso_uses_unbounded_psb_bitcast
    );
    unsafe { cmd_set_pipeline_state(xbox_ptr, unavail_cs.as_void_ptr()) };
    assert!(
        !xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .compute_pso_uses_unbounded_psb_bitcast
    );
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, bitcast_cs_pso.as_void_ptr());
        cmd_set_pipeline_state(xbox_ptr, bitcast_gfx_pso.as_void_ptr());
    }
    assert!(
        xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unbounded_psb_bitcast
    );
    unsafe { cmd_set_pipeline_state(xbox_ptr, unavail_gfx.as_void_ptr()) };
    assert!(
        !xbox_cl
            .state
            .recording
            .lock()
            .unwrap()
            .graphics_pso_uses_unbounded_psb_bitcast
    );
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, bitcast_cs_pso.as_void_ptr());
        cmd_set_pipeline_state(xbox_ptr, bitcast_gfx_pso.as_void_ptr());
        cmd_clear_state(xbox_ptr, std::ptr::null_mut());
    }
    {
        let rec = xbox_cl.state.recording.lock().unwrap();
        assert!(!rec.compute_pso_uses_unbounded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, bitcast_cs_pso.as_void_ptr());
        cmd_set_pipeline_state(xbox_ptr, bitcast_gfx_pso.as_void_ptr());
    }
    assert_eq!(
        unsafe { cmd_reset_inner(xbox_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let rec = xbox_cl.state.recording.lock().unwrap();
        assert!(!rec.compute_pso_uses_unbounded_psb_bitcast);
        assert!(!rec.graphics_pso_uses_unbounded_psb_bitcast);
    }

    // 2. Desktop command list (`is_xbox == false`) is completely unaffected.
    let desktop_cl = new_command_list(
        Arc::clone(&dyn_host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cl");
    let desktop_ptr = desktop_cl.as_void_ptr();
    desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);
    host.captured_dispatches.lock().unwrap().clear();
    let before_desktop = snapshot_gpu_execution_milestones();
    unsafe {
        super::roots::cmd_set_compute_root_signature(desktop_ptr, rs_com.as_void_ptr());
        super::roots::cmd_set_graphics_root_signature(desktop_ptr, rs_com.as_void_ptr());
        super::draws::cmd_ia_set_primitive_topology(
            desktop_ptr,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        super::draws::cmd_ia_set_index_buffer(desktop_ptr, &ibv);
        cmd_set_pipeline_state(desktop_ptr, bitcast_cs_pso.as_void_ptr());
        super::draws::cmd_dispatch(desktop_ptr, 2, 1, 1);
        cmd_set_pipeline_state(desktop_ptr, bitcast_gfx_pso.as_void_ptr());
        cmd_draw_instanced(desktop_ptr, 3, 1, 0, 0);
        super::draws::cmd_draw_indexed_instanced(desktop_ptr, 6, 1, 0, 0, 0);
    }
    let delta_desktop = snapshot_gpu_execution_milestones().saturating_sub(before_desktop);
    assert_eq!(delta_desktop.unbounded_psb_bitcast_dispatches_skipped, 0);
    assert_eq!(delta_desktop.unbounded_psb_bitcast_draws_skipped, 0);
    assert_eq!(host.captured_dispatches.lock().unwrap().len(), 1);
    let desktop_seg = desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .active_segment()
        .unwrap()
        .id
        .expect("segment id");
    let desktop_ops = host
        .ops
        .lock()
        .unwrap()
        .get(&desktop_seg)
        .cloned()
        .unwrap_or_default();
    assert_eq!(desktop_ops.iter().filter(|&&op| op == "draw").count(), 1);
    assert_eq!(
        desktop_ops
            .iter()
            .filter(|&&op| op == "draw_indexed")
            .count(),
        1
    );
    assert_eq!(unsafe { cmd_close(desktop_ptr) }, S_OK);

    buffer_addrs.remove_by_id(ib_buf);
    dyn_host.destroy_buffer(ib_buf);
    dyn_host.destroy_texture_view(rtv_view);
    dyn_host.destroy_texture(rtv_tex);
}

#[test]
fn every_pre_heaps_slot_call_is_counted_by_itself_and_a_reset_clears_the_counts() {
    let counters = crate::trace::GpuExecutionMilestones::new();
    for (index, calls) in [1u64, 2, 3, 4, 5].into_iter().enumerate() {
        for call in 0..calls {
            assert_eq!(counters.record_xbox_pre_heaps_slot_call(index), call == 0);
        }
    }
    assert!(
        !counters.record_xbox_pre_heaps_slot_call(5),
        "no sixth slot"
    );
    let snapshot = counters.snapshot();
    assert_eq!(snapshot.xbox_pre_heaps_slot_calls, [1, 2, 3, 4, 5]);
    let mut baseline = snapshot;
    baseline.xbox_pre_heaps_slot_calls = [1, 1, 1, 1, 9];
    assert_eq!(
        snapshot.saturating_sub(baseline).xbox_pre_heaps_slot_calls,
        [0, 1, 2, 3, 0]
    );
    counters.reset();
    assert_eq!(counters.snapshot().xbox_pre_heaps_slot_calls, [0; 5]);
    assert_eq!(
        crate::trace::format_xbox_pre_heaps_slot_calls([1, 0, 0, 0, 2]),
        "[nyxia-d3d12] xbox_pre_heaps_slot_calls slot27=1 slot28=0 slot29=0 slot30=0 slot31=2"
    );
}

#[test]
fn an_xbox_list_counts_the_calls_of_slots_27_to_31() {
    let cl = new_xbox_command_list(
        Arc::new(ReplayTestHost::new()),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(RwLock::new(HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let cl_ptr = cl.as_void_ptr();
    // SAFETY: A live COM object starts with its vtable pointer.
    let words = unsafe { *(cl_ptr as *const *const usize) };
    let before = crate::trace::snapshot_gpu_execution_milestones();
    for slot in 27..=31usize {
        // SAFETY: Slots `27..=31` of the Xbox vtable hold the pre-heaps stubs, which take
        // `this` and three register words and dereference none of them.
        let stub: super::super::vtable::XboxGraphicsCommandListExtensionFn =
            unsafe { std::mem::transmute(*words.add(slot)) };
        // SAFETY: As above.
        assert_eq!(
            unsafe { stub(cl_ptr, 0, 7, cl_ptr.addr()) },
            crate::com::E_NOTIMPL
        );
    }
    let counted = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    // Other tests call these slots too, so each count is at least this call's share.
    assert!(counted.xbox_pre_heaps_slot_calls.iter().all(|&n| n >= 1));

    use crate::cmdlist::xbox_slots::argument_shape;
    assert_eq!(argument_shape(0), "null");
    assert_eq!(argument_shape(7), "small:7");
    assert_eq!(argument_shape(cl_ptr.addr()), "command_list");
    assert_eq!(argument_shape(usize::MAX), "other");
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let heap = vec![0u8; 16];
        assert_eq!(argument_shape(heap.as_ptr().addr()), "readable_pointer");
    }
}

struct TrackingGuestAllocator {
    live: Mutex<HashMap<usize, (Vec<u8>, u64)>>,
    alloc_calls: AtomicUsize,
    free_calls: AtomicUsize,
}

impl TrackingGuestAllocator {
    fn new() -> Self {
        Self {
            live: Mutex::new(HashMap::new()),
            alloc_calls: AtomicUsize::new(0),
            free_calls: AtomicUsize::new(0),
        }
    }
}

impl GuestResourceAllocator for TrackingGuestAllocator {
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        let mut buf = vec![0u8; size + 4096];
        let raw_addr = buf.as_mut_ptr() as usize;
        self.live
            .lock()
            .unwrap()
            .insert(raw_addr, (buf, attributes));
        GuestAllocationOutcome::Allocated(raw_addr)
    }

    fn free(&self, address: usize, attributes: u64) {
        self.free_calls.fetch_add(1, Ordering::Relaxed);
        let removed = self
            .live
            .lock()
            .unwrap()
            .remove(&address)
            .expect("free must match exact allocated raw_addr");
        assert_eq!(removed.1, attributes, "free attributes must match allocate");
    }
}

struct InlineReaperTestEnv {
    host: Arc<ReplayTestHost>,
    dyn_host: Arc<dyn HostGpu>,
    descriptors: Arc<DescriptorRegistry>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    timeline: Arc<crate::resource::DeviceTimeline>,
    reaper: Arc<crate::resource::DeferredBufferReaper>,
    uma: Arc<UmaAutoImporter>,
    allocator: Arc<TrackingGuestAllocator>,
}

impl InlineReaperTestEnv {
    fn new() -> Self {
        let host = Arc::new(ReplayTestHost::new());
        *host.import_align.lock().unwrap() = Some(4096);
        let dyn_host: Arc<dyn HostGpu> = host.clone();
        let descriptors = Arc::new(DescriptorRegistry::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(crate::resource::DeviceTimeline::new());
        let reaper = Arc::new(
            crate::resource::DeferredBufferReaper::with_descriptors_and_timeline(
                Arc::downgrade(&descriptors),
                Arc::clone(&timeline),
            ),
        );
        reaper.set_live_reclaim_watermarks(0, 0);
        let uma = Arc::new(
            UmaAutoImporter::new(
                Arc::clone(&dyn_host),
                Arc::clone(&buffer_addrs),
                None,
                None,
                true,
            )
            .with_device_timeline(Arc::clone(&timeline))
            .with_deferred_buffer_reaper(Arc::clone(&reaper)),
        );
        let allocator = Arc::new(TrackingGuestAllocator::new());
        Self {
            host,
            dyn_host,
            descriptors,
            buffer_addrs,
            timeline,
            reaper,
            uma,
            allocator,
        }
    }

    fn make_list(&self) -> ComPtr<ID3D12GraphicsCommandList> {
        new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&self.dyn_host),
            Arc::clone(&self.descriptors),
            Arc::clone(&self.buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&self.uma)),
            Some(self.allocator.clone()),
            Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
            Some(Arc::clone(&self.timeline)),
            None,
            Arc::new(crate::rt_control::RtControlState::from_env()),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist with reaper and timeline")
    }

    fn make_queue(&self) -> (FenceId, Arc<crate::queue::ScratchBufferReaper>) {
        let fence = self.dyn_host.create_fence(0).expect("queue fence");
        let q = Arc::new(crate::queue::ScratchBufferReaper::new(
            Arc::clone(&self.dyn_host),
            fence,
        ));
        self.timeline.register_queue(&q);
        (fence, q)
    }

    fn alloc_inline(&self, cl: &ComPtr<ID3D12GraphicsCommandList>) -> (*mut u8, BufferId) {
        let cl_ptr = cl.as_void_ptr();
        let vtbl_words = unsafe { *(cl_ptr as *const *const usize) };
        let slot148: InlineUploadAllocFn = unsafe { std::mem::transmute(*vtbl_words.add(148)) };
        let ptr = unsafe { slot148(cl_ptr, 128, 256) };
        assert!(!ptr.is_null(), "slot 148 allocation failed");
        let (buf_id, _, _) = self
            .buffer_addrs
            .resolve(ptr as u64)
            .expect("slot 148 block must be registered in buffer_addrs");
        (ptr, buf_id)
    }

    fn submit_list_on_queue(
        &self,
        cl: &ComPtr<ID3D12GraphicsCommandList>,
        q: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);
        q.record_submitted(ticket);
        cl.state.record_scratch_retire(Arc::clone(q), ticket);
        cl.state.mark_submitted();
        cl.state.transition_recording_epoch_to_submitted(q, ticket);
    }
}

#[test]
fn xbox_slot_148_reset_protects_cross_list_active_recording_epoch() {
    let env = InlineReaperTestEnv::new();
    let (fence1, q1) = env.make_queue();
    let (fence2, q2) = env.make_queue();
    let list_a = env.make_list();
    let list_b = env.make_list();

    // list_a allocates an inline upload block and pins its own recording epoch.
    let (ptr_a, buf_id) = env.alloc_inline(&list_a);
    assert!(
        list_a
            .state
            .recording
            .lock()
            .unwrap()
            .recording_epoch
            .is_some(),
        "slot 148 allocation must pin recording_epoch"
    );
    let gen_before = env.buffer_addrs.mutation_generation();

    // list_b pins an active recording epoch after resolving list_a's inline block BDA.
    assert!(env.buffer_addrs.resolve(ptr_a as u64).is_some());
    list_b
        .state
        .recording
        .lock()
        .unwrap()
        .ensure_recording_epoch();

    // list_a closes, submits on q1 (ticket 1), q1 completes, and list_a resets.
    env.submit_list_on_queue(&list_a, &q1, 1);
    env.dyn_host.signal_fence(fence1, 1).expect("signal fence1");
    assert_eq!(
        unsafe {
            cmd_reset_inner(
                list_a.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );

    // Immediately after list_a.Reset(): unreachable via buffer_addrs, yet host buffer and guest
    // allocation MUST remain alive because list_b still holds an active recording epoch.
    assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
    assert!(env.buffer_addrs.mutation_generation() > gen_before);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert!(env.dyn_host.buffer_desc(buf_id).is_ok());
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(env.reaper.pending_count(), 1);

    // list_b submits on q2 (ticket 1, unfinished): still protected!
    env.submit_list_on_queue(&list_b, &q2, 1);
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 0);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);

    // q2 completes ticket 1 -> reap destroys buffer and frees guest allocation once.
    env.dyn_host.signal_fence(fence2, 1).expect("signal fence2");
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert!(env.dyn_host.buffer_desc(buf_id).is_err());
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
    assert!(env.allocator.live.lock().unwrap().is_empty());
}

#[test]
fn xbox_slot_148_reset_protects_cross_queue_inflight_ticket() {
    let env = InlineReaperTestEnv::new();
    let (fence1, q1) = env.make_queue();
    let (fence2, q2) = env.make_queue();
    let list_a = env.make_list();

    let (ptr_a, buf_id) = env.alloc_inline(&list_a);
    env.submit_list_on_queue(&list_a, &q1, 1);

    // Unrelated queue q2 has an in-flight submission (ticket 1, fence2 still 0).
    q2.record_submitted(1);

    // q1 finishes and list_a resets.
    env.dyn_host.signal_fence(fence1, 1).expect("signal fence1");
    assert_eq!(
        unsafe {
            cmd_reset_inner(
                list_a.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(env.reaper.pending_count(), 1);
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 0);

    // Completing q2 releases the buffer and guest allocation.
    env.dyn_host.signal_fence(fence2, 1).expect("signal fence2");
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert!(env.dyn_host.buffer_desc(buf_id).is_err());
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn xbox_slot_148_reset_invalidates_and_scrubs_shader_visible_descriptors() {
    let env = InlineReaperTestEnv::new();
    let list_a = env.make_list();
    let list_b = env.make_list();

    let (ptr_a, buf_id) = env.alloc_inline(&list_a);
    let host_bda = env
        .dyn_host
        .buffer_address(buf_id)
        .expect("inline block host BDA");
    assert_ne!(host_bda, 0);

    // Build a shader-visible CBV_SRV_UAV heap referencing the inline block's host BDA at slot 0.
    let heap_desc = crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
        ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2,
        flags: crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let host_heap = env
        .dyn_host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            2,
        ))
        .expect("host heap");
    let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new());
    let (cpu_ptr, _) = crate::heap::try_alloc_descriptor_heap_storage(2).expect("heap storage");
    let heap = Arc::new(crate::heap::HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: heap_desc,
        host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
            Arc::clone(&env.dyn_host),
            host_heap,
            handle_reaper,
        ))),
        slots: RwLock::new(vec![crate::heap::CpuDescriptorSlot::Empty; 2]),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: crate::heap::SyncedWords::try_new(2).unwrap(),
        cpu_backing: crate::heap::HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(
            cpu_ptr,
        )),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    });
    let _heap_id = env
        .descriptors
        .insert(Arc::clone(&heap))
        .expect("insert heap");
    let view = gantry_host_api::descriptor::BufferView::raw(host_bda, 256);
    let desc = gantry_host_api::descriptor::Descriptor::Buffer(view);
    let tok = env
        .descriptors
        .intern_xbox_token_with_meta(
            crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            desc,
            None,
            None,
        )
        .expect("intern token");
    heap.set_slot_tracked(0, crate::heap::CpuDescriptorSlot::Shader(desc));
    assert!(env.descriptors.write_xbox_slot_token(&heap, 0, tok));
    env.dyn_host
        .write_descriptors(host_heap, 0, &[desc])
        .expect("write live descriptor");

    // Hold list_b open so Phase 1 (invalidation) and Phase 2 (scrub before destroy) are distinct.
    list_b
        .state
        .recording
        .lock()
        .unwrap()
        .ensure_recording_epoch();
    env.host.write_descriptor_calls.lock().unwrap().clear();

    assert_eq!(
        unsafe {
            cmd_reset_inner(
                list_a.as_void_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );

    // Phase 1: BDA invalidated immediately while buffer stays alive and not yet scrubbed.
    assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
    assert!(env.descriptors.is_buffer_bda_dead(host_bda));
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
    assert!(env.host.write_descriptor_calls.lock().unwrap().is_empty());

    // Release list_b's epoch and reap -> Phase 2 scrubs slot 0 to null BEFORE destroy_buffer.
    list_b
        .state
        .recording
        .lock()
        .unwrap()
        .release_recording_epoch();
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
    let writes = env.host.write_descriptor_calls.lock().unwrap();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].0, host_heap);
    assert_eq!(writes[0].1, 0);
    assert!(matches!(
        writes[0].2.as_slice(),
        [gantry_host_api::descriptor::Descriptor::Buffer(v)] if v.address == 0 && v.size == 0
    ));
    drop(writes);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert!(env.dyn_host.buffer_desc(buf_id).is_err());
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn xbox_slot_148_deferred_reset_and_drop_route_through_reaper() {
    // Part A: Reset while deferred_in_flight > 0, completed via DeferredBufferRetire::wait_and_retire_sync.
    {
        let env = InlineReaperTestEnv::new();
        let (fence1, q1) = env.make_queue();
        let list_a = env.make_list();
        let list_b = env.make_list();

        let (ptr_a, buf_id) = env.alloc_inline(&list_a);
        assert_eq!(unsafe { cmd_close(list_a.as_void_ptr()) }, S_OK);
        let reset_gen = list_a.state.begin_deferred_submission();
        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .ensure_recording_epoch();

        // Reset moves inline block into deferred_reset_inline instead of destroying.
        assert_eq!(
            unsafe {
                cmd_reset_inner(
                    list_a.as_void_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            S_OK
        );
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);

        q1.record_submitted(1);
        let bufs = list_a
            .state
            .finish_deferred_submission_submitted(&q1, 1, true, reset_gen)
            .expect("deferred reset buffers");
        let ret = crate::queue::completion::DeferredBufferRetire {
            buffer_addrs: list_a.state.buffer_addrs(),
            deferred_reaper: list_a.state.deferred_buffer_reaper(),
            inline_blocks: bufs.inline_blocks,
            scratch_buffers: bufs.scratch_buffers,
            extra_tickets: bufs.tickets,
        };
        // Even with fence1 unsignaled and list_b open, wait_and_retire_sync hands off non-blockingly
        // to DeferredBufferReaper without destroying or freeing.
        ret.wait_and_retire_sync(&env.dyn_host);
        assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(env.reaper.pending_count(), 1);

        env.dyn_host.signal_fence(fence1, 1).expect("signal fence1");
        assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 0);
        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .release_recording_epoch();
        assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
        assert!(env.dyn_host.buffer_desc(buf_id).is_err());
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
    }

    // Part B: Aborted deferred submission after Reset routes through DeferredBufferReaper.
    {
        let env = InlineReaperTestEnv::new();
        let list_a = env.make_list();
        let list_b = env.make_list();

        let (ptr_a, buf_id) = env.alloc_inline(&list_a);
        let _reset_gen = list_a.state.begin_deferred_submission();
        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .ensure_recording_epoch();
        assert_eq!(
            unsafe {
                cmd_reset_inner(
                    list_a.as_void_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            S_OK
        );
        list_a.state.finish_deferred_submission_aborted();
        assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(env.reaper.pending_count(), 1);

        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .release_recording_epoch();
        assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
        assert!(env.dyn_host.buffer_desc(buf_id).is_err());
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
    }

    // Part C: CommandListState::drop routes through DeferredBufferReaper.
    {
        let env = InlineReaperTestEnv::new();
        let list_a = env.make_list();
        let list_b = env.make_list();

        let (ptr_a, buf_id) = env.alloc_inline(&list_a);
        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .ensure_recording_epoch();
        drop(list_a);

        assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(env.reaper.pending_count(), 1);

        list_b
            .state
            .recording
            .lock()
            .unwrap()
            .release_recording_epoch();
        assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
        assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
        assert!(env.dyn_host.buffer_desc(buf_id).is_err());
        assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn xbox_slot_148_reset_does_not_block_on_unfinished_ticket() {
    let env = InlineReaperTestEnv::new();
    let (fence1, q1) = env.make_queue();
    let list_a = env.make_list();

    let (ptr_a, buf_id) = env.alloc_inline(&list_a);
    env.submit_list_on_queue(&list_a, &q1, 1);

    // fence1 stays at 0 (unfinished). Reset must return S_OK immediately without blocking.
    let cl_addr = list_a.as_void_ptr() as usize;
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let hr = unsafe {
            cmd_reset_inner(
                cl_addr as *mut c_void,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        let _ = tx.send(hr);
    });
    let hr = rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("Reset() must not block waiting on unfinished queue fence");
    handle.join().expect("reset thread join");
    assert_eq!(hr, S_OK);
    assert!(env.buffer_addrs.resolve(ptr_a as u64).is_none());
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 0);
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 0);
    assert_eq!(env.reaper.pending_count(), 1);

    env.dyn_host.signal_fence(fence1, 1).expect("signal fence1");
    assert_eq!(env.reaper.reap_completed(&*env.dyn_host), 1);
    assert_eq!(env.host.destroyed_buffers.load(Ordering::Relaxed), 1);
    assert!(env.dyn_host.buffer_desc(buf_id).is_err());
    assert_eq!(env.allocator.free_calls.load(Ordering::Relaxed), 1);
}
