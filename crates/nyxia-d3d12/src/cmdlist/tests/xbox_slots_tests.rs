use super::*;
use crate::cmdlist::xbox_slots::{
    xbox_cmdlist_ext_slot_70, xbox_cmdlist_ext_slot_75, xbox_cmdlist_ext_slot_85,
    xbox_cmdlist_ext_slot_86, xbox_cmdlist_ext_slot_101, xbox_cmdlist_ext_slot_126,
    xbox_cmdlist_ext_slot_142,
};
use crate::resource::{UploadTracker, new_resource};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_COPY_LOCATION_UNION,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_SAMPLE_DESC,
};
use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension};

type OmSetDepthBoundsFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32, f32));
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
        .id;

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
