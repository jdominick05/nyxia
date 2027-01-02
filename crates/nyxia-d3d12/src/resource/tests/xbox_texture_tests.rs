use super::*;
use crate::com::E_FAIL;
use crate::types::{D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_B4G4R4A4_UNORM};

#[test]
fn xbox_texture_layout_linear_vs_nonlinear_and_rejections() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R32_TYPELESS,
    };

    let rd_linear = make_tex_desc(
        4,
        2,
        2,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let l_xbox = compute_xbox_texture_layout(&rd_linear).unwrap();
    let mut rd_rm = rd_linear;
    rd_rm.layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    let l_rm = compute_xbox_texture_layout(&rd_rm).unwrap();
    assert_eq!(l_xbox, l_rm);
    assert_eq!(l_xbox.mip_levels, 2);
    assert_eq!(l_xbox.array_size, 2);
    assert_eq!(l_xbox.subresources.len(), 4);
    // Mip 0: 4x2 RGBA8 -> 16B raw, 256B linear pitch -> 512B.
    assert_eq!(l_xbox.subresources[0].row_bytes, 16);
    assert_eq!(l_xbox.subresources[0].row_pitch, 256);
    assert_eq!(l_xbox.subresources[0].size, 512);
    assert_eq!(l_xbox.subresources[0].offset, 0);
    // Mip 1: 2x1 RGBA8 -> 8B raw, 256B linear pitch -> 256B.
    assert_eq!(l_xbox.subresources[1].row_bytes, 8);
    assert_eq!(l_xbox.subresources[1].row_pitch, 256);
    assert_eq!(l_xbox.subresources[1].size, 256);
    assert_eq!(l_xbox.subresources[1].offset, 512);
    // Slice 1 starts at 768.
    assert_eq!(l_xbox.subresources[2].offset, 768);
    assert_eq!(l_xbox.subresources[3].offset, 768 + 512);
    assert_eq!(l_xbox.total_size, 1536);

    // Non-linear keeps tight pitch.
    let rd_nl = make_tex_desc(
        4,
        2,
        1,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let l_nl = compute_xbox_texture_layout(&rd_nl).unwrap();
    assert_eq!(l_nl.subresources[0].row_pitch, 16);
    assert_eq!(l_nl.subresources[0].size, 32);
    assert_eq!(l_nl.subresources[1].offset, 32);
    assert_eq!(l_nl.subresources[1].row_pitch, 8);
    assert_eq!(l_nl.subresources[1].size, 8);
    assert_eq!(l_nl.total_size, 40);

    // mip_levels == 0 expands full mip chain.
    let rd_auto_mip = make_tex_desc(
        4,
        4,
        1,
        0,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    assert_eq!(
        compute_xbox_texture_layout(&rd_auto_mip)
            .unwrap()
            .mip_levels,
        3
    );

    // 3D texture halves depth per mip and has array_size == 1.
    let mut rd_3d = rd_auto_mip;
    rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd_3d.depth_or_array_size = 4;
    let l_3d = compute_xbox_texture_layout(&rd_3d).unwrap();
    assert_eq!(l_3d.array_size, 1);
    assert_eq!(l_3d.subresources[0].depth, 4);
    assert_eq!(l_3d.subresources[1].depth, 2);
    assert_eq!(l_3d.subresources[2].depth, 1);

    // Rejections: MSAA, depth-stencil flag/format, typeless, unknown format, zero width.
    let mut rd_msaa = rd_nl;
    rd_msaa.sample_desc.count = 4;
    assert!(compute_xbox_texture_layout(&rd_msaa).is_none());

    let mut rd_ds_flag = rd_nl;
    rd_ds_flag.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert!(compute_xbox_texture_layout(&rd_ds_flag).is_none());

    let mut rd_ds_fmt = rd_nl;
    rd_ds_fmt.format = DXGI_FORMAT_D32_FLOAT;
    assert!(compute_xbox_texture_layout(&rd_ds_fmt).is_none());

    let mut rd_typeless = rd_nl;
    rd_typeless.format = DXGI_FORMAT_R32_TYPELESS;
    assert!(compute_xbox_texture_layout(&rd_typeless).is_none());

    let mut rd_unknown = rd_nl;
    rd_unknown.format = DXGI_FORMAT_UNKNOWN;
    assert!(compute_xbox_texture_layout(&rd_unknown).is_none());

    let mut rd_zero = rd_nl;
    rd_zero.width = 0;
    assert!(compute_xbox_texture_layout(&rd_zero).is_none());
}

#[test]
fn xbox_texture_map_unmap_subresources_and_state_transitions() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        4,
        2,
        1,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let base_ptr = guest.as_ptr() as usize;
    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::Undefined,
    );
    let backing = res.state.inner.xbox_texture_backing.as_ref().unwrap();
    let res_ptr = res.as_void_ptr();

    // Map(0) returns base_addr; Map(1) returns base_addr + sub1.offset.
    let mut p0: *mut c_void = std::ptr::null_mut();
    let mut p1: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
        S_OK
    );
    assert_eq!(p0 as usize, base_ptr);
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res_ptr, 1, std::ptr::null(), &mut p1) },
        S_OK
    );
    assert_eq!(p1 as usize, base_ptr + layout.subresources[1].offset);
    assert_eq!(backing.map_count.load(Ordering::Acquire), 2);

    // Empty written range skips upload and decrements map_count.
    let empty = D3D12_RANGE { begin: 0, end: 0 };
    unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &empty) };
    assert_eq!(backing.map_count.load(Ordering::Acquire), 1);
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Write sentinel bytes to mip 0 and mip 1; Unmap(0, NULL) uploads both with
    // Undefined -> CopyDest -> Common.
    guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    let m1_off = layout.subresources[1].offset;
    guest[m1_off..m1_off + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    unsafe { ((*res.vtbl).unmap)(res_ptr, 0, std::ptr::null()) };
    assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 2);
        assert_eq!(st.captured_copies[0].0.buffer_offset, 0);
        assert_eq!(&st.captured_copies[0].1[0..4], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(st.captured_copies[1].0.buffer_offset, 512);
        assert_eq!(
            &st.captured_copies[1].1[512..516],
            &[0xAA, 0xBB, 0xCC, 0xDD]
        );
        assert_eq!(st.barriers[0].before, GpuResourceState::Undefined);
        assert_eq!(st.barriers[0].after, GpuResourceState::CopyDest);
        assert_eq!(st.barriers[2].before, GpuResourceState::CopyDest);
        assert_eq!(st.barriers[2].after, GpuResourceState::Common);
        assert_eq!(st.wait_idle_calls, 0);
    }

    // Update tracked state of subresource 1 to UnorderedAccess; Map(0) + Unmap(1, NULL)
    // must transition subresource 1 from UnorderedAccess -> CopyDest -> UnorderedAccess
    // and saturate map_count to 0.
    state.lock().unwrap().captured_copies.clear();
    state.lock().unwrap().barriers.clear();
    backing.update_tracked_state_range(Some(1), GpuResourceState::UnorderedAccess);
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
        S_OK
    );
    guest[m1_off..m1_off + 4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
    unsafe { ((*res.vtbl).unmap)(res_ptr, 1, std::ptr::null()) };
    assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
        assert_eq!(&st.captured_copies[0].1[0..4], &[0x55, 0x66, 0x77, 0x88]);
        assert_eq!(st.barriers[0].before, GpuResourceState::UnorderedAccess);
        assert_eq!(st.barriers[0].after, GpuResourceState::CopyDest);
        assert_eq!(st.barriers[1].before, GpuResourceState::CopyDest);
        assert_eq!(st.barriers[1].after, GpuResourceState::UnorderedAccess);
        assert_eq!(st.wait_idle_calls, 0);
    }

    // Map(0) + Unmap(0, Some(sub1_range)) selects only subresource 1.
    state.lock().unwrap().captured_copies.clear();
    state.lock().unwrap().barriers.clear();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
        S_OK
    );
    let mip1_range = D3D12_RANGE {
        begin: m1_off,
        end: m1_off + 4,
    };
    unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &mip1_range) };
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
    }

    // Map(0) + Unmap(0, Some(past-end range)) falls back to subresource 0.
    state.lock().unwrap().captured_copies.clear();
    state.lock().unwrap().barriers.clear();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res_ptr, 0, std::ptr::null(), &mut p0) },
        S_OK
    );
    let local_range = D3D12_RANGE {
        begin: layout.total_size + 16,
        end: layout.total_size + 32,
    };
    unsafe { ((*res.vtbl).unmap)(res_ptr, 0, &local_range) };
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 0);
        assert_eq!(st.barriers[0].before, GpuResourceState::Common);
        assert_eq!(st.wait_idle_calls, 0);
    }
}

#[test]
fn xbox_texture_map_rejects_default_out_of_range_and_uncommitted() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        2,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let default_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );
    let mut p: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*default_res.vtbl).map)(default_res.as_void_ptr(), 0, std::ptr::null(), &mut p)
        },
        E_INVALIDARG
    );

    let guest = vec![0u8; 16];
    let (placed_res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::Common,
    );
    assert_eq!(
        unsafe { ((*placed_res.vtbl).map)(placed_res.as_void_ptr(), 5, std::ptr::null(), &mut p) },
        E_INVALIDARG
    );

    // Uncommitted query returns E_FAIL.
    let bad_tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let bad_backing = Arc::new(XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        compute_xbox_texture_layout(&rd).unwrap(),
        Arc::new(|_| None),
        rd.format,
        Format::R8G8B8A8Unorm,
        bad_tex_id,
        GpuResourceState::Common,
    ));
    let bad_res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: bad_tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Device,
        0,
        &tracker,
        bad_backing,
        Box::new(|| {}),
    );
    assert_eq!(
        unsafe { ((*bad_res.vtbl).map)(bad_res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
        E_FAIL
    );
}

#[test]
fn xbox_texture_b4g4r4a4_map_unmap_unpacks_to_b8g8r8a8() {
    use crate::types::D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        2,
        2,
        1,
        1,
        DXGI_FORMAT_B4G4R4A4_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    // Row 0: (B=0x1, G=0x2, R=0x3, A=0xF) and (B=0xA, G=0xB, R=0xC, A=0xD)
    guest[0..2].copy_from_slice(&0xF321u16.to_le_bytes());
    guest[2..4].copy_from_slice(&0xDCBAu16.to_le_bytes());
    // Row 1 at 256-byte linear pitch.
    guest[256..258].copy_from_slice(&0x8420u16.to_le_bytes());
    guest[258..260].copy_from_slice(&0xFFFFu16.to_le_bytes());

    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::B8G8R8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let mut p: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
        S_OK
    );
    unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };

    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 1);
    let (copy, staging) = &st.captured_copies[0];
    assert_eq!(copy.row_pitch, 256);
    assert_eq!(
        &staging[0..8],
        &[0x11, 0x22, 0x33, 0xFF, 0xAA, 0xBB, 0xCC, 0xDD]
    );
    assert_eq!(
        &staging[256..264],
        &[0x00, 0x22, 0x44, 0x88, 0xFF, 0xFF, 0xFF, 0xFF]
    );
    assert_eq!(st.wait_idle_calls, 0);
}

#[test]
fn xbox_texture_persistent_map_upload_tracker_flush_async() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        4,
        2,
        1,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );

    let mut p: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
        S_OK
    );

    // Clean persistent map skips upload.
    tracker.flush_all_mapped().unwrap();
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Dirty only subresource 1; flush uploads only subresource 1 with no wait_idle.
    let m1_off = layout.subresources[1].offset;
    guest[m1_off..m1_off + 4].copy_from_slice(&[1, 2, 3, 4]);
    tracker.flush_all_mapped().unwrap();
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
        assert_eq!(st.wait_idle_calls, 0);
    }

    // Subsequent flush without edits skips upload.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    assert_eq!(state.lock().unwrap().wait_idle_calls, 0);
}

#[test]
fn xbox_texture_staging_reap_and_drop_waits_fence_not_idle() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        ..Default::default()
    }));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        2,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let guest = vec![7u8; 16];
    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::Common,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());

    backing.upload_subresources(&host, &[0]).unwrap();
    backing.upload_subresources(&host, &[0]).unwrap();
    assert!(state.lock().unwrap().destroyed_buffers.is_empty());

    // Advance completed fence value to 1: staging buffer #0 is reaped into the pool and reused
    // by upload #3 without allocating a third buffer or destroying buffer #0 early.
    state.lock().unwrap().override_fence_value = Some(1);
    backing.upload_subresources(&host, &[0]).unwrap();
    let (buf0, buf1) = {
        let st = state.lock().unwrap();
        assert_eq!(st.created_buffers.len(), 2);
        assert!(st.destroyed_buffers.is_empty());
        assert_eq!(st.captured_copies[2].0.buffer, st.created_buffers[0]);
        (st.created_buffers[0], st.created_buffers[1])
    };
    drop(backing);
    drop(res);

    {
        let st = state.lock().unwrap();
        assert_eq!(st.wait_idle_calls, 0);
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 3);
        assert!(st.destroyed_buffers.contains(&buf0));
        assert!(st.destroyed_buffers.contains(&buf1));
        assert_eq!(st.destroyed_fences.len(), 1);
    }

    // If wait_fence fails on drop, pending staging buffers and fence stay alive.
    let fail_state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        fail_wait_fence: true,
        ..Default::default()
    }));
    let fail_host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&fail_state));
    let (fail_res, _) = make_placed_xbox_tex(
        Arc::clone(&fail_host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::Common,
    );
    let fail_backing = Arc::clone(fail_res.state.inner.xbox_texture_backing.as_ref().unwrap());
    fail_backing.upload_subresources(&fail_host, &[0]).unwrap();
    drop(fail_backing);
    drop(fail_res);

    let fst = fail_state.lock().unwrap();
    assert_eq!(fst.wait_idle_calls, 0);
    assert_eq!(fst.wait_fence_calls.len(), 1);
    assert!(fst.destroyed_buffers.is_empty());
    assert!(fst.destroyed_textures.is_empty());
    assert!(fst.destroyed_fences.is_empty());
}

#[test]
fn xbox_texture_r32g32b32_float_staging_uses_lcm_pitch_and_offset() {
    use crate::types::D3D12_TEXTURE_LAYOUT_XBOX_LINEAR;

    const DXGI_FORMAT_R32G32B32_FLOAT: DXGI_FORMAT = 6;
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        4,
        2,
        1,
        2,
        DXGI_FORMAT_R32G32B32_FLOAT,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    // Guest linear layout stays 256-byte row-pitch aligned.
    assert_eq!(layout.subresources[0].row_bytes, 48);
    assert_eq!(layout.subresources[0].row_pitch, 256);
    assert_eq!(layout.subresources[1].row_bytes, 24);
    assert_eq!(layout.subresources[1].row_pitch, 256);

    let mut guest = vec![0u8; layout.total_size];
    guest[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    let m1_off = layout.subresources[1].offset;
    guest[m1_off..m1_off + 4].copy_from_slice(&2.0f32.to_le_bytes());

    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R32G32B32Float,
        GpuResourceState::Common,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
    backing.upload_subresources(&host, &[0, 1]).unwrap();

    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 2);
    // lcm(256, 12) = 768 for staging row_pitch; lcm(512, 12) = 1536 for staging buffer_offset.
    assert_eq!(st.captured_copies[0].0.buffer_offset, 0);
    assert_eq!(st.captured_copies[0].0.row_pitch, 768);
    assert_eq!(st.captured_copies[1].0.buffer_offset, 1536);
    assert_eq!(st.captured_copies[1].0.row_pitch, 768);
    assert_eq!(&st.captured_copies[0].1[0..4], &1.0f32.to_le_bytes());
    assert_eq!(&st.captured_copies[1].1[1536..1540], &2.0f32.to_le_bytes());
}

#[test]
fn unmapped_linear_placed_xbox_texture_auto_flushes_dirty_subresources() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    for layout_val in [
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    ] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(4, 2, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM, layout_val);
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        let (_res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );

        // Clean unmapped linear texture skips upload.
        tracker.flush_all_mapped().unwrap();
        assert!(state.lock().unwrap().captured_copies.is_empty());

        // Direct CPU write without Map()/Unmap() flushes only dirty subresource 1.
        let m1_off = layout.subresources[1].offset;
        guest[m1_off..m1_off + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        tracker.flush_all_mapped().unwrap();
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 1);
            assert_eq!(st.captured_copies[0].0.texture.subresource.base_mip, 1);
            assert_eq!(st.wait_idle_calls, 0);
        }

        // Re-flush with no further writes skips upload.
        tracker.flush_all_mapped().unwrap();
        assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    }
}

#[test]
fn unmapped_gpu_writable_and_nonlinear_xbox_textures_do_not_auto_flush() {
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    for (layout_val, flags) in [
        (
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
        (D3D12_TEXTURE_LAYOUT_UNKNOWN, 0),
    ] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let base_rd = make_tex_desc(4, 2, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, layout_val);
        let layout = compute_xbox_texture_layout(&base_rd).unwrap();
        let mut rd = base_rd;
        rd.flags = flags;
        let guest = vec![0x5Au8; layout.total_size];
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                rd.width as u32,
                rd.height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let query = readable_query_for(guest.as_ptr() as usize, guest.len());
        let backing = Arc::new(XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            layout,
            query,
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
        ));
        let _res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
            0,
            MemoryClass::Device,
            0,
            &tracker,
            backing,
            Box::new(|| {}),
        );
        tracker.flush_all_mapped().unwrap();
        assert!(
            state.lock().unwrap().captured_copies.is_empty(),
            "layout={layout_val:#x} flags={flags:#x} must NOT auto-flush when unmapped"
        );
    }
}

#[test]
fn inline_xbox_texture_dirty_sync_and_drop_safety() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let backing = Arc::new(XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    ));
    tracker.register_inline_xbox_texture(&host, &backing);

    // Clean inline texture skips upload.
    tracker.flush_all_mapped().unwrap();
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Post-registration direct CPU write flushes via UploadTracker.
    guest[0..4].copy_from_slice(&[10, 20, 30, 40]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);

    // Drop safety (1): destroy_host_resources marks destroyed even while backing Arc is held.
    guest[4..8].copy_from_slice(&[50, 60, 70, 80]);
    assert!(backing.destroy_host_resources(&*host));
    assert!(backing.is_destroyed());
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);

    // Drop safety (2): dropping host and backing before flush_all_mapped is a clean no-op.
    let host2: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let layout2 = compute_xbox_texture_layout(&rd).unwrap();
    let guest2 = vec![0x77u8; layout2.total_size];
    let tex_id2 = host2
        .create_texture(&TextureDesc::texture_2d(
            4,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let query2 = readable_query_for(guest2.as_ptr() as usize, guest2.len());
    let backing2 = Arc::new(XboxTextureGuestBacking::new(
        guest2.as_ptr() as usize,
        layout2,
        query2,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id2,
        GpuResourceState::ShaderResource,
    ));
    tracker.register_inline_xbox_texture(&host2, &backing2);
    drop(backing2);
    drop(host2);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
}

#[test]
fn mapped_once_nonlinear_xbox_texture_auto_flushes_after_unmap() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
    assert!(!backing.ever_mapped.load(Ordering::Acquire));

    // Before the first Map(), a non-linear texture does not auto-flush.
    guest[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    tracker.flush_all_mapped().unwrap();
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Map -> write -> Unmap uploads the initial bytes and latches ever_mapped.
    let mut p: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
        S_OK
    );
    assert!(backing.ever_mapped.load(Ordering::Acquire));
    guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };
    assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(&st.captured_copies[0].1[0..4], &[0x11, 0x22, 0x33, 0x44]);
    }

    // Subsequent flush with no edits skips upload.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);

    // Post-Unmap CPU write auto-flushes because ever_mapped == true and not GPU-writable.
    guest[0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    tracker.flush_all_mapped().unwrap();
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 2);
        assert_eq!(&st.captured_copies[1].1[0..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
    }

    // Clean re-flush skips upload again.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 2);
}

#[test]
fn mapped_once_gpu_writable_xbox_texture_does_not_auto_flush() {
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    for flags in [
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let mut rd = make_tex_desc(
            4,
            2,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_TEXTURE_LAYOUT_UNKNOWN,
        );
        rd.flags = flags;
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Common,
        );
        let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());

        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
            S_OK
        );
        assert!(backing.ever_mapped.load(Ordering::Acquire));
        unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };
        assert_eq!(backing.map_count.load(Ordering::Acquire), 0);
        state.lock().unwrap().captured_copies.clear();

        // After Unmap, a GPU-writable texture must NOT auto-flush CPU bytes over GPU output,
        // and a redundant Unmap while map_count == 0 must also be ignored.
        guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        tracker.flush_all_mapped().unwrap();
        assert!(
            state.lock().unwrap().captured_copies.is_empty(),
            "flags={flags:#x} must NOT auto-flush after Unmap when map_count == 0"
        );
        unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };
        assert!(
            state.lock().unwrap().captured_copies.is_empty(),
            "flags={flags:#x} redundant Unmap at map_count == 0 must NOT upload"
        );
    }
}

#[test]
fn xbox_texture_layout_rejects_unsupported_gfx10_modes_fail_closed() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    // All six supported non-XOR 2D modes succeed.
    for layout in [
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
    ] {
        let rd = make_tex_desc(64, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, layout);
        let computed = compute_xbox_texture_layout(&rd).expect("supported 2D mode");
        assert!(computed.is_tiled());
    }

    // Unsupported XOR / unknown modes in 0x101..=0x1FF fail closed.
    for layout in [
        0x103u32, 0x104, 0x107, 0x108, 0x10B, 0x115, 0x116, 0x119, 0x1FF,
    ] {
        let rd = make_tex_desc(64, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, layout);
        assert!(
            compute_xbox_texture_layout(&rd).is_none(),
            "layout={layout:#x} should fail closed"
        );
    }

    // 3D supports only SW_4KB_S (0x105) and SW_64KB_S (0x109).
    for (layout, expected_ok) in [
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S, false),
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D, false),
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, true),
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D, false),
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S, true),
        (D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, false),
    ] {
        let mut rd = make_tex_desc(17, 17, 17, 1, DXGI_FORMAT_R8G8B8A8_UNORM, layout);
        rd.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(
            compute_xbox_texture_layout(&rd).is_some(),
            expected_ok,
            "3D layout={layout:#x}"
        );
    }
}

#[test]
fn async_tiled_texture_uploads_on_post_creation_population_and_prunes() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let backing = Arc::new(XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout.clone(),
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    ));

    // All-zero at creation: no upload submitted, subresource 0 marked pending.
    assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
    assert!(backing.has_pending_unpopulated());
    assert!(state.lock().unwrap().captured_copies.is_empty());
    tracker.register_inline_xbox_texture(&host, &backing);

    // Still zero on submit -> no upload.
    tracker.flush_all_mapped().unwrap();
    assert!(backing.has_pending_unpopulated());
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Populate guest memory with swizzled RGBA8 data (simulating DirectStorage completion).
    let expected_linear: Vec<u8> = (0usize..(32 * 32 * 4))
        .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
        .collect();
    swizzle_subresource_2d(
        DetileParams2d {
            mode: Gfx10SwizzleMode::Sw4KBS,
            elem_bytes: 4,
            width_el: 32,
            height_el: 32,
            padded_width_el: layout.subresources[0].padded_width,
            base_offset: 0,
            tail_coord_x: 0,
            tail_coord_y: 0,
        },
        &expected_linear,
        &mut guest,
    );

    tracker.flush_all_mapped().unwrap();
    assert!(!backing.has_pending_unpopulated());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        let (copy, staging) = &st.captured_copies[0];
        assert_eq!(copy.row_pitch, 256);
        for y in 0..32usize {
            let src_start = y * (32 * 4);
            let dst_start = y * 256;
            assert_eq!(
                &staging[dst_start..dst_start + 32 * 4],
                &expected_linear[src_start..src_start + 32 * 4],
                "detiled row {y} mismatch"
            );
        }
    }

    // Mutating guest memory AFTER population without Map() must NOT re-scan/re-upload
    // (inline tiled texture is done and pruned on next flush).
    guest.fill(0xFE);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
}

#[test]
fn progressive_partial_mip_chain_tiled_upload() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_BC1_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        64,
        64,
        1,
        5,
        DXGI_FORMAT_BC1_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    assert_eq!(layout.total_size, 4096);
    assert_eq!(layout.first_mip_in_tail, 0);
    let mut guest = vec![0u8; layout.total_size];

    let write_mip = |buf: &mut [u8], mip_idx: usize, fill: u8| {
        let sub = &layout.subresources[mip_idx];
        let data = vec![fill; sub.logical_size];
        swizzle_subresource_2d(
            DetileParams2d {
                mode: Gfx10SwizzleMode::Sw4KBS,
                elem_bytes: 8,
                width_el: sub.row_bytes / 8,
                height_el: sub.rows,
                padded_width_el: sub.padded_width,
                base_offset: sub.offset,
                tail_coord_x: sub.mip_tail_coord_x,
                tail_coord_y: sub.mip_tail_coord_y,
            },
            &data,
            buf,
        );
    };

    // Initially populate only mip 4 (coarsest tail mip).
    write_mip(&mut guest, 4, 0x44);

    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::Bc1Unorm,
        GpuResourceState::ShaderResource,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
    let uploaded0 = backing.upload_initial_or_mark_pending(&host, true, true);
    assert_eq!(uploaded0, layout.subresources[4].logical_size as u64);
    assert!(backing.has_pending_unpopulated());
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    assert_eq!(
        state.lock().unwrap().captured_copies[0]
            .0
            .texture
            .subresource
            .base_mip,
        4
    );

    // Populate mips 0..=3 later and flush progressively.
    for mip in 0..4 {
        write_mip(&mut guest, mip, (0x10 + mip) as u8);
    }
    tracker.flush_all_mapped().unwrap();
    assert!(!backing.has_pending_unpopulated());
    assert_eq!(state.lock().unwrap().captured_copies.len(), 5);

    // Further submit is a zero-work no-op.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 5);
}

#[test]
fn tiled_b4g4r4a4_detiles_and_unpacks_to_b8g8r8a8() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S;

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        16,
        8,
        1,
        1,
        DXGI_FORMAT_B4G4R4A4_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    // Pixel (0,0) = 0xF123 (A=0xF, R=0x1, G=0x2, B=0x3 -> BGRA = [0x33, 0x22, 0x11, 0xFF]).
    // Pixel (15,7) = 0x8ABC (A=0x8, R=0xA, G=0xB, B=0xC -> BGRA = [0xCC, 0xBB, 0xAA, 0x88]).
    let mut linear = vec![0u8; 16 * 8 * 2];
    linear[0..2].copy_from_slice(&0xF123u16.to_le_bytes());
    let last = (7 * 16 + 15) * 2;
    linear[last..last + 2].copy_from_slice(&0x8ABCu16.to_le_bytes());
    swizzle_subresource_2d(
        DetileParams2d {
            mode: Gfx10SwizzleMode::Sw256BS,
            elem_bytes: 2,
            width_el: 16,
            height_el: 8,
            padded_width_el: layout.subresources[0].padded_width,
            base_offset: 0,
            tail_coord_x: 0,
            tail_coord_y: 0,
        },
        &linear,
        &mut guest,
    );
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            8,
            Format::B8G8R8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let backing = XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::B8G8R8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    let uploaded = backing.upload_subresources(&host, &[0]).unwrap();
    assert_eq!(uploaded, (16 * 8 * 2) as u64);
    let st = state.lock().unwrap();
    let (copy, staging) = &st.captured_copies[0];
    assert_eq!(&staging[0..4], &[0x33, 0x22, 0x11, 0xFF]);
    let off = 7 * copy.row_pitch as usize + 15 * 4;
    assert_eq!(&staging[off..off + 4], &[0xCC, 0xBB, 0xAA, 0x88]);
}

#[test]
fn tiled_texture_truncated_guest_range_reads_prefix_safely() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd = make_tex_desc(
        33,
        17,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    // Guest allocation is deliberately smaller than padded total_size (only 128 bytes readable).
    let mut guest = vec![0u8; 128];
    guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            33,
            17,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let backing = XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    assert_eq!(backing.readable_guest_len(), 128);
    assert!(backing.upload_subresources(&host, &[0]).unwrap() > 0);
    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 1);
    assert_eq!(&st.captured_copies[0].1[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
}

#[test]
fn mapped_tiled_texture_reuploads_modified_detiled_bytes() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let mut guest = vec![0u8; layout.total_size];
    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
    let mut p: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut p) },
        S_OK
    );
    let mut linear = vec![0u8; 32 * 32 * 4];
    linear[0..4].copy_from_slice(&[1, 2, 3, 4]);
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: 32,
        height_el: 32,
        padded_width_el: layout.subresources[0].padded_width,
        base_offset: 0,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    swizzle_subresource_2d(params, &linear, &mut guest);
    unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };
    assert!(backing.ever_mapped.load(Ordering::Acquire));
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    assert_eq!(
        &state.lock().unwrap().captured_copies[0].1[0..4],
        &[1, 2, 3, 4]
    );

    // Modify element (31, 31) and ensure submit-time auto-flush detects and detiles it.
    let last = (31 * 32 + 31) * 4;
    linear[last..last + 4].copy_from_slice(&[9, 8, 7, 6]);
    swizzle_subresource_2d(params, &linear, &mut guest);
    tracker.flush_all_mapped().unwrap();
    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 2);
    let off = 31 * st.captured_copies[1].0.row_pitch as usize + 31 * 4;
    assert_eq!(&st.captured_copies[1].1[off..off + 4], &[9, 8, 7, 6]);
}

#[derive(Default)]
struct FenceTrackState {
    created_fences: Vec<FenceId>,
    destroyed_fences: Vec<FenceId>,
    created_buffers: Vec<BufferId>,
    destroyed_buffers: Vec<BufferId>,
    wait_fence_calls: Vec<(FenceId, u64)>,
    override_fence_value: Option<u64>,
    fail_wait_fence: bool,
    on_fence_value: Option<Arc<dyn Fn(FenceId) + Send + Sync>>,
    on_wait_fence: Option<Arc<dyn Fn(FenceId, u64) + Send + Sync>>,
    on_host_io: Option<Arc<dyn Fn(&str) + Send + Sync>>,
}

struct FenceTrackHost {
    inner: MockHost,
    state: Arc<Mutex<FenceTrackState>>,
}

impl FenceTrackHost {
    fn new() -> (Arc<Self>, Arc<Mutex<FenceTrackState>>) {
        let state = Arc::new(Mutex::new(FenceTrackState::default()));
        (
            Arc::new(Self {
                inner: MockHost::new(),
                state: Arc::clone(&state),
            }),
            state,
        )
    }

    fn notify_io(&self, op: &str) {
        let hook = self.state.lock().unwrap().on_host_io.clone();
        if let Some(cb) = hook {
            cb(op);
        }
    }
}

impl HostGpu for FenceTrackHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.notify_io("create_buffer");
        let id = self.inner.create_buffer(desc)?;
        self.state.lock().unwrap().created_buffers.push(id);
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.notify_io("destroy_buffer");
        self.state.lock().unwrap().destroyed_buffers.push(buffer);
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.notify_io("map_buffer");
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.notify_io("unmap_buffer");
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.notify_io("create_command_list");
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.notify_io("copy_buffer_to_texture");
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.notify_io("create_fence");
        let id = self.inner.create_fence(initial_value)?;
        self.state.lock().unwrap().created_fences.push(id);
        Ok(id)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.state.lock().unwrap().destroyed_fences.push(fence);
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        let hook = self.state.lock().unwrap().on_fence_value.clone();
        if let Some(cb) = hook {
            cb(fence);
        }
        if let Some(val) = self.state.lock().unwrap().override_fence_value {
            return Ok(val);
        }
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.notify_io("submit");
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let (fail, hook) = {
            let mut st = self.state.lock().unwrap();
            st.wait_fence_calls.push((fence, value));
            (st.fail_wait_fence, st.on_wait_fence.clone())
        };
        if let Some(cb) = hook {
            cb(fence, value);
        }
        if fail {
            return Err(GpuError::DeviceLost);
        }
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn shared_staging_reaper_uses_one_fence_reaps_on_flush_and_drains_on_device_drop() {
    use crate::device::{DeviceOrigin, create_device_with_callbacks_and_origin};
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let (concrete_host, track) = FenceTrackHost::new();
    let host: Arc<dyn HostGpu> = concrete_host;
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = Arc::clone(&dev.state.upload_tracker);
    track.lock().unwrap().override_fence_value = Some(0);

    let rd = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let guest = vec![0x42u8; layout.total_size];
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());

    let mut backings = Vec::new();
    for _ in 0..8 {
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                32,
                32,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            guest.as_ptr() as usize,
            layout.clone(),
            Arc::clone(&query),
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::ShaderResource,
            Arc::clone(tracker.staging_reaper()),
        ));
        assert!(backing.upload_initial_or_mark_pending(&host, true, true) > 0);
        backings.push(backing);
    }

    // All 8 one-shot uploads share ONE fence and hold 8 pending staging buffers.
    {
        let st = track.lock().unwrap();
        assert_eq!(st.created_fences.len(), 1);
        assert_eq!(st.created_buffers.len(), 8);
        assert!(st.destroyed_buffers.is_empty());
    }
    assert_eq!(tracker.staging_reaper().pending_staging_count(), 8);

    // Non-blocking flush at fence value 0 reaps nothing.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.staging_reaper().pending_staging_count(), 8);

    // Advancing fence value to 5 reaps 5 completed staging buffers into the reusable pool on
    // flush_all_mapped without requiring a second upload to any texture.
    track.lock().unwrap().override_fence_value = Some(5);
    tracker.flush_all_mapped().unwrap();
    {
        let st = track.lock().unwrap();
        assert!(st.destroyed_buffers.is_empty());
        assert!(st.destroyed_fences.is_empty());
    }
    assert_eq!(tracker.staging_reaper().pending_staging_count(), 3);
    assert_eq!(tracker.staging_reaper().pooled_staging_count(), 5);

    // Destroying an earlier completed backing (ticket 3) does not wait or destroy the shared fence.
    assert!(backings[2].destroy_host_resources(&*host));
    {
        let st = track.lock().unwrap();
        assert!(st.wait_fence_calls.is_empty());
        assert!(st.destroyed_fences.is_empty());
    }

    // Destroying backing with ticket 8 waits up to 8 on the shared fence and reaps remaining
    // buffers into the pool without destroying the shared fence.
    assert!(backings[7].destroy_host_resources(&*host));
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 8);
        assert!(st.destroyed_buffers.is_empty());
        assert!(st.destroyed_fences.is_empty());
    }
    assert_eq!(tracker.staging_reaper().pending_staging_count(), 0);
    assert_eq!(tracker.staging_reaper().pooled_staging_count(), 8);

    // Dropping DeviceState while backings still survive waits/reaps and destroys pooled buffers
    // without destroying the shared fence; dropping the final Arc destroys the single shared
    // fence via Drop.
    drop(tracker);
    drop(dev);
    {
        let st = track.lock().unwrap();
        assert_eq!(st.created_fences.len(), 1);
        assert_eq!(st.destroyed_buffers.len(), 8);
        assert!(st.destroyed_fences.is_empty());
    }
    drop(backings);
    {
        let st = track.lock().unwrap();
        assert_eq!(st.created_fences.len(), 1);
        assert_eq!(st.destroyed_fences, st.created_fences);
    }

    // When DeviceState is the sole owner at drop time, it destroys the shared fence immediately.
    let (sole_concrete, sole_track) = FenceTrackHost::new();
    let sole_host: Arc<dyn HostGpu> = sole_concrete;
    let sole_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&sole_host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let sole_tex = sole_host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let sole_backing = XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        sole_tex,
        GpuResourceState::ShaderResource,
        Arc::clone(sole_dev.state.upload_tracker.staging_reaper()),
    );
    assert!(sole_backing.upload_initial_or_mark_pending(&sole_host, true, true) > 0);
    drop(sole_backing);
    drop(sole_dev);
    {
        let sst = sole_track.lock().unwrap();
        assert_eq!(sst.created_fences.len(), 1);
        assert_eq!(sst.destroyed_fences, sst.created_fences);
        assert_eq!(sst.destroyed_buffers.len(), 1);
    }

    // Fail-closed: if DeviceState::drop's wait_fence fails, pending staging buffer and fence stay alive.
    let (fail_concrete, fail_track) = FenceTrackHost::new();
    let fail_host: Arc<dyn HostGpu> = fail_concrete;
    let fail_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&fail_host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    {
        let mut fst = fail_track.lock().unwrap();
        fst.override_fence_value = Some(0);
        fst.fail_wait_fence = true;
    }
    let fail_tex = fail_host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let fail_backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        fail_tex,
        GpuResourceState::ShaderResource,
        Arc::clone(fail_dev.state.upload_tracker.staging_reaper()),
    ));
    assert!(fail_backing.upload_initial_or_mark_pending(&fail_host, true, true) > 0);
    drop(fail_dev);
    let fst = fail_track.lock().unwrap();
    assert_eq!(fst.created_fences.len(), 1);
    assert!(fst.destroyed_fences.is_empty());
    assert!(fst.destroyed_buffers.is_empty());
}

#[test]
fn static_unmapped_tiled_texture_skips_last_flushed_until_mapped() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    // Static unmapped tiled texture skips last_flushed allocation.
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let mut guest_tiled = vec![0u8; tiled_layout.total_size];
    let mut linear = vec![0u8; 32 * 32 * 4];
    linear[0..4].copy_from_slice(&[1, 2, 3, 4]);
    let params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: 32,
        height_el: 32,
        padded_width_el: tiled_layout.subresources[0].padded_width,
        base_offset: 0,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    swizzle_subresource_2d(params, &linear, &mut guest_tiled);
    let (res_tiled, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_tiled,
        rd_tiled,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let tiled_backing = Arc::clone(res_tiled.state.inner.xbox_texture_backing.as_ref().unwrap());
    assert!(tiled_backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    assert!(
        !tiled_backing.has_last_flushed(),
        "static unmapped tiled texture must not allocate a baseline"
    );

    // Linear texture STILL allocates last_flushed for dirty tracking.
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();
    let guest_lin = vec![0x11u8; lin_layout.total_size];
    let (res_lin, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_lin,
        rd_lin,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let lin_backing = Arc::clone(res_lin.state.inner.xbox_texture_backing.as_ref().unwrap());
    assert!(lin_backing.upload_initial_or_mark_pending(&host, true, true) > 0);
    assert!(
        lin_backing
            .upload_state
            .lock()
            .unwrap()
            .last_flushed
            .is_some(),
        "linear texture must keep last_flushed"
    );

    // If the static tiled texture is later mapped, dirty upload handles last_flushed == None safely
    // and then populates last_flushed for subsequent clean-skip detection.
    let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*res_tiled.vtbl).map)(
                res_tiled.as_void_ptr(),
                0,
                std::ptr::null(),
                &mut mapped_ptr,
            )
        },
        S_OK
    );
    linear[4..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    swizzle_subresource_2d(params, &linear, &mut guest_tiled);
    state.lock().unwrap().captured_copies.clear();
    let uploaded = tiled_backing.upload_dirty_subresources(&host).unwrap();
    assert_eq!(uploaded, (32 * 32 * 4) as u64);
    assert!(
        tiled_backing.has_raw_tiled_baseline() && !tiled_backing.has_detiled_last_flushed(),
        "mapped tiled texture must populate raw_tiled_baseline without duplicating detiled last_flushed"
    );
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(&st.captured_copies[0].1[4..8], &[0xAA, 0xBB, 0xCC, 0xDD]);
    }
    assert_eq!(tiled_backing.upload_dirty_subresources(&host).unwrap(), 0);
}

#[test]
fn subresource_has_nonzero_fast_path_matches_swizzle_across_modes_tail_and_prefixes() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, subresource_has_nonzero_2d, swizzle_subresource_2d,
    };
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
        DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    for (layout_id, mode, dim) in [
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
            Gfx10SwizzleMode::Sw256BS,
            16u32,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D,
            Gfx10SwizzleMode::Sw256BD,
            16,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
            Gfx10SwizzleMode::Sw4KBS,
            32,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D,
            Gfx10SwizzleMode::Sw4KBD,
            32,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
            Gfx10SwizzleMode::Sw64KBS,
            128,
        ),
        (
            D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
            Gfx10SwizzleMode::Sw64KBD,
            128,
        ),
    ] {
        let rd = make_tex_desc(
            u64::from(dim),
            dim,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            layout_id,
        );
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let sub = layout.subresources[0];
        assert!(!sub.in_mip_tail);
        let mut guest = vec![0u8; layout.total_size];
        let query = readable_query_for(guest.as_ptr() as usize, guest.len());
        let backing = XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            layout,
            query,
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::ShaderResource,
        );
        let params = DetileParams2d {
            mode,
            elem_bytes: 4,
            width_el: dim,
            height_el: dim,
            padded_width_el: sub.padded_width,
            base_offset: sub.offset,
            tail_coord_x: sub.mip_tail_coord_x,
            tail_coord_y: sub.mip_tail_coord_y,
        };

        // All-zero buffer.
        assert_eq!(
            backing.subresource_has_nonzero(&guest, 0),
            subresource_has_nonzero_2d(params, &guest),
            "mode={mode:?} all-zero"
        );
        assert!(!backing.subresource_has_nonzero(&guest, 0));

        // Single non-zero active elements (origin, center, far corner) and partial prefixes.
        for (px, py) in [(0, 0), (dim / 2, dim / 2), (dim - 1, dim - 1)] {
            guest.fill(0);
            let mut linear = vec![0u8; (dim * dim * 4) as usize];
            linear[((py * dim + px) * 4 + 2) as usize] = 0x7F;
            swizzle_subresource_2d(params, &linear, &mut guest);
            let nz_pos = guest.iter().position(|&b| b != 0).unwrap();

            assert_eq!(
                backing.subresource_has_nonzero(&guest, 0),
                subresource_has_nonzero_2d(params, &guest),
                "mode={mode:?} full ({px},{py})"
            );
            assert!(backing.subresource_has_nonzero(&guest, 0));

            // Prefix ending before nz_pos and unaligned partial element covering nz_pos.
            for prefix_len in [
                0,
                nz_pos.saturating_sub(1),
                nz_pos + 1,
                (nz_pos & !3) + 3,
                (nz_pos & !3) + 4,
            ] {
                if prefix_len <= guest.len() {
                    let prefix = &guest[..prefix_len];
                    assert_eq!(
                        backing.subresource_has_nonzero(prefix, 0),
                        subresource_has_nonzero_2d(params, prefix),
                        "mode={mode:?} ({px},{py}) prefix_len={prefix_len}"
                    );
                }
            }
        }
    }

    // Packed mip-tail keeps exact swizzle scan so neighbor mip data does not leak across mips.
    let rd_tail = make_tex_desc(
        64,
        64,
        1,
        5,
        DXGI_FORMAT_BC1_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tail_layout = compute_xbox_texture_layout(&rd_tail).unwrap();
    let mut tail_guest = vec![0u8; tail_layout.total_size];
    let sub4 = tail_layout.subresources[4];
    assert!(sub4.in_mip_tail);
    let data4 = vec![0x55u8; sub4.logical_size];
    swizzle_subresource_2d(
        DetileParams2d {
            mode: Gfx10SwizzleMode::Sw4KBS,
            elem_bytes: 8,
            width_el: sub4.row_bytes / 8,
            height_el: sub4.rows,
            padded_width_el: sub4.padded_width,
            base_offset: sub4.offset,
            tail_coord_x: sub4.mip_tail_coord_x,
            tail_coord_y: sub4.mip_tail_coord_y,
        },
        &data4,
        &mut tail_guest,
    );
    let tail_query = readable_query_for(tail_guest.as_ptr() as usize, tail_guest.len());
    let tail_backing = XboxTextureGuestBacking::new(
        tail_guest.as_ptr() as usize,
        tail_layout,
        tail_query,
        rd_tail.format,
        Format::Bc1Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    assert!(tail_backing.subresource_has_nonzero(&tail_guest, 4));
    for other in 0..4 {
        assert!(
            !tail_backing.subresource_has_nonzero(&tail_guest, other),
            "mip-tail mip {other} must stay clean when only mip 4 is populated"
        );
    }

    // 3D thick texture keeps exact swizzle scan.
    let mut rd_3d = make_tex_desc(
        8,
        16,
        8,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let layout_3d = compute_xbox_texture_layout(&rd_3d).unwrap();
    let mut guest_3d = vec![0u8; layout_3d.total_size];
    let s1 = layout_3d.subresources[1];
    let data_3d = vec![0x33u8; s1.logical_size];
    crate::resource::gfx10_swizzle::swizzle_subresource_3d(
        crate::resource::gfx10_swizzle::DetileParams3d {
            mode: Gfx10SwizzleMode::Sw4KBS,
            elem_bytes: 4,
            width_el: s1.row_bytes / 4,
            height_el: s1.rows,
            depth: s1.depth,
            padded_width_el: s1.padded_width,
            slice_stride: s1.slice_stride,
            macro_block_offset: s1.macro_block_offset,
            tail_coord_x: s1.mip_tail_coord_x,
            tail_coord_y: s1.mip_tail_coord_y,
            tail_coord_z: s1.mip_tail_coord_z,
        },
        &data_3d,
        &mut guest_3d,
    );
    let q_3d = readable_query_for(guest_3d.as_ptr() as usize, guest_3d.len());
    let backing_3d = XboxTextureGuestBacking::new(
        guest_3d.as_ptr() as usize,
        layout_3d,
        q_3d,
        rd_3d.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    assert!(backing_3d.subresource_has_nonzero(&guest_3d, 1));
    assert!(!backing_3d.subresource_has_nonzero(&guest_3d, 0));
}

#[test]
fn non_tile_aligned_subresource_ignores_nonzero_padding_and_stays_pending() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, subresource_has_nonzero_2d, swizzle_subresource_2d,
    };
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    // 33x17 RGBA8 SW_4KB_S pads to 64x32 inside a 4 KiB tile.
    let rd = make_tex_desc(
        33,
        17,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let sub = layout.subresources[0];
    assert_eq!(sub.padded_width, 64);
    assert_eq!(sub.padded_height, 32);
    let mut guest = vec![0u8; layout.total_size];

    // Write nonzero byte strictly inside padding region (x=40, y=20), leaving all 33x17 active
    // texels at zero.
    let pad_params = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: sub.padded_width,
        height_el: sub.padded_height,
        padded_width_el: sub.padded_width,
        base_offset: sub.offset,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    let mut padded_linear = vec![0u8; (sub.padded_width * sub.padded_height * 4) as usize];
    padded_linear[((20 * sub.padded_width + 40) * 4) as usize] = 0xAA;
    swizzle_subresource_2d(pad_params, &padded_linear, &mut guest);

    let (res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest,
        rd,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
    let active_params = DetileParams2d {
        width_el: 33,
        height_el: 17,
        ..pad_params
    };
    assert!(!subresource_has_nonzero_2d(active_params, &guest));
    assert!(!backing.subresource_has_nonzero(&guest, 0));
    assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
    assert!(backing.has_pending_unpopulated());
    tracker.flush_all_mapped().unwrap();
    assert!(backing.has_pending_unpopulated());
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Once real active texel data arrives at (0, 0), flush uploads it and clears pending.
    guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    assert!(backing.subresource_has_nonzero(&guest, 0));
    tracker.flush_all_mapped().unwrap();
    assert!(!backing.has_pending_unpopulated());
    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 1);
    assert_eq!(&st.captured_copies[0].1[0..4], &[0x11, 0x22, 0x33, 0x44]);
}

#[test]
fn upload_tracker_prunes_completed_static_tiled_placed_textures() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let tiled_size = compute_xbox_texture_layout(&rd_tiled).unwrap().total_size;
    let lin_size = compute_xbox_texture_layout(&rd_lin).unwrap().total_size;

    let mut guest_done = vec![0x77u8; tiled_size];
    let mut guest_pending = vec![0u8; tiled_size];
    let guest_lin = vec![0x11u8; lin_size];
    let guest_mapped = vec![0x22u8; tiled_size];

    let (res_done, tex_done) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_done,
        rd_tiled,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let (res_pending, tex_pending) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_pending,
        rd_tiled,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let (res_lin, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_lin,
        rd_lin,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let (res_mapped, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &guest_mapped,
        rd_tiled,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );

    assert!(
        res_done
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .upload_initial_or_mark_pending(&host, true, true)
            > 0
    );
    assert_eq!(
        res_pending
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .upload_initial_or_mark_pending(&host, true, true),
        0
    );
    assert!(
        res_lin
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .upload_initial_or_mark_pending(&host, true, true)
            > 0
    );
    let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*res_mapped.vtbl).map)(
                res_mapped.as_void_ptr(),
                0,
                std::ptr::null(),
                &mut mapped_ptr,
            )
        },
        S_OK
    );
    assert!(
        res_mapped
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .upload_initial_or_mark_pending(&host, true, true)
            > 0
    );

    assert_eq!(tracker.tracked_upload_count(), 4);
    state.lock().unwrap().captured_copies.clear();
    // Mutate completed static tiled guest bytes while unmapped: flush must skip it (0 copies)
    // while keeping its Weak handle so a later Map() automatically resumes flushing.
    guest_done[0..4].copy_from_slice(&[0xEE, 0xEE, 0xEE, 0xEE]);
    tracker.flush_all_mapped().unwrap();
    assert!(state.lock().unwrap().captured_copies.is_empty());
    assert_eq!(tracker.tracked_upload_count(), 4);

    // Populate pending texture: first flush uploads it, second flush skips it (0 more copies).
    guest_pending[0..4].copy_from_slice(&[1, 2, 3, 4]);
    tracker.flush_all_mapped().unwrap();
    assert!(
        !res_pending
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .has_pending_unpopulated()
    );
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.texture, tex_pending);
    }
    guest_pending[0..4].copy_from_slice(&[5, 6, 7, 8]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
    assert_eq!(tracker.tracked_inline_count(), 0);

    // Later Map() on the previously static completed tiled texture resumes flushing automatically.
    let mut late_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*res_done.vtbl).map)(res_done.as_void_ptr(), 0, std::ptr::null(), &mut late_ptr)
        },
        S_OK
    );
    assert_eq!(late_ptr as usize, guest_done.as_ptr() as usize);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.texture, tex_done);
        assert_eq!(&st.captured_copies[0].1[0..4], &[0xEE, 0xEE, 0xEE, 0xEE]);
    }

    // Dropping a placed texture prunes its dead Weak entry on the next flush.
    drop(res_pending);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_upload_count(), 3);
}

#[test]
fn pending_tiled_scan_caps_at_256_round_robin_and_always_scans_linear() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();
    // Bound background pending discovery to exactly 256 textures of this size via the byte cap.
    tracker.set_pending_budget_bytes(
        MAX_PENDING_TILED_SCANS_PER_SUBMIT as u64 * tiled_layout.total_size as u64,
    );

    // 150 placed + 150 inline = 300 pending tiled textures (> 256 cap).
    let placed_guests: Vec<Vec<u8>> = (0..150)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut placed_res = Vec::with_capacity(150);
    for g in &placed_guests {
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_tiled,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        assert_eq!(
            res.state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap()
                .upload_initial_or_mark_pending(&host, true, true),
            0
        );
        placed_res.push(res);
    }

    let mut inline_guests: Vec<Vec<u8>> = (0..150)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut inline_backings = Vec::with_capacity(150);
    for g in &inline_guests {
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                32,
                32,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new(
            g.as_ptr() as usize,
            tiled_layout.clone(),
            readable_query_for(g.as_ptr() as usize, g.len()),
            rd_tiled.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::ShaderResource,
        ));
        assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
        tracker.register_inline_xbox_texture(&host, &backing);
        inline_backings.push(backing);
    }

    // Plus a hot linear Xbox texture that must scan on every submit while hot.
    let mut lin_guest = vec![0u8; lin_layout.total_size];
    let (_lin_res, lin_tex_id) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &lin_guest,
        rd_lin,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );

    // Populate the very last pending inline texture (index 299 overall) and the linear texture.
    inline_guests[149][0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    lin_guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);

    // Submit 1: scans linear + first 256 pending tiled textures (0..256); index 299 waits.
    tracker.flush_all_mapped().unwrap();
    assert!(inline_backings[149].has_pending_unpopulated());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(st.captured_copies[0].0.texture.texture, lin_tex_id);
    }

    // Mutate linear texture again; Submit 2 scans linear + wraps from 256 through index 299.
    lin_guest[0..4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
    tracker.flush_all_mapped().unwrap();
    assert!(!inline_backings[149].has_pending_unpopulated());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 3);
        assert_eq!(st.captured_copies[1].0.texture.texture, lin_tex_id);
        assert_eq!(
            st.captured_copies[2].0.texture.texture,
            inline_backings[149].tex_id
        );
    }

    // Small workload (<= 256 pending): index 255 uploads immediately on submit 1.
    let small_tracker = UploadTracker::default();
    let mut small_guests: Vec<Vec<u8>> = (0..MAX_PENDING_TILED_SCANS_PER_SUBMIT)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut small_backings = Vec::with_capacity(MAX_PENDING_TILED_SCANS_PER_SUBMIT);
    for g in &small_guests {
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                32,
                32,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new(
            g.as_ptr() as usize,
            tiled_layout.clone(),
            readable_query_for(g.as_ptr() as usize, g.len()),
            rd_tiled.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::ShaderResource,
        ));
        assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
        small_tracker.register_inline_xbox_texture(&host, &backing);
        small_backings.push(backing);
    }
    small_guests[MAX_PENDING_TILED_SCANS_PER_SUBMIT - 1][0..4].copy_from_slice(&[9, 8, 7, 6]);
    small_tracker.flush_all_mapped().unwrap();
    assert!(!small_backings[MAX_PENDING_TILED_SCANS_PER_SUBMIT - 1].has_pending_unpopulated());
    drop(placed_res);
    let _ = &placed_guests;
}

fn make_inline_linear_xbox_tex(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    guest: &[u8],
    rd: D3D12_RESOURCE_DESC,
    layout: XboxTextureLayout,
) -> Arc<XboxTextureGuestBacking> {
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            rd.width as u32,
            rd.height,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout,
        readable_query_for(guest.as_ptr() as usize, guest.len()),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    ));
    tracker.register_inline_xbox_texture(host, &backing);
    backing
}

#[test]
fn hot_linear_placed_and_inline_flush_immediately_and_reset_on_mutation() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // Saturate the cold queue with more than MAX_COLD_LINEAR_SCANS_PER_SUBMIT static textures.
    let cold_guests: Vec<Vec<u8>> = (0..(MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 20))
        .map(|_| vec![0u8; lin_layout.total_size])
        .collect();
    let cold_placed: Vec<_> = cold_guests
        .iter()
        .map(|g| {
            make_placed_xbox_tex(
                Arc::clone(&host),
                &tracker,
                g,
                rd_lin,
                Format::R8G8B8A8Unorm,
                GpuResourceState::ShaderResource,
            )
            .0
        })
        .collect();
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    for res in &cold_placed {
        assert_eq!(
            res.state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap()
                .clean_submit_streak(),
            LINEAR_COLD_STREAK_THRESHOLD
        );
    }

    // Newly created placed and inline linear textures start hot (streak == 0).
    let mut hot_placed_guest = vec![0u8; lin_layout.total_size];
    let (hot_placed, hot_placed_tex) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &hot_placed_guest,
        rd_lin,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let mut hot_inline_guest = vec![0u8; lin_layout.total_size];
    let hot_inline =
        make_inline_linear_xbox_tex(&host, &tracker, &hot_inline_guest, rd_lin, lin_layout);
    let hot_placed_backing = hot_placed
        .state
        .inner
        .xbox_texture_backing
        .as_ref()
        .unwrap();
    assert_eq!(hot_placed_backing.clean_submit_streak(), 0);
    assert_eq!(hot_inline.clean_submit_streak(), 0);

    // First post-creation guest write flushes immediately on submit 1 for both.
    hot_placed_guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    hot_inline_guest[0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(hot_placed_backing.clean_submit_streak(), 0);
    assert_eq!(hot_inline.clean_submit_streak(), 0);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 2);
        assert_eq!(st.captured_copies[0].0.texture.texture, hot_placed_tex);
        assert_eq!(st.captured_copies[1].0.texture.texture, hot_inline.tex_id);
    }

    // Clean submits advance streak up to threshold - 1 while staying hot.
    for expected in 1..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
        assert_eq!(hot_placed_backing.clean_submit_streak(), expected);
        assert_eq!(hot_inline.clean_submit_streak(), expected);
    }

    // Actively mutating textures reset to 0 on every dirty upload and never demote.
    for iter in 0..(LINEAR_COLD_STREAK_THRESHOLD * 3) {
        let byte = (iter + 1) as u8;
        hot_placed_guest[0] = byte;
        hot_inline_guest[0] = byte.wrapping_add(0x40);
        state.lock().unwrap().captured_copies.clear();
        tracker.flush_all_mapped().unwrap();
        assert_eq!(hot_placed_backing.clean_submit_streak(), 0);
        assert_eq!(hot_inline.clean_submit_streak(), 0);
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 2);
        assert_eq!(st.captured_copies[0].0.texture.texture, hot_placed_tex);
        assert_eq!(st.captured_copies[1].0.texture.texture, hot_inline.tex_id);
    }

    drop(cold_placed);
    let _ = &cold_guests;
}

#[test]
fn cold_linear_demotes_combined_budget_round_robin_and_repromotes_on_late_write() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // 50 placed + 50 inline = 100 static unmapped linear textures (> 64 combined budget).
    let mut placed_guests: Vec<Vec<u8>> =
        (0..50).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let mut placed_res = Vec::with_capacity(50);
    let mut placed_ids = Vec::with_capacity(50);
    for g in &placed_guests {
        let (res, tex_id) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_lin,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        placed_res.push(res);
        placed_ids.push(tex_id);
    }
    let mut inline_guests: Vec<Vec<u8>> =
        (0..50).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let inline_backings: Vec<_> = inline_guests
        .iter()
        .map(|g| make_inline_linear_xbox_tex(&host, &tracker, g, rd_lin, lin_layout.clone()))
        .collect();

    // Hot phase: all 100 scan on each of the first LINEAR_COLD_STREAK_THRESHOLD submits.
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, 100);
    }

    // Late writes to inline[30] (overall index 80) and inline[49] (overall index 99), both
    // outside the first cold window 0..16.
    inline_guests[30][0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
    inline_guests[49][0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    // Cold submit 1: combined budget scans exactly 16 (0..16). Neither inline[30] nor inline[49]
    // is scanned yet.
    assert_eq!(MAX_COLD_LINEAR_SCANS_PER_SUBMIT, 16);
    let skipped_cold_1 = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped_cold_1, MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64);
    assert!(state.lock().unwrap().captured_copies.is_empty());

    // Advance round-robin until both mutated inline textures are caught and re-promoted.
    // With 100 entries and budget 16, index 80 hits on submit 6 and index 99 hits on submit 7.
    let mut saw_30 = false;
    let mut saw_49 = false;
    for submit in 2..=8 {
        tracker.advance_test_frame();
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert!(skipped <= MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64);
        let st = state.lock().unwrap();
        for (c, _) in &st.captured_copies {
            if c.texture.texture == inline_backings[30].tex_id && !saw_30 {
                saw_30 = true;
                assert_eq!(inline_backings[30].clean_submit_streak(), 0);
            }
            if c.texture.texture == inline_backings[49].tex_id && !saw_49 {
                saw_49 = true;
                assert_eq!(inline_backings[49].clean_submit_streak(), 0);
            }
        }
        if saw_30 && saw_49 {
            assert!(
                submit <= 7,
                "expected both caught by submit 7, got {submit}"
            );
            break;
        }
    }
    assert!(saw_30 && saw_49, "both late writes must be detected via RR");

    // Next submit: re-promoted inline[30] and inline[49] are hot again and flush immediately even
    // when mutated every submit alongside the remaining 98 cold textures.
    tracker.advance_test_frame();
    state.lock().unwrap().captured_copies.clear();
    inline_guests[30][0] = 0x99;
    inline_guests[49][0] = 0x88;
    let skipped_3 = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped_3, MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64);
    assert_eq!(inline_backings[30].clean_submit_streak(), 0);
    assert_eq!(inline_backings[49].clean_submit_streak(), 0);
    assert_eq!(state.lock().unwrap().captured_copies.len(), 2);

    // Late write to a placed cold texture (index 45) is also caught on its round-robin turn.
    placed_guests[45][0..4].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
    let mut saw_placed_45 = false;
    let max_rr_turns = 100usize.div_ceil(MAX_COLD_LINEAR_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_rr_turns {
        tracker.advance_test_frame();
        state.lock().unwrap().captured_copies.clear();
        let _ = tracker.flush_all_mapped_skipped_clean().unwrap();
        if state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == placed_ids[45])
        {
            saw_placed_45 = true;
            assert_eq!(
                placed_res[45]
                    .state
                    .inner
                    .xbox_texture_backing
                    .as_ref()
                    .unwrap()
                    .clean_submit_streak(),
                0
            );
            break;
        }
    }
    assert!(saw_placed_45, "placed cold texture must be detected via RR");

    // Small cold workload (<= MAX_COLD_LINEAR_SCANS_PER_SUBMIT) scans all entries on submit 1.
    let small_tracker = UploadTracker::default();
    let mut small_guests: Vec<Vec<u8>> = (0..MAX_COLD_LINEAR_SCANS_PER_SUBMIT)
        .map(|_| vec![0u8; lin_layout.total_size])
        .collect();
    let small_backings: Vec<_> = small_guests
        .iter()
        .map(|g| make_inline_linear_xbox_tex(&host, &small_tracker, g, rd_lin, lin_layout.clone()))
        .collect();
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        assert_eq!(
            small_tracker.flush_all_mapped_skipped_clean().unwrap(),
            MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64
        );
    }
    state.lock().unwrap().captured_copies.clear();
    small_guests[MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1][0..4].copy_from_slice(&[1, 2, 3, 4]);
    let small_skipped = small_tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(small_skipped, (MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1) as u64);
    assert_eq!(
        small_backings[MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1].clean_submit_streak(),
        0
    );
    assert_eq!(state.lock().unwrap().captured_copies.len(), 1);
}

#[test]
fn map_keeps_linear_texture_hot_and_unmapped_ever_mapped_demotes_after_streak() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // Fill the cold queue past MAX_COLD_LINEAR_SCANS_PER_SUBMIT so any cold texture only scans
    // on its bounded round-robin turn.
    let cold_count = MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 36;
    let cold_guests: Vec<Vec<u8>> = (0..cold_count)
        .map(|_| vec![0u8; lin_layout.total_size])
        .collect();
    let cold_placed: Vec<_> = cold_guests
        .iter()
        .map(|g| {
            make_placed_xbox_tex(
                Arc::clone(&host),
                &tracker,
                g,
                rd_lin,
                Format::R8G8B8A8Unorm,
                GpuResourceState::ShaderResource,
            )
            .0
        })
        .collect();

    let mut mapped_guest = vec![0u8; lin_layout.total_size];
    let (mapped_res, mapped_tex_id) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &mapped_guest,
        rd_lin,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    let mapped_backing = mapped_res
        .state
        .inner
        .xbox_texture_backing
        .as_ref()
        .unwrap();

    // Demote everything including mapped_res first.
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(
        mapped_backing.clean_submit_streak(),
        LINEAR_COLD_STREAK_THRESHOLD
    );

    // Map() resets streak to 0, marks ever_mapped = true, and keeps the texture hot while mapped.
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    assert_eq!(mapped_res.state.inner.map(0, &mut ptr), S_OK);
    assert_eq!(mapped_backing.clean_submit_streak(), 0);
    assert!(mapped_backing.ever_mapped.load(Ordering::Acquire));

    for _ in 0..(LINEAR_COLD_STREAK_THRESHOLD + 2) {
        tracker.advance_test_frame();
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, (MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 1) as u64);
    }
    assert!(mapped_backing.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD);

    // Unmap({0, 0}) resets streak to 0 and keeps the ever_mapped texture hot across
    // DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD submits before demoting.
    mapped_res
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    assert_eq!(mapped_backing.clean_submit_streak(), 0);
    for _ in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        tracker.advance_test_frame();
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, (MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 1) as u64);
    }
    assert_eq!(
        mapped_backing.clean_submit_streak(),
        DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD
    );

    // Once unmapped and past the dynamic threshold, the ever_mapped texture demotes into cold.
    tracker.advance_test_frame();
    let cold_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(cold_skipped, MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64);

    // A late write while cold is still detected on its round-robin turn and resets streak to 0.
    mapped_guest[0..4].copy_from_slice(&[0x55, 0xAA, 0x55, 0xAA]);
    let mut saw_mapped = false;
    let max_turns = (cold_count + 1).div_ceil(MAX_COLD_LINEAR_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_turns {
        tracker.advance_test_frame();
        state.lock().unwrap().captured_copies.clear();
        let _ = tracker.flush_all_mapped_skipped_clean().unwrap();
        if state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == mapped_tex_id)
        {
            saw_mapped = true;
            assert_eq!(mapped_backing.clean_submit_streak(), 0);
            break;
        }
    }
    assert!(
        saw_mapped,
        "ever_mapped cold linear texture must detect late writes on its RR turn"
    );

    // Re-demote, then verify force_full bypasses cold deferral immediately.
    for _ in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(
        mapped_backing.clean_submit_streak(),
        DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD
    );
    mapped_guest[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    tracker.set_force_full_flush(true);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert!(
        state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == mapped_tex_id)
    );
    assert_eq!(mapped_backing.clean_submit_streak(), 0);

    drop(cold_placed);
    let _ = &cold_guests;
}

#[test]
fn unreadable_linear_scans_advance_streak_and_destroyed_does_not() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();
    let guest = vec![0u8; lin_layout.total_size];

    // Uncommitted/unreadable backing (query always returns None) must advance clean_submit_streak
    // so textures without committed memory demote to cold instead of staying hot forever.
    let unreadable_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let unreadable = XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        lin_layout.clone(),
        Arc::new(|_| None),
        rd_lin.format,
        Format::R8G8B8A8Unorm,
        unreadable_tex,
        GpuResourceState::ShaderResource,
    );
    for _ in 0..(LINEAR_COLD_STREAK_THRESHOLD + 2) {
        assert_eq!(unreadable.upload_dirty_subresources(&host).unwrap(), 0);
    }
    assert_eq!(
        unreadable.clean_submit_streak(),
        LINEAR_COLD_STREAK_THRESHOLD + 2
    );

    // Destroyed backing must NOT advance clean_submit_streak.
    let destroyed_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let destroyed = XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        lin_layout,
        readable_query_for(guest.as_ptr() as usize, guest.len()),
        rd_lin.format,
        Format::R8G8B8A8Unorm,
        destroyed_tex,
        GpuResourceState::ShaderResource,
    );
    destroyed.mark_destroyed();
    for _ in 0..(LINEAR_COLD_STREAK_THRESHOLD + 2) {
        assert_eq!(destroyed.upload_dirty_subresources(&host).unwrap(), 0);
    }
    assert_eq!(destroyed.clean_submit_streak(), 0);
}

#[test]
fn non_scanning_placed_textures_do_not_consume_cold_linear_budget() {
    use crate::types::{
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // Put GPU-writable and unknown-layout placed textures FIRST in tracker.uploads and
    // artificially push their streak past LINEAR_COLD_STREAK_THRESHOLD. If the cold predicate
    // failed to mirror flush eligibility, they would steal slots from the 64-entry cold budget.
    let dummy_guest = vec![0u8; lin_layout.total_size];
    let mut non_scanning = Vec::new();
    for flags in [
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    ] {
        let mut rd = rd_lin;
        rd.flags = flags;
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &dummy_guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        let b = res.state.inner.xbox_texture_backing.as_ref().unwrap();
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            b.record_clean_scan();
        }
        non_scanning.push(res);
    }
    let mut rd_unknown = rd_lin;
    rd_unknown.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    let (unknown_res, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &dummy_guest,
        rd_unknown,
        Format::R8G8B8A8Unorm,
        GpuResourceState::ShaderResource,
    );
    {
        let b = unknown_res
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap();
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            b.record_clean_scan();
        }
    }
    non_scanning.push(unknown_res);

    // Exactly MAX_COLD_LINEAR_SCANS_PER_SUBMIT real non-writable linear textures.
    let mut real_guests: Vec<Vec<u8>> = (0..MAX_COLD_LINEAR_SCANS_PER_SUBMIT)
        .map(|_| vec![0u8; lin_layout.total_size])
        .collect();
    let mut real_res = Vec::with_capacity(MAX_COLD_LINEAR_SCANS_PER_SUBMIT);
    let mut real_ids = Vec::with_capacity(MAX_COLD_LINEAR_SCANS_PER_SUBMIT);
    for g in &real_guests {
        let (res, id) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_lin,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        real_res.push(res);
        real_ids.push(id);
    }
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        assert_eq!(
            tracker.flush_all_mapped_skipped_clean().unwrap(),
            MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64
        );
    }

    // Mutate the very last real cold texture; it MUST scan and upload immediately on submit 1.
    real_guests[MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1][0..4].copy_from_slice(&[7, 8, 9, 10]);
    state.lock().unwrap().captured_copies.clear();
    let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped, (MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1) as u64);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 1);
        assert_eq!(
            st.captured_copies[0].0.texture.texture,
            real_ids[MAX_COLD_LINEAR_SCANS_PER_SUBMIT - 1]
        );
    }
    drop(non_scanning);
    drop(real_res);
}

#[test]
fn force_full_flush_bypasses_cold_linear_throttling() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    let placed_guests: Vec<Vec<u8>> = (0..50).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let placed_res: Vec<_> = placed_guests
        .iter()
        .map(|g| {
            make_placed_xbox_tex(
                Arc::clone(&host),
                &tracker,
                g,
                rd_lin,
                Format::R8G8B8A8Unorm,
                GpuResourceState::ShaderResource,
            )
            .0
        })
        .collect();
    let mut inline_guests: Vec<Vec<u8>> =
        (0..50).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let inline_backings: Vec<_> = inline_guests
        .iter()
        .map(|g| make_inline_linear_xbox_tex(&host, &tracker, g, rd_lin, lin_layout.clone()))
        .collect();

    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }

    // Mutate the last inline texture (index 99 overall, outside a 64-entry cold window).
    inline_guests[49][0..4].copy_from_slice(&[0xFE, 0xED, 0xFA, 0xCE]);
    tracker.set_force_full_flush(true);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();

    // All 50 placed textures force-uploaded + inline[49] scanned & uploaded immediately.
    {
        let st = state.lock().unwrap();
        assert_eq!(st.captured_copies.len(), 51);
        assert!(
            st.captured_copies
                .iter()
                .any(|(c, _)| c.texture.texture == inline_backings[49].tex_id)
        );
    }
    assert_eq!(inline_backings[49].clean_submit_streak(), 0);
    for res in &placed_res {
        assert_eq!(
            res.state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap()
                .clean_submit_streak(),
            0
        );
    }
}

#[test]
fn covering_range_zero_precheck_2d_unpadded_mip_tail_and_3d_exact_fallback() {
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, DetileParams3d, Gfx10SwizzleMode, covering_byte_range_2d,
        covering_byte_range_3d, subresource_has_nonzero_2d, subresource_has_nonzero_3d,
        swizzle_subresource_2d, swizzle_subresource_3d,
    };
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
        DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    // 1. Unpadded 2D (33x17 RGBA8 SW_4KB_S, padded 64x32) covers sub.offset..sub.offset+sub.size.
    let rd_2d = make_tex_desc(
        33,
        17,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let layout_2d = compute_xbox_texture_layout(&rd_2d).unwrap();
    let sub0 = layout_2d.subresources[0];
    let p_2d = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: sub0.row_bytes / 4,
        height_el: sub0.rows,
        padded_width_el: sub0.padded_width,
        base_offset: sub0.offset,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    assert_eq!(
        covering_byte_range_2d(p_2d, layout_2d.total_size),
        Some(sub0.offset..sub0.offset + sub0.size)
    );
    assert_eq!(covering_byte_range_2d(p_2d, 100), Some(0..100));
    let mut overflow_2d = p_2d;
    overflow_2d.base_offset = usize::MAX - 8;
    assert_eq!(covering_byte_range_2d(overflow_2d, usize::MAX), None);

    // 2. Mip-tail covers the full 4 KiB hardware macro block (not just sub.size).
    let rd_tail = make_tex_desc(
        64,
        64,
        1,
        5,
        DXGI_FORMAT_BC1_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tail_layout = compute_xbox_texture_layout(&rd_tail).unwrap();
    let tail_sub = tail_layout.subresources[4];
    assert!(tail_sub.in_mip_tail);
    assert!(tail_sub.size < 4096);
    let p_tail = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 8,
        width_el: tail_sub.row_bytes / 8,
        height_el: tail_sub.rows,
        padded_width_el: tail_sub.padded_width,
        base_offset: tail_sub.offset,
        tail_coord_x: tail_sub.mip_tail_coord_x,
        tail_coord_y: tail_sub.mip_tail_coord_y,
    };
    assert_eq!(
        covering_byte_range_2d(p_tail, tail_layout.total_size),
        Some(0..4096)
    );
    let mut tail_guest = vec![0u8; tail_layout.total_size];
    let tail_backing = XboxTextureGuestBacking::new(
        tail_guest.as_ptr() as usize,
        tail_layout.clone(),
        readable_query_for(tail_guest.as_ptr() as usize, tail_guest.len()),
        rd_tail.format,
        Format::Bc1Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    for i in 0..5 {
        assert!(!tail_backing.subresource_has_nonzero(&tail_guest, i));
    }
    swizzle_subresource_2d(
        p_tail,
        &vec![0x7Au8; tail_sub.logical_size],
        &mut tail_guest,
    );
    assert!(tail_backing.subresource_has_nonzero(&tail_guest, 4));
    for i in 0..4 {
        assert!(!tail_backing.subresource_has_nonzero(&tail_guest, i));
    }

    // 3. Multi-mip 3D thick (depth > block_slices) spans slice groups; sibling mip nonzero
    //    between slice groups falls through and stays exact.
    let mut rd_3d = make_tex_desc(
        17,
        17,
        17,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let layout_3d = compute_xbox_texture_layout(&rd_3d).unwrap();
    let s0 = layout_3d.subresources[0];
    let s1 = layout_3d.subresources[1];
    assert!(s0.depth > layout_3d.block_slices);
    let p_3d_0 = DetileParams3d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: s0.row_bytes / 4,
        height_el: s0.rows,
        depth: s0.depth,
        padded_width_el: s0.padded_width,
        slice_stride: s0.slice_stride,
        macro_block_offset: s0.macro_block_offset,
        tail_coord_x: s0.mip_tail_coord_x,
        tail_coord_y: s0.mip_tail_coord_y,
        tail_coord_z: s0.mip_tail_coord_z,
    };
    let p_3d_1 = DetileParams3d {
        mode: Gfx10SwizzleMode::Sw4KBS,
        elem_bytes: 4,
        width_el: s1.row_bytes / 4,
        height_el: s1.rows,
        depth: s1.depth,
        padded_width_el: s1.padded_width,
        slice_stride: s1.slice_stride,
        macro_block_offset: s1.macro_block_offset,
        tail_coord_x: s1.mip_tail_coord_x,
        tail_coord_y: s1.mip_tail_coord_y,
        tail_coord_z: s1.mip_tail_coord_z,
    };
    let cover_3d = covering_byte_range_3d(p_3d_0, layout_3d.total_size).expect("3d cover");
    assert_eq!(cover_3d.start, s0.macro_block_offset);
    assert!(cover_3d.end > s0.slice_stride);
    let mut guest_3d = vec![0u8; layout_3d.total_size];
    let backing_3d = XboxTextureGuestBacking::new(
        guest_3d.as_ptr() as usize,
        layout_3d.clone(),
        readable_query_for(guest_3d.as_ptr() as usize, guest_3d.len()),
        rd_3d.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    assert!(!backing_3d.subresource_has_nonzero(&guest_3d, 0));
    assert!(!backing_3d.subresource_has_nonzero(&guest_3d, 1));
    // Write a single byte into mip 1 in slice group 1 (between mip 0 slice groups).
    swizzle_subresource_3d(p_3d_1, &vec![0x5Au8; s1.logical_size], &mut guest_3d);
    assert_eq!(
        backing_3d.subresource_has_nonzero(&guest_3d, 0),
        subresource_has_nonzero_3d(p_3d_0, &guest_3d)
    );
    assert!(!backing_3d.subresource_has_nonzero(&guest_3d, 0));
    assert!(backing_3d.subresource_has_nonzero(&guest_3d, 1));

    // 4. 1920x1080 unpadded SW_64KB_S all-zero and truncated prefix parity.
    let rd_hd = make_tex_desc(
        1920,
        1080,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
    );
    let layout_hd = compute_xbox_texture_layout(&rd_hd).unwrap();
    let sub_hd = layout_hd.subresources[0];
    assert!(sub_hd.rows < sub_hd.padded_height);
    let p_hd = DetileParams2d {
        mode: Gfx10SwizzleMode::Sw64KBS,
        elem_bytes: 4,
        width_el: sub_hd.row_bytes / 4,
        height_el: sub_hd.rows,
        padded_width_el: sub_hd.padded_width,
        base_offset: sub_hd.offset,
        tail_coord_x: 0,
        tail_coord_y: 0,
    };
    assert_eq!(
        covering_byte_range_2d(p_hd, layout_hd.total_size),
        Some(sub_hd.offset..sub_hd.offset + sub_hd.size)
    );
    let mut guest_hd = vec![0u8; layout_hd.total_size];
    let backing_hd = XboxTextureGuestBacking::new(
        guest_hd.as_ptr() as usize,
        layout_hd,
        readable_query_for(guest_hd.as_ptr() as usize, guest_hd.len()),
        rd_hd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
    );
    assert!(!backing_hd.subresource_has_nonzero(&guest_hd, 0));
    let last_row_off = sub_hd.size - 65536;
    guest_hd[last_row_off] = 1;
    assert_eq!(
        backing_hd.subresource_has_nonzero(&guest_hd, 0),
        subresource_has_nonzero_2d(p_hd, &guest_hd)
    );
    assert_eq!(
        backing_hd.subresource_has_nonzero(&guest_hd[..last_row_off], 0),
        false
    );
}

#[test]
fn pending_tiled_demotes_to_cold_budget_repromotes_and_respects_force_full() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();

    // Uncommitted/unreadable pending tiled backing MUST advance clean_submit_streak so textures
    // without committed memory demote into the cold pending bucket instead of staying hot forever;
    // destroyed backings still never advance the streak.
    let unreadable_buf = vec![0u8; tiled_layout.total_size];
    let unreadable_tex = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let unreadable_backing = XboxTextureGuestBacking::new(
        unreadable_buf.as_ptr() as usize,
        tiled_layout.clone(),
        Arc::new(|_| None),
        rd_tiled.format,
        Format::R8G8B8A8Unorm,
        unreadable_tex,
        GpuResourceState::ShaderResource,
    );
    assert_eq!(
        unreadable_backing.upload_initial_or_mark_pending(&host, true, true),
        0
    );
    assert!(unreadable_backing.has_pending_unpopulated());
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        assert_eq!(
            unreadable_backing
                .upload_pending_subresources(&host)
                .unwrap(),
            0
        );
    }
    assert_eq!(
        unreadable_backing.clean_submit_streak(),
        LINEAR_COLD_STREAK_THRESHOLD
    );
    unreadable_backing.mark_destroyed();
    let streak_at_destroy = unreadable_backing.clean_submit_streak();
    assert_eq!(
        unreadable_backing
            .upload_pending_subresources(&host)
            .unwrap(),
        0
    );
    assert_eq!(unreadable_backing.clean_submit_streak(), streak_at_destroy);

    // 40 permanently-zero pending tiled placed textures (> MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT).
    let count = MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT + 24;
    let mut guests: Vec<Vec<u8>> = (0..count)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut resources = Vec::with_capacity(count);
    for g in &guests {
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_tiled,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        assert_eq!(
            res.state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap()
                .upload_initial_or_mark_pending(&host, true, true),
            0
        );
        resources.push(res);
    }

    // First LINEAR_COLD_STREAK_THRESHOLD submits scan all 40 in the hot pending queue.
    for expected in 1..=LINEAR_COLD_STREAK_THRESHOLD {
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, count as u64);
        assert_eq!(
            resources[count - 1]
                .state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap()
                .clean_submit_streak(),
            expected
        );
    }

    // After demotion, apply a 16-texture byte budget and verify each submit scans at most 16.
    tracker.set_pending_budget_bytes(
        MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT as u64 * tiled_layout.total_size as u64,
    );
    let cold_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(cold_skipped, MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT as u64);

    // Populate the very last cold pending texture; it is caught on its RR turn and clears pending.
    guests[count - 1][0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let last_backing = resources[count - 1]
        .state
        .inner
        .xbox_texture_backing
        .as_ref()
        .unwrap();
    let mut saw_last = false;
    let max_turns = count.div_ceil(MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_turns {
        tracker.advance_test_frame();
        tracker.flush_all_mapped().unwrap();
        if !last_backing.has_pending_unpopulated() {
            saw_last = true;
            assert_eq!(last_backing.clean_submit_streak(), 0);
            break;
        }
    }
    assert!(
        saw_last,
        "late pending tiled population must be caught via RR"
    );

    // Map/Unmap resets streak on a cold pending tiled texture and re-promotes it.
    let target_res = &resources[0];
    let target_backing = target_res
        .state
        .inner
        .xbox_texture_backing
        .as_ref()
        .unwrap();
    assert!(target_backing.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD);
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    assert_eq!(target_res.state.inner.map(0, &mut ptr), S_OK);
    assert_eq!(target_backing.clean_submit_streak(), 0);
    target_res
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    assert_eq!(target_backing.clean_submit_streak(), 0);

    // force_full bypasses cold pending deferral immediately.
    guests[1][0..4].copy_from_slice(&[1, 2, 3, 4]);
    let res1_backing = resources[1]
        .state
        .inner
        .xbox_texture_backing
        .as_ref()
        .unwrap();
    assert!(res1_backing.has_pending_unpopulated());
    tracker.set_force_full_flush(true);
    tracker.flush_all_mapped().unwrap();
    assert!(!res1_backing.has_pending_unpopulated());
    assert_eq!(res1_backing.clean_submit_streak(), 0);
}

#[test]
fn ever_mapped_tiled_texture_demotes_when_unmapped_keeps_snapshot_and_repromotes() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_tiled = make_tex_desc(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    );
    let tiled_layout = compute_xbox_texture_layout(&rd_tiled).unwrap();

    let count = MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 20;
    let mut guests: Vec<Vec<u8>> = (0..count)
        .map(|_| vec![0u8; tiled_layout.total_size])
        .collect();
    let mut resources = Vec::with_capacity(count);
    let mut ids = Vec::with_capacity(count);
    for g in &guests {
        let (res, id) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_tiled,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        res.state
            .inner
            .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
        resources.push(res);
        ids.push(id);
    }

    // All ever_mapped unmapped tiled textures scan hot until the dynamic threshold.
    for _ in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        assert_eq!(
            tracker.flush_all_mapped_skipped_clean().unwrap(),
            count as u64
        );
    }
    // After dynamic threshold, cold budget limits per-submit scans to 16.
    assert_eq!(
        tracker.flush_all_mapped_skipped_clean().unwrap(),
        MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64
    );

    // Mutate the last ever_mapped tiled texture; it is caught on its RR turn with snapshot intact.
    guests[count - 1][0..4].copy_from_slice(&[0xAB, 0xCD, 0xEF, 0x01]);
    let mut saw_last = false;
    let max_turns = count.div_ceil(MAX_COLD_LINEAR_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_turns {
        tracker.advance_test_frame();
        state.lock().unwrap().captured_copies.clear();
        tracker.flush_all_mapped().unwrap();
        if state
            .lock()
            .unwrap()
            .captured_copies
            .iter()
            .any(|(c, _)| c.texture.texture == ids[count - 1])
        {
            saw_last = true;
            let b = resources[count - 1]
                .state
                .inner
                .xbox_texture_backing
                .as_ref()
                .unwrap();
            assert_eq!(b.clean_submit_streak(), 0);
            assert!(b.has_raw_tiled_baseline() && !b.has_detiled_last_flushed());
            break;
        }
    }
    assert!(
        saw_last,
        "ever_mapped cold tiled texture must detect late writes on its RR turn"
    );

    // Active map keeps it hot even past threshold.
    // Wait out any re-promotion of resources[count - 1] first so exact cold count is stable.
    for _ in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    assert_eq!(resources[0].state.inner.map(0, &mut ptr), S_OK);
    for _ in 0..(LINEAR_COLD_STREAK_THRESHOLD + 2) {
        tracker.advance_test_frame();
        assert_eq!(
            tracker.flush_all_mapped_skipped_clean().unwrap(),
            (MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 1) as u64
        );
    }
    resources[0]
        .state
        .inner
        .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    assert_eq!(
        resources[0]
            .state
            .inner
            .xbox_texture_backing
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );

    // force_full flushes all ever_mapped tiled textures immediately.
    tracker.set_force_full_flush(true);
    state.lock().unwrap().captured_copies.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(state.lock().unwrap().captured_copies.len(), count);
}

#[test]
fn dynamic_triple_buffered_ring_stays_hot_and_static_demotes_at_four() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_lin = make_tex_desc(
        4,
        2,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let lin_layout = compute_xbox_texture_layout(&rd_lin).unwrap();

    // Saturate the cold queue with static never-mapped linear textures.
    let cold_count = MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 48;
    let cold_guests: Vec<Vec<u8>> = (0..cold_count)
        .map(|_| vec![0u8; lin_layout.total_size])
        .collect();
    let cold_placed: Vec<_> = cold_guests
        .iter()
        .map(|g| {
            make_placed_xbox_tex(
                Arc::clone(&host),
                &tracker,
                g,
                rd_lin,
                Format::R8G8B8A8Unorm,
                GpuResourceState::ShaderResource,
            )
            .0
        })
        .collect();

    // Create a 3-slot triple-buffered ring of ever_mapped linear textures (unmapped after setup).
    let mut ring_guests: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; lin_layout.total_size]).collect();
    let mut ring_res = Vec::with_capacity(3);
    let mut ring_ids = Vec::with_capacity(3);
    for g in &ring_guests {
        let (res, id) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            g,
            rd_lin,
            Format::R8G8B8A8Unorm,
            GpuResourceState::ShaderResource,
        );
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        res.state
            .inner
            .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
        ring_res.push(res);
        ring_ids.push(id);
    }

    // Create a never-mapped multi-upload inline linear texture.
    let mut inline_guest = vec![0u8; lin_layout.total_size];
    inline_guest[0..4].copy_from_slice(&[1, 0, 0, 0]);
    let inline_backing =
        make_inline_linear_xbox_tex(&host, &tracker, &inline_guest, rd_lin, lin_layout.clone());
    // First upload (upload_count = 1): still static.
    assert!(inline_backing.upload_dirty_subresources(&host).unwrap() > 0);
    assert!(!inline_backing.is_dynamic());
    assert_eq!(
        inline_backing.cold_streak_threshold(),
        LINEAR_COLD_STREAK_THRESHOLD
    );
    // Second upload (upload_count = 2): promoted to dynamic.
    inline_guest[0..4].copy_from_slice(&[2, 0, 0, 0]);
    assert!(inline_backing.upload_dirty_subresources(&host).unwrap() > 0);
    assert!(inline_backing.is_dynamic());
    assert_eq!(
        inline_backing.cold_streak_threshold(),
        DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD
    );

    // Demote static textures at LINEAR_COLD_STREAK_THRESHOLD = 4.
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    for (idx, res) in cold_placed.iter().enumerate() {
        let b = res.state.inner.xbox_texture_backing.as_ref().unwrap();
        assert_eq!(
            b.clean_submit_streak(),
            LINEAR_COLD_STREAK_THRESHOLD,
            "static texture {idx} must demote at LINEAR_COLD_STREAK_THRESHOLD"
        );
    }

    // Simulate triple-buffered video playback with 10 clean submits between writes to each slot
    // (well past LINEAR_COLD_STREAK_THRESHOLD = 4, well below 128). Every single write MUST flush
    // immediately on the very next submit with zero cold-queue stalling!
    for round in 1u8..=4 {
        for slot in 0..3 {
            // 10 submits between writes to a given slot (slot written once every 30 submits ->
            // each slot actually sees > 20 clean submits between its writes!).
            for sub in 0..10 {
                if sub == 0 {
                    ring_guests[slot][0..4].copy_from_slice(&[round, slot as u8, 0xAA, 0x55]);
                    inline_guest[0..4].copy_from_slice(&[round, slot as u8, 0x77, 0x88]);
                    state.lock().unwrap().captured_copies.clear();
                    tracker.flush_all_mapped().unwrap();
                    let st = state.lock().unwrap();
                    assert!(
                        st.captured_copies
                            .iter()
                            .any(|(c, _)| c.texture.texture == ring_ids[slot]),
                        "ring slot {slot} round {round} must flush immediately without cold stall"
                    );
                    assert!(
                        st.captured_copies
                            .iter()
                            .any(|(c, _)| c.texture.texture == inline_backing.tex_id),
                        "multi-upload inline texture must flush immediately without cold stall"
                    );
                } else {
                    tracker.flush_all_mapped().unwrap();
                }
            }
        }
    }

    // Once playback stops, all 3 ring slots + multi-upload inline stay hot until
    // DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD and then demote to cold.
    inline_guest[0..4].copy_from_slice(&[0xFF, 0xEE, 0xDD, 0xCC]);
    tracker.flush_all_mapped().unwrap();
    // Reset all 3 ring slots after the inline flush so all 4 dynamic textures start at streak 0.
    for res in &ring_res {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        res.state
            .inner
            .unmap(0, Some(D3D12_RANGE { begin: 0, end: 0 }));
    }
    for step in 0..DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD {
        tracker.advance_test_frame();
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(
            skipped,
            (MAX_COLD_LINEAR_SCANS_PER_SUBMIT + 4) as u64,
            "step {step}: 3 ring + 1 dynamic inline must stay hot until threshold 128"
        );
    }
    // Past threshold: all 4 demote into the cold queue.
    tracker.advance_test_frame();
    let cold_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(cold_skipped, MAX_COLD_LINEAR_SCANS_PER_SUBMIT as u64);

    drop(cold_placed);
    drop(ring_res);
    let _ = (&cold_guests, &ring_guests, &inline_guest);
}

#[test]
fn staging_pool_reuse_size_matching_caps_and_full_drain() {
    let state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        ..Default::default()
    }));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();

    let submit_dummy = |size: u64| -> (BufferId, u64) {
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        let ticket = reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap();
        (buf_id, ticket)
    };

    // Submit a 4096-byte staging buffer and confirm it is NOT pooled while pending.
    let (buf_4k, t1) = submit_dummy(4096);
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pooled_staging_count(), 0);
    // Requesting 4096 while buf_4k is still pending must allocate a fresh buffer.
    let (buf_4k_b, t2) = submit_dummy(4096);
    assert_ne!(buf_4k, buf_4k_b);
    assert_eq!(reaper.pending_staging_count(), 2);

    // Complete t1 and t2: both move to pool.
    state.lock().unwrap().override_fence_value = Some(t2);
    reaper.reap_completed();
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pooled_staging_count(), 2);
    assert_eq!(reaper.pooled_staging_bytes(), 8192);
    assert!(state.lock().unwrap().destroyed_buffers.is_empty());

    // Exact-size reuse pops buf_4k (no new buffer created).
    let created_before = state.lock().unwrap().created_buffers.len();
    let (reused_exact, reused_cap) = reaper.acquire_staging_buffer(host.as_ref(), 4096).unwrap();
    assert_eq!(reused_cap, 4096);
    assert!(reused_exact == buf_4k || reused_exact == buf_4k_b);
    assert_eq!(state.lock().unwrap().created_buffers.len(), created_before);
    assert_eq!(reaper.pooled_staging_count(), 1);

    // Put the buffer back via submit + complete, then verify 4x upper bound:
    // - needed = 2048 -> 4096 <= 2048 * 4 -> REUSES pooled 4096 buffer!
    let cmd = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        .unwrap();
    host.begin_command_list(cmd).unwrap();
    host.end_command_list(cmd).unwrap();
    let t_re = reaper
        .submit_staging(host.as_ref(), fence, cmd, reused_exact, reused_cap)
        .unwrap()
        .unwrap();
    state.lock().unwrap().override_fence_value = Some(t_re);
    reaper.reap_completed();
    assert_eq!(reaper.pooled_staging_count(), 2);
    let (reused_2x, cap_2x) = reaper.acquire_staging_buffer(host.as_ref(), 2048).unwrap();
    assert_eq!(cap_2x, 4096);
    assert_eq!(reaper.pooled_staging_count(), 1);
    host.destroy_buffer(reused_2x);

    // - needed = 1024 -> 4096 <= 1024 * 4 -> REUSES pooled 4096 buffer!
    let created_before_4x = state.lock().unwrap().created_buffers.len();
    let (reused_4x, cap_4x) = reaper.acquire_staging_buffer(host.as_ref(), 1024).unwrap();
    assert_eq!(cap_4x, 4096);
    assert_eq!(
        state.lock().unwrap().created_buffers.len(),
        created_before_4x
    );
    assert_eq!(reaper.pooled_staging_count(), 0);
    // Re-pool the 4096 buffer to verify the > 4x rejection boundary.
    let cmd = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        .unwrap();
    host.begin_command_list(cmd).unwrap();
    host.end_command_list(cmd).unwrap();
    let t_re = reaper
        .submit_staging(host.as_ref(), fence, cmd, reused_4x, cap_4x)
        .unwrap()
        .unwrap();
    state.lock().unwrap().override_fence_value = Some(t_re);
    reaper.reap_completed();
    assert_eq!(reaper.pooled_staging_count(), 1);

    // - needed = 512 -> 4096 > 512 * 4 -> MUST NOT reuse oversized 4096 buffer!
    let created_before_small = state.lock().unwrap().created_buffers.len();
    let (fresh_512, cap_512) = reaper.acquire_staging_buffer(host.as_ref(), 512).unwrap();
    assert_eq!(cap_512, 512);
    assert_eq!(
        state.lock().unwrap().created_buffers.len(),
        created_before_small + 1
    );
    host.destroy_buffer(fresh_512);

    // Test MAX_POOLED_STAGING_BUFFERS count cap eviction (FIFO oldest evicted).
    let mut last_ticket = t_re;
    for _ in 0..(MAX_POOLED_STAGING_BUFFERS + 3) {
        let (b, t) = submit_dummy(1024);
        let _ = b;
        last_ticket = t;
    }
    state.lock().unwrap().override_fence_value = Some(last_ticket);
    reaper.reap_completed();
    assert_eq!(reaper.pooled_staging_count(), MAX_POOLED_STAGING_BUFFERS);
    assert!(
        state.lock().unwrap().destroyed_buffers.len() >= 4,
        "oldest excess buffers must be destroyed when count cap is exceeded"
    );

    // Drain & destroy destroys ALL remaining pooled buffers and the fence.
    assert!(reaper.drain_and_destroy(host.as_ref()));
    assert_eq!(reaper.pooled_staging_count(), 0);
    assert_eq!(reaper.pooled_staging_bytes(), 0);
    assert_eq!(state.lock().unwrap().destroyed_fences.len(), 1);
    // Every created buffer has been destroyed exactly once.
    let st = state.lock().unwrap();
    assert_eq!(st.destroyed_buffers.len(), st.created_buffers.len());

    // Test MAX_POOLED_STAGING_BYTES byte cap eviction and oversized bypass.
    let byte_state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        ..Default::default()
    }));
    let byte_host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&byte_state));
    let byte_reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &byte_host,
    ))));
    let byte_fence = byte_reaper
        .ensure_fence_and_reap(&byte_host)
        .unwrap()
        .unwrap();
    let chunk = 32 * 1024 * 1024u64; // 32 MiB; 4 fit in 128 MiB.
    let mut chunk_ids = Vec::new();
    let mut last_t = 0u64;
    for _ in 0..5 {
        let (b, cap) = byte_reaper
            .acquire_staging_buffer(byte_host.as_ref(), chunk)
            .unwrap();
        let cmd = byte_host
            .create_command_list(CommandListKind::Graphics)
            .unwrap();
        byte_host.begin_command_list(cmd).unwrap();
        byte_host.end_command_list(cmd).unwrap();
        last_t = byte_reaper
            .submit_staging(byte_host.as_ref(), byte_fence, cmd, b, cap)
            .unwrap()
            .unwrap();
        chunk_ids.push(b);
    }
    byte_state.lock().unwrap().override_fence_value = Some(last_t);
    byte_reaper.reap_completed();
    assert_eq!(byte_reaper.pooled_staging_count(), 4);
    assert_eq!(byte_reaper.pooled_staging_bytes(), MAX_POOLED_STAGING_BYTES);
    assert_eq!(byte_state.lock().unwrap().destroyed_buffers.len(), 1);

    // Oversized buffer (> MAX_POOLED_STAGING_BYTES) is destroyed directly without evicting the
    // 4 healthy pooled 16 MiB buffers.
    let huge = MAX_POOLED_STAGING_BYTES + 4096;
    let (huge_id, huge_cap) = byte_reaper
        .acquire_staging_buffer(byte_host.as_ref(), huge)
        .unwrap();
    let cmd = byte_host
        .create_command_list(CommandListKind::Graphics)
        .unwrap();
    byte_host.begin_command_list(cmd).unwrap();
    byte_host.end_command_list(cmd).unwrap();
    let huge_t = byte_reaper
        .submit_staging(byte_host.as_ref(), byte_fence, cmd, huge_id, huge_cap)
        .unwrap()
        .unwrap();
    byte_state.lock().unwrap().override_fence_value = Some(huge_t);
    byte_reaper.reap_completed();
    assert_eq!(byte_reaper.pooled_staging_count(), 4);
    assert_eq!(byte_reaper.pooled_staging_bytes(), MAX_POOLED_STAGING_BYTES);
    assert!(
        byte_state
            .lock()
            .unwrap()
            .destroyed_buffers
            .contains(&huge_id)
    );

    // Drop destroys all remaining pooled buffers cleanly.
    drop(byte_reaper);
    let bst = byte_state.lock().unwrap();
    assert_eq!(bst.destroyed_buffers.len(), bst.created_buffers.len());
    assert_eq!(bst.destroyed_fences.len(), 1);
    let _ = t1;
}

#[test]
fn in_place_linear_upload_exactness_error_invalidation_and_b4g4r4a4_parity() {
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_B4G4R4A4_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    // 1. Pitch-padded linear (XBOX_LINEAR) + tight-pitch (UNKNOWN) multi-mip exactness &
    //    error-path last_flushed invalidation.
    for layout_enum in [
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    ] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let rd = make_tex_desc(4, 2, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM, layout_enum);
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let mut guest = vec![0u8; layout.total_size];
        for (i, b) in guest.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(1);
        }
        let (res, _) = make_placed_xbox_tex(
            Arc::clone(&host),
            &tracker,
            &guest,
            rd,
            Format::R8G8B8A8Unorm,
            GpuResourceState::Common,
        );
        let backing = Arc::clone(res.state.inner.xbox_texture_backing.as_ref().unwrap());
        assert!(backing.upload_subresources(&host, &[0, 1]).unwrap() > 0);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.captured_copies.len(), 2);
            let sub0 = &layout.subresources[0];
            // Verify every pixel row of mip 0 matches guest verbatim.
            for y in 0..sub0.rows as usize {
                let g_off = sub0.offset + y * sub0.row_pitch as usize;
                let s_off = st.captured_copies[0].0.buffer_offset as usize
                    + y * st.captured_copies[0].0.row_pitch as usize;
                let row_len = sub0.row_bytes as usize;
                assert_eq!(
                    &st.captured_copies[0].1[s_off..s_off + row_len],
                    &guest[g_off..g_off + row_len]
                );
            }
        }
        let saved_frame1 = backing
            .upload_state
            .lock()
            .unwrap()
            .last_flushed
            .as_deref()
            .map(<[u8]>::to_vec)
            .unwrap();
        assert_eq!(saved_frame1, guest);

        // create_buffer failure (with fence held at 0 so the staging pool cannot satisfy the
        // request) happens BEFORE mutating last_flushed -> prior snapshot preserved.
        guest[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        {
            let mut st = state.lock().unwrap();
            st.override_fence_value = Some(0);
            st.fail_next_create_buffer = true;
        }
        assert!(backing.upload_subresources(&host, &[0]).is_err());
        state.lock().unwrap().override_fence_value = None;
        assert_eq!(
            backing.upload_state.lock().unwrap().last_flushed.as_deref(),
            Some(saved_frame1.as_slice()),
            "create_buffer error must preserve prior last_flushed snapshot"
        );

        // map_buffer failure AFTER mutating last_flushed -> invalidates last_flushed to None.
        state.lock().unwrap().fail_next_map = true;
        assert!(backing.upload_subresources(&host, &[0]).is_err());
        assert!(
            backing.upload_state.lock().unwrap().last_flushed.is_none(),
            "map_buffer error must invalidate last_flushed so next scan retries"
        );
        // Recovery: upload_dirty_subresources sees last_flushed == None and uploads the new bytes.
        state.lock().unwrap().captured_copies.clear();
        assert!(backing.upload_dirty_subresources(&host).unwrap() > 0);
        {
            let st = state.lock().unwrap();
            assert_eq!(&st.captured_copies[0].1[0..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
        }

        // submit failure AFTER mutating last_flushed -> invalidates last_flushed to None.
        guest[0..4].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
        state.lock().unwrap().fail_next_submit = true;
        assert!(backing.upload_subresources(&host, &[0]).is_err());
        assert!(
            backing.upload_state.lock().unwrap().last_flushed.is_none(),
            "submit error must invalidate last_flushed so next scan retries"
        );
        // Recovery: dirty scan uploads [0xCA, 0xFE, 0xBA, 0xBE].
        state.lock().unwrap().captured_copies.clear();
        assert!(backing.upload_dirty_subresources(&host).unwrap() > 0);
        {
            let st = state.lock().unwrap();
            assert_eq!(&st.captured_copies[0].1[0..4], &[0xCA, 0xFE, 0xBA, 0xBE]);
        }
    }

    // 2. B4G4R4A4 -> B8G8R8A8 repacked path retains exact unpacking and snapshot semantics.
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let rd_b4 = make_tex_desc(
        2,
        1,
        1,
        1,
        DXGI_FORMAT_B4G4R4A4_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let b4_layout = compute_xbox_texture_layout(&rd_b4).unwrap();
    let mut b4_guest = vec![0u8; b4_layout.total_size];
    // Pixel 0: 0xF0F0 -> B=0, G=15, R=0, A=15 -> BGRA (0, 255, 0, 255).
    // Pixel 1: 0x0FF0 -> B=0, G=15, R=15, A=0 -> BGRA (0, 255, 255, 0).
    b4_guest[0..4].copy_from_slice(&[0xF0, 0xF0, 0xF0, 0x0F]);
    let (res_b4, _) = make_placed_xbox_tex(
        Arc::clone(&host),
        &tracker,
        &b4_guest,
        rd_b4,
        Format::B8G8R8A8Unorm,
        GpuResourceState::Common,
    );
    let b4_backing = Arc::clone(res_b4.state.inner.xbox_texture_backing.as_ref().unwrap());
    assert!(b4_backing.upload_subresources(&host, &[0]).unwrap() > 0);
    let st = state.lock().unwrap();
    assert_eq!(
        &st.captured_copies[0].1[0..8],
        &[0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0xFF, 0x00]
    );
    drop(st);
    assert_eq!(
        b4_backing
            .upload_state
            .lock()
            .unwrap()
            .last_flushed
            .as_deref(),
        Some(b4_guest.as_slice())
    );
}

#[test]
fn staging_backpressure_count_watermark_reaps_older_half_and_bounds_allocations() {
    use crate::resource::xbox_texture::{MAX_INFLIGHT_STAGING_BUFFERS, MAX_INFLIGHT_STAGING_BYTES};

    assert_eq!(MAX_INFLIGHT_STAGING_BUFFERS, 64);
    assert_eq!(MAX_INFLIGHT_STAGING_BYTES, 256 * 1024 * 1024);

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;
    let max_buffers = 4usize;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        max_buffers,
        MAX_INFLIGHT_STAGING_BYTES,
    ));

    let submit_one = |size: u64| -> u64 {
        let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap()
    };

    // Fill up to max_buffers (4) without waiting.
    for i in 1..=max_buffers {
        let t = submit_one(4096);
        assert_eq!(t, i as u64);
        assert_eq!(reaper.pending_staging_count(), i);
        assert_eq!(reaper.pending_staging_bytes(), (i as u64) * 4096);
    }
    assert!(track.lock().unwrap().wait_fence_calls.is_empty());
    assert_eq!(track.lock().unwrap().created_buffers.len(), max_buffers);

    // Next ensure_fence_and_reap hits count watermark (4 >= 4): waits on midpoint (len-1)/2 = 1
    // (ticket 2), reaps older half [1, 2] into pool, leaves newer half [3, 4] pipelined.
    let _fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 2);
    }
    assert_eq!(reaper.pending_staging_count(), 2);
    assert_eq!(reaper.pending_staging_bytes(), 2 * 4096);
    assert_eq!(reaper.pending_staging_tickets(), vec![3, 4]);
    assert_eq!(reaper.pooled_staging_count(), 2);
    assert_eq!(reaper.pooled_staging_bytes(), 2 * 4096);

    // Run 16 more uploads: pool reuse keeps total created_buffers strictly bounded at max_buffers
    // and pending_staging_count() <= max_buffers throughout.
    for _ in 0..16 {
        let _ = submit_one(4096);
        assert!(reaper.pending_staging_count() <= max_buffers);
        assert!(reaper.pending_staging_bytes() <= (max_buffers as u64) * 4096);
    }
    {
        let st = track.lock().unwrap();
        assert_eq!(st.created_buffers.len(), max_buffers);
        assert!(st.wait_fence_calls.len() >= 8);
        assert!(st.wait_fence_calls.windows(2).all(|w| w[0].1 < w[1].1));
    }

    assert!(reaper.drain_and_destroy(host.as_ref()));
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pending_staging_bytes(), 0);
    assert_eq!(reaper.pooled_staging_count(), 0);
    assert_eq!(reaper.pooled_staging_bytes(), 0);
    let st = track.lock().unwrap();
    assert_eq!(st.destroyed_buffers.len(), st.created_buffers.len());
    assert_eq!(st.destroyed_fences.len(), 1);
}

#[test]
fn staging_backpressure_byte_watermark_and_upload_subresources_integration() {
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM};

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;

    // 4x16 RGBA8 linear texture -> 256B row pitch * 16 rows = 4096B staging buffer per upload.
    let rd = make_tex_desc(
        4,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    assert_eq!(layout.total_size, 4096);
    let guest = vec![0x5Au8; layout.total_size];
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    // High buffer count cap (64), tight byte cap (16 KiB = 4 * 4096B).
    let max_bytes = 16 * 1024u64;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        64,
        max_bytes,
    ));
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout,
        readable_query_for(guest.as_ptr() as usize, guest.len()),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
        Arc::clone(&reaper),
    ));

    // First 4 uploads reach exactly 16 KiB without triggering wait_fence.
    for i in 1..=4 {
        assert_eq!(backing.upload_subresources(&host, &[0]).unwrap(), 4096);
        assert_eq!(reaper.pending_staging_count(), i);
        assert_eq!(reaper.pending_staging_bytes(), (i as u64) * 4096);
    }
    assert!(track.lock().unwrap().wait_fence_calls.is_empty());

    // 5th upload triggers byte watermark -> waits on midpoint ticket 2, reaps 1 & 2 into pool,
    // reuses one pooled buffer for ticket 5 -> pending_staging = [3, 4, 5] (12 KiB).
    assert_eq!(backing.upload_subresources(&host, &[0]).unwrap(), 4096);
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 2);
        assert_eq!(st.created_buffers.len(), 4);
    }
    assert_eq!(reaper.pending_staging_count(), 3);
    assert_eq!(reaper.pending_staging_bytes(), 12 * 1024);
    assert_eq!(reaper.pooled_staging_count(), 1);

    // 12 more uploads stay strictly bounded <= 16 KiB and <= 4 created buffers.
    for _ in 0..12 {
        assert_eq!(backing.upload_subresources(&host, &[0]).unwrap(), 4096);
        assert!(reaper.pending_staging_bytes() <= max_bytes);
        assert!(reaper.pending_staging_count() <= 4);
    }
    assert_eq!(track.lock().unwrap().created_buffers.len(), 4);

    // reap_and_wait_all clears pending_bytes and pooled_bytes cleanly.
    assert!(reaper.reap_and_wait_all(host.as_ref()));
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pending_staging_bytes(), 0);
    assert_eq!(reaper.pooled_staging_count(), 0);
    assert_eq!(reaper.pooled_staging_bytes(), 0);

    assert!(reaper.drain_and_destroy(host.as_ref()));
}

#[test]
fn staging_backpressure_single_oversized_buffer_serializes_without_spinning() {
    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;

    // Tight 8 KiB byte watermark; oversized uploads are 32 KiB (> max_inflight_bytes).
    let max_bytes = 8 * 1024u64;
    let oversized = 32 * 1024u64;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        8,
        max_bytes,
    ));

    let submit_one = |size: u64| -> u64 {
        let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap()
    };

    // First oversized upload proceeds immediately on empty queue (existing pending only).
    assert_eq!(submit_one(oversized), 1);
    assert!(track.lock().unwrap().wait_fence_calls.is_empty());
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), oversized);

    // Second oversized upload drains ticket 1 cleanly via index 0 and proceeds without spinning.
    assert_eq!(submit_one(oversized), 2);
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 1);
        // Ticket 1 was pooled and reused for ticket 2!
        assert_eq!(st.created_buffers.len(), 1);
    }
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), oversized);

    // Drain ticket 2 first, then queue two small buffers (2 KiB each = 4 KiB < 8 KiB) followed by
    // an oversized 32 KiB buffer (total = 36 KiB >= 8 KiB). The subsequent upload must loop twice:
    // first reaping the older half [t3, t4], then draining the oversized t5, before proceeding.
    track.lock().unwrap().override_fence_value = Some(2);
    reaper.reap_completed();
    track.lock().unwrap().override_fence_value = Some(0);
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pending_staging_bytes(), 0);

    let t3 = submit_one(2048);
    let t4 = submit_one(2048);
    let t5 = submit_one(oversized);
    assert_eq!((t3, t4, t5), (3, 4, 5));
    assert_eq!(reaper.pending_staging_bytes(), 4096 + oversized);

    let waits_before = track.lock().unwrap().wait_fence_calls.len();
    let t6 = submit_one(2048);
    assert_eq!(t6, 6);
    {
        let st = track.lock().unwrap();
        let new_waits: Vec<u64> = st.wait_fence_calls[waits_before..]
            .iter()
            .map(|(_, v)| *v)
            .collect();
        assert_eq!(new_waits, vec![4, 5]);
    }
    assert_eq!(reaper.pending_staging_tickets(), vec![6]);
    assert_eq!(reaper.pending_staging_bytes(), 2048);

    assert!(reaper.drain_and_destroy(host.as_ref()));
}

#[test]
fn staging_backpressure_drops_lock_before_wait_fence_reentrant() {
    use crate::resource::xbox_texture::MAX_INFLIGHT_STAGING_BYTES;

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        2,
        MAX_INFLIGHT_STAGING_BYTES,
    ));

    let submit_one = |size: u64| -> u64 {
        let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap()
    };

    assert_eq!(submit_one(4096), 1);
    assert_eq!(submit_one(4096), 2);

    // Install a wait_fence hook that re-entrantly inspects pending_staging_count(),
    // pending_staging_bytes(), and calls reap_completed() (advancing the mock fence so ticket 1
    // gets reaped inside the hook). Must not deadlock or double-subtract pending_bytes.
    let hook_ran = Arc::new(AtomicBool::new(false));
    let observed_before_reap = Arc::new(Mutex::new((0usize, 0u64)));
    let observed_after_reap = Arc::new(Mutex::new((0usize, 0u64)));
    {
        let reaper_cb = Arc::clone(&reaper);
        let track_cb = Arc::clone(&track);
        let hook_ran_cb = Arc::clone(&hook_ran);
        let before_cb = Arc::clone(&observed_before_reap);
        let after_cb = Arc::clone(&observed_after_reap);
        track.lock().unwrap().on_wait_fence = Some(Arc::new(move |_fence, target| {
            assert_eq!(target, 1);
            *before_cb.lock().unwrap() = (
                reaper_cb.pending_staging_count(),
                reaper_cb.pending_staging_bytes(),
            );
            track_cb.lock().unwrap().override_fence_value = Some(target);
            reaper_cb.reap_completed();
            *after_cb.lock().unwrap() = (
                reaper_cb.pending_staging_count(),
                reaper_cb.pending_staging_bytes(),
            );
            hook_ran_cb.store(true, Ordering::Release);
        }));
    }

    let _fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    assert!(hook_ran.load(Ordering::Acquire));
    assert_eq!(*observed_before_reap.lock().unwrap(), (2, 8192));
    assert_eq!(*observed_after_reap.lock().unwrap(), (1, 4096));
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), 4096);
    assert_eq!(reaper.pending_staging_tickets(), vec![2]);
    assert_eq!(reaper.pooled_staging_count(), 1);

    track.lock().unwrap().on_wait_fence = None;
    assert!(reaper.drain_and_destroy(host.as_ref()));
}

#[test]
fn staging_backpressure_wait_fence_error_fails_closed_preserving_pending_bytes() {
    use crate::resource::xbox_texture::MAX_INFLIGHT_STAGING_BYTES;

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        2,
        MAX_INFLIGHT_STAGING_BYTES,
    ));

    let submit_one = |size: u64| -> u64 {
        let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap()
    };

    assert_eq!(submit_one(4096), 1);
    assert_eq!(submit_one(8192), 2);
    assert_eq!(reaper.pending_staging_count(), 2);
    assert_eq!(reaper.pending_staging_bytes(), 12288);

    // Inject wait_fence failure during backpressure: must propagate Err, destroy nothing,
    // pool nothing, and keep pending_staging + pending_bytes completely intact.
    track.lock().unwrap().fail_wait_fence = true;
    let err = reaper.ensure_fence_and_reap(&host).unwrap_err();
    assert_eq!(err, GpuError::DeviceLost);
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 1);
        assert!(st.destroyed_buffers.is_empty());
    }
    assert_eq!(reaper.pending_staging_count(), 2);
    assert_eq!(reaper.pending_staging_bytes(), 12288);
    assert_eq!(reaper.pending_staging_tickets(), vec![1, 2]);
    assert_eq!(reaper.pooled_staging_count(), 0);
    assert_eq!(reaper.pooled_staging_bytes(), 0);

    // Recovery once wait_fence succeeds again: backpressure and teardown still work cleanly.
    track.lock().unwrap().fail_wait_fence = false;
    let _fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    assert_eq!(reaper.pending_staging_tickets(), vec![2]);
    assert_eq!(reaper.pending_staging_bytes(), 8192);
    assert_eq!(reaper.pooled_staging_count(), 1);

    assert!(reaper.drain_and_destroy(host.as_ref()));
    assert_eq!(reaper.pending_staging_bytes(), 0);
    let st = track.lock().unwrap();
    assert_eq!(st.destroyed_buffers.len(), st.created_buffers.len());
}

#[test]
fn reap_completed_is_non_blocking_end_to_end_and_recovers_from_poison() {
    use std::sync::mpsc;

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(1);
    let host: Arc<dyn HostGpu> = concrete_host;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));

    let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), 4096).unwrap();
    let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(cmd).unwrap();
    host.end_command_list(cmd).unwrap();
    assert_eq!(
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap(),
        1
    );
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), 4096);

    // Phase 1: lock held across initial peek in reap_completed() -> skips immediately without
    // deadlocking.
    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let reaper_t1 = Arc::clone(&reaper);
    let t1 = std::thread::spawn(move || {
        reaper_t1.with_state_locked_for_test(|| {
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
    });
    locked_rx.recv().unwrap();
    reaper.reap_completed();
    release_tx.send(()).unwrap();
    t1.join().unwrap();
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), 4096);

    // Phase 2: lock acquired by another thread AFTER phase 1 peek, inside host.fence_value(),
    // right before try_reap_up_to() -> skips immediately on WouldBlock without blocking.
    let (p2_release_tx, p2_release_rx) = mpsc::channel();
    let p2_release_rx = Arc::new(Mutex::new(Some(p2_release_rx)));
    let p2_join = Arc::new(Mutex::new(None));
    {
        let reaper_cb = Arc::clone(&reaper);
        let rx_cb = Arc::clone(&p2_release_rx);
        let join_cb = Arc::clone(&p2_join);
        track.lock().unwrap().on_fence_value = Some(Arc::new(move |_| {
            let (l_tx, l_rx) = mpsc::channel();
            let rel_rx = rx_cb.lock().unwrap().take().unwrap();
            let r = Arc::clone(&reaper_cb);
            let handle = std::thread::spawn(move || {
                r.with_state_locked_for_test(|| {
                    l_tx.send(()).unwrap();
                    rel_rx.recv().unwrap();
                });
            });
            l_rx.recv().unwrap();
            *join_cb.lock().unwrap() = Some(handle);
        }));
    }
    reaper.reap_completed();
    track.lock().unwrap().on_fence_value = None;
    p2_release_tx.send(()).unwrap();
    p2_join.lock().unwrap().take().unwrap().join().unwrap();
    assert_eq!(reaper.pending_staging_count(), 1);
    assert_eq!(reaper.pending_staging_bytes(), 4096);

    // Poisoned mutex still recovers via TryLockError::Poisoned(p).into_inner() and reaps!
    let reaper_poison = Arc::clone(&reaper);
    let _ = std::thread::spawn(move || {
        reaper_poison.with_state_locked_for_test(|| {
            panic!("intentional poison for try_lock recovery test");
        });
    })
    .join();
    reaper.reap_completed();
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pending_staging_bytes(), 0);
    assert_eq!(reaper.pooled_staging_count(), 1);
    assert_eq!(reaper.pooled_staging_bytes(), 4096);

    assert!(reaper.drain_and_destroy(host.as_ref()));
}

#[test]
fn pending_staging_preserves_monotonic_ticket_order_and_exact_bytes_across_partial_reaps() {
    use crate::resource::xbox_texture::MAX_INFLIGHT_STAGING_BYTES;

    let (concrete_host, track) = FenceTrackHost::new();
    track.lock().unwrap().override_fence_value = Some(0);
    let host: Arc<dyn HostGpu> = concrete_host;
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared_with_limits(
        Some(Arc::downgrade(&host)),
        5,
        MAX_INFLIGHT_STAGING_BYTES,
    ));

    let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    let submit_direct = |size: u64| -> u64 {
        let (buf_id, cap) = reaper.acquire_staging_buffer(host.as_ref(), size).unwrap();
        let cmd = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(cmd).unwrap();
        host.end_command_list(cmd).unwrap();
        reaper
            .submit_staging(host.as_ref(), fence, cmd, buf_id, cap)
            .unwrap()
            .unwrap()
    };

    // Submit 6 distinct-sized buffers: tickets [1, 2, 3, 4, 5, 6].
    for (idx, sz) in [1024u64, 2048, 3072, 4096, 5120, 6144].iter().enumerate() {
        assert_eq!(submit_direct(*sz), (idx + 1) as u64);
    }
    assert_eq!(reaper.pending_staging_tickets(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(reaper.pending_staging_bytes(), 21504);

    // Partial reap #1 (ticket 1): retain keeps [2, 3, 4, 5, 6] strictly ordered (not swap_remove).
    track.lock().unwrap().override_fence_value = Some(1);
    reaper.reap_completed();
    assert_eq!(reaper.pending_staging_tickets(), vec![2, 3, 4, 5, 6]);
    assert_eq!(reaper.pending_staging_bytes(), 20480);

    // Partial reap #2 (tickets 2, 3): retain keeps [4, 5, 6].
    track.lock().unwrap().override_fence_value = Some(3);
    reaper.reap_completed();
    assert_eq!(reaper.pending_staging_tickets(), vec![4, 5, 6]);
    assert_eq!(reaper.pending_staging_bytes(), 15360);

    // Submit tickets 7 and 8 (using distinct sizes > 2x pooled sizes so fresh capacities match).
    track.lock().unwrap().override_fence_value = Some(0);
    assert_eq!(submit_direct(16384), 7);
    assert_eq!(submit_direct(32768), 8);
    assert_eq!(reaper.pending_staging_tickets(), vec![4, 5, 6, 7, 8]);
    assert_eq!(reaper.pending_staging_bytes(), 15360 + 16384 + 32768);

    // Backpressure at len == 5 selects true midpoint index (5 - 1) / 2 = 2 -> ticket 6!
    let _ = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();
    {
        let st = track.lock().unwrap();
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 6);
    }
    assert_eq!(reaper.pending_staging_tickets(), vec![7, 8]);
    assert_eq!(reaper.pending_staging_bytes(), 16384 + 32768);

    // Partial reap_and_wait_all: submit ticket 9 (65536B) concurrently during wait_fence(8).
    // retain must remove [7, 8] and keep [9] with exact pending_bytes == 65536.
    {
        let reaper_cb = Arc::clone(&reaper);
        let host_cb = Arc::clone(&host);
        let submitted = Arc::new(AtomicBool::new(false));
        track.lock().unwrap().on_wait_fence = Some(Arc::new(move |f, target| {
            if target == 8 && !submitted.swap(true, Ordering::AcqRel) {
                let (b, cap) = reaper_cb
                    .acquire_staging_buffer(host_cb.as_ref(), 65536)
                    .unwrap();
                let cmd = host_cb
                    .create_command_list(CommandListKind::Graphics)
                    .unwrap();
                host_cb.begin_command_list(cmd).unwrap();
                host_cb.end_command_list(cmd).unwrap();
                let t9 = reaper_cb
                    .submit_staging(host_cb.as_ref(), f, cmd, b, cap)
                    .unwrap()
                    .unwrap();
                assert_eq!(t9, 9);
            }
        }));
    }
    assert!(reaper.reap_and_wait_all(host.as_ref()));
    track.lock().unwrap().on_wait_fence = None;
    assert_eq!(reaper.pending_staging_tickets(), vec![9]);
    assert_eq!(reaper.pending_staging_bytes(), 65536);

    assert!(reaper.drain_and_destroy(host.as_ref()));
    assert_eq!(reaper.pending_staging_count(), 0);
    assert_eq!(reaper.pending_staging_bytes(), 0);
}

#[test]
fn xbox_texture_guest_backing_pins_across_detile_and_drops_before_host_staging() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, Gfx10SwizzleMode, swizzle_subresource_2d,
    };
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, DXGI_FORMAT_R8G8B8A8_UNORM};
    use std::sync::atomic::AtomicUsize;

    struct TrackedPin {
        active: Arc<AtomicUsize>,
    }
    impl Drop for TrackedPin {
        fn drop(&mut self) {
            self.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
    impl GuestMemoryPin for TrackedPin {}

    struct TrackingPinner {
        active: Arc<AtomicUsize>,
        pin_calls: AtomicUsize,
        pinned_ranges: Mutex<Vec<(usize, usize)>>,
    }
    impl TrackingPinner {
        fn new() -> Self {
            Self {
                active: Arc::new(AtomicUsize::new(0)),
                pin_calls: AtomicUsize::new(0),
                pinned_ranges: Mutex::new(Vec::new()),
            }
        }
    }
    impl GuestMemoryPinner for TrackingPinner {
        fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.fetch_add(1, Ordering::AcqRel);
            self.active.fetch_add(1, Ordering::AcqRel);
            self.pinned_ranges.lock().unwrap().push((addr, size));
            Some(Box::new(TrackedPin {
                active: Arc::clone(&self.active),
            }))
        }
    }

    let pinner = Arc::new(TrackingPinner::new());
    let (track_host, track_state) = FenceTrackHost::new();
    let host_io_calls = Arc::new(AtomicUsize::new(0));
    {
        let active = Arc::clone(&pinner.active);
        let calls = Arc::clone(&host_io_calls);
        track_state.lock().unwrap().on_host_io = Some(Arc::new(move |op| {
            calls.fetch_add(1, Ordering::AcqRel);
            assert_eq!(
                active.load(Ordering::Acquire),
                0,
                "GuestMemoryPin MUST be dropped before host staging call `{op}`!"
            );
        }));
    }
    let host: Arc<dyn HostGpu> = track_host;

    let rd = make_tex_desc(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    assert!(layout.is_tiled());
    let sub = layout.subresources[0];
    let linear_src = vec![0x7Au8; sub.logical_size];
    let mut guest = vec![0u8; layout.total_size];
    swizzle_subresource_2d(
        DetileParams2d {
            mode: Gfx10SwizzleMode::Sw64KBD,
            elem_bytes: layout.block_bytes,
            width_el: sub.row_bytes / layout.block_bytes,
            height_el: sub.rows,
            padded_width_el: sub.padded_width,
            base_offset: sub.offset,
            tail_coord_x: sub.mip_tail_coord_x,
            tail_coord_y: sub.mip_tail_coord_y,
        },
        &linear_src,
        &mut guest,
    );
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    let backing = Arc::new(
        XboxTextureGuestBacking::new(
            guest.as_ptr() as usize,
            layout,
            readable_query_for(guest.as_ptr() as usize, guest.len()),
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
        )
        .with_memory_pinner(Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>)),
    );

    // 1. `upload_initial_or_mark_pending`: pins across scan + detile, drops pin before staging!
    assert_eq!(
        backing.upload_initial_or_mark_pending(&host, true, true),
        sub.logical_size as u64
    );
    assert_eq!(pinner.active.load(Ordering::Acquire), 0);
    let pins_after_init = pinner.pin_calls.load(Ordering::Acquire);
    assert!(pins_after_init >= 1);
    assert!(backing.detile_count() >= 1);
    assert!(host_io_calls.load(Ordering::Acquire) > 0);

    // 2. `upload_subresources`: pins across detile, drops pin before staging!
    assert_eq!(
        backing.upload_subresources(&host, &[0]).unwrap(),
        sub.logical_size as u64
    );
    assert_eq!(pinner.active.load(Ordering::Acquire), 0);
    let pins_after_upload = pinner.pin_calls.load(Ordering::Acquire);
    assert!(pins_after_upload > pins_after_init);

    // 3. `upload_dirty_subresources`: pins across baseline scan + detile, drops pin before staging!
    backing.ever_mapped.store(true, Ordering::Release);
    guest[0] ^= 0xFF;
    assert_eq!(
        backing.upload_dirty_subresources(&host).unwrap(),
        sub.logical_size as u64
    );
    assert_eq!(pinner.active.load(Ordering::Acquire), 0);
    let pins_after_dirty = pinner.pin_calls.load(Ordering::Acquire);
    assert!(pins_after_dirty > pins_after_upload);

    // 4. `prepare_dirty_upload`: pins across scan + detile, drops pin before returning!
    guest[0] ^= 0x55;
    let prepared = backing
        .prepare_dirty_upload(&host, false, None)
        .unwrap()
        .expect("prepared dirty upload");
    assert_eq!(pinner.active.load(Ordering::Acquire), 0);
    assert!(pinner.pin_calls.load(Ordering::Acquire) > pins_after_dirty);
    assert_eq!(prepared.backing.tex_id, tex_id);

    assert!(backing.destroy_host_resources(host.as_ref()));
}

#[test]
fn xbox_texture_guest_backing_unpinnable_mem_reserve_fails_closed() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, DXGI_FORMAT_R8G8B8A8_UNORM};
    use std::sync::atomic::AtomicUsize;

    struct DenyPinner {
        calls: AtomicUsize,
    }
    impl GuestMemoryPinner for DenyPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            None
        }
    }

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rd = make_tex_desc(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    // Unmapped sentinel address whose query falsely reports committed+readable: any dereference
    // would immediately fault if `pin_readable == None` did not fail closed!
    let sentinel_addr: usize = 0x0000_0000_DEAD_0000;
    let pinner = Arc::new(DenyPinner {
        calls: AtomicUsize::new(0),
    });
    let backing = Arc::new(
        XboxTextureGuestBacking::new(
            sentinel_addr,
            layout.clone(),
            readable_query_for(sentinel_addr, layout.total_size),
            rd.format,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
        )
        .with_memory_pinner(Some(Arc::clone(&pinner) as Arc<dyn GuestMemoryPinner>)),
    );

    assert_eq!(backing.upload_initial_or_mark_pending(&host, true, true), 0);
    assert!(backing.has_pending_unpopulated());
    assert_eq!(backing.upload_subresources(&host, &[0]).unwrap(), 0);
    assert_eq!(backing.upload_dirty_subresources(&host).unwrap(), 0);
    assert_eq!(backing.upload_pending_subresources(&host).unwrap(), 0);
    assert!(
        backing
            .prepare_dirty_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert!(
        backing
            .prepare_pending_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert_eq!(backing.detile_count(), 0);
    assert!(pinner.calls.load(Ordering::Acquire) >= 6);
    assert!(backing.destroy_host_resources(host.as_ref()));
}

#[test]
fn xbox_texture_guest_backing_post_pin_readability_shrink_clamps_safely() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use crate::types::{D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, DXGI_FORMAT_R8G8B8A8_UNORM};
    use std::sync::atomic::AtomicUsize;

    struct CountPin(Arc<AtomicUsize>);
    impl Drop for CountPin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    impl GuestMemoryPin for CountPin {}

    struct ShrinkingPinner {
        active: Arc<AtomicUsize>,
        readable_bytes: Arc<AtomicUsize>,
        shrink_to: usize,
    }
    impl GuestMemoryPinner for ShrinkingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.active.fetch_add(1, Ordering::AcqRel);
            // Simulate concurrent shrink occurring right before pin stabilization!
            self.readable_bytes.store(self.shrink_to, Ordering::Release);
            Some(Box::new(CountPin(Arc::clone(&self.active))))
        }
    }

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rd = make_tex_desc(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let full_len = layout.total_size;
    let half_len = full_len / 2;
    assert!(half_len > 0);
    let guest = vec![0x22u8; full_len];
    let base = guest.as_ptr() as usize;
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();

    // Case 1: Readability shrinks from `full_len` -> `half_len` under pin: clamps to `half_len`.
    let readable_bytes = Arc::new(AtomicUsize::new(full_len));
    let rb_q = Arc::clone(&readable_bytes);
    let dynamic_query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let cur = rb_q.load(Ordering::Acquire);
        if cur == 0 || addr < base || addr >= base + cur {
            return None;
        }
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: cur,
            region_base: base,
            region_size: cur,
            committed: true,
            protection: 0x04,
            is_physical: false,
        })
    });
    let active = Arc::new(AtomicUsize::new(0));
    let pinner = Arc::new(ShrinkingPinner {
        active: Arc::clone(&active),
        readable_bytes: Arc::clone(&readable_bytes),
        shrink_to: half_len,
    });
    let backing = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&dynamic_query),
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(pinner));

    let (verified_len, pin) = backing
        .pin_readable_guest_len()
        .expect("should clamp to half_len");
    assert_eq!(verified_len, half_len);
    assert_eq!(active.load(Ordering::Acquire), 1);
    drop(pin);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // Case 2: Readability shrinks to `0` under pin: returns `None` and drops pin immediately!
    readable_bytes.store(full_len, Ordering::Release);
    let pinner_zero = Arc::new(ShrinkingPinner {
        active: Arc::clone(&active),
        readable_bytes: Arc::clone(&readable_bytes),
        shrink_to: 0,
    });
    let backing_zero = XboxTextureGuestBacking::new(
        base,
        layout,
        dynamic_query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(pinner_zero));
    assert!(backing_zero.pin_readable_guest_len().is_none());
    assert_eq!(
        active.load(Ordering::Acquire),
        0,
        "pin MUST be dropped immediately when post-pin readability shrinks to 0"
    );
}

#[test]
fn staging_buffer_size_classes_and_cmdlist_pooling_reuse_completed_handles() {
    use crate::resource::xbox_texture::{MAX_POOLED_CMDLISTS_PER_KIND, STAGING_REUSE_MAX_FACTOR};
    assert_eq!(STAGING_REUSE_MAX_FACTOR, 4);
    let state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        ..Default::default()
    }));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(&host)));
    let fence = reaper.ensure_fence_and_reap(&host).unwrap().unwrap();

    // Size-class rounding: 100 KiB -> 128 KiB, 17 MiB -> 17 MiB, 33 MiB -> 34 MiB, >cap exact.
    let (b100k, c100k) = reaper
        .acquire_staging_buffer(host.as_ref(), 100 * 1024)
        .unwrap();
    assert_eq!(c100k, 128 * 1024);
    host.destroy_buffer(b100k);

    let (b17m, c17m) = reaper
        .acquire_staging_buffer(host.as_ref(), 17 * 1024 * 1024)
        .unwrap();
    assert_eq!(c17m, 17 * 1024 * 1024);
    host.destroy_buffer(b17m);

    let (b33m, c33m) = reaper
        .acquire_staging_buffer(host.as_ref(), 33 * 1024 * 1024 + 4096)
        .unwrap();
    assert_eq!(c33m, 34 * 1024 * 1024);
    host.destroy_buffer(b33m);

    // Command-list pooling: in-flight lists stay pending, completed lists reuse per kind.
    let (buf1, cap1) = reaper
        .acquire_staging_buffer(host.as_ref(), 100 * 1024)
        .unwrap();
    let cmd1 = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        .unwrap();
    host.begin_command_list(cmd1).unwrap();
    host.end_command_list(cmd1).unwrap();
    let t1 = reaper
        .submit_staging_kind_or_retry_buffer(
            host.as_ref(),
            fence,
            CommandListKind::Graphics,
            cmd1,
            buf1,
            cap1,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (0, 1)
    );

    // While cmd1 is in flight, acquiring another Graphics command list creates a distinct handle.
    let (buf2, cap2) = reaper
        .acquire_staging_buffer(host.as_ref(), 120 * 1024)
        .unwrap();
    let cmd2 = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        .unwrap();
    assert_ne!(cmd1, cmd2);
    host.begin_command_list(cmd2).unwrap();
    host.end_command_list(cmd2).unwrap();
    let t2 = reaper
        .submit_staging_kind_or_retry_buffer(
            host.as_ref(),
            fence,
            CommandListKind::Graphics,
            cmd2,
            buf2,
            cap2,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (0, 2)
    );

    // Complete both tickets -> both move to the Graphics pool.
    state.lock().unwrap().override_fence_value = Some(t2.max(t1));
    reaper.reap_completed();
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (2, 0)
    );
    assert_eq!(reaper.pooled_cmdlist_counts(CommandListKind::Copy), (0, 0));

    // Copy kind MUST NOT steal a pooled Graphics command list.
    let copy_cmd = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Copy)
        .unwrap();
    assert_ne!(copy_cmd, cmd1);
    assert_ne!(copy_cmd, cmd2);
    host.destroy_command_list(copy_cmd);

    // Graphics acquire MUST reuse cmd1 or cmd2 after reset_command_list.
    let reused_cmd = reaper
        .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        .unwrap();
    assert!(reused_cmd == cmd1 || reused_cmd == cmd2);
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (1, 0)
    );
    host.destroy_command_list(reused_cmd);

    // Burst of 120 KiB and 128 KiB requests reuses the pooled 128 KiB buffer with zero creates
    // (checked before the cmdlist-eviction burst pushes 20 x 1 KiB buffers through the pool).
    let created_before = state.lock().unwrap().created_buffers.len();
    let (reused_120k, cap_120k) = reaper
        .acquire_staging_buffer(host.as_ref(), 120 * 1024)
        .unwrap();
    assert_eq!(cap_120k, 128 * 1024);
    assert_eq!(state.lock().unwrap().created_buffers.len(), created_before);
    host.destroy_buffer(reused_120k);

    // Burst exceeding MAX_POOLED_CMDLISTS_PER_KIND stays bounded.
    let mut last_t = t2;
    for _ in 0..(MAX_POOLED_CMDLISTS_PER_KIND + 4) {
        let (b, cap) = reaper.acquire_staging_buffer(host.as_ref(), 1024).unwrap();
        let c = reaper
            .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
            .unwrap();
        host.begin_command_list(c).unwrap();
        host.end_command_list(c).unwrap();
        last_t = reaper
            .submit_staging_kind_or_retry_buffer(
                host.as_ref(),
                fence,
                CommandListKind::Graphics,
                c,
                b,
                cap,
            )
            .unwrap()
            .unwrap();
    }
    state.lock().unwrap().override_fence_value = Some(last_t);
    reaper.reap_completed();
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (MAX_POOLED_CMDLISTS_PER_KIND, 0)
    );

    assert!(reaper.drain_and_destroy(host.as_ref()));
    assert_eq!(
        reaper.pooled_cmdlist_counts(CommandListKind::Graphics),
        (0, 0)
    );
}

#[test]
fn snapshot_buffer_pool_reuses_warm_pages_bounds_memory_and_releases_when_idle() {
    use crate::resource::xbox_texture::{
        MAX_POOLED_SNAPSHOT_BUFFERS, MAX_POOLED_SNAPSHOT_BYTES, MIN_POOLED_SNAPSHOT_BYTES,
        POOL_IDLE,
    };
    use std::time::Duration;
    let reaper = XboxTextureStagingReaper::new_standalone();

    // Below MIN_POOLED_SNAPSHOT_BYTES: never pooled.
    let tiny = vec![0xAAu8; MIN_POOLED_SNAPSHOT_BYTES / 2];
    reaper.recycle_snapshot_buffer(tiny);
    assert_eq!(reaper.pooled_snapshot_stats(), (0, 0));

    // Above MIN_POOLED_SNAPSHOT_BYTES: pooled and reused with zero-fill.
    let size = 128 * 1024;
    let mut buf = reaper.take_snapshot_buffer(size);
    let orig_ptr = buf.as_ptr() as usize;
    buf.fill(0x55);
    reaper.recycle_snapshot_buffer(buf);
    assert_eq!(reaper.pooled_snapshot_stats(), (1, size));

    let reused = reaper.take_snapshot_buffer(size);
    assert_eq!(reused.as_ptr() as usize, orig_ptr);
    assert!(
        reused.iter().all(|&b| b == 0),
        "reused snapshot must be zeroed"
    );
    reaper.recycle_snapshot_buffer(reused);

    // Count cap (MAX_POOLED_SNAPSHOT_BUFFERS = 8).
    for _ in 0..(MAX_POOLED_SNAPSHOT_BUFFERS + 3) {
        reaper.recycle_snapshot_buffer(vec![0u8; MIN_POOLED_SNAPSHOT_BYTES]);
    }
    let (count, bytes) = reaper.pooled_snapshot_stats();
    assert_eq!(count, MAX_POOLED_SNAPSHOT_BUFFERS);
    assert!(bytes <= MAX_POOLED_SNAPSHOT_BYTES);

    // Byte cap (MAX_POOLED_SNAPSHOT_BYTES = 32 MiB): 5 x 8 MiB -> retains 4 x 8 MiB.
    for _ in 0..5 {
        reaper.recycle_snapshot_buffer(vec![0u8; 8 * 1024 * 1024]);
    }
    let (count, bytes) = reaper.pooled_snapshot_stats();
    assert_eq!(count, 4);
    assert_eq!(bytes, MAX_POOLED_SNAPSHOT_BYTES);

    // Idle release clears the snapshot pool.
    reaper.age_snapshot_pool(POOL_IDLE + Duration::from_secs(1));
    reaper.reap_completed();
    assert_eq!(reaper.pooled_snapshot_stats(), (0, 0));
}

#[test]
fn pin_readable_guest_bytes_uses_single_lock_batched_callback_and_falls_back_cleanly() {
    use crate::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, PinnedReadableRun,
    };
    use crate::types::{
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };
    use std::sync::atomic::AtomicUsize;

    struct NoopPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for NoopPin {}
    impl Drop for NoopPin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct BatchedPinner {
        active: Arc<AtomicUsize>,
        batched_calls: Arc<AtomicUsize>,
        pin_calls: Arc<AtomicUsize>,
        result: Option<Vec<(usize, usize)>>,
    }
    impl GuestMemoryPinner for BatchedPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.fetch_add(1, Ordering::AcqRel);
            self.active.fetch_add(1, Ordering::AcqRel);
            Some(Box::new(NoopPin(Arc::clone(&self.active))))
        }
        fn query_and_pin_readable_runs(
            &self,
            _range_start: usize,
            _range_end: usize,
            _align_base: usize,
            _align_step: usize,
            _max_steps: usize,
        ) -> Option<Vec<PinnedReadableRun>> {
            self.batched_calls.fetch_add(1, Ordering::AcqRel);
            let runs = self.result.as_ref()?;
            let mut out = Vec::with_capacity(runs.len());
            for &(addr, len) in runs {
                self.active.fetch_add(1, Ordering::AcqRel);
                out.push((
                    addr,
                    len,
                    Box::new(NoopPin(Arc::clone(&self.active))) as Box<dyn GuestMemoryPin>,
                ));
            }
            Some(out)
        }
    }

    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let guest = vec![0u8; total];
    let base = guest.as_ptr() as usize;
    let query_calls = Arc::new(AtomicUsize::new(0));
    let qc = Arc::clone(&query_calls);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        qc.fetch_add(1, Ordering::AcqRel);
        (addr >= base && addr < base + total).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: total,
            region_base: base,
            region_size: total,
            committed: true,
            protection: 0x04,
            is_physical: false,
        })
    });

    // 1. Batched contiguous tiled run: 1 batched call, 0 fallback query calls, 0 pin_readable calls.
    let active = Arc::new(AtomicUsize::new(0));
    let batched_calls = Arc::new(AtomicUsize::new(0));
    let pin_calls = Arc::new(AtomicUsize::new(0));
    let backing = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(1, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(base, total)]),
    })));
    let pinned = backing.pin_readable_guest_bytes().expect("batched pin");
    assert_eq!(pinned.verified_runs(), vec![0..total]);
    assert_eq!(batched_calls.load(Ordering::Acquire), 1);
    assert_eq!(query_calls.load(Ordering::Acquire), 0);
    assert_eq!(pin_calls.load(Ordering::Acquire), 0);
    assert_eq!(active.load(Ordering::Acquire), 1);
    drop(pinned);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 2. Batched sparse tiled runs: preserves holes and releases all pins on drop.
    let backing_sparse = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(2, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(base, 4096), (base + 8192, 4096)]),
    })));
    let pinned_sparse = backing_sparse
        .pin_readable_guest_bytes()
        .expect("sparse pin");
    assert_eq!(pinned_sparse.verified_runs(), vec![0..4096, 8192..12288]);
    assert_eq!(active.load(Ordering::Acquire), 2);
    drop(pinned_sparse);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 3. Batched empty return: fails closed immediately without falling back to double walk.
    let backing_empty = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(3, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(Vec::new()),
    })));
    assert!(backing_empty.pin_readable_guest_bytes().is_none());
    assert_eq!(query_calls.load(Ordering::Acquire), 0);

    // 4. Batched unsupported (`None`): falls back cleanly to query + pin_readable.
    let backing_fallback = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(4, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: None,
    })));
    let pinned_fb = backing_fallback
        .pin_readable_guest_bytes()
        .expect("fallback pin");
    assert_eq!(pinned_fb.verified_runs(), vec![0..total]);
    assert!(query_calls.load(Ordering::Acquire) > 0);
    assert_eq!(pin_calls.load(Ordering::Acquire), 1);
    drop(pinned_fb);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 5. Linear texture rejects partial batched run.
    let lin_rd = make_tex_desc(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    );
    let lin_layout = compute_xbox_texture_layout(&lin_rd).unwrap();
    let lin_total = lin_layout.total_size;
    let lin_guest = vec![0u8; lin_total];
    let lin_base = lin_guest.as_ptr() as usize;
    let backing_lin = XboxTextureGuestBacking::new(
        lin_base,
        lin_layout,
        Arc::clone(&query),
        lin_rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(5, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(lin_base, lin_total / 2)]),
    })));
    assert!(backing_lin.pin_readable_guest_bytes().is_none());
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 6. Unsorted or overlapping batched runs are rejected and drop all pins immediately, while
    //    adjacent runs coalesce cleanly into one sorted disjoint run.
    let backing_unsorted = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(6, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(base + 8192, 4096), (base, 4096)]),
    })));
    assert!(backing_unsorted.pin_readable_guest_bytes().is_none());
    assert_eq!(active.load(Ordering::Acquire), 0);

    let backing_overlap = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(7, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(base, 8192), (base + 4096, 8192)]),
    })));
    assert!(backing_overlap.pin_readable_guest_bytes().is_none());
    assert_eq!(active.load(Ordering::Acquire), 0);

    let backing_adj = XboxTextureGuestBacking::new(
        base,
        layout,
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(8, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        result: Some(vec![(base, 4096), (base + 4096, 4096)]),
    })));
    let pinned_adj = backing_adj
        .pin_readable_guest_bytes()
        .expect("adjacent runs should coalesce");
    assert_eq!(pinned_adj.verified_runs(), vec![0..8192]);
    assert_eq!(active.load(Ordering::Acquire), 2);
    drop(pinned_adj);
    assert_eq!(active.load(Ordering::Acquire), 0);
}

#[test]
fn pin_readable_guest_len_uses_batched_fast_path_and_falls_back_on_uncoalesced_runs() {
    use crate::exports::{GuestMemoryPinner, GuestVirtualAllocation, PinnedReadableRun};
    use crate::types::DXGI_FORMAT_R8G8B8A8_UNORM;
    use std::sync::atomic::AtomicUsize;

    struct NoopPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for NoopPin {}
    impl Drop for NoopPin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct BatchedLenPinner {
        active: Arc<AtomicUsize>,
        batched_calls: Arc<AtomicUsize>,
        pin_calls: Arc<AtomicUsize>,
        runs: Vec<(usize, usize)>,
    }
    impl GuestMemoryPinner for BatchedLenPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.fetch_add(1, Ordering::AcqRel);
            self.active.fetch_add(1, Ordering::AcqRel);
            Some(Box::new(NoopPin(Arc::clone(&self.active))))
        }
        fn query_and_pin_readable_runs(
            &self,
            _range_start: usize,
            _range_end: usize,
            _align_base: usize,
            _align_step: usize,
            _max_steps: usize,
        ) -> Option<Vec<PinnedReadableRun>> {
            self.batched_calls.fetch_add(1, Ordering::AcqRel);
            let mut out = Vec::with_capacity(self.runs.len());
            for &(addr, len) in &self.runs {
                self.active.fetch_add(1, Ordering::AcqRel);
                out.push((
                    addr,
                    len,
                    Box::new(NoopPin(Arc::clone(&self.active))) as Box<dyn GuestMemoryPin>,
                ));
            }
            Some(out)
        }
    }

    let rd = make_tex_desc(
        32,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    );
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    assert!(total >= 2);
    let split = total / 2;
    let guest = vec![0u8; total];
    let base = guest.as_ptr() as usize;
    let query_calls = Arc::new(AtomicUsize::new(0));
    let qc = Arc::clone(&query_calls);
    let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
        qc.fetch_add(1, Ordering::AcqRel);
        (addr >= base && addr < base + total).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: total,
            region_base: base,
            region_size: total,
            committed: true,
            protection: 0x04,
            is_physical: false,
        })
    });

    // 1. Single-lock batched happy path: 1 batched call, 0 fallback queries, 0 pin_readable calls.
    let active = Arc::new(AtomicUsize::new(0));
    let batched_calls = Arc::new(AtomicUsize::new(0));
    let pin_calls = Arc::new(AtomicUsize::new(0));
    let backing_fast = XboxTextureGuestBacking::new(
        base,
        layout.clone(),
        Arc::clone(&query),
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(10, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedLenPinner {
        active: Arc::clone(&active),
        batched_calls: Arc::clone(&batched_calls),
        pin_calls: Arc::clone(&pin_calls),
        runs: vec![(base, total)],
    })));
    let (len, pin) = backing_fast
        .pin_readable_guest_len()
        .expect("single-lock batched linear pin");
    assert_eq!(len, total);
    assert_eq!(batched_calls.load(Ordering::Acquire), 1);
    assert_eq!(query_calls.load(Ordering::Acquire), 0);
    assert_eq!(pin_calls.load(Ordering::Acquire), 0);
    assert_eq!(active.load(Ordering::Acquire), 1);
    drop(pin);
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 2. Non-coalesced adjacent runs for a linear texture: drops batched pins and falls through to
    //    readable_guest_len + pin_readable + re-verify.
    let active_fb = Arc::new(AtomicUsize::new(0));
    let batched_fb = Arc::new(AtomicUsize::new(0));
    let pin_fb = Arc::new(AtomicUsize::new(0));
    query_calls.store(0, Ordering::Release);
    let backing_fb = XboxTextureGuestBacking::new(
        base,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        TextureId::new(11, 0),
        GpuResourceState::Common,
    )
    .with_memory_pinner(Some(Arc::new(BatchedLenPinner {
        active: Arc::clone(&active_fb),
        batched_calls: Arc::clone(&batched_fb),
        pin_calls: Arc::clone(&pin_fb),
        runs: vec![(base, split), (base + split, total - split)],
    })));
    let (len_fb, pin_fb_guard) = backing_fb
        .pin_readable_guest_len()
        .expect("fallback pin should succeed on non-coalesced adjacent runs");
    assert_eq!(len_fb, total);
    assert_eq!(batched_fb.load(Ordering::Acquire), 1);
    assert_eq!(pin_fb.load(Ordering::Acquire), 1);
    assert!(query_calls.load(Ordering::Acquire) >= 2);
    assert_eq!(active_fb.load(Ordering::Acquire), 1);
    drop(pin_fb_guard);
    assert_eq!(active_fb.load(Ordering::Acquire), 0);
}
