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

    // Advance completed fence value to 1: only staging buffer #1 should be reaped on upload #3.
    state.lock().unwrap().override_fence_value = Some(1);
    backing.upload_subresources(&host, &[0]).unwrap();
    let (buf0, buf1, buf2) = {
        let st = state.lock().unwrap();
        assert_eq!(st.created_buffers.len(), 3);
        assert_eq!(st.destroyed_buffers, vec![st.created_buffers[0]]);
        (
            st.created_buffers[0],
            st.created_buffers[1],
            st.created_buffers[2],
        )
    };
    let _ = buf0;
    drop(backing);
    drop(res);

    {
        let st = state.lock().unwrap();
        assert_eq!(st.wait_idle_calls, 0);
        assert_eq!(st.wait_fence_calls.len(), 1);
        assert_eq!(st.wait_fence_calls[0].1, 3);
        assert!(st.destroyed_buffers.contains(&buf1));
        assert!(st.destroyed_buffers.contains(&buf2));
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
