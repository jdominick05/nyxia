//! Legal inputs of resource and heap creation: whole mip chains and committed heap flags.

use nyxia_d3d12::com::{IID_ID3D12HEAP, IID_ID3D12RESOURCE, S_OK};
use std::ffi::c_void;

use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC, d3d12_committed_resource_footprint,
};

use super::helpers::{GuestDeviceEnv, com_release, resource_get_desc, tex2d_desc1};

/// Gap #9 (fixed): `MipLevels == 0` on texture creation expands to the full mip chain on host
/// texture allocation and in `ID3D12Resource::GetDesc()` across committed and placed creation.
#[test]
fn mip_levels_zero_expands_full_mip_chain() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        // 64x32 2D texture with MipLevels == 0 -> floor(log2(64)) + 1 = 7 mips.
        let mut tex2d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        tex2d.mip_levels = 0;
        let mut r2d: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex2d,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r2d,
            ),
            S_OK
        );
        assert_eq!(resource_get_desc(r2d).mip_levels, 7);

        // 16x16x8 3D texture with MipLevels == 0 -> floor(log2(16)) + 1 = 5 mips.
        let tex3d = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 8,
            mip_levels: 0,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut r3d: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex3d,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r3d,
            ),
            S_OK
        );
        assert_eq!(resource_get_desc(r3d).mip_levels, 5);

        // CreateCommittedResource3 with D3D12_RESOURCE_DESC1 and MipLevels == 0 (32x32 -> 6 mips).
        let d1 = tex2d_desc1(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            0,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut r3: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r3,
            ),
            S_OK
        );
        assert_eq!(resource_get_desc(r3).mip_levels, 6);

        // CreatePlacedResource with MipLevels == 0 (16x8 -> 5 mips).
        let heap_desc = D3D12_HEAP_DESC {
            size_in_bytes: 256 * 1024,
            properties: hp,
            alignment: 0,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_heap)(dp, &heap_desc, &IID_ID3D12HEAP, &mut heap_ptr),
            S_OK
        );
        let mut placed_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            8,
            D3D12_RESOURCE_FLAG_NONE,
        );
        placed_desc.mip_levels = 0;
        let mut r_placed: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_placed_resource)(
                dp,
                heap_ptr,
                0,
                &placed_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut r_placed,
            ),
            S_OK
        );
        assert_eq!(resource_get_desc(r_placed).mip_levels, 5);

        let created = env.host.created_textures.lock().unwrap();
        assert_eq!(created.len(), 3);
        assert_eq!(created[0].mip_levels, 7);
        assert_eq!(created[1].mip_levels, 5);
        assert_eq!(created[2].mip_levels, 6);
        drop(created);

        let placed = env.host.created_placed_textures.lock().unwrap();
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].2.mip_levels, 5);
        drop(placed);

        assert_eq!(com_release(r_placed), 0);
        assert_eq!(com_release(heap_ptr), 0);
        assert_eq!(com_release(r3), 0);
        assert_eq!(com_release(r3d), 0);
        assert_eq!(com_release(r2d), 0);
    }

    assert_eq!(env.release_device(), 0);
}

/// Gap #17 (fixed): `ID3D12Device::CreateCommittedResource` (slot 27) preserves `HeapFlags` so
/// `ID3D12Resource::GetHeapProperties` reports the flags supplied at creation.
#[test]
fn create_committed_resource_preserves_heap_flags() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let desc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut res_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res_ptr,
            ),
            S_OK
        );

        let res_vt = &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut got_props = D3D12_HEAP_PROPERTIES::default();
        let mut got_flags = 0u32;
        assert_eq!(
            (res_vt.get_heap_properties)(res_ptr, &mut got_props, &mut got_flags),
            S_OK
        );
        assert_eq!(got_props, hp);
        assert_eq!(got_flags, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED);
        assert_eq!(com_release(res_ptr), 0);
    }

    assert_eq!(env.release_device(), 0);
}

/// A multisampled texture has one mip level, also when the description says 0, so it takes no
/// more bytes than with 1.
#[test]
fn multisampled_texture_with_zero_mip_levels_counts_one_level() {
    let mut desc = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 0);
    desc.sample_desc.count = 4;
    let one = d3d12_committed_resource_footprint(&desc).expect("footprint with one level");

    desc.mip_levels = 0;
    assert_eq!(desc.resolved_mip_levels(), 1);
    assert_eq!(d3d12_committed_resource_footprint(&desc), Some(one));

    desc.sample_desc.count = 1;
    assert_eq!(desc.resolved_mip_levels(), 9);

    // The device's own size queries give the same for 0 as for 1.
    desc.sample_desc.count = 4;
    let env = GuestDeviceEnv::new();
    // SAFETY: A live device, and every output holds what its call writes.
    unsafe {
        let vt = env.vtbl();
        let answers = [1u16, 0].map(|mip_levels| {
            desc.mip_levels = mip_levels;
            let mut info = D3D12_RESOURCE_ALLOCATION_INFO::default();
            (vt.get_resource_allocation_info)(env.dev_ptr, &mut info as *mut _ as _, 0, 1, &desc);
            let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            (vt.get_copyable_footprints)(
                env.dev_ptr,
                &desc,
                0,
                1,
                0,
                &mut layout,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            let mut past_end = 0u64;
            (vt.get_copyable_footprints)(
                env.dev_ptr,
                &desc,
                1,
                1,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut past_end,
            );
            assert_eq!(past_end, u64::MAX, "one subresource, mips {mip_levels}");
            (info.size_in_bytes, layout.width, layout.row_pitch, total)
        });
        assert_ne!(answers[0].0, 0);
        assert_ne!(answers[0].3, u64::MAX);
        assert_eq!(answers[0], answers[1]);

        // A width past 32 bits has no footprint, and a level past 31 is one texel.
        let mut wide = desc;
        wide.sample_desc.count = 1;
        wide.width = 1 << 32;
        wide.mip_levels = 0;
        let mut deep = D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 0);
        deep.mip_levels = 40;
        for (desc, expected) in [(wide, u64::MAX), (deep, 4)] {
            let mut total = 0u64;
            (vt.get_copyable_footprints)(
                env.dev_ptr,
                &desc,
                32,
                1,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            assert_eq!(total, expected);
        }
    }
    assert_eq!(env.release_device(), 0);
}
