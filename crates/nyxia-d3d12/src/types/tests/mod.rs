use gantry_host_api::resource::Format;

use super::*;

mod translator_files;

#[test]
fn b4g4r4a4_and_sibling_dxgi_formats_map_and_size_correctly() {
    assert_eq!(DXGI_FORMAT_B8G8R8X8_UNORM, 88);
    assert_eq!(DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, 93);
    assert_eq!(DXGI_FORMAT_B4G4R4A4_UNORM, 115);

    assert_eq!(
        dxgi_to_format(DXGI_FORMAT_B8G8R8X8_UNORM),
        Some(Format::B8G8R8A8Unorm)
    );
    assert_eq!(
        dxgi_to_format(DXGI_FORMAT_B8G8R8X8_UNORM_SRGB),
        Some(Format::B8G8R8A8UnormSrgb)
    );
    assert_eq!(
        dxgi_to_format(DXGI_FORMAT_B4G4R4A4_UNORM),
        Some(Format::B8G8R8A8Unorm)
    );

    assert_eq!(
        dxgi_resource_to_format(DXGI_FORMAT_B8G8R8X8_UNORM, 0),
        Some(Format::B8G8R8A8Unorm)
    );
    assert_eq!(
        dxgi_resource_to_format(DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, 0),
        Some(Format::B8G8R8A8UnormSrgb)
    );
    assert_eq!(
        dxgi_resource_to_format(
            DXGI_FORMAT_B4G4R4A4_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        Some(Format::B8G8R8A8Unorm)
    );

    assert_eq!(dxgi_format_block_info(DXGI_FORMAT_A8_UNORM), Some((1, 1)));
    assert_eq!(
        dxgi_format_block_info(DXGI_FORMAT_B4G4R4A4_UNORM),
        Some((1, 2))
    );
    assert_eq!(
        dxgi_format_block_info(DXGI_FORMAT_R9G9B9E5_SHAREDEXP),
        Some((1, 4))
    );
    assert_eq!(
        dxgi_format_block_info(DXGI_FORMAT_B8G8R8X8_UNORM),
        Some((1, 4))
    );
    assert_eq!(
        dxgi_format_block_info(DXGI_FORMAT_B8G8R8X8_UNORM_SRGB),
        Some((1, 4))
    );
}

#[test]
fn unpack_b4g4r4a4_to_b8g8r8a8_bit_exact() {
    let samples: &[(u16, [u8; 4])] = &[
        (0x0000, [0x00, 0x00, 0x00, 0x00]),
        (0xFFFF, [0xFF, 0xFF, 0xFF, 0xFF]),
        (0x0F00, [0x00, 0x00, 0xFF, 0x00]),
        (0x00F0, [0x00, 0xFF, 0x00, 0x00]),
        (0x000F, [0xFF, 0x00, 0x00, 0x00]),
        (0xF000, [0x00, 0x00, 0x00, 0xFF]),
        (0xF841, [0x11, 0x44, 0x88, 0xFF]),
    ];
    let mut src = Vec::with_capacity(samples.len() * 2);
    let mut expected = Vec::with_capacity(samples.len() * 4);
    for &(texel, bgra) in samples {
        src.extend_from_slice(&texel.to_le_bytes());
        expected.extend_from_slice(&bgra);
    }
    let mut dst = vec![0xAAu8; expected.len()];
    unpack_b4g4r4a4_to_b8g8r8a8(&src, &mut dst);
    assert_eq!(dst, expected);

    let mut repacked = vec![0xAAu8; src.len()];
    pack_b8g8r8a8_to_b4g4r4a4(&dst, &mut repacked);
    assert_eq!(repacked, src);

    // Verify exact inverse for every 4-bit nibble 0..=15.
    for n in 0u8..=15 {
        let v = u16::from(n) | (u16::from(n) << 4) | (u16::from(n) << 8) | (u16::from(n) << 12);
        let mut u8_bgra = [0u8; 4];
        unpack_b4g4r4a4_to_b8g8r8a8(&v.to_le_bytes(), &mut u8_bgra);
        let mut back = [0u8; 2];
        pack_b8g8r8a8_to_b4g4r4a4(&u8_bgra, &mut back);
        assert_eq!(back, v.to_le_bytes());
    }
    // Nearest quantization for non-exact 8-bit rendered values (246/255*15=14.47 -> 0xE,
    // 247/255*15=14.53 -> 0xF).
    let mut q = [0u8; 2];
    pack_b8g8r8a8_to_b4g4r4a4(&[8, 9, 128, 246], &mut q);
    assert_eq!(u16::from_le_bytes(q), 0xE810);
    pack_b8g8r8a8_to_b4g4r4a4(&[8, 9, 128, 247], &mut q);
    assert_eq!(u16::from_le_bytes(q), 0xF810);
}

#[test]
fn raytracing_state_and_aliasing_barrier_abi_and_mapping() {
    use gantry_host_api::resource::ResourceState;
    use std::ffi::c_void;
    use std::mem::{align_of, size_of};

    assert_eq!(
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        0x0040_0000
    );
    assert_eq!(
        d3d12_state_to_gantry(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
        ResourceState::UnorderedAccess
    );
    assert_eq!(
        d3d12_state_to_gantry(
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        ),
        ResourceState::UnorderedAccess
    );

    assert_eq!(size_of::<D3D12_RESOURCE_ALIASING_BARRIER>(), 16);
    assert_eq!(align_of::<D3D12_RESOURCE_ALIASING_BARRIER>(), 8);
    assert_eq!(size_of::<D3D12_RESOURCE_BARRIER>(), 32);
    assert_eq!(align_of::<D3D12_RESOURCE_BARRIER>(), 8);

    let before = 0x1000usize as *mut c_void;
    let after = 0x2000usize as *mut c_void;
    let b = D3D12_RESOURCE_BARRIER::aliasing(before, after);
    assert_eq!(b.ty, D3D12_RESOURCE_BARRIER_TYPE_ALIASING);
    assert_eq!(b.flags, D3D12_RESOURCE_BARRIER_FLAG_NONE);
    let payload = unsafe { b.u.aliasing };
    assert_eq!(payload.resource_before, before);
    assert_eq!(payload.resource_after, after);
}
