use super::super::vtable::resource_write_to_subresource;
use super::*;
use crate::types::{
    DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_R16_UNORM,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
};

#[test]
fn write_to_subresource_b4g4r4a4_unpacks_to_b8g8r8a8() {
    use crate::types::{
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let dyn_host: Arc<dyn HostGpu> = host;
    let tracker = UploadTracker::default();
    let tex_id = dyn_host
        .create_texture(&TextureDesc::texture_2d(
            2,
            2,
            Format::B8G8R8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 2,
        height: 2,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_B4G4R4A4_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: 0,
    };
    let res = new_resource(
        Arc::clone(&dyn_host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::B8G8R8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );

    // Two rows with non-tight source row pitch = 8 bytes (4 bytes texels + 4 bytes pad).
    let mut src = vec![0u8; 16];
    src[0..2].copy_from_slice(&0x000Fu16.to_le_bytes());
    src[2..4].copy_from_slice(&0x00F0u16.to_le_bytes());
    src[8..10].copy_from_slice(&0x0F00u16.to_le_bytes());
    src[10..12].copy_from_slice(&0xF000u16.to_le_bytes());

    let hr = unsafe {
        resource_write_to_subresource(
            res.as_void_ptr(),
            0,
            std::ptr::null(),
            src.as_ptr() as *const c_void,
            8,
            16,
        )
    };
    assert_eq!(hr, S_OK);
    let st = state.lock().unwrap();
    assert_eq!(st.captured_copies.len(), 1);
    let (copy, data) = &st.captured_copies[0];
    assert_eq!(copy.row_pitch, 256);
    assert_eq!(copy.extent, Extent3::texture_2d(2, 2));
    assert_eq!(&data[0..8], &[255, 0, 0, 0, 0, 255, 0, 0]);
    assert_eq!(&data[256..264], &[0, 0, 255, 0, 0, 0, 0, 255]);
    drop(st);

    // Row pitch smaller than width * 2 is rejected cleanly.
    let bad_hr = unsafe {
        resource_write_to_subresource(
            res.as_void_ptr(),
            0,
            std::ptr::null(),
            src.as_ptr() as *const c_void,
            2,
            16,
        )
    };
    assert_eq!(bad_hr, E_INVALIDARG);
}

#[test]
fn dual_depth_uav_resolve_storage_view_format_d16s8_promotion() {
    use crate::types::{
        DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_SINT, DXGI_FORMAT_R16_TYPELESS,
        DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
    };

    // Lossless promotion only for D16_UNORM_S8_UINT backed by D32FloatS8Uint.
    assert_eq!(
        DualDepthUavState::resolve_storage_view_format(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            Format::D32FloatS8Uint,
            DXGI_FORMAT_R16_UNORM,
            Format::R16Unorm,
        ),
        Format::R32Float
    );
    assert_eq!(
        DualDepthUavState::resolve_storage_view_format(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            Format::D32FloatS8Uint,
            DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
            Format::R16Unorm,
        ),
        Format::R32Float
    );
    assert_eq!(
        DualDepthUavState::resolve_storage_view_format(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            Format::D32FloatS8Uint,
            DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
            Format::D32FloatS8Uint,
        ),
        Format::R32Float
    );

    // Non-normalized integer/float views and stencil views are untouched.
    for (view_dxgi, view_fmt) in [
        (DXGI_FORMAT_R16_UINT, Format::R16Uint),
        (DXGI_FORMAT_R16_SINT, Format::R16Sint),
        (DXGI_FORMAT_R16_FLOAT, Format::R16Float),
        (DXGI_FORMAT_R8_UINT, Format::R8Uint),
        (DXGI_FORMAT_X16_TYPELESS_G8_UINT, Format::R8Uint),
    ] {
        assert_eq!(
            DualDepthUavState::resolve_storage_view_format(
                DXGI_FORMAT_D16_UNORM_S8_UINT,
                Format::D32FloatS8Uint,
                view_dxgi,
                view_fmt,
            ),
            view_fmt
        );
    }

    // Other guest resource formats are never promoted.
    for (res_dxgi, depth_fmt) in [
        (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Format::D32FloatS8Uint),
        (DXGI_FORMAT_R32G8X24_TYPELESS, Format::D32FloatS8Uint),
        (DXGI_FORMAT_D16_UNORM, Format::D16Unorm),
        (DXGI_FORMAT_R16_TYPELESS, Format::D16Unorm),
    ] {
        assert_eq!(
            DualDepthUavState::resolve_storage_view_format(
                res_dxgi,
                depth_fmt,
                DXGI_FORMAT_R16_UNORM,
                Format::R16Unorm,
            ),
            Format::R16Unorm
        );
    }

    // Raw ensure_storage stays strict: unpromoted R16Unorm on D32FloatS8Uint is rejected.
    let host = MockHost::new();
    let depth_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                sampled: true,
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let dual = DualDepthUavState::new(
        depth_id,
        DXGI_FORMAT_D16_UNORM_S8_UINT,
        Format::D32FloatS8Uint,
        crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        4,
        4,
        1,
        1,
        GpuResourceState::Common,
    );
    assert_eq!(
        dual.ensure_storage(&host, Format::R16Unorm),
        Err("incompatible_storage_format")
    );
    let promoted = DualDepthUavState::resolve_storage_view_format(
        dual.guest_dxgi_format,
        dual.depth_format,
        DXGI_FORMAT_R16_UNORM,
        Format::R16Unorm,
    );
    assert_eq!(promoted, Format::R32Float);
    let (sid, sfmt) = dual.ensure_storage(&host, promoted).unwrap();
    assert_eq!(sfmt, Format::R32Float);
    assert_eq!(
        dual.ensure_storage(&host, Format::R32Float),
        Ok((sid, Format::R32Float))
    );
    // Same-plane depth conflict is rejected.
    assert_eq!(
        dual.ensure_storage(&host, Format::R32Uint),
        Err("storage_format_conflict")
    );
    // Different plane (stencil R8Uint) coexists cleanly alongside depth R32Float.
    let (stencil_sid, stencil_fmt) = dual.ensure_storage(&host, Format::R8Uint).unwrap();
    assert_eq!(stencil_fmt, Format::R8Uint);
    assert_ne!(stencil_sid, sid);
    assert_eq!(
        dual.ensure_storage(&host, Format::R8Uint),
        Ok((stencil_sid, Format::R8Uint))
    );
    // Same-plane stencil conflict is rejected.
    assert_eq!(
        dual.ensure_storage(&host, Format::R8Sint),
        Err("storage_format_conflict")
    );
    assert_eq!(
        dual.storage_for_aspect(TextureAspect::Depth),
        Some((sid, Format::R32Float))
    );
    assert_eq!(
        dual.storage_for_aspect(TextureAspect::Stencil),
        Some((stencil_sid, Format::R8Uint))
    );
    host.destroy_texture(stencil_sid);
    host.destroy_texture(sid);
    host.destroy_texture(depth_id);
}
