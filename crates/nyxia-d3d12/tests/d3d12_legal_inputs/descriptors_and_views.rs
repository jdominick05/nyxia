//! Legal inputs of view creation.

use gantry_host_api::resource::TextureViewDimension;
use nyxia_d3d12::com::{IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12RESOURCE, S_OK};
use nyxia_d3d12::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SRV_DIMENSION_TEXTURE1DARRAY, D3D12_SRV_DIMENSION_TEXTURE2DMS,
    D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_SAMPLE_DESC,
};
use std::ffi::c_void;

use super::helpers::{GuestDeviceEnv, com_release};

/// Gap #10 (fixed): `ID3D12Device::CreateShaderResourceView` exposes the full mip chain when
/// `pDesc == NULL` (including `D1Array` for multi-slice 1D textures) and handles explicit
/// `TEXTURE1DARRAY`, `TEXTURE2DMS`, and `TEXTURE2DMSARRAY` views.
#[test]
fn create_srv_null_desc_full_mips_and_1darray_2dms() {
    let env = GuestDeviceEnv::new();
    let dp = env.dev_ptr;

    unsafe {
        let dvt = env.vtbl();
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let dh_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(dp, &dh_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap_ptr),
            S_OK
        );
        let hvt = &*(*(heap_ptr as *const nyxia_d3d12::heap::ID3D12DescriptorHeap)).vtbl;
        let base_cpu = (hvt.get_cpu_handle)(heap_ptr);
        let inc =
            (dvt.get_descriptor_handle_increment_size)(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base_cpu.ptr + i * inc,
        };

        // 1. 64x64 Texture2D with MipLevels == 0 (expands to 7 mips) + NULL SRV desc.
        let mut tex2d_desc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        tex2d_desc.mip_levels = 0;
        let mut tex2d: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex2d_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex2d,
            ),
            S_OK
        );
        (dvt.create_shader_resource_view)(dp, tex2d, std::ptr::null(), slot(0));

        // 2. 4-slice 32px Texture1D with 2 mips: NULL desc -> D1Array, explicit TEXTURE1DARRAY.
        let tex1d_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            alignment: 0,
            width: 32,
            height: 1,
            depth_or_array_size: 4,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut tex1d: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex1d_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex1d,
            ),
            S_OK
        );
        (dvt.create_shader_resource_view)(dp, tex1d, std::ptr::null(), slot(1));

        let srv_1d_array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            shader_4_component_mapping: 0x1688,
            // MostDetailedMip = 1, MipLevels = 1
            first_element_or_mip: (1u64 << 32) | 1u64,
            // FirstArraySlice = 1, ArraySize = 2
            num_elements_or_mips: 1,
            structure_byte_stride: 2,
        };
        (dvt.create_shader_resource_view)(dp, tex1d, &srv_1d_array, slot(2));

        // 3. 4x MSAA 4-slice 32x32 Texture2D: TEXTURE2DMS and TEXTURE2DMSARRAY.
        let tex_ms_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 4,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 4,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let mut tex_ms: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_ms_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_ms,
            ),
            S_OK
        );

        let srv_2dms = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        (dvt.create_shader_resource_view)(dp, tex_ms, &srv_2dms, slot(3));

        let srv_2dms_array = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            shader_4_component_mapping: 0x1688,
            // D3D12_TEX2DMS_ARRAY_SRV: FirstArraySlice = 1, ArraySize = 2.
            first_element_or_mip: (2u64 << 32) | 1u64,
            num_elements_or_mips: 0,
            structure_byte_stride: 0,
        };
        (dvt.create_shader_resource_view)(dp, tex_ms, &srv_2dms_array, slot(4));

        let views = env.host.created_texture_views.lock().unwrap();
        assert_eq!(views.len(), 5);

        assert_eq!(views[0].dimension, TextureViewDimension::D2);
        assert_eq!(views[0].base_mip, 0);
        assert_eq!(views[0].mip_count, 7);
        assert_eq!(views[0].base_layer, 0);
        assert_eq!(views[0].layer_count, 1);

        assert_eq!(views[1].dimension, TextureViewDimension::D1Array);
        assert_eq!(views[1].base_mip, 0);
        assert_eq!(views[1].mip_count, 2);
        assert_eq!(views[1].base_layer, 0);
        assert_eq!(views[1].layer_count, 4);

        assert_eq!(views[2].dimension, TextureViewDimension::D1Array);
        assert_eq!(views[2].base_mip, 1);
        assert_eq!(views[2].mip_count, 1);
        assert_eq!(views[2].base_layer, 1);
        assert_eq!(views[2].layer_count, 2);

        assert_eq!(views[3].dimension, TextureViewDimension::D2);
        assert_eq!(views[3].base_mip, 0);
        assert_eq!(views[3].mip_count, 1);
        assert_eq!(views[3].base_layer, 0);
        assert_eq!(views[3].layer_count, 1);

        assert_eq!(views[4].dimension, TextureViewDimension::D2Array);
        assert_eq!(views[4].base_mip, 0);
        assert_eq!(views[4].mip_count, 1);
        assert_eq!(views[4].base_layer, 1);
        assert_eq!(views[4].layer_count, 2);
        drop(views);

        assert_eq!(com_release(tex_ms), 0);
        assert_eq!(com_release(tex1d), 0);
        assert_eq!(com_release(tex2d), 0);
        assert_eq!(com_release(heap_ptr), 0);
    }

    assert_eq!(env.release_device(), 0);
}
