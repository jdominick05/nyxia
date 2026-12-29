//! Clean-room `xg_xs.dll` ABI types, constants, vtable definition, and layout assertions.

use std::ffi::c_void;
use std::sync::atomic::AtomicU32;

// ============================================================================
// `xg_xs.dll` — Clean-Room Texture Layout / Swizzle Helper
// ============================================================================

pub(super) const XG_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub(super) const XG_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
pub(super) const XG_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
pub(super) const XG_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

pub(super) const XG_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
pub(super) const XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: u32 = 2;
pub(super) const XG_TEXTURE_LAYOUT_XBOX_LINEAR: u32 = 0x100;
pub(super) const XG_TEXTURE_LAYOUT_XBOX_SWIZZLE_2D: u32 = 0x102;

pub(super) const XG_DEFAULT_RESOURCE_ALIGNMENT: u64 = 65_536;
pub(super) const XG_ROW_PITCH_ALIGNMENT: u64 = 256;
pub(super) const XG_STENCIL_PLANE_ALIGNMENT: u64 = 256;
pub(super) const XG_STANDARD_TILE_BYTES: u64 = 65_536;
pub(super) const XG_MAX_MIP_LEVELS: usize = 15;
pub(super) const XG_PACKED_TILE: u32 = u32::MAX;

pub(super) const XG_PLANE_USAGE_DEFAULT: u32 = 1;
pub(super) const XG_PLANE_USAGE_DEPTH: u32 = 7;
pub(super) const XG_PLANE_USAGE_STENCIL: u32 = 8;

/// Public `D3D12_RESOURCE_DESC` / `XG_RESOURCE_DESC` (`#[repr(C)]`, `0x38` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGResourceDesc {
    /// `D3D12_RESOURCE_DIMENSION` (`1` = Buffer, `2` = Texture1D, `3` = Texture2D, `4` = Texture3D).
    pub dimension: u32,
    /// Alignment padding for `u64` `alignment`.
    pub _pad0: u32,
    /// Alignment in bytes (`0` = default 64 KiB).
    pub alignment: u64,
    /// Width in texels or buffer bytes.
    pub width: u64,
    /// Height in texels.
    pub height: u32,
    /// Depth (for Texture3D) or array size (for Texture1D/Texture2D).
    pub depth_or_array_size: u16,
    /// Mip levels (`0` = full mip chain, clamped to 15).
    pub mip_levels: u16,
    /// `DXGI_FORMAT`.
    pub format: u32,
    /// `DXGI_SAMPLE_DESC.Count`.
    pub sample_count: u32,
    /// `DXGI_SAMPLE_DESC.Quality`.
    pub sample_quality: u32,
    /// `D3D12_TEXTURE_LAYOUT` (`0` = Unknown, `1` = RowMajor, `0x100` = Xbox linear, `0x101..=0x1FF` = swizzle mode).
    pub tile_mode: u32,
    /// `D3D12_RESOURCE_FLAGS` bitmask.
    pub misc_flags: u32,
}

/// Clean-room `XG_MIPLEVEL_LAYOUT` (`#[repr(C)]`, `0x70` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGMipLevelLayout {
    /// Total byte size of this mip level (across all depth slices and samples for one array slice).
    pub size_bytes: u64,
    /// Byte offset of this mip level relative to the start of its array slice.
    pub offset_bytes: u64,
    /// Byte size of one 2D slice (`pitch_bytes * padded_height_elements`).
    pub slice_2d_size_bytes: u64,
    /// Row pitch in pixels/texels.
    pub pitch_pixels: u32,
    /// Row pitch in bytes.
    pub pitch_bytes: u32,
    /// Required subresource alignment in bytes.
    pub alignment_bytes: u32,
    /// Padded width in texel/block elements.
    pub padded_width_elements: u32,
    /// Padded height in texel/block elements.
    pub padded_height_elements: u32,
    /// Padded depth (Texture3D) or array size (Texture1D/Texture2D).
    pub padded_depth_or_array_size: u32,
    /// Reserved trailing bytes (zero-initialized).
    pub _reserved: [u8; 0x40],
}

impl Default for XGMipLevelLayout {
    fn default() -> Self {
        Self {
            size_bytes: 0,
            offset_bytes: 0,
            slice_2d_size_bytes: 0,
            pitch_pixels: 0,
            pitch_bytes: 0,
            alignment_bytes: 0,
            padded_width_elements: 0,
            padded_height_elements: 0,
            padded_depth_or_array_size: 0,
            _reserved: [0u8; 0x40],
        }
    }
}

/// Clean-room `XG_PLANE_LAYOUT` (`#[repr(C)]`, `0x6C8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGPlaneLayout {
    /// Plane usage (`1` = Default/Color, `7` = Depth, `8` = Stencil).
    pub usage: u32,
    /// Padding.
    pub _pad0: u32,
    /// Total bytes for this plane (across all array slices and mips).
    pub size_bytes: u64,
    /// Byte stride between consecutive array slices in this plane.
    pub array_slice_stride_bytes: u64,
    /// Base byte offset of this plane from the resource base address.
    pub base_offset_bytes: u64,
    /// Base alignment requirement for this plane in bytes.
    pub base_alignment_bytes: u64,
    /// Bytes per texel/block element.
    pub bytes_per_element: u32,
    /// Number of standard (unpacked) mip levels in this plane.
    pub num_standard_mips: u32,
    /// Number of packed tail mip levels in this plane.
    pub num_packed_mips: u32,
    /// Padding aligning `mip_layout` to `0x38`.
    pub _pad1: u32,
    /// Per-mip layout descriptors.
    pub mip_layout: [XGMipLevelLayout; XG_MAX_MIP_LEVELS],
}

/// Clean-room `XG_RESOURCE_LAYOUT` (`#[repr(C)]`, `0x1B40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct XGResourceLayout {
    /// Total resource size in bytes (aligned to `base_alignment_bytes`).
    pub size_bytes: u64,
    /// Base alignment in bytes.
    pub base_alignment_bytes: u64,
    /// Number of mip levels in the resource.
    pub mip_levels: u32,
    /// Number of active planes.
    pub planes: u32,
    /// Per-plane layout descriptors.
    pub plane: [XGPlaneLayout; 4],
    /// `D3D12_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// Trailing alignment padding to 8-byte struct boundary (`0x1B40`).
    pub _pad_tail: u32,
}

/// Clean-room `D3D12_PACKED_MIP_INFO` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGPackedMipInfo {
    /// Number of standard (unpacked) mip levels.
    pub num_standard_mips: u8,
    /// Number of packed tail mip levels.
    pub num_packed_mips: u8,
    /// Struct padding.
    pub _pad: [u8; 2],
    /// Number of tiles occupied by all packed mip levels.
    pub num_tiles_for_packed_mips: u32,
    /// Tile index of the first packed mip level in the resource.
    pub start_tile_index_in_overall_resource: u32,
}

/// Clean-room `D3D12_TILE_SHAPE` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGTileShape {
    /// Tile width in texels.
    pub width_in_texels: u32,
    /// Tile height in texels.
    pub height_in_texels: u32,
    /// Tile depth in texels.
    pub depth_in_texels: u32,
}

/// Clean-room `D3D12_SUBRESOURCE_TILING` (`#[repr(C)]`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XGSubresourceTiling {
    /// Subresource width in tiles (`0` for packed mip levels).
    pub width_in_tiles: u32,
    /// Subresource height in tiles (`0` for packed mip levels).
    pub height_in_tiles: u16,
    /// Subresource depth in tiles (`0` for packed mip levels).
    pub depth_in_tiles: u16,
    /// Starting tile index in the overall resource (`u32::MAX` for packed mip levels).
    pub start_tile_index_in_overall_resource: u32,
}

#[repr(C)]
pub(super) struct IXGTextureAddressComputerVtbl {
    pub(super) add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    pub(super) get_resource_layout:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut XGResourceLayout) -> i32),
    pub(super) get_resource_size_bytes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    pub(super) get_resource_base_alignment_bytes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u64),
    pub(super) get_mip_level_offset_bytes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, u32) -> u64),
    pub(super) get_texel_element_offset_bytes: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64
    ),
    pub(super) get_texel_coordinate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u64,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
            *mut u32,
            *mut u32,
        ) -> i32
    ),
    pub(super) copy_into_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    ),
    pub(super) copy_from_subresource: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> i32
    ),
    pub(super) get_resource_tiling: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut u32,
            *mut XGPackedMipInfo,
            *mut XGTileShape,
            *mut u32,
            u32,
            *mut XGSubresourceTiling,
        ) -> i32
    ),
    pub(super) get_texture_view_descriptor:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32),
    pub(super) is_tiled_resource: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    pub(super) get_swizzle_pattern_info:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32),
}

const _: () = {
    assert!(std::mem::size_of::<XGResourceDesc>() == 0x38);
    assert!(std::mem::offset_of!(XGResourceDesc, dimension) == 0x00);
    assert!(std::mem::offset_of!(XGResourceDesc, alignment) == 0x08);
    assert!(std::mem::offset_of!(XGResourceDesc, width) == 0x10);
    assert!(std::mem::offset_of!(XGResourceDesc, height) == 0x18);
    assert!(std::mem::offset_of!(XGResourceDesc, depth_or_array_size) == 0x1C);
    assert!(std::mem::offset_of!(XGResourceDesc, mip_levels) == 0x1E);
    assert!(std::mem::offset_of!(XGResourceDesc, format) == 0x20);
    assert!(std::mem::offset_of!(XGResourceDesc, sample_count) == 0x24);
    assert!(std::mem::offset_of!(XGResourceDesc, sample_quality) == 0x28);
    assert!(std::mem::offset_of!(XGResourceDesc, tile_mode) == 0x2C);
    assert!(std::mem::offset_of!(XGResourceDesc, misc_flags) == 0x30);

    assert!(std::mem::size_of::<XGMipLevelLayout>() == 0x70);
    assert!(std::mem::offset_of!(XGMipLevelLayout, size_bytes) == 0x00);
    assert!(std::mem::offset_of!(XGMipLevelLayout, offset_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGMipLevelLayout, slice_2d_size_bytes) == 0x10);
    assert!(std::mem::offset_of!(XGMipLevelLayout, pitch_pixels) == 0x18);
    assert!(std::mem::offset_of!(XGMipLevelLayout, pitch_bytes) == 0x1C);
    assert!(std::mem::offset_of!(XGMipLevelLayout, alignment_bytes) == 0x20);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_width_elements) == 0x24);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_height_elements) == 0x28);
    assert!(std::mem::offset_of!(XGMipLevelLayout, padded_depth_or_array_size) == 0x2C);
    assert!(std::mem::offset_of!(XGMipLevelLayout, _reserved) == 0x30);

    assert!(std::mem::size_of::<XGPlaneLayout>() == 0x6C8);
    assert!(std::mem::offset_of!(XGPlaneLayout, usage) == 0x00);
    assert!(std::mem::offset_of!(XGPlaneLayout, size_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGPlaneLayout, array_slice_stride_bytes) == 0x10);
    assert!(std::mem::offset_of!(XGPlaneLayout, base_offset_bytes) == 0x18);
    assert!(std::mem::offset_of!(XGPlaneLayout, base_alignment_bytes) == 0x20);
    assert!(std::mem::offset_of!(XGPlaneLayout, bytes_per_element) == 0x28);
    assert!(std::mem::offset_of!(XGPlaneLayout, num_standard_mips) == 0x2C);
    assert!(std::mem::offset_of!(XGPlaneLayout, num_packed_mips) == 0x30);
    assert!(std::mem::offset_of!(XGPlaneLayout, mip_layout) == 0x38);

    assert!(std::mem::size_of::<XGResourceLayout>() == 0x1B40);
    assert!(std::mem::offset_of!(XGResourceLayout, size_bytes) == 0x00);
    assert!(std::mem::offset_of!(XGResourceLayout, base_alignment_bytes) == 0x08);
    assert!(std::mem::offset_of!(XGResourceLayout, mip_levels) == 0x10);
    assert!(std::mem::offset_of!(XGResourceLayout, planes) == 0x14);
    assert!(std::mem::offset_of!(XGResourceLayout, plane) == 0x18);
    assert!(std::mem::offset_of!(XGResourceLayout, dimension) == 0x1B38);

    assert!(std::mem::size_of::<XGPackedMipInfo>() == 12);
    assert!(std::mem::size_of::<XGTileShape>() == 12);
    assert!(std::mem::size_of::<XGSubresourceTiling>() == 12);

    assert!(std::mem::size_of::<IXGTextureAddressComputerVtbl>() == 14 * 8);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, add_ref) == 0x00);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, release) == 0x08);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_layout) == 0x10);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_size_bytes) == 0x18);
    assert!(
        std::mem::offset_of!(
            IXGTextureAddressComputerVtbl,
            get_resource_base_alignment_bytes
        ) == 0x20
    );
    assert!(
        std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_mip_level_offset_bytes) == 0x28
    );
    assert!(
        std::mem::offset_of!(
            IXGTextureAddressComputerVtbl,
            get_texel_element_offset_bytes
        ) == 0x30
    );
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_texel_coordinate) == 0x38);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, copy_into_subresource) == 0x40);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, copy_from_subresource) == 0x48);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_resource_tiling) == 0x50);
    assert!(
        std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_texture_view_descriptor) == 0x58
    );
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, is_tiled_resource) == 0x60);
    assert!(std::mem::offset_of!(IXGTextureAddressComputerVtbl, get_swizzle_pattern_info) == 0x68);
};

#[repr(C)]
pub(super) struct XGTextureComputerObject {
    pub(super) lp_vtbl: *const IXGTextureAddressComputerVtbl,
    pub(super) refcount: AtomicU32,
    pub(super) desc: XGResourceDesc,
}
