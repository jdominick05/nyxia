//! Clean-room Win64 D3D12-family POD types, enums, and Gantry `HostGpu` conversions.

use std::ffi::c_void;

use gantry_host_api::command::IndexFormat;
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, Filter, SamplerBorder, SamplerDesc, SamplerDescEx,
    SamplerReduction,
};
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, CullMode, DepthState, FillMode, FrontFace,
    PrimitiveTopology, RasterState, StencilFaceState, StencilOp, StencilState, VertexFormat,
};
use gantry_host_api::resource::{Format, MemoryClass, ResourceState};

use crate::com::GUID;

/// GPU virtual address (64-bit).
pub type D3D12_GPU_VIRTUAL_ADDRESS = u64;

/// CPU descriptor handle (`#[repr(C)]`).
///
/// For a live descriptor heap, `ptr` is the address of the first 32-byte descriptor slot in
/// either host-owned CPU-addressable storage or a guest-owned placement range registered by
/// value. Nyxia resolves handles by pointer-value range membership only and never dereferences,
/// writes, or reinterprets placed guest descriptor bytes; applications offset and pass handles
/// through D3D12 APIs rather than interpreting descriptor contents directly. Handles are not
/// refcounted or generational and are invalid after their heap is destroyed (public D3D12
/// contract); an address-like handle value must not be used as a post-destruction identity
/// token. If a later live heap reuses a destroyed heap's CPU address (allocator reuse or an
/// explicit placement address reuse), old handle values alias the new heap (documented ABA
/// lifetime limitation).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3D12_CPU_DESCRIPTOR_HANDLE {
    /// Address-like opaque CPU descriptor handle value.
    pub ptr: usize,
}

/// GPU descriptor handle (`#[repr(C)]`).
///
/// Returns `0` for non-shader-visible heaps and for RTV/DSV heaps; shader-visible
/// CBV/SRV/UAV and sampler heaps return an opaque non-zero encoded token independent of
/// whether the heap's CPU backing is host-owned or guest-placed. Slot offsets use the same
/// 32-byte increment as CPU handles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3D12_GPU_DESCRIPTOR_HANDLE {
    /// Opaque GPU descriptor handle value (`0` when no shader-visible handle exists).
    pub ptr: u64,
}

/// Byte range for `Map` / `Unmap`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RANGE {
    /// Inclusive start byte offset.
    pub begin: usize,
    /// Exclusive end byte offset.
    pub end: usize,
}

/// Box region for `CopyTextureRegion`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_BOX {
    /// Left X.
    pub left: u32,
    /// Top Y.
    pub top: u32,
    /// Front Z.
    pub front: u32,
    /// Right X (exclusive).
    pub right: u32,
    /// Bottom Y (exclusive).
    pub bottom: u32,
    /// Back Z (exclusive).
    pub back: u32,
}

/// Viewport (`D3D12_VIEWPORT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3D12_VIEWPORT {
    /// Left X.
    pub top_left_x: f32,
    /// Top Y.
    pub top_left_y: f32,
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
    /// Minimum depth.
    pub min_depth: f32,
    /// Maximum depth.
    pub max_depth: f32,
}

/// Scissor rectangle (`D3D12_RECT` / Win32 `RECT`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RECT {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge.
    pub right: i32,
    /// Bottom edge.
    pub bottom: i32,
}

/// DXGI format subset mapped to Gantry [`Format`].
pub type DXGI_FORMAT = u32;

/// Unknown / typeless placeholder.
pub const DXGI_FORMAT_UNKNOWN: DXGI_FORMAT = 0;
/// `R32G32B32A32_TYPELESS`.
pub const DXGI_FORMAT_R32G32B32A32_TYPELESS: DXGI_FORMAT = 1;
/// `R32G32B32A32_FLOAT`.
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: DXGI_FORMAT = 2;
/// `R32G32B32A32_UINT`.
pub const DXGI_FORMAT_R32G32B32A32_UINT: DXGI_FORMAT = 3;
/// `R32G32B32A32_SINT`.
pub const DXGI_FORMAT_R32G32B32A32_SINT: DXGI_FORMAT = 4;
/// `R32G32B32_TYPELESS`.
pub const DXGI_FORMAT_R32G32B32_TYPELESS: DXGI_FORMAT = 5;
/// `R32G32B32_FLOAT`.
pub const DXGI_FORMAT_R32G32B32_FLOAT: DXGI_FORMAT = 6;
/// `R16G16B16A16_TYPELESS`.
pub const DXGI_FORMAT_R16G16B16A16_TYPELESS: DXGI_FORMAT = 9;
/// `R16G16B16A16_FLOAT`.
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: DXGI_FORMAT = 10;
/// `R16G16B16A16_UNORM`.
pub const DXGI_FORMAT_R16G16B16A16_UNORM: DXGI_FORMAT = 11;
/// `R16G16B16A16_UINT`.
pub const DXGI_FORMAT_R16G16B16A16_UINT: DXGI_FORMAT = 12;
/// `R16G16B16A16_SNORM`.
pub const DXGI_FORMAT_R16G16B16A16_SNORM: DXGI_FORMAT = 13;
/// `R16G16B16A16_SINT`.
pub const DXGI_FORMAT_R16G16B16A16_SINT: DXGI_FORMAT = 14;
/// `R32G32_TYPELESS`.
pub const DXGI_FORMAT_R32G32_TYPELESS: DXGI_FORMAT = 15;
/// `R32G32_FLOAT`.
pub const DXGI_FORMAT_R32G32_FLOAT: DXGI_FORMAT = 16;
/// `R32G32_UINT`.
pub const DXGI_FORMAT_R32G32_UINT: DXGI_FORMAT = 17;
/// `R32G32_SINT`.
pub const DXGI_FORMAT_R32G32_SINT: DXGI_FORMAT = 18;
/// `R32G8X24_TYPELESS`.
pub const DXGI_FORMAT_R32G8X24_TYPELESS: DXGI_FORMAT = 19;
/// `D32_FLOAT_S8X24_UINT`.
pub const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: DXGI_FORMAT = 20;
/// `R10G10B10A2_TYPELESS`.
pub const DXGI_FORMAT_R10G10B10A2_TYPELESS: DXGI_FORMAT = 23;
/// `R10G10B10A2_UNORM`.
pub const DXGI_FORMAT_R10G10B10A2_UNORM: DXGI_FORMAT = 24;
/// `R10G10B10A2_UINT`.
pub const DXGI_FORMAT_R10G10B10A2_UINT: DXGI_FORMAT = 25;
/// `R11G11B10_FLOAT`.
pub const DXGI_FORMAT_R11G11B10_FLOAT: DXGI_FORMAT = 26;
/// `R8G8B8A8_TYPELESS`.
pub const DXGI_FORMAT_R8G8B8A8_TYPELESS: DXGI_FORMAT = 27;
/// `R8G8B8A8_UNORM`.
pub const DXGI_FORMAT_R8G8B8A8_UNORM: DXGI_FORMAT = 28;
/// `R8G8B8A8_UNORM_SRGB`.
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: DXGI_FORMAT = 29;
/// `R8G8B8A8_UINT`.
pub const DXGI_FORMAT_R8G8B8A8_UINT: DXGI_FORMAT = 30;
/// `R8G8B8A8_SNORM`.
pub const DXGI_FORMAT_R8G8B8A8_SNORM: DXGI_FORMAT = 31;
/// `R8G8B8A8_SINT`.
pub const DXGI_FORMAT_R8G8B8A8_SINT: DXGI_FORMAT = 32;
/// `R16G16_TYPELESS`.
pub const DXGI_FORMAT_R16G16_TYPELESS: DXGI_FORMAT = 33;
/// `R16G16_FLOAT`.
pub const DXGI_FORMAT_R16G16_FLOAT: DXGI_FORMAT = 34;
/// `R16G16_UNORM`.
pub const DXGI_FORMAT_R16G16_UNORM: DXGI_FORMAT = 35;
/// `R16G16_UINT`.
pub const DXGI_FORMAT_R16G16_UINT: DXGI_FORMAT = 36;
/// `R16G16_SNORM`.
pub const DXGI_FORMAT_R16G16_SNORM: DXGI_FORMAT = 37;
/// `R16G16_SINT`.
pub const DXGI_FORMAT_R16G16_SINT: DXGI_FORMAT = 38;
/// `R32_TYPELESS`.
pub const DXGI_FORMAT_R32_TYPELESS: DXGI_FORMAT = 39;
/// `D32_FLOAT`.
pub const DXGI_FORMAT_D32_FLOAT: DXGI_FORMAT = 40;
/// `R32_FLOAT`.
pub const DXGI_FORMAT_R32_FLOAT: DXGI_FORMAT = 41;
/// `R32_UINT`.
pub const DXGI_FORMAT_R32_UINT: DXGI_FORMAT = 42;
/// `R32_SINT`.
pub const DXGI_FORMAT_R32_SINT: DXGI_FORMAT = 43;
/// `R24G8_TYPELESS`.
pub const DXGI_FORMAT_R24G8_TYPELESS: DXGI_FORMAT = 44;
/// `D24_UNORM_S8_UINT`.
pub const DXGI_FORMAT_D24_UNORM_S8_UINT: DXGI_FORMAT = 45;
/// `R8G8_TYPELESS`.
pub const DXGI_FORMAT_R8G8_TYPELESS: DXGI_FORMAT = 48;
/// `R8G8_UNORM`.
pub const DXGI_FORMAT_R8G8_UNORM: DXGI_FORMAT = 49;
/// `R8G8_UINT`.
pub const DXGI_FORMAT_R8G8_UINT: DXGI_FORMAT = 50;
/// `R8G8_SNORM`.
pub const DXGI_FORMAT_R8G8_SNORM: DXGI_FORMAT = 51;
/// `R8G8_SINT`.
pub const DXGI_FORMAT_R8G8_SINT: DXGI_FORMAT = 52;
/// `R16_TYPELESS`.
pub const DXGI_FORMAT_R16_TYPELESS: DXGI_FORMAT = 53;
/// `R16_FLOAT`.
pub const DXGI_FORMAT_R16_FLOAT: DXGI_FORMAT = 54;
/// `D16_UNORM`.
pub const DXGI_FORMAT_D16_UNORM: DXGI_FORMAT = 55;
/// `R16_UNORM`.
pub const DXGI_FORMAT_R16_UNORM: DXGI_FORMAT = 56;
/// `R16_UINT`.
pub const DXGI_FORMAT_R16_UINT: DXGI_FORMAT = 57;
/// `R16_SNORM`.
pub const DXGI_FORMAT_R16_SNORM: DXGI_FORMAT = 58;
/// `R16_SINT`.
pub const DXGI_FORMAT_R16_SINT: DXGI_FORMAT = 59;
/// `R8_TYPELESS`.
pub const DXGI_FORMAT_R8_TYPELESS: DXGI_FORMAT = 60;
/// `R8_UNORM`.
pub const DXGI_FORMAT_R8_UNORM: DXGI_FORMAT = 61;
/// `R8_UINT`.
pub const DXGI_FORMAT_R8_UINT: DXGI_FORMAT = 62;
/// `R8_SNORM`.
pub const DXGI_FORMAT_R8_SNORM: DXGI_FORMAT = 63;
/// `R8_SINT`.
pub const DXGI_FORMAT_R8_SINT: DXGI_FORMAT = 64;
/// `A8_UNORM`.
pub const DXGI_FORMAT_A8_UNORM: DXGI_FORMAT = 65;
/// `R9G9B9E5_SHAREDEXP`.
pub const DXGI_FORMAT_R9G9B9E5_SHAREDEXP: DXGI_FORMAT = 67;
/// `BC1_TYPELESS`.
pub const DXGI_FORMAT_BC1_TYPELESS: DXGI_FORMAT = 70;
/// `BC1_UNORM`.
pub const DXGI_FORMAT_BC1_UNORM: DXGI_FORMAT = 71;
/// `BC1_UNORM_SRGB`.
pub const DXGI_FORMAT_BC1_UNORM_SRGB: DXGI_FORMAT = 72;
/// `BC2_TYPELESS`.
pub const DXGI_FORMAT_BC2_TYPELESS: DXGI_FORMAT = 73;
/// `BC2_UNORM`.
pub const DXGI_FORMAT_BC2_UNORM: DXGI_FORMAT = 74;
/// `BC2_UNORM_SRGB`.
pub const DXGI_FORMAT_BC2_UNORM_SRGB: DXGI_FORMAT = 75;
/// `BC3_TYPELESS`.
pub const DXGI_FORMAT_BC3_TYPELESS: DXGI_FORMAT = 76;
/// `BC3_UNORM`.
pub const DXGI_FORMAT_BC3_UNORM: DXGI_FORMAT = 77;
/// `BC3_UNORM_SRGB`.
pub const DXGI_FORMAT_BC3_UNORM_SRGB: DXGI_FORMAT = 78;
/// `BC4_TYPELESS`.
pub const DXGI_FORMAT_BC4_TYPELESS: DXGI_FORMAT = 79;
/// `BC4_UNORM`.
pub const DXGI_FORMAT_BC4_UNORM: DXGI_FORMAT = 80;
/// `BC4_SNORM`.
pub const DXGI_FORMAT_BC4_SNORM: DXGI_FORMAT = 81;
/// `BC5_TYPELESS`.
pub const DXGI_FORMAT_BC5_TYPELESS: DXGI_FORMAT = 82;
/// `BC5_UNORM`.
pub const DXGI_FORMAT_BC5_UNORM: DXGI_FORMAT = 83;
/// `BC5_SNORM`.
pub const DXGI_FORMAT_BC5_SNORM: DXGI_FORMAT = 84;
/// `B5G6R5_UNORM`.
pub const DXGI_FORMAT_B5G6R5_UNORM: DXGI_FORMAT = 85;
/// `B5G5R5A1_UNORM`.
pub const DXGI_FORMAT_B5G5R5A1_UNORM: DXGI_FORMAT = 86;
/// `B8G8R8A8_UNORM`.
pub const DXGI_FORMAT_B8G8R8A8_UNORM: DXGI_FORMAT = 87;
/// `B8G8R8X8_UNORM`.
pub const DXGI_FORMAT_B8G8R8X8_UNORM: DXGI_FORMAT = 88;
/// `B8G8R8A8_TYPELESS`.
pub const DXGI_FORMAT_B8G8R8A8_TYPELESS: DXGI_FORMAT = 90;
/// `B8G8R8A8_UNORM_SRGB`.
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: DXGI_FORMAT = 91;
/// `B8G8R8X8_TYPELESS`.
pub const DXGI_FORMAT_B8G8R8X8_TYPELESS: DXGI_FORMAT = 92;
/// `B8G8R8X8_UNORM_SRGB`.
pub const DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: DXGI_FORMAT = 93;
/// `BC6H_TYPELESS`.
pub const DXGI_FORMAT_BC6H_TYPELESS: DXGI_FORMAT = 94;
/// `BC6H_UF16`.
pub const DXGI_FORMAT_BC6H_UF16: DXGI_FORMAT = 95;
/// `BC6H_SF16`.
pub const DXGI_FORMAT_BC6H_SF16: DXGI_FORMAT = 96;
/// `BC7_TYPELESS`.
pub const DXGI_FORMAT_BC7_TYPELESS: DXGI_FORMAT = 97;
/// `BC7_UNORM`.
pub const DXGI_FORMAT_BC7_UNORM: DXGI_FORMAT = 98;
/// `BC7_UNORM_SRGB`.
pub const DXGI_FORMAT_BC7_UNORM_SRGB: DXGI_FORMAT = 99;
/// `B4G4R4A4_UNORM`.
pub const DXGI_FORMAT_B4G4R4A4_UNORM: DXGI_FORMAT = 115;
/// Xbox-extended combined depth-stencil format `D16_UNORM_S8_UINT`.
pub const DXGI_FORMAT_D16_UNORM_S8_UINT: DXGI_FORMAT = 118;
/// Xbox-extended single-plane depth SRV view format `R16_UNORM_X8_TYPELESS`.
pub const DXGI_FORMAT_R16_UNORM_X8_TYPELESS: DXGI_FORMAT = 119;
/// Xbox-extended single-plane stencil SRV view format `X16_TYPELESS_G8_UINT`.
pub const DXGI_FORMAT_X16_TYPELESS_G8_UINT: DXGI_FORMAT = 120;

/// Convert a `DXGI_FORMAT` into a Gantry [`Format`].
pub const fn dxgi_to_format(fmt: DXGI_FORMAT) -> Option<Format> {
    Some(match fmt {
        DXGI_FORMAT_R32G32B32A32_FLOAT => Format::R32G32B32A32Float,
        DXGI_FORMAT_R32G32B32A32_UINT => Format::R32G32B32A32Uint,
        DXGI_FORMAT_R32G32B32A32_SINT => Format::R32G32B32A32Sint,
        DXGI_FORMAT_R32G32B32_FLOAT => Format::R32G32B32Float,
        DXGI_FORMAT_R16G16B16A16_FLOAT => Format::R16G16B16A16Float,
        DXGI_FORMAT_R16G16B16A16_UNORM => Format::R16G16B16A16Unorm,
        DXGI_FORMAT_R16G16B16A16_UINT => Format::R16G16B16A16Uint,
        DXGI_FORMAT_R16G16B16A16_SNORM => Format::R16G16B16A16Snorm,
        DXGI_FORMAT_R16G16B16A16_SINT => Format::R16G16B16A16Sint,
        DXGI_FORMAT_R32G32_FLOAT => Format::R32G32Float,
        DXGI_FORMAT_R32G32_UINT => Format::R32G32Uint,
        DXGI_FORMAT_R32G32_SINT => Format::R32G32Sint,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT => Format::D32FloatS8Uint,
        DXGI_FORMAT_R10G10B10A2_UNORM => Format::R10G10B10A2Unorm,
        DXGI_FORMAT_R10G10B10A2_UINT => Format::R10G10B10A2Uint,
        DXGI_FORMAT_R11G11B10_FLOAT => Format::R11G11B10Float,
        DXGI_FORMAT_R8G8B8A8_UNORM => Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Format::R8G8B8A8UnormSrgb,
        DXGI_FORMAT_R8G8B8A8_UINT => Format::R8G8B8A8Uint,
        DXGI_FORMAT_R8G8B8A8_SNORM => Format::R8G8B8A8Snorm,
        DXGI_FORMAT_R8G8B8A8_SINT => Format::R8G8B8A8Sint,
        DXGI_FORMAT_R16G16_FLOAT => Format::R16G16Float,
        DXGI_FORMAT_R16G16_UNORM => Format::R16G16Unorm,
        DXGI_FORMAT_R16G16_UINT => Format::R16G16Uint,
        DXGI_FORMAT_R16G16_SNORM => Format::R16G16Snorm,
        DXGI_FORMAT_R16G16_SINT => Format::R16G16Sint,
        DXGI_FORMAT_D32_FLOAT => Format::D32Float,
        DXGI_FORMAT_R32_FLOAT => Format::R32Float,
        DXGI_FORMAT_R32_UINT => Format::R32Uint,
        DXGI_FORMAT_R32_SINT => Format::R32Sint,
        DXGI_FORMAT_D24_UNORM_S8_UINT => Format::D24UnormS8Uint,
        DXGI_FORMAT_R8G8_UNORM => Format::R8G8Unorm,
        DXGI_FORMAT_R8G8_UINT => Format::R8G8Uint,
        DXGI_FORMAT_R8G8_SNORM => Format::R8G8Snorm,
        DXGI_FORMAT_R8G8_SINT => Format::R8G8Sint,
        DXGI_FORMAT_R16_FLOAT => Format::R16Float,
        DXGI_FORMAT_D16_UNORM => Format::D16Unorm,
        DXGI_FORMAT_R16_UNORM => Format::R16Unorm,
        DXGI_FORMAT_R16_UINT => Format::R16Uint,
        DXGI_FORMAT_R16_SNORM => Format::R16Snorm,
        DXGI_FORMAT_R16_SINT => Format::R16Sint,
        DXGI_FORMAT_R8_UNORM => Format::R8Unorm,
        DXGI_FORMAT_R8_UINT => Format::R8Uint,
        DXGI_FORMAT_R8_SNORM => Format::R8Snorm,
        DXGI_FORMAT_R8_SINT => Format::R8Sint,
        DXGI_FORMAT_A8_UNORM => Format::A8Unorm,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => Format::R9G9B9E5Ufloat,
        DXGI_FORMAT_BC1_UNORM => Format::Bc1Unorm,
        DXGI_FORMAT_BC1_UNORM_SRGB => Format::Bc1UnormSrgb,
        DXGI_FORMAT_BC2_UNORM => Format::Bc2Unorm,
        DXGI_FORMAT_BC2_UNORM_SRGB => Format::Bc2UnormSrgb,
        DXGI_FORMAT_BC3_UNORM => Format::Bc3Unorm,
        DXGI_FORMAT_BC3_UNORM_SRGB => Format::Bc3UnormSrgb,
        DXGI_FORMAT_BC4_UNORM => Format::Bc4Unorm,
        DXGI_FORMAT_BC4_SNORM => Format::Bc4Snorm,
        DXGI_FORMAT_BC5_UNORM => Format::Bc5Unorm,
        DXGI_FORMAT_BC5_SNORM => Format::Bc5Snorm,
        DXGI_FORMAT_B5G6R5_UNORM => Format::B5G6R5Unorm,
        DXGI_FORMAT_B5G5R5A1_UNORM => Format::B5G5R5A1Unorm,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8X8_UNORM => Format::B8G8R8A8Unorm,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => {
            Format::B8G8R8A8UnormSrgb
        }
        // Map to B8G8R8A8Unorm as a lossless 8-bit UNORM superset universally supported for
        // color attachments, blending, sampling, and storage across Vulkan 1.3 drivers (including
        // software rasterizers) without requiring optional `VK_EXT_4444_formats` render-target
        // support.
        DXGI_FORMAT_B4G4R4A4_UNORM => Format::B8G8R8A8Unorm,
        DXGI_FORMAT_BC6H_UF16 => Format::Bc6hUfloat,
        DXGI_FORMAT_BC6H_SF16 => Format::Bc6hSfloat,
        DXGI_FORMAT_BC7_UNORM => Format::Bc7Unorm,
        DXGI_FORMAT_BC7_UNORM_SRGB => Format::Bc7UnormSrgb,
        // Map to D32FloatS8Uint (universally supported across Vulkan 1.3 drivers including AMD,
        // where D24UnormS8Uint may be unavailable) as a lossless precision superset of D16 + S8.
        DXGI_FORMAT_D16_UNORM_S8_UINT => Format::D32FloatS8Uint,
        _ => return None,
    })
}

/// Convert a resource `DXGI_FORMAT` (including `*_TYPELESS` formats) into a Gantry [`Format`].
///
/// Typed formats delegate directly to [`dxgi_to_format`]. For `R32_TYPELESS` and
/// `R16_TYPELESS`, `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL` selects the depth format
/// (`D32Float` / `D16Unorm`) rather than the color format (`R32Float` / `R16Float`).
pub const fn dxgi_resource_to_format(
    fmt: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<Format> {
    if let Some(f) = dxgi_to_format(fmt) {
        return Some(f);
    }
    let allow_ds = (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    Some(match fmt {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => Format::R32G32B32A32Float,
        DXGI_FORMAT_R32G32B32_TYPELESS => Format::R32G32B32Float,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => Format::R16G16B16A16Float,
        DXGI_FORMAT_R32G32_TYPELESS => Format::R32G32Float,
        DXGI_FORMAT_R32G8X24_TYPELESS => Format::D32FloatS8Uint,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => Format::R10G10B10A2Unorm,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R16G16_TYPELESS => Format::R16G16Float,
        DXGI_FORMAT_R32_TYPELESS => {
            if allow_ds {
                Format::D32Float
            } else {
                Format::R32Float
            }
        }
        DXGI_FORMAT_R24G8_TYPELESS => Format::D24UnormS8Uint,
        DXGI_FORMAT_R8G8_TYPELESS => Format::R8G8Unorm,
        DXGI_FORMAT_R16_TYPELESS => {
            if allow_ds {
                Format::D16Unorm
            } else {
                Format::R16Float
            }
        }
        DXGI_FORMAT_R8_TYPELESS => Format::R8Unorm,
        DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8X8_TYPELESS => Format::B8G8R8A8Unorm,
        DXGI_FORMAT_BC1_TYPELESS => Format::Bc1Unorm,
        DXGI_FORMAT_BC2_TYPELESS => Format::Bc2Unorm,
        DXGI_FORMAT_BC3_TYPELESS => Format::Bc3Unorm,
        DXGI_FORMAT_BC4_TYPELESS => Format::Bc4Unorm,
        DXGI_FORMAT_BC5_TYPELESS => Format::Bc5Unorm,
        DXGI_FORMAT_BC6H_TYPELESS => Format::Bc6hUfloat,
        DXGI_FORMAT_BC7_TYPELESS => Format::Bc7Unorm,
        _ => return None,
    })
}

/// Convert a `DXGI_FORMAT` into a Gantry [`VertexFormat`].
pub const fn dxgi_to_vertex_format(fmt: DXGI_FORMAT) -> Option<VertexFormat> {
    Some(match fmt {
        DXGI_FORMAT_R8G8_UNORM => VertexFormat::Unorm8x2,
        DXGI_FORMAT_R8G8_SNORM => VertexFormat::Snorm8x2,
        DXGI_FORMAT_R8G8_UINT => VertexFormat::Uint8x2,
        DXGI_FORMAT_R8G8_SINT => VertexFormat::Sint8x2,
        DXGI_FORMAT_R8G8B8A8_UNORM => VertexFormat::Unorm8x4,
        DXGI_FORMAT_R8G8B8A8_SNORM => VertexFormat::Snorm8x4,
        DXGI_FORMAT_R8G8B8A8_UINT => VertexFormat::Uint8x4,
        DXGI_FORMAT_R8G8B8A8_SINT => VertexFormat::Sint8x4,
        DXGI_FORMAT_R16_FLOAT => VertexFormat::Float16,
        DXGI_FORMAT_R16_UNORM => VertexFormat::Unorm16,
        DXGI_FORMAT_R16_SNORM => VertexFormat::Snorm16,
        DXGI_FORMAT_R16_UINT => VertexFormat::Uint16,
        DXGI_FORMAT_R16_SINT => VertexFormat::Sint16,
        DXGI_FORMAT_R16G16_FLOAT => VertexFormat::Float16x2,
        DXGI_FORMAT_R16G16_UNORM => VertexFormat::Unorm16x2,
        DXGI_FORMAT_R16G16_SNORM => VertexFormat::Snorm16x2,
        DXGI_FORMAT_R16G16_UINT => VertexFormat::Uint16x2,
        DXGI_FORMAT_R16G16_SINT => VertexFormat::Sint16x2,
        DXGI_FORMAT_R16G16B16A16_FLOAT => VertexFormat::Float16x4,
        DXGI_FORMAT_R16G16B16A16_UNORM => VertexFormat::Unorm16x4,
        DXGI_FORMAT_R16G16B16A16_SNORM => VertexFormat::Snorm16x4,
        DXGI_FORMAT_R16G16B16A16_UINT => VertexFormat::Uint16x4,
        DXGI_FORMAT_R16G16B16A16_SINT => VertexFormat::Sint16x4,
        DXGI_FORMAT_R32_FLOAT => VertexFormat::Float32,
        DXGI_FORMAT_R32G32_FLOAT => VertexFormat::Float32x2,
        DXGI_FORMAT_R32G32B32_FLOAT => VertexFormat::Float32x3,
        DXGI_FORMAT_R32G32B32A32_FLOAT => VertexFormat::Float32x4,
        DXGI_FORMAT_R32_UINT => VertexFormat::Uint32,
        DXGI_FORMAT_R32G32_UINT => VertexFormat::Uint32x2,
        DXGI_FORMAT_R32G32B32A32_UINT => VertexFormat::Uint32x4,
        DXGI_FORMAT_R32_SINT => VertexFormat::Sint32,
        DXGI_FORMAT_R32G32_SINT => VertexFormat::Sint32x2,
        DXGI_FORMAT_R32G32B32A32_SINT => VertexFormat::Sint32x4,
        DXGI_FORMAT_R10G10B10A2_UNORM => VertexFormat::Unorm10_10_10_2,
        _ => return None,
    })
}

/// Sentinel for `D3D12_INPUT_ELEMENT_DESC::aligned_byte_offset` that packs an element immediately
/// after the previous element in the same input slot.
pub const D3D12_APPEND_ALIGNED_ELEMENT: u32 = 0xFFFF_FFFF;

/// Required row-pitch alignment in bytes for texture copy footprints (`256`).
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;

/// Required subresource placement alignment in bytes for texture copy footprints (`512`).
pub const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

/// Byte size of a [`VertexFormat`].
pub const fn vertex_format_byte_size(fmt: VertexFormat) -> u32 {
    match fmt {
        VertexFormat::Float32 | VertexFormat::Uint32 | VertexFormat::Sint32 => 4,
        VertexFormat::Float32x2
        | VertexFormat::Uint32x2
        | VertexFormat::Sint32x2
        | VertexFormat::Float16x4
        | VertexFormat::Unorm16x4
        | VertexFormat::Snorm16x4
        | VertexFormat::Uint16x4
        | VertexFormat::Sint16x4 => 8,
        VertexFormat::Float32x3 => 12,
        VertexFormat::Float32x4 | VertexFormat::Uint32x4 | VertexFormat::Sint32x4 => 16,
        VertexFormat::Float16x2
        | VertexFormat::Unorm16x2
        | VertexFormat::Snorm16x2
        | VertexFormat::Uint16x2
        | VertexFormat::Sint16x2
        | VertexFormat::Unorm10_10_10_2 => 4,
        _ => 4,
    }
}

/// Block dimension (`1` for uncompressed, `4` for BCn) and bytes per block/texel for a `DXGI_FORMAT`.
pub const fn dxgi_format_block_info(fmt: DXGI_FORMAT) -> Option<(u32, u32)> {
    Some(match fmt {
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => (1, 16),
        DXGI_FORMAT_R32G32B32_TYPELESS | DXGI_FORMAT_R32G32B32_FLOAT => (1, 12),
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT
        | DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => (1, 8),
        DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        | DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_D16_UNORM_S8_UINT
        | DXGI_FORMAT_R16_UNORM_X8_TYPELESS
        | DXGI_FORMAT_X16_TYPELESS_G8_UINT => (1, 4),
        DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT
        | DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT
        | DXGI_FORMAT_B5G6R5_UNORM
        | DXGI_FORMAT_B5G5R5A1_UNORM
        | DXGI_FORMAT_B4G4R4A4_UNORM => (1, 2),
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT
        | DXGI_FORMAT_A8_UNORM => (1, 1),
        DXGI_FORMAT_BC1_TYPELESS
        | DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC4_TYPELESS
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM => (4, 8),
        DXGI_FORMAT_BC2_TYPELESS
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_TYPELESS
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC5_TYPELESS
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_TYPELESS
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_TYPELESS
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => (4, 16),
        _ => return None,
    })
}

/// `D3D12_GUEST_ALLOCATOR_ID_D3D` (`128`) placed in bits `16..23` of guest XMem attributes.
pub const D3D12_GUEST_ALLOCATOR_ID: u64 = 128;
/// Guest allocator-id field `(128 << 16)` for committed-resource `XMemAlloc` requests.
pub const D3D12_GUEST_ALLOCATOR_ATTRIBUTE_BITS: u64 = D3D12_GUEST_ALLOCATOR_ID << 16;
/// Observed public page-class bit for 64 KiB-granule allocations (`0x4000`).
pub const D3D12_GUEST_PAGE_CLASS_64K_BITS: u64 = 0x4000;
/// Observed public page-class bit for 2 MiB-granule allocations (`0x8000`).
pub const D3D12_GUEST_PAGE_CLASS_2M_BITS: u64 = 0x8000;
/// Footprint threshold at which committed resources request the 2 MiB page class.
pub const D3D12_GUEST_PAGE_CLASS_2M_THRESHOLD: u64 = 2 * 1024 * 1024;

/// Guest `XMemAlloc` attributes for a committed-resource request of `footprint` bytes.
///
/// Uses only the public allocator id (`128` in bits `16..23`) and observed page-class
/// bits (`0x8000` for footprints `>= 2 MiB`, `0x4000` otherwise); all other bits are zero.
#[must_use]
pub const fn d3d12_guest_committed_resource_attributes(footprint: u64) -> u64 {
    D3D12_GUEST_ALLOCATOR_ATTRIBUTE_BITS
        | if footprint >= D3D12_GUEST_PAGE_CLASS_2M_THRESHOLD {
            D3D12_GUEST_PAGE_CLASS_2M_BITS
        } else {
            D3D12_GUEST_PAGE_CLASS_64K_BITS
        }
}

/// Unpack little-endian `DXGI_FORMAT_B4G4R4A4_UNORM` texels (2 bytes/texel) into
/// `B8G8R8A8_UNORM` texels (4 bytes/texel) using exact 4-bit-to-8-bit bit replication
/// (`nibble * 0x11`).
///
/// Processes `min(src.len() / 2, dst.len() / 4)` complete texels.
pub fn unpack_b4g4r4a4_to_b8g8r8a8(src: &[u8], dst: &mut [u8]) {
    let texels = (src.len() / 2).min(dst.len() / 4);
    for i in 0..texels {
        let v = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        let b = ((v & 0xF) as u8) * 17;
        let g = (((v >> 4) & 0xF) as u8) * 17;
        let r = (((v >> 8) & 0xF) as u8) * 17;
        let a = (((v >> 12) & 0xF) as u8) * 17;
        let o = i * 4;
        dst[o] = b;
        dst[o + 1] = g;
        dst[o + 2] = r;
        dst[o + 3] = a;
    }
}

/// Pack `B8G8R8A8_UNORM` texels (4 bytes/texel) into little-endian `DXGI_FORMAT_B4G4R4A4_UNORM`
/// texels (2 bytes/texel) using nearest UNORM quantization (`((c * 15 + 127) / 255) as u8`),
/// which is the exact inverse of 4-bit nibble replication (`* 0x11`).
///
/// Processes `min(src.len() / 4, dst.len() / 2)` complete texels.
pub(crate) fn pack_b8g8r8a8_to_b4g4r4a4(src: &[u8], dst: &mut [u8]) {
    let texels = (src.len() / 4).min(dst.len() / 2);
    for i in 0..texels {
        let o = i * 4;
        let b = ((u16::from(src[o]) * 15 + 127) / 255) & 0xF;
        let g = ((u16::from(src[o + 1]) * 15 + 127) / 255) & 0xF;
        let r = ((u16::from(src[o + 2]) * 15 + 127) / 255) & 0xF;
        let a = ((u16::from(src[o + 3]) * 15 + 127) / 255) & 0xF;
        let v = b | (g << 4) | (r << 8) | (a << 12);
        dst[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
}

fn footprint_format_block_info(fmt: DXGI_FORMAT) -> Option<(u64, u64)> {
    dxgi_format_block_info(fmt).map(|(dim, bytes)| (u64::from(dim), u64::from(bytes)))
}

fn footprint_align_up(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// Deterministic 64 KiB-aligned logical allocation footprint for a committed D3D12 resource.
///
/// Buffers use `align_up(width.max(1), 64 KiB)`. Textures use public block-compression,
/// 256-byte row-pitch, and 64 KiB placement alignment with per-subresource footprint rounding;
/// `mip_levels == 0` expands to the full mip chain. Returns `None` for unsupported dimensions
/// or formats and on arithmetic overflow. This helper is used only for guest allocation
/// accounting and does not change `GetResourceAllocationInfo` or `GetCopyableFootprints`.
#[must_use]
pub fn d3d12_committed_resource_footprint(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let placement = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    match desc.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => footprint_align_up(desc.width.max(1), placement),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            let (block_dim, block_bytes) = footprint_format_block_info(desc.format)?;
            let is_1d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
            let is_3d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            let base_w = desc.width.max(1);
            let base_h = if is_1d {
                1
            } else {
                u64::from(desc.height).max(1)
            };
            let base_d = if is_3d {
                u64::from(desc.depth_or_array_size).max(1)
            } else {
                1
            };
            let array = if is_3d {
                1
            } else {
                u64::from(desc.depth_or_array_size).max(1)
            };
            let mip_count = if desc.mip_levels == 0 {
                let max_dim = base_w.max(base_h).max(base_d);
                64 - u64::from(max_dim.leading_zeros())
            } else {
                u64::from(desc.mip_levels)
            };
            let samples = u64::from(desc.sample_desc.count).max(1);
            let pitch_align = u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let mut total = 0u64;
            for mip in 0..mip_count {
                let (w, h, d) = if mip >= 64 {
                    (1, 1, 1)
                } else {
                    (
                        (base_w >> mip).max(1),
                        (base_h >> mip).max(1),
                        (base_d >> mip).max(1),
                    )
                };
                let blocks_w = w.div_ceil(block_dim);
                let rows = h.div_ceil(block_dim);
                let row_size = blocks_w.checked_mul(block_bytes)?;
                let row_pitch = footprint_align_up(row_size, pitch_align)?;
                let slice_bytes = rows
                    .checked_mul(row_pitch)?
                    .checked_mul(d)?
                    .checked_mul(samples)?;
                let aligned_slice = footprint_align_up(slice_bytes, placement)?;
                let contribution = aligned_slice.checked_mul(array)?;
                total = total.checked_add(contribution)?;
            }
            footprint_align_up(total, placement)
        }
        _ => None,
    }
}

/// Convert a `DXGI_FORMAT` into an [`IndexFormat`].
pub const fn dxgi_to_index_format(fmt: DXGI_FORMAT) -> Option<IndexFormat> {
    match fmt {
        DXGI_FORMAT_R16_UINT => Some(IndexFormat::Uint16),
        DXGI_FORMAT_R32_UINT => Some(IndexFormat::Uint32),
        _ => None,
    }
}

/// `DXGI_SAMPLE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DXGI_SAMPLE_DESC {
    /// Sample count (typically 1).
    pub count: u32,
    /// Quality level (typically 0).
    pub quality: u32,
}

impl Default for DXGI_SAMPLE_DESC {
    fn default() -> Self {
        Self {
            count: 1,
            quality: 0,
        }
    }
}

/// `D3D12_COMMAND_LIST_TYPE`.
pub type D3D12_COMMAND_LIST_TYPE = u32;
/// Direct (graphics + compute + copy).
pub const D3D12_COMMAND_LIST_TYPE_DIRECT: D3D12_COMMAND_LIST_TYPE = 0;
/// Bundle.
pub const D3D12_COMMAND_LIST_TYPE_BUNDLE: D3D12_COMMAND_LIST_TYPE = 1;
/// Compute.
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: D3D12_COMMAND_LIST_TYPE = 2;
/// Copy.
pub const D3D12_COMMAND_LIST_TYPE_COPY: D3D12_COMMAND_LIST_TYPE = 3;

/// `D3D12_COMMAND_QUEUE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_COMMAND_QUEUE_DESC {
    /// Command list type.
    pub ty: D3D12_COMMAND_LIST_TYPE,
    /// Priority.
    pub priority: i32,
    /// Flags.
    pub flags: u32,
    /// Node mask.
    pub node_mask: u32,
}

/// `D3D12_HEAP_TYPE`.
pub type D3D12_HEAP_TYPE = u32;
/// Device-local default heap.
pub const D3D12_HEAP_TYPE_DEFAULT: D3D12_HEAP_TYPE = 1;
/// Host-visible upload heap.
pub const D3D12_HEAP_TYPE_UPLOAD: D3D12_HEAP_TYPE = 2;
/// Host-visible readback heap.
pub const D3D12_HEAP_TYPE_READBACK: D3D12_HEAP_TYPE = 3;
/// Custom heap.
pub const D3D12_HEAP_TYPE_CUSTOM: D3D12_HEAP_TYPE = 4;

/// `D3D12_CPU_PAGE_PROPERTY_UNKNOWN`: CPU page property not specified.
pub const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
/// `D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE`: CPU cannot access the heap.
pub const D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE: u32 = 1;
/// `D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE`: CPU-accessible write-combined memory.
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE: u32 = 2;
/// `D3D12_CPU_PAGE_PROPERTY_WRITE_BACK`: CPU-accessible write-back cached memory.
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_BACK: u32 = 3;

/// `D3D12_MEMORY_POOL_UNKNOWN`: memory pool preference not specified.
pub const D3D12_MEMORY_POOL_UNKNOWN: u32 = 0;
/// `D3D12_MEMORY_POOL_L0`: system memory pool.
pub const D3D12_MEMORY_POOL_L0: u32 = 1;
/// `D3D12_MEMORY_POOL_L1`: device-local memory pool.
pub const D3D12_MEMORY_POOL_L1: u32 = 2;

/// `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT` (`65536` bytes / 64 KiB).
pub const D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 64 * 1024;

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_HEAP_PROPERTIES {
    /// Heap type.
    pub ty: D3D12_HEAP_TYPE,
    /// CPU page property.
    pub cpu_page_property: u32,
    /// Memory pool preference.
    pub memory_pool_preference: u32,
    /// Creation node mask.
    pub creation_node_mask: u32,
    /// Visible node mask.
    pub visible_node_mask: u32,
}

impl D3D12_HEAP_PROPERTIES {
    /// Convenience constructor for a standard heap type.
    pub const fn new(ty: D3D12_HEAP_TYPE) -> Self {
        Self {
            ty,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        }
    }

    /// Convert to Gantry [`MemoryClass`].
    pub const fn to_memory_class(&self) -> Option<MemoryClass> {
        match self.ty {
            D3D12_HEAP_TYPE_DEFAULT => Some(MemoryClass::Device),
            D3D12_HEAP_TYPE_UPLOAD => Some(MemoryClass::Upload),
            D3D12_HEAP_TYPE_READBACK => Some(MemoryClass::Readback),
            _ => None,
        }
    }
}

/// `D3D12_HEAP_FLAGS`.
pub type D3D12_HEAP_FLAGS = u32;
/// No heap flags.
pub const D3D12_HEAP_FLAG_NONE: D3D12_HEAP_FLAGS = 0;
/// Heap is shared across adapters/processes.
pub const D3D12_HEAP_FLAG_SHARED: D3D12_HEAP_FLAGS = 0x1;
/// Implicit heap denies buffers.
pub const D3D12_HEAP_FLAG_DENY_BUFFERS: D3D12_HEAP_FLAGS = 0x4;
/// Heap is displayable; public docs restrict this to committed DEFAULT-heap 2D textures.
pub const D3D12_HEAP_FLAG_ALLOW_DISPLAY: D3D12_HEAP_FLAGS = 0x8;
/// Heap is shared across adapters (cross-adapter system-memory heap).
pub const D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER: D3D12_HEAP_FLAGS = 0x20;
/// Implicit heap denies render-target/depth-stencil textures.
pub const D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x40;
/// Implicit heap denies non-render-target/depth-stencil textures.
pub const D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x80;
/// Heap requires hardware-protected resource sessions.
pub const D3D12_HEAP_FLAG_HARDWARE_PROTECTED: D3D12_HEAP_FLAGS = 0x100;
/// Heap supports write-watch tracking.
pub const D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH: D3D12_HEAP_FLAGS = 0x200;
/// Heap supports shader atomics on committed resources.
pub const D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS: D3D12_HEAP_FLAGS = 0x400;
/// Heap may be created non-resident.
pub const D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT: D3D12_HEAP_FLAGS = 0x800;
/// Heap contents need not be zeroed by the OS.
pub const D3D12_HEAP_FLAG_CREATE_NOT_ZEROED: D3D12_HEAP_FLAGS = 0x1000;
/// Heap uses tools manual write tracking.
pub const D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING: D3D12_HEAP_FLAGS = 0x2000;
/// Alias of [`D3D12_HEAP_FLAG_NONE`]: all buffers and textures allowed.
pub const D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES: D3D12_HEAP_FLAGS = 0;
/// Alias allowing only buffers (`DENY_RT_DS_TEXTURES | DENY_NON_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS: D3D12_HEAP_FLAGS = 0xc0;
/// Alias allowing only non-RT/DS textures (`DENY_BUFFERS | DENY_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x44;
/// Alias allowing only RT/DS textures (`DENY_BUFFERS | DENY_NON_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x84;
/// Union of all documented public `D3D12_HEAP_FLAGS` bits (SDK 10.0.26100.0).
pub const D3D12_HEAP_FLAGS_DOCUMENTED_MASK: D3D12_HEAP_FLAGS = 0x3fed;
/// Committed-resource heap flags accepted/ignored by the Xbox slot-127 handler.
pub const D3D12_HEAP_FLAGS_ACCEPTED_MASK: D3D12_HEAP_FLAGS = 0x10cc;
/// Documented heap flags refused with `E_NOTIMPL` by the Xbox slot-127 handler.
pub const D3D12_HEAP_FLAGS_REFUSED_MASK: D3D12_HEAP_FLAGS = 0x2f21;

/// `D3D12_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_HEAP_DESC {
    /// Size of the heap in bytes.
    pub size_in_bytes: u64,
    /// Heap properties.
    pub properties: D3D12_HEAP_PROPERTIES,
    /// Heap alignment in bytes (0 defaults to 64 KiB).
    pub alignment: u64,
    /// Heap flags.
    pub flags: D3D12_HEAP_FLAGS,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_ALLOCATION_INFO {
    /// Required size in bytes.
    pub size_in_bytes: u64,
    /// Required alignment in bytes.
    pub alignment: u64,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_ALLOCATION_INFO1 {
    /// Byte offset from the start of the combined allocation.
    pub offset: u64,
    /// Required alignment in bytes.
    pub alignment: u64,
    /// Required size in bytes.
    pub size_in_bytes: u64,
}

/// `D3D12_RESOURCE_DIMENSION`.
pub type D3D12_RESOURCE_DIMENSION = u32;
/// Unknown.
pub const D3D12_RESOURCE_DIMENSION_UNKNOWN: D3D12_RESOURCE_DIMENSION = 0;
/// Buffer.
pub const D3D12_RESOURCE_DIMENSION_BUFFER: D3D12_RESOURCE_DIMENSION = 1;
/// 1D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE1D: D3D12_RESOURCE_DIMENSION = 2;
/// 2D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: D3D12_RESOURCE_DIMENSION = 3;
/// 3D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: D3D12_RESOURCE_DIMENSION = 4;

/// `D3D12_TEXTURE_LAYOUT`.
pub type D3D12_TEXTURE_LAYOUT = u32;
/// Unknown layout.
pub const D3D12_TEXTURE_LAYOUT_UNKNOWN: D3D12_TEXTURE_LAYOUT = 0;
/// Row-major (buffers).
pub const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: D3D12_TEXTURE_LAYOUT = 1;
/// 64 KiB undefined swizzle (required layout for reserved/tiled textures).
pub const D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: D3D12_TEXTURE_LAYOUT = 2;
/// 64 KiB standard swizzle.
pub const D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE: D3D12_TEXTURE_LAYOUT = 3;
/// Console-specific linear texture layout (256-byte row-pitch aligned per mip).
pub const D3D12_TEXTURE_LAYOUT_XBOX_LINEAR: D3D12_TEXTURE_LAYOUT = 0x100;

/// Return `true` when `layout` stores texels in linear row-major order requiring 256-byte
/// row-pitch alignment per mip level (`ROW_MAJOR` or [`D3D12_TEXTURE_LAYOUT_XBOX_LINEAR`]).
#[must_use]
pub const fn is_linear_texture_layout(layout: D3D12_TEXTURE_LAYOUT) -> bool {
    layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR || layout == D3D12_TEXTURE_LAYOUT_XBOX_LINEAR
}

/// `D3D12_RESOURCE_FLAGS`.
pub type D3D12_RESOURCE_FLAGS = u32;
/// No flags.
pub const D3D12_RESOURCE_FLAG_NONE: D3D12_RESOURCE_FLAGS = 0;
/// Allow render target.
pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: D3D12_RESOURCE_FLAGS = 0x1;
/// Allow depth stencil.
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: D3D12_RESOURCE_FLAGS = 0x2;
/// Allow unordered access.
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: D3D12_RESOURCE_FLAGS = 0x4;
/// Deny shader resource.
pub const D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE: D3D12_RESOURCE_FLAGS = 0x8;
/// Allow cross-adapter sharing (`ID3D12Device10` flag; outside the Gantry resource model).
pub const D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER: D3D12_RESOURCE_FLAGS = 0x10;
/// Allow simultaneous access.
pub const D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS: D3D12_RESOURCE_FLAGS = 0x20;
/// Video decode reference-only resource.
pub const D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY: D3D12_RESOURCE_FLAGS = 0x40;
/// Video encode reference-only resource.
pub const D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY: D3D12_RESOURCE_FLAGS = 0x80;
/// Raytracing acceleration structure resource.
pub const D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE: D3D12_RESOURCE_FLAGS = 0x100;

/// Observed Xbox-origin console-only resource flag bits accepted by the Xbox slot-127
/// committed-resource handler.
///
/// `0x0030_0000 == 0x0010_0000 | 0x0020_0000`. These bits are not part of the public Win32
/// `D3D12_RESOURCE_FLAGS` bits modeled by Nyxia and have no assumed individual semantics: Xbox
/// slot 127 accepts, stores, and preserves them verbatim in `GetDesc` while mapping only public
/// resource bits into host usage. Unknown bits outside this mask remain `E_INVALIDARG`.
pub const XBOX_CONSOLE_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = 0x0030_0000;

/// `D3D12_RESOURCE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_DESC {
    /// Resource dimension.
    pub dimension: D3D12_RESOURCE_DIMENSION,
    /// Alignment (0 for default).
    pub alignment: u64,
    /// Width in bytes (Buffer) or texels (Texture).
    pub width: u64,
    /// Height in texels (1 for Buffer/1D).
    pub height: u32,
    /// Depth or array size.
    pub depth_or_array_size: u16,
    /// Mip levels.
    pub mip_levels: u16,
    /// DXGI format.
    pub format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Texture layout.
    pub layout: D3D12_TEXTURE_LAYOUT,
    /// Resource flags.
    pub flags: D3D12_RESOURCE_FLAGS,
}

impl D3D12_RESOURCE_DESC {
    /// Create a buffer description.
    pub const fn buffer(size: u64, flags: D3D12_RESOURCE_FLAGS) -> Self {
        Self {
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
            flags,
        }
    }

    /// Create a 2D texture description.
    pub const fn texture_2d(
        format: DXGI_FORMAT,
        width: u64,
        height: u32,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> Self {
        Self {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags,
        }
    }
}

/// `D3D12_MIP_REGION`: sampler-feedback mip region (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_MIP_REGION {
    /// Region width in texels.
    pub width: u32,
    /// Region height in texels.
    pub height: u32,
    /// Region depth in texels.
    pub depth: u32,
}

/// `D3D12_RESOURCE_DESC1`: 64-byte extension of [`D3D12_RESOURCE_DESC`] with the
/// `SamplerFeedbackMipRegion` tail at byte offset 52.
///
/// The common field prefix through `flags` occupies bytes `0..52` with the same field
/// order and offsets as the 56-byte [`D3D12_RESOURCE_DESC`]. Nyxia's Xbox slot-127
/// handler reads only that prefix and never reads or interprets bytes `52..64`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3D12_RESOURCE_DESC1 {
    /// Resource dimension.
    pub dimension: D3D12_RESOURCE_DIMENSION,
    /// Alignment (0 for default).
    pub alignment: u64,
    /// Width in bytes (Buffer) or texels (Texture).
    pub width: u64,
    /// Height in texels (1 for Buffer/1D).
    pub height: u32,
    /// Depth or array size.
    pub depth_or_array_size: u16,
    /// Mip levels.
    pub mip_levels: u16,
    /// DXGI format.
    pub format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Texture layout.
    pub layout: D3D12_TEXTURE_LAYOUT,
    /// Resource flags.
    pub flags: D3D12_RESOURCE_FLAGS,
    /// Sampler-feedback mip region tail (offset 52..64; not consumed by Nyxia).
    pub sampler_feedback_mip_region: D3D12_MIP_REGION,
}

impl D3D12_RESOURCE_DESC1 {
    /// Return the 56-byte common-prefix [`D3D12_RESOURCE_DESC`] (tail excluded).
    #[must_use]
    pub const fn prefix(&self) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_desc: self.sample_desc,
            layout: self.layout,
            flags: self.flags,
        }
    }

    /// Create a 2D texture `DESC1` with aligned common fields and a zeroed tail.
    pub const fn texture_2d(
        format: DXGI_FORMAT,
        width: u64,
        height: u32,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> Self {
        let prefix = D3D12_RESOURCE_DESC::texture_2d(format, width, height, flags);
        Self {
            dimension: prefix.dimension,
            alignment: prefix.alignment,
            width: prefix.width,
            height: prefix.height,
            depth_or_array_size: prefix.depth_or_array_size,
            mip_levels: prefix.mip_levels,
            format: prefix.format,
            sample_desc: prefix.sample_desc,
            layout: prefix.layout,
            flags: prefix.flags,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }

    /// Create a buffer `DESC1` with aligned common fields and a zeroed tail.
    pub const fn buffer(size: u64, flags: D3D12_RESOURCE_FLAGS) -> Self {
        let prefix = D3D12_RESOURCE_DESC::buffer(size, flags);
        Self {
            dimension: prefix.dimension,
            alignment: prefix.alignment,
            width: prefix.width,
            height: prefix.height,
            depth_or_array_size: prefix.depth_or_array_size,
            mip_levels: prefix.mip_levels,
            format: prefix.format,
            sample_desc: prefix.sample_desc,
            layout: prefix.layout,
            flags: prefix.flags,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }
}

/// `D3D12_RESOURCE_STATES`.
pub type D3D12_RESOURCE_STATES = u32;
/// Common state.
pub const D3D12_RESOURCE_STATE_COMMON: D3D12_RESOURCE_STATES = 0;
/// Vertex and constant buffer.
pub const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: D3D12_RESOURCE_STATES = 0x1;
/// Index buffer.
pub const D3D12_RESOURCE_STATE_INDEX_BUFFER: D3D12_RESOURCE_STATES = 0x2;
/// Render target.
pub const D3D12_RESOURCE_STATE_RENDER_TARGET: D3D12_RESOURCE_STATES = 0x4;
/// Unordered access.
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: D3D12_RESOURCE_STATES = 0x8;
/// Depth write.
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: D3D12_RESOURCE_STATES = 0x10;
/// Depth read.
pub const D3D12_RESOURCE_STATE_DEPTH_READ: D3D12_RESOURCE_STATES = 0x20;
/// Non-pixel shader resource.
pub const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: D3D12_RESOURCE_STATES = 0x40;
/// Pixel shader resource.
pub const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: D3D12_RESOURCE_STATES = 0x80;
/// Indirect argument.
pub const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: D3D12_RESOURCE_STATES = 0x200;
/// Copy destination.
pub const D3D12_RESOURCE_STATE_COPY_DEST: D3D12_RESOURCE_STATES = 0x400;
/// Copy source.
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: D3D12_RESOURCE_STATES = 0x800;
/// Resolve destination.
pub const D3D12_RESOURCE_STATE_RESOLVE_DEST: D3D12_RESOURCE_STATES = 0x1000;
/// Resolve source.
pub const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: D3D12_RESOURCE_STATES = 0x2000;
/// Generic read (`0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800`).
pub const D3D12_RESOURCE_STATE_GENERIC_READ: D3D12_RESOURCE_STATES = 0xAC3;
/// Present.
pub const D3D12_RESOURCE_STATE_PRESENT: D3D12_RESOURCE_STATES = 0;

/// Convert `D3D12_RESOURCE_STATES` to Gantry [`ResourceState`].
pub const fn d3d12_state_to_gantry(state: D3D12_RESOURCE_STATES) -> ResourceState {
    if state == D3D12_RESOURCE_STATE_COMMON {
        ResourceState::Common
    } else if state & D3D12_RESOURCE_STATE_RENDER_TARGET != 0 {
        ResourceState::RenderTarget
    } else if state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS != 0 {
        ResourceState::UnorderedAccess
    } else if state & D3D12_RESOURCE_STATE_DEPTH_WRITE != 0 {
        ResourceState::DepthStencilWrite
    } else if state & D3D12_RESOURCE_STATE_DEPTH_READ != 0 {
        ResourceState::DepthStencilRead
    } else if state & (D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_RESOLVE_DEST) != 0 {
        ResourceState::CopyDest
    } else if state & (D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_RESOLVE_SOURCE) != 0
    {
        ResourceState::CopySource
    } else if state & D3D12_RESOURCE_STATE_INDEX_BUFFER != 0 {
        ResourceState::IndexBuffer
    } else if state & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER != 0 {
        ResourceState::VertexBuffer
    } else if state & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT != 0 {
        ResourceState::IndirectArgument
    } else if state
        & (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
        != 0
    {
        ResourceState::ShaderResource
    } else {
        ResourceState::Common
    }
}

/// `D3D12_BARRIER_LAYOUT` (public Windows SDK 10.0.26100.0 `um/d3d12.h`).
pub type D3D12_BARRIER_LAYOUT = u32;
/// No barrier layout is defined (`0xffff_ffff`).
pub const D3D12_BARRIER_LAYOUT_UNDEFINED: D3D12_BARRIER_LAYOUT = 0xffff_ffff;
/// Common layout (alias of [`D3D12_BARRIER_LAYOUT_PRESENT`]).
pub const D3D12_BARRIER_LAYOUT_COMMON: D3D12_BARRIER_LAYOUT = 0;
/// Present layout (alias of [`D3D12_BARRIER_LAYOUT_COMMON`]).
pub const D3D12_BARRIER_LAYOUT_PRESENT: D3D12_BARRIER_LAYOUT = 0;
/// Generic read layout.
pub const D3D12_BARRIER_LAYOUT_GENERIC_READ: D3D12_BARRIER_LAYOUT = 1;
/// Render target layout.
pub const D3D12_BARRIER_LAYOUT_RENDER_TARGET: D3D12_BARRIER_LAYOUT = 2;
/// Unordered access layout.
pub const D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 3;
/// Depth/stencil write layout.
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE: D3D12_BARRIER_LAYOUT = 4;
/// Depth/stencil read layout.
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ: D3D12_BARRIER_LAYOUT = 5;
/// Shader resource layout.
pub const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 6;
/// Copy source layout.
pub const D3D12_BARRIER_LAYOUT_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 7;
/// Copy destination layout.
pub const D3D12_BARRIER_LAYOUT_COPY_DEST: D3D12_BARRIER_LAYOUT = 8;
/// Resolve source layout.
pub const D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE: D3D12_BARRIER_LAYOUT = 9;
/// Resolve destination layout.
pub const D3D12_BARRIER_LAYOUT_RESOLVE_DEST: D3D12_BARRIER_LAYOUT = 10;
/// Shading-rate source layout.
pub const D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE: D3D12_BARRIER_LAYOUT = 11;
/// Video decode read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ: D3D12_BARRIER_LAYOUT = 12;
/// Video decode write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE: D3D12_BARRIER_LAYOUT = 13;
/// Video process read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ: D3D12_BARRIER_LAYOUT = 14;
/// Video process write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE: D3D12_BARRIER_LAYOUT = 15;
/// Video encode read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ: D3D12_BARRIER_LAYOUT = 16;
/// Video encode write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE: D3D12_BARRIER_LAYOUT = 17;
/// Direct queue common layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 18;
/// Direct queue generic read layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ: D3D12_BARRIER_LAYOUT = 19;
/// Direct queue unordered access layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 20;
/// Direct queue shader resource layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 21;
/// Direct queue copy source layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 22;
/// Direct queue copy destination layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST: D3D12_BARRIER_LAYOUT = 23;
/// Compute queue common layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 24;
/// Compute queue generic read layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ: D3D12_BARRIER_LAYOUT = 25;
/// Compute queue unordered access layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 26;
/// Compute queue shader resource layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 27;
/// Compute queue copy source layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 28;
/// Compute queue copy destination layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST: D3D12_BARRIER_LAYOUT = 29;
/// Video queue common layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 30;

/// Map a supported public [`D3D12_BARRIER_LAYOUT`] to the nearest Gantry [`ResourceState`].
///
/// Documented-but-unsupported layouts (`SHADING_RATE_SOURCE`, video and queue-specific layouts)
/// and unknown numeric values return `None`; handlers distinguish `E_NOTIMPL` from `E_INVALIDARG`
/// separately.
pub const fn d3d12_barrier_layout_to_gantry(layout: D3D12_BARRIER_LAYOUT) -> Option<ResourceState> {
    match layout {
        D3D12_BARRIER_LAYOUT_UNDEFINED => Some(ResourceState::Undefined),
        D3D12_BARRIER_LAYOUT_COMMON => Some(ResourceState::Common),
        D3D12_BARRIER_LAYOUT_GENERIC_READ => Some(ResourceState::ShaderResource),
        D3D12_BARRIER_LAYOUT_RENDER_TARGET => Some(ResourceState::RenderTarget),
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS => Some(ResourceState::UnorderedAccess),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => Some(ResourceState::DepthStencilWrite),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => Some(ResourceState::DepthStencilRead),
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE => Some(ResourceState::ShaderResource),
        D3D12_BARRIER_LAYOUT_COPY_SOURCE | D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE => {
            Some(ResourceState::CopySource)
        }
        D3D12_BARRIER_LAYOUT_COPY_DEST | D3D12_BARRIER_LAYOUT_RESOLVE_DEST => {
            Some(ResourceState::CopyDest)
        }
        _ => None,
    }
}

/// `D3D12_RESOURCE_BARRIER_TYPE`.
pub type D3D12_RESOURCE_BARRIER_TYPE = u32;
/// State transition barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: D3D12_RESOURCE_BARRIER_TYPE = 0;
/// Aliasing barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_ALIASING: D3D12_RESOURCE_BARRIER_TYPE = 1;
/// UAV barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_UAV: D3D12_RESOURCE_BARRIER_TYPE = 2;

/// `D3D12_RESOURCE_BARRIER_FLAGS`.
pub type D3D12_RESOURCE_BARRIER_FLAGS = u32;
/// No flags.
pub const D3D12_RESOURCE_BARRIER_FLAG_NONE: D3D12_RESOURCE_BARRIER_FLAGS = 0;

/// All subresources sentinel (`0xFFFF_FFFF`).
pub const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = u32::MAX;

/// `D3D12_RESOURCE_TRANSITION_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RESOURCE_TRANSITION_BARRIER {
    /// Target `ID3D12Resource` pointer.
    pub resource: *mut c_void,
    /// Subresource index or `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`.
    pub subresource: u32,
    /// Before state.
    pub state_before: D3D12_RESOURCE_STATES,
    /// After state.
    pub state_after: D3D12_RESOURCE_STATES,
}

/// `D3D12_RESOURCE_UAV_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RESOURCE_UAV_BARRIER {
    /// Target `ID3D12Resource` pointer (or null).
    pub resource: *mut c_void,
}

/// Union payload of `D3D12_RESOURCE_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_RESOURCE_BARRIER_UNION {
    /// Transition barrier payload.
    pub transition: D3D12_RESOURCE_TRANSITION_BARRIER,
    /// UAV barrier payload.
    pub uav: D3D12_RESOURCE_UAV_BARRIER,
}

/// `D3D12_RESOURCE_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_RESOURCE_BARRIER {
    /// Barrier type.
    pub ty: D3D12_RESOURCE_BARRIER_TYPE,
    /// Flags.
    pub flags: D3D12_RESOURCE_BARRIER_FLAGS,
    /// Payload union.
    pub u: D3D12_RESOURCE_BARRIER_UNION,
}

impl D3D12_RESOURCE_BARRIER {
    /// Construct a transition barrier.
    pub const fn transition(
        resource: *mut c_void,
        subresource: u32,
        state_before: D3D12_RESOURCE_STATES,
        state_after: D3D12_RESOURCE_STATES,
    ) -> Self {
        Self {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource,
                    subresource,
                    state_before,
                    state_after,
                },
            },
        }
    }

    /// Construct a UAV barrier.
    pub const fn uav(resource: *mut c_void) -> Self {
        Self {
            ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                uav: D3D12_RESOURCE_UAV_BARRIER { resource },
            },
        }
    }
}

/// `D3D12_DESCRIPTOR_HEAP_TYPE`.
pub type D3D12_DESCRIPTOR_HEAP_TYPE = u32;
/// CBV / SRV / UAV heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: D3D12_DESCRIPTOR_HEAP_TYPE = 0;
/// Sampler heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: D3D12_DESCRIPTOR_HEAP_TYPE = 1;
/// Render target view heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: D3D12_DESCRIPTOR_HEAP_TYPE = 2;
/// Depth stencil view heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: D3D12_DESCRIPTOR_HEAP_TYPE = 3;
/// Number of public `D3D12_DESCRIPTOR_HEAP_TYPE` values (`CBV_SRV_UAV`..=`DSV`).
///
/// Reference/test documentation only; descriptor handles always use the uniform
/// 32-byte stride in [`crate::heap::DESCRIPTOR_HANDLE_INCREMENT`].
pub const D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES: u32 = 4;

/// `D3D12_DESCRIPTOR_HEAP_FLAGS`.
pub type D3D12_DESCRIPTOR_HEAP_FLAGS = u32;
/// CPU-only heap.
pub const D3D12_DESCRIPTOR_HEAP_FLAG_NONE: D3D12_DESCRIPTOR_HEAP_FLAGS = 0;
/// Shader-visible heap.
pub const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: D3D12_DESCRIPTOR_HEAP_FLAGS = 1;

/// `D3D12_DESCRIPTOR_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_DESCRIPTOR_HEAP_DESC {
    /// Heap type.
    pub ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    /// Slot count.
    pub num_descriptors: u32,
    /// Flags.
    pub flags: D3D12_DESCRIPTOR_HEAP_FLAGS,
    /// Node mask.
    pub node_mask: u32,
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_CONSTANT_BUFFER_VIEW_DESC {
    /// GPU virtual address of buffer.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` (subset for buffer and 2D texture SRVs).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_SHADER_RESOURCE_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`1` = Buffer, `4` = Texture2D).
    pub view_dimension: u32,
    /// Shader 4-component mapping (`0x1688` = identity).
    pub shader_4_component_mapping: u32,
    /// First element (Buffer) or most detailed mip (Texture2D).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or mip levels (Texture2D).
    pub num_elements_or_mips: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed).
    pub structure_byte_stride: u32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` (subset for buffer and 2D texture UAVs).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_UNORDERED_ACCESS_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`1` = Buffer, `4` = Texture2D).
    pub view_dimension: u32,
    /// First element (Buffer) or mip slice (Texture2D).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or plane slice (Texture2D).
    pub num_elements_or_plane: u32,
    /// Structure byte stride (Buffer).
    pub structure_byte_stride: u32,
}

/// `D3D12_SRV_DIMENSION_BUFFER` (`1`).
pub const D3D12_SRV_DIMENSION_BUFFER: u32 = 1;
/// `D3D12_SRV_DIMENSION_TEXTURE1D` (`2`).
pub const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
/// `D3D12_SRV_DIMENSION_TEXTURE2D` (`4`).
pub const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
/// `D3D12_SRV_DIMENSION_TEXTURE2DARRAY` (`5`).
pub const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
/// `D3D12_SRV_DIMENSION_TEXTURE3D` (`8`).
pub const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
/// `D3D12_SRV_DIMENSION_TEXTURECUBE` (`9`).
pub const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
/// `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY` (`10`).
pub const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
/// `D3D12_UAV_DIMENSION_BUFFER` (`1`).
pub const D3D12_UAV_DIMENSION_BUFFER: u32 = 1;
/// `D3D12_BUFFER_SRV_FLAG_RAW` (`1`).
pub const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 1;
/// `D3D12_BUFFER_UAV_FLAG_RAW` (`1`).
pub const D3D12_BUFFER_UAV_FLAG_RAW: u32 = 1;

/// Xbox-origin extended shader resource view descriptor (`ID3D12Device` slot 70).
///
/// Prefix `0x00..0x20` matches [`D3D12_SHADER_RESOURCE_VIEW_DESC`] byte-for-byte; total size is
/// `0x40` (64 bytes, `#[repr(C)]`, alignment 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_SHADER_RESOURCE_VIEW_DESC_X {
    /// Format (`+0x00`).
    pub format: DXGI_FORMAT,
    /// View dimension (`+0x04`: `1` = `D3D12_SRV_DIMENSION_BUFFER`).
    pub view_dimension: u32,
    /// Shader 4-component mapping (`+0x08`: `0x1688` = identity).
    pub shader_4_component_mapping: u32,
    /// Alignment padding before 8-byte `first_element_or_mip` (`+0x0C`).
    pub _pad0: u32,
    /// First element (Buffer) or most detailed mip (Texture) (`+0x10`).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or mip levels (Texture) (`+0x18`).
    pub num_elements_or_mips: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed) (`+0x1C`).
    pub structure_byte_stride: u32,
    /// Buffer SRV flags (`+0x20`: `1` = `D3D12_BUFFER_SRV_FLAG_RAW`).
    pub flags: u32,
    /// Alignment padding before 8-byte `gpu_virtual_address` (`+0x24`).
    pub _pad1: u32,
    /// Base GPU virtual address of the underlying resource (`+0x28`).
    pub gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Additional descriptor metadata word (`+0x30`).
    pub metadata: u32,
    /// Reserved trailing words (`+0x34..+0x40`).
    pub reserved: [u32; 3],
}

/// Xbox-origin extended unordered access view descriptor (`ID3D12Device` slot 71).
///
/// Prefix `0x00..0x18` matches [`D3D12_UNORDERED_ACCESS_VIEW_DESC`] byte-for-byte; total size is
/// `0x40` (64 bytes, `#[repr(C)]`, alignment 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
    /// Format (`+0x00`).
    pub format: DXGI_FORMAT,
    /// View dimension (`+0x04`: `1` = `D3D12_UAV_DIMENSION_BUFFER`).
    pub view_dimension: u32,
    /// First element (Buffer) or mip slice (Texture) (`+0x08`).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or plane slice (Texture) (`+0x10`).
    pub num_elements_or_plane: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed) (`+0x14`).
    pub structure_byte_stride: u32,
    /// Counter byte offset inside the counter resource (`+0x18`).
    pub counter_offset_in_bytes: u64,
    /// Buffer UAV flags (`+0x20`: `1` = `D3D12_BUFFER_UAV_FLAG_RAW`).
    pub flags: u32,
    /// Alignment padding before 8-byte `gpu_virtual_address` (`+0x24`).
    pub _pad1: u32,
    /// Base GPU virtual address of the underlying resource (`+0x28`).
    pub gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Optional GPU virtual address of the counter resource (`+0x30`).
    pub counter_gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Reserved trailing words (`+0x38..+0x40`).
    pub reserved: [u32; 2],
}

/// `D3D12_RENDER_TARGET_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RENDER_TARGET_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`4` = Texture2D).
    pub view_dimension: u32,
    /// Mip slice.
    pub mip_slice: u32,
    /// Plane slice.
    pub plane_slice: u32,
}

/// `D3D12_DSV_DIMENSION_UNKNOWN` (`0`).
pub const D3D12_DSV_DIMENSION_UNKNOWN: u32 = 0;
/// `D3D12_DSV_DIMENSION_TEXTURE1D` (`1`).
pub const D3D12_DSV_DIMENSION_TEXTURE1D: u32 = 1;
/// `D3D12_DSV_DIMENSION_TEXTURE1DARRAY` (`2`).
pub const D3D12_DSV_DIMENSION_TEXTURE1DARRAY: u32 = 2;
/// `D3D12_DSV_DIMENSION_TEXTURE2D` (`3`).
pub const D3D12_DSV_DIMENSION_TEXTURE2D: u32 = 3;
/// `D3D12_DSV_DIMENSION_TEXTURE2DARRAY` (`4`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DARRAY: u32 = 4;
/// `D3D12_DSV_DIMENSION_TEXTURE2DMS` (`5`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;
/// `D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY` (`6`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY: u32 = 6;

/// `D3D12_DEPTH_STENCIL_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_DEPTH_STENCIL_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`3` = Texture2D, `4` = Texture2DArray).
    pub view_dimension: u32,
    /// Flags.
    pub flags: u32,
    /// Mip slice (or `FirstArraySlice` for `Texture2DMSArray`).
    pub mip_slice: u32,
    /// First array slice (or `ArraySize` for `Texture2DMSArray`).
    pub first_array_slice: u32,
    /// Array size for `Texture1DArray` / `Texture2DArray`.
    pub array_size: u32,
}

/// `D3D12_CLEAR_FLAGS` for `ClearDepthStencilView`.
pub type D3D12_CLEAR_FLAGS = u32;
/// Clear depth plane.
pub const D3D12_CLEAR_FLAG_DEPTH: D3D12_CLEAR_FLAGS = 0x1;
/// Clear stencil plane.
pub const D3D12_CLEAR_FLAG_STENCIL: D3D12_CLEAR_FLAGS = 0x2;

/// `D3D12_SHADER_BYTECODE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_SHADER_BYTECODE {
    /// Pointer to shader bytecode (SPIR-V words or `NYXS` blob).
    pub shader_bytecode: *const c_void,
    /// Byte length of shader bytecode.
    pub byte_length: usize,
}

impl Default for D3D12_SHADER_BYTECODE {
    fn default() -> Self {
        Self {
            shader_bytecode: std::ptr::null(),
            byte_length: 0,
        }
    }
}

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_COMPUTE_PIPELINE_STATE_DESC {
    /// Root signature pointer.
    pub root_signature: *mut c_void,
    /// Compute shader bytecode.
    pub cs: D3D12_SHADER_BYTECODE,
    /// Node mask.
    pub node_mask: u32,
    /// Cached PSO pointer (ignored).
    pub cached_pso: *const c_void,
    /// Cached PSO size (ignored).
    pub cached_pso_size: usize,
    /// Pipeline flags.
    pub flags: u32,
}

/// `D3D12_INPUT_ELEMENT_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_INPUT_ELEMENT_DESC {
    /// Semantic name pointer (UTF-8/ASCII C string).
    pub semantic_name: *const u8,
    /// Semantic index.
    pub semantic_index: u32,
    /// Attribute format.
    pub format: DXGI_FORMAT,
    /// Input slot (vertex buffer binding).
    pub input_slot: u32,
    /// Byte offset inside vertex.
    pub aligned_byte_offset: u32,
    /// Input slot class (`0` = per-vertex, `1` = per-instance).
    pub input_slot_class: u32,
    /// Instance data step rate.
    pub instance_data_step_rate: u32,
}

/// `D3D12_INPUT_LAYOUT_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_INPUT_LAYOUT_DESC {
    /// Pointer to input element array.
    pub input_element_descs: *const D3D12_INPUT_ELEMENT_DESC,
    /// Number of elements.
    pub num_elements: u32,
}

impl Default for D3D12_INPUT_LAYOUT_DESC {
    fn default() -> Self {
        Self {
            input_element_descs: std::ptr::null(),
            num_elements: 0,
        }
    }
}

/// `D3D12_RENDER_TARGET_BLEND_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RENDER_TARGET_BLEND_DESC {
    /// Enable blending (`0` = false, non-zero = true).
    pub blend_enable: i32,
    /// Enable logic op (unsupported if non-zero).
    pub logic_op_enable: i32,
    /// Source color blend factor.
    pub src_blend: u32,
    /// Dest color blend factor.
    pub dest_blend: u32,
    /// Color blend op.
    pub blend_op: u32,
    /// Source alpha blend factor.
    pub src_blend_alpha: u32,
    /// Dest alpha blend factor.
    pub dest_blend_alpha: u32,
    /// Alpha blend op.
    pub blend_op_alpha: u32,
    /// Logic op.
    pub logic_op: u32,
    /// 4-bit write mask.
    pub render_target_write_mask: u8,
}

impl Default for D3D12_RENDER_TARGET_BLEND_DESC {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            logic_op_enable: 0,
            src_blend: 2,        // ONE
            dest_blend: 1,       // ZERO
            blend_op: 1,         // ADD
            src_blend_alpha: 2,  // ONE
            dest_blend_alpha: 1, // ZERO
            blend_op_alpha: 1,   // ADD
            logic_op: 4,
            render_target_write_mask: 0xF,
        }
    }
}

/// `D3D12_BLEND_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_BLEND_DESC {
    /// Alpha-to-coverage enable.
    pub alpha_to_coverage_enable: i32,
    /// Independent blend enable.
    pub independent_blend_enable: i32,
    /// Render target blend descs.
    pub render_target: [D3D12_RENDER_TARGET_BLEND_DESC; 8],
}

/// `D3D12_RASTERIZER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RASTERIZER_DESC {
    /// Fill mode (`2` = Wireframe, `3` = Solid).
    pub fill_mode: u32,
    /// Cull mode (`1` = None, `2` = Front, `3` = Back).
    pub cull_mode: u32,
    /// Front counter-clockwise (`0` = false, non-zero = true).
    pub front_counter_clockwise: i32,
    /// Depth bias.
    pub depth_bias: i32,
    /// Depth bias clamp.
    pub depth_bias_clamp: f32,
    /// Slope-scaled depth bias.
    pub slope_scaled_depth_bias: f32,
    /// Depth clip enable.
    pub depth_clip_enable: i32,
    /// Multisample enable.
    pub multisample_enable: i32,
    /// Antialiased line enable.
    pub antialiased_line_enable: i32,
    /// Forced sample count.
    pub forced_sample_count: u32,
    /// Conservative raster mode.
    pub conservative_raster: u32,
}

impl Default for D3D12_RASTERIZER_DESC {
    fn default() -> Self {
        Self {
            fill_mode: 3, // SOLID
            cull_mode: 3, // BACK
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            multisample_enable: 0,
            antialiased_line_enable: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
        }
    }
}

/// `D3D12_DEPTH_STENCILOP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCILOP_DESC {
    /// Stencil fail op.
    pub stencil_fail_op: u32,
    /// Stencil depth fail op.
    pub stencil_depth_fail_op: u32,
    /// Stencil pass op.
    pub stencil_pass_op: u32,
    /// Stencil func.
    pub stencil_func: u32,
}

impl Default for D3D12_DEPTH_STENCILOP_DESC {
    fn default() -> Self {
        Self {
            stencil_fail_op: 1,       // KEEP
            stencil_depth_fail_op: 1, // KEEP
            stencil_pass_op: 1,       // KEEP
            stencil_func: 8,          // ALWAYS
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCIL_DESC {
    /// Depth test enable.
    pub depth_enable: i32,
    /// Depth write mask (`0` = Zero, `1` = All).
    pub depth_write_mask: u32,
    /// Depth comparison func.
    pub depth_func: u32,
    /// Stencil test enable.
    pub stencil_enable: i32,
    /// Stencil read mask.
    pub stencil_read_mask: u8,
    /// Stencil write mask.
    pub stencil_write_mask: u8,
    /// Front face stencil op.
    pub front_face: D3D12_DEPTH_STENCILOP_DESC,
    /// Back face stencil op.
    pub back_face: D3D12_DEPTH_STENCILOP_DESC,
}

impl Default for D3D12_DEPTH_STENCIL_DESC {
    fn default() -> Self {
        Self {
            depth_enable: 0,
            depth_write_mask: 1,
            depth_func: 4, // LESS_EQUAL
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3D12_DEPTH_STENCILOP_DESC::default(),
            back_face: D3D12_DEPTH_STENCILOP_DESC::default(),
        }
    }
}

/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
pub type D3D12_PRIMITIVE_TOPOLOGY_TYPE = u32;
/// Undefined (accepted on Xbox-origin pipeline state streams; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 0;
/// Point.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 1;
/// Line.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 2;
/// Triangle.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 3;
/// Patch (tessellation; unsupported).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 4;
/// Console rectangle primitive topology type (Xbox-origin; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 19;
/// Console quad primitive topology type (Xbox-origin; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 32;

/// `D3D_PRIMITIVE_TOPOLOGY`.
pub type D3D_PRIMITIVE_TOPOLOGY = u32;
/// Point list.
pub const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: D3D_PRIMITIVE_TOPOLOGY = 1;
/// Line list.
pub const D3D_PRIMITIVE_TOPOLOGY_LINELIST: D3D_PRIMITIVE_TOPOLOGY = 2;
/// Line strip.
pub const D3D_PRIMITIVE_TOPOLOGY_LINESTRIP: D3D_PRIMITIVE_TOPOLOGY = 3;
/// Triangle list.
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: D3D_PRIMITIVE_TOPOLOGY = 4;
/// Triangle strip.
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: D3D_PRIMITIVE_TOPOLOGY = 5;
/// Console rectangle list (Xbox-origin).
///
/// Supplies 3 corners `(v0, v1, v2)` per rectangle; the 4th corner is inferred as
/// `v3 = v0 + v2 - v1` and expanded to 6 triangle-list vertices `(v0, v1, v2, v0, v2, v3)`.
pub const D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST: D3D_PRIMITIVE_TOPOLOGY = 17;
/// Console quad list (Xbox-origin).
///
/// Supplies 4 corners `(v0, v1, v2, v3)` per quad, triangulated as `(v0, v1, v2, v0, v2, v3)`.
pub const D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST: D3D_PRIMITIVE_TOPOLOGY = 19;

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    /// Root signature pointer.
    pub root_signature: *mut c_void,
    /// Vertex shader bytecode.
    pub vs: D3D12_SHADER_BYTECODE,
    /// Pixel (fragment) shader bytecode.
    pub ps: D3D12_SHADER_BYTECODE,
    /// Blend state.
    pub blend_state: D3D12_BLEND_DESC,
    /// Sample mask.
    pub sample_mask: u32,
    /// Rasterizer state.
    pub rasterizer_state: D3D12_RASTERIZER_DESC,
    /// Depth-stencil state.
    pub depth_stencil_state: D3D12_DEPTH_STENCIL_DESC,
    /// Input layout.
    pub input_layout: D3D12_INPUT_LAYOUT_DESC,
    /// Primitive topology type.
    pub primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    /// Number of render targets.
    pub num_render_targets: u32,
    /// Render target formats.
    pub rtv_formats: [DXGI_FORMAT; 8],
    /// Depth-stencil format.
    pub dsv_format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Node mask.
    pub node_mask: u32,
    /// Flags.
    pub flags: u32,
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_VERTEX_BUFFER_VIEW {
    /// GPU virtual address.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
    /// Stride in bytes.
    pub stride_in_bytes: u32,
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDEX_BUFFER_VIEW {
    /// GPU virtual address.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
    /// Index format (`R16_UINT` or `R32_UINT`).
    pub format: DXGI_FORMAT,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    /// Byte offset inside buffer.
    pub offset: u64,
    /// Format.
    pub format: DXGI_FORMAT,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth in texels.
    pub depth: u32,
    /// Row pitch in bytes.
    pub row_pitch: u32,
}

/// `D3D12_TEXTURE_COPY_TYPE`.
pub type D3D12_TEXTURE_COPY_TYPE = u32;
/// Subresource index (texture).
pub const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: D3D12_TEXTURE_COPY_TYPE = 0;
/// Placed footprint (buffer).
pub const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: D3D12_TEXTURE_COPY_TYPE = 1;

/// Payload union for `D3D12_TEXTURE_COPY_LOCATION`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_TEXTURE_COPY_LOCATION_UNION {
    /// Placed footprint (when `ty == PLACED_FOOTPRINT`).
    pub placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Subresource index (when `ty == SUBRESOURCE_INDEX`).
    pub subresource_index: u32,
}

/// `D3D12_TEXTURE_COPY_LOCATION`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_TEXTURE_COPY_LOCATION {
    /// Target `ID3D12Resource` pointer.
    pub resource: *mut c_void,
    /// Copy location type.
    pub ty: D3D12_TEXTURE_COPY_TYPE,
    /// Payload union.
    pub u: D3D12_TEXTURE_COPY_LOCATION_UNION,
}

impl D3D12_TEXTURE_COPY_LOCATION {
    /// Construct a subresource-index texture location.
    pub const fn subresource(resource: *mut c_void, subresource_index: u32) -> Self {
        Self {
            resource,
            ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION { subresource_index },
        }
    }

    /// Construct a placed-footprint buffer location.
    pub const fn placed_footprint(
        resource: *mut c_void,
        placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Self {
        Self {
            resource,
            ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION { placed_footprint },
        }
    }
}

/// `D3D12_FENCE_FLAGS`.
pub type D3D12_FENCE_FLAGS = u32;
/// No fence flags.
pub const D3D12_FENCE_FLAG_NONE: D3D12_FENCE_FLAGS = 0;

/// Convert `D3D12_PRIMITIVE_TOPOLOGY_TYPE` to Gantry [`PrimitiveTopology`].
pub const fn d3d12_topology_type_to_gantry(ty: D3D12_PRIMITIVE_TOPOLOGY_TYPE) -> PrimitiveTopology {
    match ty {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT => PrimitiveTopology::PointList,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE => PrimitiveTopology::LineList,
        _ => PrimitiveTopology::TriangleList,
    }
}

/// Convert `D3D_PRIMITIVE_TOPOLOGY` to Gantry [`PrimitiveTopology`].
pub const fn d3d_topology_to_gantry(topo: D3D_PRIMITIVE_TOPOLOGY) -> PrimitiveTopology {
    match topo {
        D3D_PRIMITIVE_TOPOLOGY_POINTLIST => PrimitiveTopology::PointList,
        D3D_PRIMITIVE_TOPOLOGY_LINELIST => PrimitiveTopology::LineList,
        D3D_PRIMITIVE_TOPOLOGY_LINESTRIP => PrimitiveTopology::LineStrip,
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP => PrimitiveTopology::TriangleStrip,
        _ => PrimitiveTopology::TriangleList,
    }
}

/// Convert D3D12 blend factor (`1..=19`) to Gantry [`BlendFactor`].
pub const fn d3d12_blend_factor(v: u32) -> BlendFactor {
    match v {
        1 => BlendFactor::Zero,
        2 => BlendFactor::One,
        3 => BlendFactor::SrcColor,
        4 => BlendFactor::OneMinusSrcColor,
        5 => BlendFactor::SrcAlpha,
        6 => BlendFactor::OneMinusSrcAlpha,
        7 => BlendFactor::DstAlpha,
        8 => BlendFactor::OneMinusDstAlpha,
        9 => BlendFactor::DstColor,
        10 => BlendFactor::OneMinusDstColor,
        11 => BlendFactor::SrcAlphaSaturate,
        14 => BlendFactor::ConstantColor,
        15 => BlendFactor::OneMinusConstantColor,
        16 => BlendFactor::Src1Color,
        17 => BlendFactor::OneMinusSrc1Color,
        18 => BlendFactor::Src1Alpha,
        19 => BlendFactor::OneMinusSrc1Alpha,
        _ => BlendFactor::One,
    }
}

/// Convert D3D12 blend op (`1..=5`) to Gantry [`BlendOp`].
pub const fn d3d12_blend_op(v: u32) -> BlendOp {
    match v {
        1 => BlendOp::Add,
        2 => BlendOp::Subtract,
        3 => BlendOp::ReverseSubtract,
        4 => BlendOp::Min,
        5 => BlendOp::Max,
        _ => BlendOp::Add,
    }
}

/// Convert [`D3D12_RENDER_TARGET_BLEND_DESC`] to Gantry [`BlendState`] and [`ColorWriteMask`].
pub fn d3d12_rt_blend_to_gantry(
    desc: &D3D12_RENDER_TARGET_BLEND_DESC,
) -> (BlendState, ColorWriteMask) {
    let write_mask = ColorWriteMask::from_bits(desc.render_target_write_mask & 0xF)
        .unwrap_or(ColorWriteMask::ALL);
    if desc.blend_enable == 0 {
        return (BlendState::replace(), write_mask);
    }
    let blend = BlendState::separate(
        d3d12_blend_factor(desc.src_blend),
        d3d12_blend_factor(desc.dest_blend),
        d3d12_blend_op(desc.blend_op),
        d3d12_blend_factor(desc.src_blend_alpha),
        d3d12_blend_factor(desc.dest_blend_alpha),
        d3d12_blend_op(desc.blend_op_alpha),
    );
    (blend, write_mask)
}

/// Convert [`D3D12_RASTERIZER_DESC`] to Gantry [`RasterState`].
pub fn d3d12_raster_to_gantry(desc: &D3D12_RASTERIZER_DESC) -> RasterState {
    RasterState {
        fill: if desc.fill_mode == 2 {
            FillMode::Wireframe
        } else {
            FillMode::Solid
        },
        cull: match desc.cull_mode {
            1 => CullMode::None,
            2 => CullMode::Front,
            _ => CullMode::Back,
        },
        front_face: if desc.front_counter_clockwise != 0 {
            FrontFace::CounterClockwise
        } else {
            FrontFace::Clockwise
        },
        depth_clip: desc.depth_clip_enable != 0,
        ..RasterState::default()
    }
}

/// Convert D3D12 comparison function (`1..=8`) to Gantry [`CompareOp`].
pub const fn d3d12_compare_op(v: u32) -> CompareOp {
    match v {
        1 => CompareOp::Never,
        2 => CompareOp::Less,
        3 => CompareOp::Equal,
        4 => CompareOp::LessEqual,
        5 => CompareOp::Greater,
        6 => CompareOp::NotEqual,
        7 => CompareOp::GreaterEqual,
        _ => CompareOp::Always,
    }
}

/// Convert D3D12 stencil op (`1..=8`) to Gantry [`StencilOp`].
pub const fn d3d12_stencil_op(v: u32) -> StencilOp {
    match v {
        2 => StencilOp::Zero,
        3 => StencilOp::Replace,
        4 => StencilOp::IncrementClamp,
        5 => StencilOp::DecrementClamp,
        6 => StencilOp::Invert,
        7 => StencilOp::IncrementWrap,
        8 => StencilOp::DecrementWrap,
        _ => StencilOp::Keep,
    }
}

/// Convert [`D3D12_DEPTH_STENCIL_DESC`] to Gantry [`DepthState`].
pub fn d3d12_depth_to_gantry(desc: &D3D12_DEPTH_STENCIL_DESC) -> DepthState {
    let stencil = if desc.stencil_enable != 0 {
        let map_face = |f: D3D12_DEPTH_STENCILOP_DESC| StencilFaceState {
            compare: d3d12_compare_op(f.stencil_func),
            fail: d3d12_stencil_op(f.stencil_fail_op),
            pass: d3d12_stencil_op(f.stencil_pass_op),
            depth_fail: d3d12_stencil_op(f.stencil_depth_fail_op),
        };
        Some(
            StencilState::new(map_face(desc.front_face))
                .with_faces(map_face(desc.front_face), map_face(desc.back_face))
                .with_masks(desc.stencil_read_mask, desc.stencil_write_mask),
        )
    } else {
        None
    };
    DepthState {
        test: desc.depth_enable != 0,
        write: desc.depth_write_mask != 0,
        compare: d3d12_compare_op(desc.depth_func),
        stencil,
        depth_bounds_test: false,
    }
}

/// `D3D12_SAMPLER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3D12_SAMPLER_DESC {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// Address mode U (`1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Address mode V.
    pub address_v: u32,
    /// Address mode W.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`1..=16`).
    pub max_anisotropy: u32,
    /// Comparison function (`1..=8`).
    pub comparison_func: u32,
    /// Border color RGBA.
    pub border_color: [f32; 4],
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
}

impl Default for D3D12_SAMPLER_DESC {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 8, // ALWAYS
            border_color: [0.0, 0.0, 0.0, 0.0],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

/// Convert D3D12 texture address mode (`1..=5`) to Gantry [`AddressMode`].
pub const fn d3d12_address_mode(v: u32) -> AddressMode {
    match v {
        2 => AddressMode::Mirror,
        3 => AddressMode::Clamp,
        4 => AddressMode::Border,
        5 => AddressMode::MirrorOnce,
        _ => AddressMode::Wrap,
    }
}

/// Convert [`D3D12_SAMPLER_DESC`] to Gantry [`SamplerDesc`].
///
/// Public D3D12 semantics use `MaxAnisotropy` only for anisotropic filters (the `0x40`
/// filter bit, covering anisotropic/comparison-anisotropic/min/max-anisotropic encodings).
/// Non-anisotropic filters normalize to `max_anisotropy = 1` so Gantry/Vulkan does not enable
/// anisotropy the guest did not request; anisotropic filters keep the guest value clamped to
/// at least 1 (existing slot-22 behavior).
pub fn d3d12_sampler_to_gantry(desc: &D3D12_SAMPLER_DESC) -> SamplerDesc {
    // D3D12_FILTER encodes min/mag/mip bits and comparison bit (0x80).
    let is_comparison = (desc.filter & 0x80) != 0;
    let is_aniso = (desc.filter & 0x40) != 0;
    let min_linear = is_aniso || (desc.filter & 0x10) != 0;
    let mag_linear = is_aniso || (desc.filter & 0x04) != 0;
    let mip_linear = is_aniso || (desc.filter & 0x01) != 0;
    let filter = if min_linear || mag_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let border_color = if desc.border_color == [1.0, 1.0, 1.0, 1.0] {
        BorderColor::OpaqueWhite
    } else if desc.border_color == [0.0, 0.0, 0.0, 1.0] {
        BorderColor::OpaqueBlack
    } else {
        BorderColor::TransparentBlack
    };
    let max_anisotropy = if is_aniso {
        desc.max_anisotropy.max(1)
    } else {
        1
    };
    SamplerDesc {
        filter,
        mip_filter,
        address_u: d3d12_address_mode(desc.address_u),
        address_v: d3d12_address_mode(desc.address_v),
        address_w: d3d12_address_mode(desc.address_w),
        mip_lod_bias: desc.mip_lod_bias,
        max_anisotropy,
        compare: is_comparison.then(|| d3d12_compare_op(desc.comparison_func)),
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
        border_color,
    }
}

/// `D3D12_SAMPLER_FLAGS` (`ID3D12Device11::CreateSampler2` / `D3D12_SAMPLER_DESC2`).
pub type D3D12_SAMPLER_FLAGS = u32;
/// No sampler flags.
pub const D3D12_SAMPLER_FLAG_NONE: D3D12_SAMPLER_FLAGS = 0;
/// Interpret the border color union as integer RGBA values.
pub const D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR: D3D12_SAMPLER_FLAGS = 0x1;
/// Sampler coordinates are not normalized.
pub const D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES: D3D12_SAMPLER_FLAGS = 0x2;

/// `D3D12_SAMPLER_DESC2` border-color union (`FloatBorderColor` / `UintBorderColor`).
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_SAMPLER_BORDER_COLOR {
    /// Floating-point RGBA border color.
    pub float_border_color: [f32; 4],
    /// Unsigned integer RGBA border color (same bytes as `float_border_color`).
    pub uint_border_color: [u32; 4],
}

impl D3D12_SAMPLER_BORDER_COLOR {
    /// Construct from floating-point RGBA components.
    pub const fn from_floats(rgba: [f32; 4]) -> Self {
        Self {
            float_border_color: rgba,
        }
    }

    /// Construct from unsigned integer RGBA components.
    pub const fn from_uints(rgba: [u32; 4]) -> Self {
        Self {
            uint_border_color: rgba,
        }
    }

    /// Return the floating-point RGBA components (bit-preserving union read).
    pub const fn floats(&self) -> [f32; 4] {
        // SAFETY: Both union fields are 16-byte arrays occupying the same storage.
        unsafe { self.float_border_color }
    }

    /// Return the unsigned integer RGBA components (bit-preserving union read).
    pub const fn uints(&self) -> [u32; 4] {
        // SAFETY: Both union fields are 16-byte arrays occupying the same storage.
        unsafe { self.uint_border_color }
    }

    /// Return the four RGBA components as raw 32-bit bit patterns.
    pub const fn bit_patterns(&self) -> [u32; 4] {
        let value = self.uints();
        [value[0], value[1], value[2], value[3]]
    }
}

impl Default for D3D12_SAMPLER_BORDER_COLOR {
    fn default() -> Self {
        Self::from_floats([0.0, 0.0, 0.0, 0.0])
    }
}

/// `D3D12_SAMPLER_DESC2` (56 bytes, alignment 4; matches SDK 10.0.26100.0 `um/d3d12.h`).
///
/// This SDK layout has no extra LOD-bias field after `Flags`. Field order:
/// `Filter` (0), `AddressU` (4), `AddressV` (8), `AddressW` (12), `MipLODBias` (16),
/// `MaxAnisotropy` (20), `ComparisonFunc` (24), the anonymous border-color union (28),
/// `MinLOD` (44), `MaxLOD` (48), `Flags` (52).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_SAMPLER_DESC2 {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// Address mode U (`1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Address mode V.
    pub address_v: u32,
    /// Address mode W.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`1..=16`).
    pub max_anisotropy: u32,
    /// Comparison function (`1..=8` for comparison filters).
    pub comparison_func: u32,
    /// Float/uint RGBA border color union.
    pub border_color: D3D12_SAMPLER_BORDER_COLOR,
    /// Minimum LOD.
    pub min_lod: f32,
    /// Maximum LOD.
    pub max_lod: f32,
    /// `D3D12_SAMPLER_FLAGS`.
    pub flags: D3D12_SAMPLER_FLAGS,
}

impl Default for D3D12_SAMPLER_DESC2 {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 8, // ALWAYS
            border_color: D3D12_SAMPLER_BORDER_COLOR::default(),
            min_lod: 0.0,
            max_lod: f32::MAX,
            flags: D3D12_SAMPLER_FLAG_NONE,
        }
    }
}

/// Convert a [`D3D12_SAMPLER_DESC2`] to Gantry [`SamplerDescEx`], or `None` if unrepresentable.
///
/// Rejects non-zero sampler flags (`UINT_BORDER_COLOR`, `NON_NORMALIZED_COORDINATES`, and
/// unknown bits), malformed filter type bits, out-of-range address modes, out-of-range
/// anisotropy for anisotropic filters, out-of-range comparison functions, non-finite floats,
/// inverted LOD ranges, and anisotropic filters whose min/mag/mip type bits are not all
/// linear. Non-anisotropic filters ignore `max_anisotropy` and normalize it to `1`, matching
/// public D3D12 semantics and the legacy slot-22 conversion.
pub fn d3d12_sampler_desc2_to_gantry(desc: &D3D12_SAMPLER_DESC2) -> Option<SamplerDescEx> {
    if desc.flags != D3D12_SAMPLER_FLAG_NONE {
        return None;
    }
    let filter = desc.filter;
    if filter & !0x1FF != 0 {
        return None;
    }
    let reduction_bits = (filter >> 7) & 0x3;
    let min_bits = (filter >> 4) & 0x3;
    let mag_bits = (filter >> 2) & 0x3;
    let mip_bits = filter & 0x3;
    let anisotropic = (filter & 0x40) != 0;
    if anisotropic {
        if min_bits != 1 || mag_bits != 1 || mip_bits != 1 {
            return None;
        }
    } else if min_bits > 1 || mag_bits > 1 || mip_bits > 1 {
        return None;
    }
    let min_filter = if min_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mag_filter = if mag_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_bits == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let reduction = match reduction_bits {
        0 | 1 => SamplerReduction::WeightedAverage,
        2 => SamplerReduction::Min,
        _ => SamplerReduction::Max,
    };
    let compare = if reduction_bits == 1 {
        if !(1..=8).contains(&desc.comparison_func) {
            return None;
        }
        Some(d3d12_compare_op(desc.comparison_func))
    } else {
        None
    };
    let map_address = |mode: u32| -> Option<AddressMode> {
        match mode {
            1 => Some(AddressMode::Wrap),
            2 => Some(AddressMode::Mirror),
            3 => Some(AddressMode::Clamp),
            4 => Some(AddressMode::Border),
            5 => Some(AddressMode::MirrorOnce),
            _ => None,
        }
    };
    let address_u = map_address(desc.address_u)?;
    let address_v = map_address(desc.address_v)?;
    let address_w = map_address(desc.address_w)?;
    let max_anisotropy = if anisotropic {
        if !(1..=16).contains(&desc.max_anisotropy) {
            return None;
        }
        desc.max_anisotropy
    } else {
        1
    };
    if !desc.mip_lod_bias.is_finite()
        || !desc.min_lod.is_finite()
        || !desc.max_lod.is_finite()
        || !(desc.min_lod <= desc.max_lod)
    {
        return None;
    }
    let border_floats = desc.border_color.floats();
    if !border_floats.iter().all(|component| component.is_finite()) {
        return None;
    }
    let border = SamplerBorder::custom_float(border_floats).canonical();
    let legacy = SamplerDesc {
        filter: min_filter,
        mip_filter,
        address_u,
        address_v,
        address_w,
        mip_lod_bias: desc.mip_lod_bias,
        max_anisotropy,
        compare,
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
        border_color: BorderColor::TransparentBlack,
    };
    let mut ex = SamplerDescEx::from_legacy(&legacy);
    ex.min_filter = min_filter;
    ex.mag_filter = mag_filter;
    ex.mip_filter = mip_filter;
    ex.reduction = reduction;
    ex.address_u = address_u;
    ex.address_v = address_v;
    ex.address_w = address_w;
    ex.mip_lod_bias = desc.mip_lod_bias;
    ex.max_anisotropy = max_anisotropy;
    ex.compare = compare;
    ex.min_lod = desc.min_lod;
    ex.max_lod = desc.max_lod;
    ex.border = border;
    Some(ex)
}

/// Xbox-origin extended sampler descriptor (`ID3D12Device` slot 61).
///
/// Covers offsets `0x00..0x54` (84 bytes, `#[repr(C)]`, alignment 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3D12_SAMPLER_DESC_X {
    /// Reserved / flags (`+0x00`).
    pub flags: u32,
    /// Minification filter (`+0x04`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub min_filter: u32,
    /// Magnification filter (`+0x08`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub mag_filter: u32,
    /// Mip filter (`+0x0C`: `0` = point, `1` = linear, `2`/`3` = aniso/other).
    pub mip_filter: u32,
    /// Reduction mode (`+0x10`: `0` = standard, `1` = comparison, others sanitized).
    pub reduction: u32,
    /// Filter mode flags (`+0x14`).
    pub filter_mode_flags: u32,
    /// Texture address mode U (`+0x18`: `1` = Wrap, `2` = Mirror, `3` = Clamp, `4` = Border, `5` = MirrorOnce).
    pub address_u: u32,
    /// Texture address mode V (`+0x1C`).
    pub address_v: u32,
    /// Texture address mode W (`+0x20`).
    pub address_w: u32,
    /// Minimum LOD (`+0x24`).
    pub min_lod: f32,
    /// Maximum LOD (`+0x28`).
    pub max_lod: f32,
    /// Reserved / padding (`+0x2C`).
    pub reserved0: u32,
    /// Mip LOD bias (`+0x30`).
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (`+0x34`, clamped to `1..=16` when anisotropic).
    pub max_anisotropy: u32,
    /// Reserved / padding (`+0x38..+0x40`).
    pub reserved1: [u32; 2],
    /// Comparison function (`+0x40`: `1..=8`).
    pub comparison_func: u32,
    /// Border color RGBA (`+0x44`).
    pub border_color: [f32; 4],
}

impl Default for D3D12_SAMPLER_DESC_X {
    fn default() -> Self {
        Self {
            flags: 0,
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 1,
            reduction: 0,
            filter_mode_flags: 0,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            min_lod: 0.0,
            max_lod: f32::MAX,
            reserved0: 0,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            reserved1: [0, 0],
            comparison_func: 8,
            border_color: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Convert an Xbox-origin [`D3D12_SAMPLER_DESC_X`] into a Gantry [`SamplerDesc`].
///
/// Unknown enum values are sanitized to safe defaults (`Filter::Linear`, `AddressMode::Clamp`,
/// `CompareOp::Never`). Anisotropy is enabled when any filter stage encodes `2` or `3` and is
/// clamped to `1..=16`; non-anisotropic filters normalize `max_anisotropy` to `1`. Non-finite
/// LOD bias/bounds and inverted or negative LOD ranges are sanitized to finite ordered values.
#[must_use]
pub fn d3d12_sampler_x_to_gantry(desc: &D3D12_SAMPLER_DESC_X) -> SamplerDesc {
    let min_linear = desc.min_filter != 0;
    let mag_linear = desc.mag_filter != 0;
    let mip_linear = desc.mip_filter != 0;
    let filter = if min_linear || mag_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let mip_filter = if mip_linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let is_aniso = matches!(desc.min_filter, 2 | 3)
        || matches!(desc.mag_filter, 2 | 3)
        || matches!(desc.mip_filter, 2 | 3);
    let max_anisotropy = if is_aniso {
        desc.max_anisotropy.clamp(1, 16)
    } else {
        1
    };
    let map_address = |v: u32| -> AddressMode {
        match v {
            1 => AddressMode::Wrap,
            2 => AddressMode::Mirror,
            3 => AddressMode::Clamp,
            4 => AddressMode::Border,
            5 => AddressMode::MirrorOnce,
            _ => AddressMode::Clamp,
        }
    };
    let compare = if desc.reduction == 1 {
        Some(match desc.comparison_func {
            1..=8 => d3d12_compare_op(desc.comparison_func),
            _ => CompareOp::Never,
        })
    } else {
        None
    };
    let border_color = if desc.border_color == [1.0, 1.0, 1.0, 1.0] {
        BorderColor::OpaqueWhite
    } else if desc.border_color == [0.0, 0.0, 0.0, 1.0] {
        BorderColor::OpaqueBlack
    } else {
        BorderColor::TransparentBlack
    };
    let mip_lod_bias = if desc.mip_lod_bias.is_finite() {
        desc.mip_lod_bias
    } else {
        0.0
    };
    let min_lod = if desc.min_lod.is_finite() && desc.min_lod >= 0.0 {
        desc.min_lod
    } else {
        0.0
    };
    let max_lod = if desc.max_lod.is_finite() {
        desc.max_lod.max(min_lod)
    } else {
        f32::MAX
    };
    SamplerDesc {
        filter,
        mip_filter,
        address_u: map_address(desc.address_u),
        address_v: map_address(desc.address_v),
        address_w: map_address(desc.address_w),
        mip_lod_bias,
        max_anisotropy,
        compare,
        min_lod,
        max_lod,
        border_color,
    }
}

/// Convert D3D12 sampler filter / address mode defaults into Gantry [`SamplerDesc`].
pub const fn default_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        filter: Filter::Linear,
        mip_filter: Filter::Linear,
        address_u: AddressMode::Wrap,
        address_v: AddressMode::Wrap,
        address_w: AddressMode::Wrap,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        compare: None,
        min_lod: 0.0,
        max_lod: f32::MAX,
        border_color: BorderColor::TransparentBlack,
    }
}

/// `D3D_ROOT_SIGNATURE_VERSION`.
pub type D3D_ROOT_SIGNATURE_VERSION = u32;
/// Root signature version 1.0.
pub const D3D_ROOT_SIGNATURE_VERSION_1: D3D_ROOT_SIGNATURE_VERSION = 1;
/// Root signature version 1.0 alias.
pub const D3D_ROOT_SIGNATURE_VERSION_1_0: D3D_ROOT_SIGNATURE_VERSION = 1;
/// Root signature version 1.1.
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: D3D_ROOT_SIGNATURE_VERSION = 2;

/// `D3D12_SHADER_VISIBILITY`.
pub type D3D12_SHADER_VISIBILITY = u32;
/// Visible to all shader stages.
pub const D3D12_SHADER_VISIBILITY_ALL: D3D12_SHADER_VISIBILITY = 0;

/// `D3D12_ROOT_PARAMETER_TYPE`.
pub type D3D12_ROOT_PARAMETER_TYPE = u32;
/// Descriptor table.
pub const D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: D3D12_ROOT_PARAMETER_TYPE = 0;
/// Inline 32-bit constants.
pub const D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: D3D12_ROOT_PARAMETER_TYPE = 1;
/// Root CBV.
pub const D3D12_ROOT_PARAMETER_TYPE_CBV: D3D12_ROOT_PARAMETER_TYPE = 2;
/// Root SRV.
pub const D3D12_ROOT_PARAMETER_TYPE_SRV: D3D12_ROOT_PARAMETER_TYPE = 3;
/// Root UAV.
pub const D3D12_ROOT_PARAMETER_TYPE_UAV: D3D12_ROOT_PARAMETER_TYPE = 4;

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
pub type D3D12_DESCRIPTOR_RANGE_TYPE = u32;
/// Shader resource view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SRV: D3D12_DESCRIPTOR_RANGE_TYPE = 0;
/// Unordered access view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_UAV: D3D12_DESCRIPTOR_RANGE_TYPE = 1;
/// Constant buffer view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_CBV: D3D12_DESCRIPTOR_RANGE_TYPE = 2;
/// Sampler range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER: D3D12_DESCRIPTOR_RANGE_TYPE = 3;

/// `D3D12_DESCRIPTOR_RANGE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_DESCRIPTOR_RANGE {
    /// Range type (`SRV`, `UAV`, `CBV`, or `SAMPLER`).
    pub range_type: D3D12_DESCRIPTOR_RANGE_TYPE,
    /// Number of descriptors (`u32::MAX` for unbounded).
    pub num_descriptors: u32,
    /// Base shader register (`t#`, `u#`, `b#`, `s#`).
    pub base_shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Offset in descriptors from table start.
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_DESCRIPTOR_RANGE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_DESCRIPTOR_RANGE1 {
    /// Range type.
    pub range_type: D3D12_DESCRIPTOR_RANGE_TYPE,
    /// Number of descriptors.
    pub num_descriptors: u32,
    /// Base shader register.
    pub base_shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Range flags.
    pub flags: u32,
    /// Offset in descriptors from table start.
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_DESCRIPTOR_TABLE {
    /// Number of ranges.
    pub num_descriptor_ranges: u32,
    /// Pointer to ranges.
    pub p_descriptor_ranges: *const D3D12_DESCRIPTOR_RANGE,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_DESCRIPTOR_TABLE1 {
    /// Number of ranges.
    pub num_descriptor_ranges: u32,
    /// Pointer to ranges.
    pub p_descriptor_ranges: *const D3D12_DESCRIPTOR_RANGE1,
}

/// `D3D12_ROOT_CONSTANTS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_CONSTANTS {
    /// Shader register (`b#`).
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Number of 32-bit values.
    pub num_32bit_values: u32,
}

/// `D3D12_ROOT_DESCRIPTOR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_DESCRIPTOR {
    /// Shader register.
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
}

/// `D3D12_ROOT_DESCRIPTOR1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_DESCRIPTOR1 {
    /// Shader register.
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Descriptor flags.
    pub flags: u32,
}

/// Union payload of [`D3D12_ROOT_PARAMETER`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_ROOT_PARAMETER_UNION {
    /// Descriptor table.
    pub descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE,
    /// Inline 32-bit constants.
    pub constants: D3D12_ROOT_CONSTANTS,
    /// Root CBV/SRV/UAV descriptor.
    pub descriptor: D3D12_ROOT_DESCRIPTOR,
}

/// `D3D12_ROOT_PARAMETER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_ROOT_PARAMETER {
    /// Parameter type.
    pub parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    /// Parameter payload.
    pub u: D3D12_ROOT_PARAMETER_UNION,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// Union payload of [`D3D12_ROOT_PARAMETER1`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_ROOT_PARAMETER1_UNION {
    /// Descriptor table.
    pub descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1,
    /// Inline 32-bit constants.
    pub constants: D3D12_ROOT_CONSTANTS,
    /// Root CBV/SRV/UAV descriptor.
    pub descriptor: D3D12_ROOT_DESCRIPTOR1,
}

/// `D3D12_ROOT_PARAMETER1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_ROOT_PARAMETER1 {
    /// Parameter type.
    pub parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    /// Parameter payload.
    pub u: D3D12_ROOT_PARAMETER1_UNION,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// `D3D12_STATIC_SAMPLER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_STATIC_SAMPLER_DESC {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// U address mode.
    pub address_u: u32,
    /// V address mode.
    pub address_v: u32,
    /// W address mode.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Max anisotropy.
    pub max_anisotropy: u32,
    /// Comparison function.
    pub comparison_func: u32,
    /// Static border color (`0` transparent black, `1` opaque black, `2` opaque white).
    pub border_color: u32,
    /// Min LOD.
    pub min_lod: f32,
    /// Max LOD.
    pub max_lod: f32,
    /// Shader register (`s#`).
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// `D3D12_ROOT_SIGNATURE_FLAGS`.
pub type D3D12_ROOT_SIGNATURE_FLAGS = u32;
/// No root signature flags.
pub const D3D12_ROOT_SIGNATURE_FLAG_NONE: D3D12_ROOT_SIGNATURE_FLAGS = 0;
/// Allow input assembler input layout.
pub const D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT: D3D12_ROOT_SIGNATURE_FLAGS =
    0x1;
/// Allow `ResourceDescriptorHeap[]` direct indexing (SM 6.6).
pub const D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS =
    0x400;
/// Allow `SamplerDescriptorHeap[]` direct indexing (SM 6.6).
pub const D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS =
    0x800;

/// `D3D12_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_SIGNATURE_DESC {
    /// Number of root parameters.
    pub num_parameters: u32,
    /// Pointer to root parameters.
    pub p_parameters: *const D3D12_ROOT_PARAMETER,
    /// Number of static samplers.
    pub num_static_samplers: u32,
    /// Pointer to static samplers.
    pub p_static_samplers: *const D3D12_STATIC_SAMPLER_DESC,
    /// Root signature flags.
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
}

/// `D3D12_ROOT_SIGNATURE_DESC1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_SIGNATURE_DESC1 {
    /// Number of root parameters.
    pub num_parameters: u32,
    /// Pointer to root parameters.
    pub p_parameters: *const D3D12_ROOT_PARAMETER1,
    /// Number of static samplers.
    pub num_static_samplers: u32,
    /// Pointer to static samplers.
    pub p_static_samplers: *const D3D12_STATIC_SAMPLER_DESC,
    /// Root signature flags.
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
}

/// Union payload of [`D3D12_VERSIONED_ROOT_SIGNATURE_DESC`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
    /// Version 1.0 description.
    pub desc_1_0: D3D12_ROOT_SIGNATURE_DESC,
    /// Version 1.1 description.
    pub desc_1_1: D3D12_ROOT_SIGNATURE_DESC1,
}

/// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
    /// Root signature version (`1` for 1.0, `2` for 1.1).
    pub version: D3D_ROOT_SIGNATURE_VERSION,
    /// Versioned description union.
    pub u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
}

// ============================================================================
// Shader cache types & constants
// ============================================================================

/// `D3D12_SHADER_CACHE_MODE`.
pub type D3D12_SHADER_CACHE_MODE = u32;
/// `D3D12_SHADER_CACHE_MODE_MEMORY` (`0`): volatile in-memory cache.
pub const D3D12_SHADER_CACHE_MODE_MEMORY: D3D12_SHADER_CACHE_MODE = 0;
/// `D3D12_SHADER_CACHE_MODE_DISK` (`1`): disk-backed cache mode.
pub const D3D12_SHADER_CACHE_MODE_DISK: D3D12_SHADER_CACHE_MODE = 1;

/// `D3D12_SHADER_CACHE_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_FLAGS = u32;
/// No shader cache flags.
pub const D3D12_SHADER_CACHE_FLAG_NONE: D3D12_SHADER_CACHE_FLAGS = 0;
/// Cache implicitly versioned by the driver (`0x1`).
pub const D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED: D3D12_SHADER_CACHE_FLAGS = 0x1;
/// Store cache in the working directory (`0x2`).
pub const D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR: D3D12_SHADER_CACHE_FLAGS = 0x2;

/// `D3D12_SHADER_CACHE_SESSION_DESC` (48 bytes on x64, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3D12_SHADER_CACHE_SESSION_DESC {
    /// Unique cache identifier (`GUID`).
    pub identifier: GUID,
    /// Cache mode (`D3D12_SHADER_CACHE_MODE`).
    pub mode: D3D12_SHADER_CACHE_MODE,
    /// Cache flags (`D3D12_SHADER_CACHE_FLAGS`).
    pub flags: D3D12_SHADER_CACHE_FLAGS,
    /// Maximum in-memory cache size in bytes (0 -> documented default 1 KB).
    pub maximum_in_memory_cache_size_bytes: u32,
    /// Maximum in-memory cache entries (0 -> documented default 128).
    pub maximum_in_memory_cache_entries: u32,
    /// Maximum value file size for disk mode (0 -> documented default 128 MB).
    pub maximum_value_file_size_bytes: u32,
    /// Application/driver cache version (`UINT64`; any value accepted).
    pub version: u64,
}

impl Default for D3D12_SHADER_CACHE_SESSION_DESC {
    fn default() -> Self {
        Self {
            identifier: GUID::new(0, 0, 0, [0; 8]),
            mode: 0,
            flags: 0,
            maximum_in_memory_cache_size_bytes: 0,
            maximum_in_memory_cache_entries: 0,
            maximum_value_file_size_bytes: 0,
            version: 0,
        }
    }
}

// ============================================================================
// CheckFeatureSupport types & constants
// ============================================================================

/// `D3D12_FEATURE` enum value.
pub type D3D12_FEATURE = u32;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS`.
pub const D3D12_FEATURE_D3D12_OPTIONS: D3D12_FEATURE = 0;
/// Query `D3D12_FEATURE_DATA_ARCHITECTURE`.
pub const D3D12_FEATURE_ARCHITECTURE: D3D12_FEATURE = 1;
/// Query `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
pub const D3D12_FEATURE_FEATURE_LEVELS: D3D12_FEATURE = 2;
/// Query `D3D12_FEATURE_DATA_FORMAT_SUPPORT`.
pub const D3D12_FEATURE_FORMAT_SUPPORT: D3D12_FEATURE = 3;
/// Query `D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS`.
pub const D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: D3D12_FEATURE = 4;
/// Query `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT`.
pub const D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: D3D12_FEATURE = 6;
/// Query `D3D12_FEATURE_DATA_SHADER_MODEL`.
pub const D3D12_FEATURE_SHADER_MODEL: D3D12_FEATURE = 7;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS1`.
pub const D3D12_FEATURE_D3D12_OPTIONS1: D3D12_FEATURE = 8;
/// Query `D3D12_FEATURE_DATA_ROOT_SIGNATURE`.
pub const D3D12_FEATURE_ROOT_SIGNATURE: D3D12_FEATURE = 12;
/// Query `D3D12_FEATURE_DATA_ARCHITECTURE1`.
pub const D3D12_FEATURE_ARCHITECTURE1: D3D12_FEATURE = 16;
/// Query `D3D12_FEATURE_DATA_SHADER_CACHE` (`19`).
pub const D3D12_FEATURE_SHADER_CACHE: D3D12_FEATURE = 19;
/// Query `D3D12_FEATURE_DATA_EXISTING_HEAPS`.
pub const D3D12_FEATURE_EXISTING_HEAPS: D3D12_FEATURE = 22;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS5`.
pub const D3D12_FEATURE_D3D12_OPTIONS5: D3D12_FEATURE = 27;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS7`.
pub const D3D12_FEATURE_D3D12_OPTIONS7: D3D12_FEATURE = 32;
/// Query `D3D12_FEATURE_DATA_D3D12_OPTIONS12`.
pub const D3D12_FEATURE_D3D12_OPTIONS12: D3D12_FEATURE = 41;

/// `D3D_FEATURE_LEVEL_11_0`.
pub const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
/// `D3D_FEATURE_LEVEL_11_1`.
pub const D3D_FEATURE_LEVEL_11_1: u32 = 0xb100;
/// `D3D_FEATURE_LEVEL_12_0`.
pub const D3D_FEATURE_LEVEL_12_0: u32 = 0xc000;
/// `D3D_FEATURE_LEVEL_12_1`.
pub const D3D_FEATURE_LEVEL_12_1: u32 = 0xc100;
/// `D3D_FEATURE_LEVEL_12_2`.
pub const D3D_FEATURE_LEVEL_12_2: u32 = 0xc200;

/// `D3D_SHADER_MODEL_6_0`.
pub const D3D_SHADER_MODEL_6_0: u32 = 0x60;
/// `D3D_SHADER_MODEL_6_6`.
pub const D3D_SHADER_MODEL_6_6: u32 = 0x66;

/// `D3D12_FORMAT_SUPPORT1` bitmask.
pub type D3D12_FORMAT_SUPPORT1 = u32;
/// Format can be used as a buffer.
pub const D3D12_FORMAT_SUPPORT1_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0001;
/// Format can be used as a vertex buffer.
pub const D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0002;
/// Format can be used as an index buffer.
pub const D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER: D3D12_FORMAT_SUPPORT1 = 0x0000_0004;
/// Format can be used as a 1D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE1D: D3D12_FORMAT_SUPPORT1 = 0x0000_0010;
/// Format can be used as a 2D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE2D: D3D12_FORMAT_SUPPORT1 = 0x0000_0020;
/// Format can be used as a 3D texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURE3D: D3D12_FORMAT_SUPPORT1 = 0x0000_0040;
/// Format can be used as a cube texture.
pub const D3D12_FORMAT_SUPPORT1_TEXTURECUBE: D3D12_FORMAT_SUPPORT1 = 0x0000_0080;
/// Format supports `Load` in shaders.
pub const D3D12_FORMAT_SUPPORT1_SHADER_LOAD: D3D12_FORMAT_SUPPORT1 = 0x0000_0100;
/// Format supports `Sample` in shaders.
pub const D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE: D3D12_FORMAT_SUPPORT1 = 0x0000_0200;
/// Format supports mipmaps.
pub const D3D12_FORMAT_SUPPORT1_MIP: D3D12_FORMAT_SUPPORT1 = 0x0000_1000;
/// Format can be used as a render target.
pub const D3D12_FORMAT_SUPPORT1_RENDER_TARGET: D3D12_FORMAT_SUPPORT1 = 0x0000_4000;
/// Format supports blendable render target operations.
pub const D3D12_FORMAT_SUPPORT1_BLENDABLE: D3D12_FORMAT_SUPPORT1 = 0x0000_8000;
/// Format can be used as a depth-stencil target.
pub const D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL: D3D12_FORMAT_SUPPORT1 = 0x0001_0000;
/// Format supports multisample resolve.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE: D3D12_FORMAT_SUPPORT1 = 0x0004_0000;
/// Format supports display scanout.
pub const D3D12_FORMAT_SUPPORT1_DISPLAY: D3D12_FORMAT_SUPPORT1 = 0x0008_0000;
/// Format can be cast within its bit layout.
pub const D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT: D3D12_FORMAT_SUPPORT1 = 0x0010_0000;
/// Format supports multisample render targets.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET: D3D12_FORMAT_SUPPORT1 = 0x0020_0000;
/// Format supports multisample shader load.
pub const D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD: D3D12_FORMAT_SUPPORT1 = 0x0040_0000;
/// Format supports typed UAVs.
pub const D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW: D3D12_FORMAT_SUPPORT1 = 0x0100_0000;

/// `D3D12_FORMAT_SUPPORT2` bitmask.
pub type D3D12_FORMAT_SUPPORT2 = u32;
/// Format supports atomic add on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD: D3D12_FORMAT_SUPPORT2 = 0x0000_0001;
/// Format supports bitwise atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS: D3D12_FORMAT_SUPPORT2 = 0x0000_0002;
/// Format supports compare-exchange atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE:
    D3D12_FORMAT_SUPPORT2 = 0x0000_0004;
/// Format supports atomic exchange on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE: D3D12_FORMAT_SUPPORT2 = 0x0000_0008;
/// Format supports signed min/max atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX: D3D12_FORMAT_SUPPORT2 = 0x0000_0010;
/// Format supports unsigned min/max atomics on UAVs.
pub const D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX: D3D12_FORMAT_SUPPORT2 = 0x0000_0020;
/// Format supports typed UAV loads.
pub const D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD: D3D12_FORMAT_SUPPORT2 = 0x0000_0040;
/// Format supports typed UAV stores.
pub const D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE: D3D12_FORMAT_SUPPORT2 = 0x0000_0080;

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS {
    /// Double-precision float shader ops supported.
    pub double_precision_float_shader_ops: i32,
    /// Output-merger logic op supported.
    pub output_merger_logic_op: i32,
    /// Min-precision support flags.
    pub min_precision_support: u32,
    /// Tiled resources tier (`0..=3`).
    pub tiled_resources_tier: u32,
    /// Resource binding tier (`1..=3`).
    pub resource_binding_tier: u32,
    /// PS-specified stencil ref supported.
    pub ps_specified_stencil_ref_supported: i32,
    /// Typed UAV load for additional formats supported.
    pub typed_uav_load_additional_formats: i32,
    /// Rasterizer-ordered views supported.
    pub rovs_supported: i32,
    /// Conservative rasterization tier (`0..=3`).
    pub conservative_rasterization_tier: u32,
    /// Max GPU virtual address bits per resource.
    pub max_gpu_virtual_address_bits_per_resource: u32,
    /// 64KB standard swizzle supported.
    pub standard_swizzle_64kb_supported: i32,
    /// Cross-node sharing tier.
    pub cross_node_sharing_tier: u32,
    /// Cross-adapter row-major texture supported.
    pub cross_adapter_row_major_texture_supported: i32,
    /// VP and RT array index from any shader feeding rasterizer supported.
    pub vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation:
        i32,
    /// Resource heap tier (`1..=2`).
    pub resource_heap_tier: u32,
}

/// `D3D12_FEATURE_DATA_ARCHITECTURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE {
    /// Node index (input).
    pub node_index: u32,
    /// Tile-based renderer.
    pub tile_based_renderer: i32,
    /// Unified memory architecture.
    pub uma: i32,
    /// Cache-coherent UMA.
    pub cache_coherent_uma: i32,
}

/// `D3D12_FEATURE_DATA_ARCHITECTURE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ARCHITECTURE1 {
    /// Node index (input).
    pub node_index: u32,
    /// Tile-based renderer.
    pub tile_based_renderer: i32,
    /// Unified memory architecture.
    pub uma: i32,
    /// Cache-coherent UMA.
    pub cache_coherent_uma: i32,
    /// Isolated MMU.
    pub isolated_mmu: i32,
}

/// `D3D12_FEATURE_DATA_EXISTING_HEAPS`: whether heaps from an existing address are supported.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_EXISTING_HEAPS {
    /// Non-zero (`TRUE`) when `ID3D12Device3::OpenExistingHeapFromAddress` is supported.
    pub supported: i32,
}

/// `D3D12_FEATURE_DATA_FEATURE_LEVELS`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_FEATURE_DATA_FEATURE_LEVELS {
    /// Number of requested feature levels (input).
    pub num_feature_levels: u32,
    /// Pointer to requested feature levels array (input).
    pub p_feature_levels_requested: *const u32,
    /// Highest supported feature level (output).
    pub max_supported_feature_level: u32,
}

/// `D3D12_FEATURE_DATA_FORMAT_SUPPORT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_FORMAT_SUPPORT {
    /// `DXGI_FORMAT` (input).
    pub format: DXGI_FORMAT,
    /// `D3D12_FORMAT_SUPPORT1` flags (output).
    pub support1: D3D12_FORMAT_SUPPORT1,
    /// `D3D12_FORMAT_SUPPORT2` flags (output).
    pub support2: D3D12_FORMAT_SUPPORT2,
}

/// `D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
    /// `DXGI_FORMAT` (input).
    pub format: DXGI_FORMAT,
    /// Sample count (input).
    pub sample_count: u32,
    /// Multisample quality level flags (input).
    pub flags: u32,
    /// Number of quality levels (output).
    pub num_quality_levels: u32,
}

/// `D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT {
    /// Max GPU virtual address bits per resource.
    pub max_gpu_virtual_address_bits_per_resource: u32,
    /// Max GPU virtual address bits per process.
    pub max_gpu_virtual_address_bits_per_process: u32,
}

/// `D3D12_FEATURE_DATA_SHADER_MODEL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_SHADER_MODEL {
    /// Highest shader model (input/output).
    pub highest_shader_model: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
    /// Wave/subgroup operations supported.
    pub wave_ops: i32,
    /// Minimum wave lane count.
    pub wave_lane_count_min: u32,
    /// Maximum wave lane count.
    pub wave_lane_count_max: u32,
    /// Total lane count.
    pub total_lane_count: u32,
    /// Expanded compute resource states supported.
    pub expanded_compute_resource_states: i32,
    /// 64-bit integer shader ops supported.
    pub int64_shader_ops: i32,
}

/// `D3D12_FEATURE_DATA_ROOT_SIGNATURE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_ROOT_SIGNATURE {
    /// Highest root signature version (input/output).
    pub highest_version: D3D_ROOT_SIGNATURE_VERSION,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS5`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
    /// SRV-only tiled resource tier 3.
    pub srv_only_tiled_resource_tier3: i32,
    /// Render passes tier.
    pub render_passes_tier: u32,
    /// Raytracing tier.
    pub raytracing_tier: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS7`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
    /// Mesh shader tier.
    pub mesh_shader_tier: u32,
    /// Sampler feedback tier.
    pub sampler_feedback_tier: u32,
}

/// `D3D12_FEATURE_DATA_D3D12_OPTIONS12`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
    /// Mesh shader primitives pipeline statistic includes culled primitives.
    pub ms_primitives_pipeline_statistic_includes_culled_primitives: i32,
    /// Enhanced barriers supported.
    pub enhanced_barriers_supported: i32,
    /// Relaxed format casting supported.
    pub relaxed_format_casting_supported: i32,
}

/// `D3D12_SHADER_CACHE_SUPPORT_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_SUPPORT_FLAGS = u32;
/// No shader caching support.
pub const D3D12_SHADER_CACHE_SUPPORT_NONE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0;
/// CachedPSO pipeline-state member support (`0x1`).
pub const D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x1;
/// Pipeline library support (`0x2`).
pub const D3D12_SHADER_CACHE_SUPPORT_LIBRARY: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x2;
/// Automatic in-process cache (`0x4`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x4;
/// Automatic disk cache (`0x8`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x8;
/// Driver-managed cache (`0x10`).
pub const D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x10;
/// Explicit shader-cache clear control (`0x20`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x20;
/// Shader cache session deletion support (`0x40`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x40;

/// `D3D12_FEATURE_DATA_SHADER_CACHE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_SHADER_CACHE {
    /// Supported shader-caching feature bits.
    pub support_flags: D3D12_SHADER_CACHE_SUPPORT_FLAGS,
}

/// `D3D12_PIPELINE_STATE_STREAM_DESC` (16 bytes, align 8 on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_PIPELINE_STATE_STREAM_DESC {
    /// Size of the subobject stream buffer in bytes.
    pub size_in_bytes: usize,
    /// Pointer to the pointer-aligned (`align_of::<*mut c_void>()`) subobject stream.
    pub p_pipeline_state_subobject_stream: *mut c_void,
}

/// `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` discriminant.
pub type D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = u32;
/// Root signature subobject (`*mut c_void`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    0;
/// Vertex shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 1;
/// Pixel shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 2;
/// Domain shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 3;
/// Hull shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 4;
/// Geometry shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 5;
/// Compute shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 6;
/// Stream output descriptor subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    7;
/// Blend state subobject (`D3D12_BLEND_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 8;
/// Sample mask subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 9;
/// Rasterizer state subobject (`D3D12_RASTERIZER_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 10;
/// Depth-stencil state subobject (`D3D12_DEPTH_STENCIL_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    11;
/// Input layout descriptor subobject (`D3D12_INPUT_LAYOUT_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    12;
/// Index-buffer strip-cut value subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 13;
/// Primitive topology type subobject (`D3D12_PRIMITIVE_TOPOLOGY_TYPE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 14;
/// Render-target format array subobject (`D3D12_RT_FORMAT_ARRAY`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 15;
/// Depth-stencil format subobject (`DXGI_FORMAT`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 16;
/// Multisample descriptor subobject (`DXGI_SAMPLE_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 17;
/// Node mask subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 18;
/// Cached PSO blob subobject (`D3D12_CACHED_PIPELINE_STATE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 19;
/// Pipeline state flags subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 20;
/// Depth-stencil state v1 subobject (`D3D12_DEPTH_STENCIL_DESC1`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    21;
/// View instancing descriptor subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    22;
/// Amplification shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
///
/// Note: value `23` is intentionally unassigned/reserved in the public D3D12 enum.
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 24;
/// Mesh shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 25;
/// Depth-stencil state v2 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    26;
/// Rasterizer state v1 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 27;
/// Rasterizer state v2 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 28;
/// Serialized root signature subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 29;
/// Exclusive upper bound for valid `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` discriminants (`30`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 30;

/// `D3D12_RT_FORMAT_ARRAY` (36 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RT_FORMAT_ARRAY {
    /// Array of up to 8 render target formats.
    pub rt_formats: [DXGI_FORMAT; 8],
    /// Number of valid entries in `rt_formats` (`0..=8`).
    pub num_render_targets: u32,
}

/// `D3D12_CACHED_PIPELINE_STATE` (16 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_CACHED_PIPELINE_STATE {
    /// Pointer to cached pipeline blob bytes (ignored during creation).
    pub p_cached_blob: *const c_void,
    /// Size of `p_cached_blob` in bytes.
    pub cached_blob_size_in_bytes: usize,
}

impl Default for D3D12_CACHED_PIPELINE_STATE {
    fn default() -> Self {
        Self {
            p_cached_blob: std::ptr::null(),
            cached_blob_size_in_bytes: 0,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC1` (56 bytes, align 4).
///
/// The first 52 bytes match [`D3D12_DEPTH_STENCIL_DESC`] field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCIL_DESC1 {
    /// Depth test enable.
    pub depth_enable: i32,
    /// Depth write mask (`0` = Zero, `1` = All).
    pub depth_write_mask: u32,
    /// Depth comparison func.
    pub depth_func: u32,
    /// Stencil test enable.
    pub stencil_enable: i32,
    /// Stencil read mask.
    pub stencil_read_mask: u8,
    /// Stencil write mask.
    pub stencil_write_mask: u8,
    /// Front face stencil op.
    pub front_face: D3D12_DEPTH_STENCILOP_DESC,
    /// Back face stencil op.
    pub back_face: D3D12_DEPTH_STENCILOP_DESC,
    /// Depth bounds test enable (`0` = disabled; non-zero unsupported).
    pub depth_bounds_test_enable: i32,
}

impl Default for D3D12_DEPTH_STENCIL_DESC1 {
    fn default() -> Self {
        let base = D3D12_DEPTH_STENCIL_DESC::default();
        Self {
            depth_enable: base.depth_enable,
            depth_write_mask: base.depth_write_mask,
            depth_func: base.depth_func,
            stencil_enable: base.stencil_enable,
            stencil_read_mask: base.stencil_read_mask,
            stencil_write_mask: base.stencil_write_mask,
            front_face: base.front_face,
            back_face: base.back_face,
            depth_bounds_test_enable: 0,
        }
    }
}

impl D3D12_DEPTH_STENCIL_DESC1 {
    /// Lower this descriptor to its matching 52-byte [`D3D12_DEPTH_STENCIL_DESC`] prefix.
    #[must_use]
    pub const fn prefix(&self) -> D3D12_DEPTH_STENCIL_DESC {
        D3D12_DEPTH_STENCIL_DESC {
            depth_enable: self.depth_enable,
            depth_write_mask: self.depth_write_mask,
            depth_func: self.depth_func,
            stencil_enable: self.stencil_enable,
            stencil_read_mask: self.stencil_read_mask,
            stencil_write_mask: self.stencil_write_mask,
            front_face: self.front_face,
            back_face: self.back_face,
        }
    }
}

// Compile-time Win64 ABI layout guards for pipeline state stream subobjects.
const _: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<D3D12_PIPELINE_STATE_STREAM_DESC>() == 16);
    assert!(align_of::<D3D12_PIPELINE_STATE_STREAM_DESC>() == 8);
    assert!(size_of::<D3D12_RT_FORMAT_ARRAY>() == 36);
    assert!(align_of::<D3D12_RT_FORMAT_ARRAY>() == 4);
    assert!(size_of::<D3D12_CACHED_PIPELINE_STATE>() == 16);
    assert!(align_of::<D3D12_CACHED_PIPELINE_STATE>() == 8);
    assert!(size_of::<D3D12_DEPTH_STENCIL_DESC>() == 52);
    assert!(align_of::<D3D12_DEPTH_STENCIL_DESC>() == 4);
    assert!(size_of::<D3D12_DEPTH_STENCIL_DESC1>() == 56);
    assert!(align_of::<D3D12_DEPTH_STENCIL_DESC1>() == 4);
    assert!(size_of::<D3D12_BLEND_DESC>() == 328);
    assert!(align_of::<D3D12_BLEND_DESC>() == 4);
    assert!(size_of::<D3D12_RENDER_TARGET_BLEND_DESC>() == 40);
    assert!(align_of::<D3D12_RENDER_TARGET_BLEND_DESC>() == 4);
    assert!(size_of::<D3D12_RASTERIZER_DESC>() == 44);
    assert!(align_of::<D3D12_RASTERIZER_DESC>() == 4);
    assert!(size_of::<D3D12_SHADER_BYTECODE>() == 16);
    assert!(align_of::<D3D12_SHADER_BYTECODE>() == 8);
    assert!(size_of::<D3D12_INPUT_LAYOUT_DESC>() == 16);
    assert!(align_of::<D3D12_INPUT_LAYOUT_DESC>() == 8);
    assert!(size_of::<DXGI_SAMPLE_DESC>() == 8);
    assert!(align_of::<DXGI_SAMPLE_DESC>() == 4);
};

// ============================================================================
// Command signatures (`ID3D12CommandSignature`) & query heaps (`ID3D12QueryHeap`)
// ============================================================================

/// Indirect argument kind (`D3D12_INDIRECT_ARGUMENT_TYPE`).
pub type D3D12_INDIRECT_ARGUMENT_TYPE = u32;

/// Indirect `DrawInstanced` arguments (`D3D12_DRAW_ARGUMENTS`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: D3D12_INDIRECT_ARGUMENT_TYPE = 0;
/// Indirect `DrawIndexedInstanced` arguments (`D3D12_DRAW_INDEXED_ARGUMENTS`, 20 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: D3D12_INDIRECT_ARGUMENT_TYPE = 1;
/// Indirect `Dispatch` arguments (`D3D12_DISPATCH_ARGUMENTS`, 12 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: D3D12_INDIRECT_ARGUMENT_TYPE = 2;
/// Indirect `IASetVertexBuffers` view (`D3D12_VERTEX_BUFFER_VIEW`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 3;
/// Indirect `IASetIndexBuffer` view (`D3D12_INDEX_BUFFER_VIEW`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 4;
/// Indirect root 32-bit constants.
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: D3D12_INDIRECT_ARGUMENT_TYPE = 5;
/// Indirect root CBV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 6;
/// Indirect root SRV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 7;
/// Indirect root UAV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 8;
/// Indirect `DispatchRays` arguments (`D3D12_DISPATCH_RAYS_DESC`, 104 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: D3D12_INDIRECT_ARGUMENT_TYPE = 9;
/// Indirect `DispatchMesh` arguments (`D3D12_DISPATCH_MESH_ARGUMENTS`, 12 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: D3D12_INDIRECT_ARGUMENT_TYPE = 10;
/// Indirect incrementing root constant (0 bytes in indirect argument buffer).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT: D3D12_INDIRECT_ARGUMENT_TYPE = 11;
/// Nyxia-owned Xbox device extended indirect action discriminant (`0x69` / `105`).
///
/// Only accepted on [`crate::device::DeviceOrigin::Xbox`] devices as a terminal 12-byte indirect
/// action; Windows-origin devices reject it with `E_INVALIDARG`. No official Xbox enum name is
/// claimed.
pub const D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105: D3D12_INDIRECT_ARGUMENT_TYPE = 0x69;

/// Vertex buffer payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER {
    /// Input assembler slot index.
    pub slot: u32,
}

/// Root constant payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_CONSTANT {
    /// Root parameter index.
    pub root_parameter_index: u32,
    /// Destination offset in 32-bit values.
    pub dest_offset_in_32bit_values: u32,
    /// Number of 32-bit values to set.
    pub num_32bit_values_to_set: u32,
}

/// Root descriptor payload (CBV/SRV/UAV) for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
    /// Root parameter index.
    pub root_parameter_index: u32,
}

/// Incrementing root constant payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
    /// Root parameter index.
    pub root_parameter_index: u32,
    /// Destination offset in 32-bit values.
    pub dest_offset_in_32bit_values: u32,
}

/// Union payload of [`D3D12_INDIRECT_ARGUMENT_DESC`] (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_INDIRECT_ARGUMENT_UNION {
    /// `VertexBuffer`.
    pub vertex_buffer: D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER,
    /// `Constant`.
    pub constant: D3D12_INDIRECT_ARGUMENT_CONSTANT,
    /// `ConstantBufferView`.
    pub constant_buffer_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `ShaderResourceView`.
    pub shader_resource_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `UnorderedAccessView`.
    pub unordered_access_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `IncrementingConstant`.
    pub incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT,
}

impl Default for D3D12_INDIRECT_ARGUMENT_UNION {
    fn default() -> Self {
        Self {
            constant: D3D12_INDIRECT_ARGUMENT_CONSTANT::default(),
        }
    }
}

/// Indirect argument descriptor (`D3D12_INDIRECT_ARGUMENT_DESC`, 16 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_INDIRECT_ARGUMENT_DESC {
    /// Argument kind (`D3D12_INDIRECT_ARGUMENT_TYPE`).
    pub ty: D3D12_INDIRECT_ARGUMENT_TYPE,
    /// Type-specific payload union.
    pub data: D3D12_INDIRECT_ARGUMENT_UNION,
}

impl Default for D3D12_INDIRECT_ARGUMENT_DESC {
    fn default() -> Self {
        Self {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        }
    }
}

/// Command signature descriptor (`D3D12_COMMAND_SIGNATURE_DESC`, 24 bytes, align 8 on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_COMMAND_SIGNATURE_DESC {
    /// Stride in bytes between consecutive command entries in the indirect argument buffer.
    pub byte_stride: u32,
    /// Number of entries in `p_argument_descs`.
    pub num_argument_descs: u32,
    /// Pointer to `num_argument_descs` [`D3D12_INDIRECT_ARGUMENT_DESC`] entries.
    pub p_argument_descs: *const D3D12_INDIRECT_ARGUMENT_DESC,
    /// Node mask (0 or 1 for single-GPU operation).
    pub node_mask: u32,
}

impl Default for D3D12_COMMAND_SIGNATURE_DESC {
    fn default() -> Self {
        Self {
            byte_stride: 0,
            num_argument_descs: 0,
            p_argument_descs: std::ptr::null(),
            node_mask: 0,
        }
    }
}

/// Query heap kind (`D3D12_QUERY_HEAP_TYPE`).
pub type D3D12_QUERY_HEAP_TYPE = u32;

/// Occlusion / binary occlusion query heap.
pub const D3D12_QUERY_HEAP_TYPE_OCCLUSION: D3D12_QUERY_HEAP_TYPE = 0;
/// Timestamp query heap.
pub const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: D3D12_QUERY_HEAP_TYPE = 1;
/// Pipeline statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS: D3D12_QUERY_HEAP_TYPE = 2;
/// Stream-output statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_SO_STATISTICS: D3D12_QUERY_HEAP_TYPE = 3;
/// Video decode statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS: D3D12_QUERY_HEAP_TYPE = 4;
/// Copy-queue timestamp query heap.
pub const D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP: D3D12_QUERY_HEAP_TYPE = 5;
/// Pipeline statistics v1 query heap (`6` is unassigned in `d3d12.h`).
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1: D3D12_QUERY_HEAP_TYPE = 7;

/// Query heap descriptor (`D3D12_QUERY_HEAP_DESC`, 12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_QUERY_HEAP_DESC {
    /// Query heap kind (`D3D12_QUERY_HEAP_TYPE`).
    pub ty: D3D12_QUERY_HEAP_TYPE,
    /// Number of queries contained in the heap.
    pub count: u32,
    /// Node mask (0 or 1 for single-GPU operation).
    pub node_mask: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<D3D12_INDIRECT_ARGUMENT_UNION>() == 12);
    assert!(align_of::<D3D12_INDIRECT_ARGUMENT_UNION>() == 4);
    assert!(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>() == 16);
    assert!(align_of::<D3D12_INDIRECT_ARGUMENT_DESC>() == 4);
    assert!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, ty) == 0);
    assert!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, data) == 4);
    assert!(size_of::<D3D12_COMMAND_SIGNATURE_DESC>() == 24);
    assert!(align_of::<D3D12_COMMAND_SIGNATURE_DESC>() == 8);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, byte_stride) == 0);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, num_argument_descs) == 4);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, p_argument_descs) == 8);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, node_mask) == 16);
    assert!(size_of::<D3D12_QUERY_HEAP_DESC>() == 12);
    assert!(align_of::<D3D12_QUERY_HEAP_DESC>() == 4);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, ty) == 0);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, count) == 4);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, node_mask) == 8);
};

#[cfg(test)]
mod tests {
    use super::*;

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
}
