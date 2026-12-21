use gantry_host_api::command::IndexFormat;
use gantry_host_api::pipeline::VertexFormat;
use gantry_host_api::resource::Format;

use super::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAGS,
};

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
