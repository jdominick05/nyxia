//! Format classification, patch coordinates, pixel statistics decoders, and PNG conversion
//! for the opt-in native GPU frame inspector.

use gantry_host_api::command::{Extent3, Offset3};
use gantry_host_api::resource::{Format, TextureAspect};

/// Default edge length of sampled diagnostic patches in texels.
pub(crate) const PATCH_SIZE: u32 = 16;

/// Broad pixel interpretation used by stats decoders and PNG export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FormatClass {
    /// Unorm/snorm/sRGB formats that decode into normalized `f32` channels.
    Ldr,
    /// Float formats (including shared-exponent RGB9E5) that decode into `f32` channels.
    HdrFloat,
    /// Raw unsigned/signed integer formats, decoded exactly as `i64` (never through `f32`).
    Integer,
    /// Single-aspect depth plane copies.
    Depth,
}

/// Complete readback metadata for an inspectable format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InspectFormatSpec {
    pub(crate) class: FormatClass,
    pub(crate) aspect: TextureAspect,
    pub(crate) bytes_per_texel: u32,
    /// Number of meaningful channels a shader read returns (`1..=4`; depth reports `1`).
    ///
    /// `A8Unorm` reports `4`: its only stored channel is alpha, so the decoded texel is
    /// `(0, 0, 0, a)` and every channel must take part in stats.
    pub(crate) channel_count: u8,
}

const fn color_spec(
    class: FormatClass,
    bytes_per_texel: u32,
    channel_count: u8,
) -> InspectFormatSpec {
    InspectFormatSpec {
        class,
        aspect: TextureAspect::Color,
        bytes_per_texel,
        channel_count,
    }
}

const fn depth_spec(bytes_per_texel: u32) -> InspectFormatSpec {
    InspectFormatSpec {
        class: FormatClass::Depth,
        aspect: TextureAspect::Depth,
        bytes_per_texel,
        channel_count: 1,
    }
}

/// Return the inspectable format spec (`class`, `aspect`, `bytes_per_texel`, `channel_count`) or
/// `None` for block-compressed and unknown formats, which the v1 decoder cannot read back.
#[must_use]
pub(crate) const fn inspect_format_spec(format: Format) -> Option<InspectFormatSpec> {
    use FormatClass::{HdrFloat, Integer, Ldr};
    match format {
        // Normalized (LDR) formats.
        Format::R8Unorm | Format::R8Snorm => Some(color_spec(Ldr, 1, 1)),
        Format::A8Unorm => Some(color_spec(Ldr, 1, 4)),
        Format::R8G8Unorm | Format::R8G8Snorm => Some(color_spec(Ldr, 2, 2)),
        Format::R16Unorm | Format::R16Snorm => Some(color_spec(Ldr, 2, 1)),
        Format::B5G6R5Unorm => Some(color_spec(Ldr, 2, 3)),
        Format::B5G5R5A1Unorm => Some(color_spec(Ldr, 2, 4)),
        Format::R16G16Unorm | Format::R16G16Snorm => Some(color_spec(Ldr, 4, 2)),
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8UnormSrgb
        | Format::R8G8B8A8Snorm
        | Format::B8G8R8A8Unorm
        | Format::B8G8R8A8UnormSrgb
        | Format::R10G10B10A2Unorm => Some(color_spec(Ldr, 4, 4)),
        Format::R16G16B16A16Unorm | Format::R16G16B16A16Snorm => Some(color_spec(Ldr, 8, 4)),
        // Float formats.
        Format::R16Float => Some(color_spec(HdrFloat, 2, 1)),
        Format::R32Float => Some(color_spec(HdrFloat, 4, 1)),
        Format::R16G16Float => Some(color_spec(HdrFloat, 4, 2)),
        Format::R32G32Float => Some(color_spec(HdrFloat, 8, 2)),
        Format::R11G11B10Float | Format::R9G9B9E5Ufloat => Some(color_spec(HdrFloat, 4, 3)),
        Format::R32G32B32Float => Some(color_spec(HdrFloat, 12, 3)),
        Format::R16G16B16A16Float => Some(color_spec(HdrFloat, 8, 4)),
        Format::R32G32B32A32Float => Some(color_spec(HdrFloat, 16, 4)),
        // Raw integer formats.
        Format::R8Uint | Format::R8Sint => Some(color_spec(Integer, 1, 1)),
        Format::R8G8Uint | Format::R8G8Sint => Some(color_spec(Integer, 2, 2)),
        Format::R16Uint | Format::R16Sint => Some(color_spec(Integer, 2, 1)),
        Format::R16G16Uint | Format::R16G16Sint => Some(color_spec(Integer, 4, 2)),
        Format::R32Uint | Format::R32Sint => Some(color_spec(Integer, 4, 1)),
        Format::R8G8B8A8Uint | Format::R8G8B8A8Sint | Format::R10G10B10A2Uint => {
            Some(color_spec(Integer, 4, 4))
        }
        Format::R16G16B16A16Uint | Format::R16G16B16A16Sint => Some(color_spec(Integer, 8, 4)),
        Format::R32G32Uint | Format::R32G32Sint => Some(color_spec(Integer, 8, 2)),
        Format::R32G32B32A32Uint | Format::R32G32B32A32Sint => Some(color_spec(Integer, 16, 4)),
        // Depth formats (single-aspect depth plane copy).
        Format::D32Float | Format::D32FloatS8Uint | Format::D24UnormS8Uint => Some(depth_spec(4)),
        Format::D16Unorm => Some(depth_spec(2)),
        // Block-compressed formats keep their exact token but cannot be read back or decoded.
        Format::Bc1Unorm
        | Format::Bc1UnormSrgb
        | Format::Bc2Unorm
        | Format::Bc2UnormSrgb
        | Format::Bc3Unorm
        | Format::Bc3UnormSrgb
        | Format::Bc4Unorm
        | Format::Bc4Snorm
        | Format::Bc5Unorm
        | Format::Bc5Snorm
        | Format::Bc6hUfloat
        | Format::Bc6hSfloat
        | Format::Bc7Unorm
        | Format::Bc7UnormSrgb => None,
        // `Format` is `#[non_exhaustive]`; formats added by a future Gantry pin are unsupported
        // until they are classified here and named in `crate::format_name`.
        _ => None,
    }
}

/// Stable short format token for JSON output and filenames (shared with descriptor traces).
#[must_use]
pub(crate) const fn format_token(format: Format) -> &'static str {
    crate::format_name::format_name(format)
}

/// One clamped rectangular patch to sample from a 2D texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PatchRegion {
    pub(crate) name: &'static str,
    pub(crate) offset: Offset3,
    pub(crate) extent: Extent3,
}

/// Clamp a `PATCH_SIZE x PATCH_SIZE` patch centered on `(anchor_x, anchor_y)` into `width x height`.
#[must_use]
pub(crate) const fn clamp_patch_region(
    name: &'static str,
    width: u32,
    height: u32,
    anchor_x: u32,
    anchor_y: u32,
) -> PatchRegion {
    let pw = if width < PATCH_SIZE {
        width
    } else {
        PATCH_SIZE
    };
    let ph = if height < PATCH_SIZE {
        height
    } else {
        PATCH_SIZE
    };
    let max_x = width.saturating_sub(pw);
    let max_y = height.saturating_sub(ph);
    let ox_raw = anchor_x.saturating_sub(pw / 2);
    let oy_raw = anchor_y.saturating_sub(ph / 2);
    let ox = if ox_raw > max_x { max_x } else { ox_raw };
    let oy = if oy_raw > max_y { max_y } else { oy_raw };
    PatchRegion {
        name,
        offset: Offset3::new(ox, oy, 0),
        extent: Extent3::new(pw, ph, 1),
    }
}

/// Build the 4 canonical diagnostic sample patches for a `width x height` target:
/// center `(w/2, h/2)`, intermediate `(w/3, h/2)`, outer top `(w/2, h/10)`, outer left `(w/10, h/2)`.
#[must_use]
pub(crate) const fn sample_patch_regions(width: u32, height: u32) -> [PatchRegion; 4] {
    [
        clamp_patch_region("center", width, height, width / 2, height / 2),
        clamp_patch_region("intermediate", width, height, width / 3, height / 2),
        clamp_patch_region("outer_top", width, height, width / 2, height / 10),
        clamp_patch_region("outer_left", width, height, width / 10, height / 2),
    ]
}

/// Exact IEEE-754 binary16 -> binary32 conversion (normals, subnormals, +/-0, +/-Inf, NaN).
#[must_use]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = u32::from(mant);
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (u32::from(mant) << 13))
    } else {
        let f_exp = ((i32::from(exp) - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (u32::from(mant) << 13))
    }
}

/// Decode an unsigned mini-float with 5-bit exponent and `mant_bits` mantissa bits (6 for R/G, 5 for B).
#[must_use]
pub(crate) fn unsigned_float_to_f32(raw: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u32 << mant_bits) - 1;
    let exp = (raw >> mant_bits) & 0x1F;
    let mant = raw & mant_mask;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        // Subnormal: mant * 2^(-(14 + mant_bits)).
        let scale = 2.0_f32.powi(-(14 + mant_bits as i32));
        (mant as f32) * scale
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::from_bits(0x7FC0_0000 | (mant << (23 - mant_bits)))
        }
    } else {
        let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
        f32::from_bits(f_exp | (mant << (23 - mant_bits)))
    }
}

/// Decode a packed `R11G11B10Float` texel word into `(r, g, b, 1.0)`.
#[must_use]
pub(crate) fn decode_r11g11b10_float(word: u32) -> [f32; 4] {
    let r = unsigned_float_to_f32(word & 0x07FF, 6);
    let g = unsigned_float_to_f32((word >> 11) & 0x07FF, 6);
    let b = unsigned_float_to_f32((word >> 22) & 0x03FF, 5);
    [r, g, b, 1.0]
}

#[inline]
fn rd_u16(px: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([px[off], px[off + 1]])
}

#[inline]
fn rd_u32(px: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([px[off], px[off + 1], px[off + 2], px[off + 3]])
}

#[inline]
fn unorm8(v: u8) -> f32 {
    f32::from(v) / 255.0
}

#[inline]
fn unorm16(v: u16) -> f32 {
    f32::from(v) / 65_535.0
}

/// Vulkan/D3D signed-normalized conversion: `max(c / 127, -1)`.
#[inline]
fn snorm8(v: u8) -> f32 {
    (f32::from(v as i8) / 127.0).max(-1.0)
}

/// Vulkan/D3D signed-normalized conversion: `max(c / 32767, -1)`.
#[inline]
fn snorm16(v: u16) -> f32 {
    (f32::from(v as i16) / 32_767.0).max(-1.0)
}

/// Decode a packed `R9G9B9E5Ufloat` (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`) texel word into
/// `(r, g, b, 1.0)`.
///
/// Per the Vulkan shared-exponent rules the word holds red in bits 0..9, green in bits 9..18,
/// blue in bits 18..27 and the shared biased exponent `E` in bits 27..32. Each channel is
/// `mantissa * 2^(E - 15 - 9)` (exponent bias 15, 9 mantissa bits, no implicit leading one), so
/// `E == 0` is the linear range `mantissa * 2^-24` (including exact zero) and `E == 31` is the
/// finite `mantissa * 2^7`. Unlike IEEE-754 minifloats this format has no infinity or NaN, and it
/// cannot reuse [`unsigned_float_to_f32`], which assumes a per-channel exponent.
#[must_use]
pub(crate) fn decode_r9g9b9e5_word(word: u32) -> [f32; 4] {
    let exp = (word >> 27) as i32;
    // Exact power of two `2^(exp - 24)`; the biased f32 exponent stays within 103..=134.
    let scale = f32::from_bits(((exp - 24 + 127) as u32) << 23);
    [
        (word & 0x1FF) as f32 * scale,
        ((word >> 9) & 0x1FF) as f32 * scale,
        ((word >> 18) & 0x1FF) as f32 * scale,
        1.0,
    ]
}

/// Decode a single uncompressed integer texel into exact per-channel `i64` values.
///
/// Missing channels are `0`. Signed formats sign-extend; `R10G10B10A2Uint` unpacks red from
/// bits 0..10, green 10..20, blue 20..30 and alpha 30..32.
#[must_use]
pub(crate) fn decode_integer_texel(format: Format, px: &[u8]) -> [i64; 4] {
    let u8c = |i: usize| i64::from(px[i]);
    let i8c = |i: usize| i64::from(px[i] as i8);
    let u16c = |i: usize| i64::from(rd_u16(px, i * 2));
    let i16c = |i: usize| i64::from(rd_u16(px, i * 2) as i16);
    let u32c = |i: usize| i64::from(rd_u32(px, i * 4));
    let i32c = |i: usize| i64::from(rd_u32(px, i * 4) as i32);
    match format {
        Format::R8Uint => [u8c(0), 0, 0, 0],
        Format::R8Sint => [i8c(0), 0, 0, 0],
        Format::R8G8Uint => [u8c(0), u8c(1), 0, 0],
        Format::R8G8Sint => [i8c(0), i8c(1), 0, 0],
        Format::R8G8B8A8Uint => [u8c(0), u8c(1), u8c(2), u8c(3)],
        Format::R8G8B8A8Sint => [i8c(0), i8c(1), i8c(2), i8c(3)],
        Format::R16Uint => [u16c(0), 0, 0, 0],
        Format::R16Sint => [i16c(0), 0, 0, 0],
        Format::R16G16Uint => [u16c(0), u16c(1), 0, 0],
        Format::R16G16Sint => [i16c(0), i16c(1), 0, 0],
        Format::R16G16B16A16Uint => [u16c(0), u16c(1), u16c(2), u16c(3)],
        Format::R16G16B16A16Sint => [i16c(0), i16c(1), i16c(2), i16c(3)],
        Format::R32Uint => [u32c(0), 0, 0, 0],
        Format::R32Sint => [i32c(0), 0, 0, 0],
        Format::R32G32Uint => [u32c(0), u32c(1), 0, 0],
        Format::R32G32Sint => [i32c(0), i32c(1), 0, 0],
        Format::R32G32B32A32Uint => [u32c(0), u32c(1), u32c(2), u32c(3)],
        Format::R32G32B32A32Sint => [i32c(0), i32c(1), i32c(2), i32c(3)],
        Format::R10G10B10A2Uint => {
            let w = rd_u32(px, 0);
            [
                i64::from(w & 0x3FF),
                i64::from((w >> 10) & 0x3FF),
                i64::from((w >> 20) & 0x3FF),
                i64::from(w >> 30),
            ]
        }
        _ => [0; 4],
    }
}

/// Decode a single uncompressed color/HDR texel into normalized RGBA floats.
#[must_use]
pub(crate) fn decode_color_texel(format: Format, px: &[u8]) -> [f32; 4] {
    match format {
        Format::R8G8B8A8Unorm | Format::R8G8B8A8UnormSrgb => [
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
            f32::from(px[3]) / 255.0,
        ],
        Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => [
            f32::from(px[2]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[0]) / 255.0,
            f32::from(px[3]) / 255.0,
        ],
        Format::R10G10B10A2Unorm => {
            let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            let r = (word & 0x3FF) as f32 / 1023.0;
            let g = ((word >> 10) & 0x3FF) as f32 / 1023.0;
            let b = ((word >> 20) & 0x3FF) as f32 / 1023.0;
            let a = ((word >> 30) & 0x3) as f32 / 3.0;
            [r, g, b, a]
        }
        Format::R16G16B16A16Float => [
            f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
            f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
            f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
            f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
        ],
        Format::R11G11B10Float => {
            decode_r11g11b10_float(u32::from_le_bytes([px[0], px[1], px[2], px[3]]))
        }
        Format::R32G32B32A32Float => [
            f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
            f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
            f32::from_le_bytes([px[8], px[9], px[10], px[11]]),
            f32::from_le_bytes([px[12], px[13], px[14], px[15]]),
        ],
        Format::R16G16Float => [
            f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
            f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
            0.0,
            1.0,
        ],
        Format::R16Float => [
            f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
            0.0,
            0.0,
            1.0,
        ],
        Format::R32Float => [
            f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
            0.0,
            0.0,
            1.0,
        ],
        Format::R32G32Float => [
            f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
            f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
            0.0,
            1.0,
        ],
        Format::R32G32B32Float => [
            f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
            f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
            f32::from_le_bytes([px[8], px[9], px[10], px[11]]),
            1.0,
        ],
        Format::R9G9B9E5Ufloat => {
            decode_r9g9b9e5_word(u32::from_le_bytes([px[0], px[1], px[2], px[3]]))
        }
        Format::R8Unorm => [unorm8(px[0]), 0.0, 0.0, 1.0],
        Format::R8Snorm => [snorm8(px[0]), 0.0, 0.0, 1.0],
        Format::A8Unorm => [0.0, 0.0, 0.0, unorm8(px[0])],
        Format::R8G8Unorm => [unorm8(px[0]), unorm8(px[1]), 0.0, 1.0],
        Format::R8G8Snorm => [snorm8(px[0]), snorm8(px[1]), 0.0, 1.0],
        Format::R8G8B8A8Snorm => [snorm8(px[0]), snorm8(px[1]), snorm8(px[2]), snorm8(px[3])],
        Format::R16Unorm => [unorm16(rd_u16(px, 0)), 0.0, 0.0, 1.0],
        Format::R16Snorm => [snorm16(rd_u16(px, 0)), 0.0, 0.0, 1.0],
        Format::R16G16Unorm => [unorm16(rd_u16(px, 0)), unorm16(rd_u16(px, 2)), 0.0, 1.0],
        Format::R16G16Snorm => [snorm16(rd_u16(px, 0)), snorm16(rd_u16(px, 2)), 0.0, 1.0],
        Format::R16G16B16A16Unorm => [
            unorm16(rd_u16(px, 0)),
            unorm16(rd_u16(px, 2)),
            unorm16(rd_u16(px, 4)),
            unorm16(rd_u16(px, 6)),
        ],
        Format::R16G16B16A16Snorm => [
            snorm16(rd_u16(px, 0)),
            snorm16(rd_u16(px, 2)),
            snorm16(rd_u16(px, 4)),
            snorm16(rd_u16(px, 6)),
        ],
        // Little-endian `u16`: blue in bits 0..5, green in bits 5..11, red in bits 11..16.
        Format::B5G6R5Unorm => {
            let w = u32::from(rd_u16(px, 0));
            [
                (w >> 11) as f32 / 31.0,
                ((w >> 5) & 0x3F) as f32 / 63.0,
                (w & 0x1F) as f32 / 31.0,
                1.0,
            ]
        }
        // Little-endian `u16`: blue 0..5, green 5..10, red 10..15, alpha bit 15.
        Format::B5G5R5A1Unorm => {
            let w = u32::from(rd_u16(px, 0));
            [
                ((w >> 10) & 0x1F) as f32 / 31.0,
                ((w >> 5) & 0x1F) as f32 / 31.0,
                (w & 0x1F) as f32 / 31.0,
                (w >> 15) as f32,
            ]
        }
        _ => [0.0, 0.0, 0.0, 0.0],
    }
}

/// Decode a single depth-plane texel into `f32`.
#[must_use]
pub(crate) fn decode_depth_texel(format: Format, px: &[u8]) -> f32 {
    match format {
        Format::D32Float | Format::D32FloatS8Uint => {
            f32::from_le_bytes([px[0], px[1], px[2], px[3]])
        }
        Format::D16Unorm => f32::from(u16::from_le_bytes([px[0], px[1]])) / 65_535.0,
        Format::D24UnormS8Uint => {
            // Per Vulkan 1.3 ("Copying Data Between Buffers and Images"):
            // `vkCmdCopyImageToBuffer` with `VK_IMAGE_ASPECT_DEPTH_BIT` on
            // `VK_FORMAT_D24_UNORM_S8_UINT` stores the 24-bit depth plane in bits
            // 0..23 (least significant 24 bits) of each 32-bit word, with bits
            // 24..31 undefined. Do not shift right by 8.
            let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]) & 0x00FF_FFFF;
            word as f32 / 16_777_215.0
        }
        _ => 0.0,
    }
}

/// Decoded color/HDR statistics over a sampled region.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ColorStats {
    pub(crate) pixel_count: u64,
    pub(crate) min: [f32; 4],
    pub(crate) max: [f32; 4],
    pub(crate) mean: [f32; 4],
    pub(crate) center_px: [f32; 4],
    pub(crate) nonzero_pct: f64,
    pub(crate) nan_count: u64,
    pub(crate) inf_count: u64,
}

/// Decoded depth statistics over a sampled region (covers both reverse-Z and standard-Z).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DepthStats {
    pub(crate) pixel_count: u64,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
    pub(crate) center_depth: f32,
    pub(crate) non_clear_vs_0_pct: f64,
    pub(crate) non_clear_vs_1_pct: f64,
    pub(crate) nan_count: u64,
    pub(crate) inf_count: u64,
}

/// Exact integer statistics over a sampled region.
///
/// Raw integer texels are never coerced into `f32` (`R32Uint` values above `2^24` would lose
/// exactness): `min`, `max` and `center_px` are exact `i64`, and `mean` accumulates in `i128`.
/// Channels the format does not have read as `0`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct IntegerStats {
    pub(crate) pixel_count: u64,
    pub(crate) min: [i64; 4],
    pub(crate) max: [i64; 4],
    pub(crate) mean: [f64; 4],
    pub(crate) center_px: [i64; 4],
    /// Pixels where any channel is non-zero.
    pub(crate) nonzero_count: u64,
    pub(crate) nonzero_pct: f64,
}

impl IntegerStats {
    /// Largest observed magnitude per channel (`max(|min|, |max|)`).
    #[must_use]
    pub(crate) fn max_abs(&self) -> [u64; 4] {
        let mut out = [0u64; 4];
        for (c, slot) in out.iter_mut().enumerate() {
            *slot = self.min[c].unsigned_abs().max(self.max[c].unsigned_abs());
        }
        out
    }
}

/// Decoded patch statistics discriminated by format class.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DecodedStats {
    Color(ColorStats),
    Depth(DepthStats),
    Integer(IntegerStats),
}

/// Decode statistics for a `width x height` row-pitch-aligned staging buffer.
pub(crate) fn decode_region_stats(
    raw: &[u8],
    width: u32,
    height: u32,
    row_pitch: usize,
    format: Format,
) -> Result<DecodedStats, &'static str> {
    let spec = inspect_format_spec(format).ok_or("unsupported_format")?;
    let bpp = spec.bytes_per_texel as usize;
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Err("zero_dimensions");
    }
    let row_bytes = w.checked_mul(bpp).ok_or("row_overflow")?;
    if row_pitch < row_bytes {
        return Err("row_pitch_too_small");
    }
    let required = (h - 1)
        .checked_mul(row_pitch)
        .and_then(|s| s.checked_add(row_bytes))
        .ok_or("buffer_size_overflow")?;
    if raw.len() < required {
        return Err("short_readback_buffer");
    }

    let cx = w / 2;
    let cy = h / 2;
    let total = (w as u64).saturating_mul(h as u64);

    match spec.class {
        FormatClass::Ldr | FormatClass::HdrFloat => {
            let mut min = [f32::INFINITY; 4];
            let mut max = [f32::NEG_INFINITY; 4];
            let mut sum = [0.0f64; 4];
            let mut finite_count = [0u64; 4];
            let mut center_px = [0.0f32; 4];
            let mut nonzero = 0u64;
            let mut nan_count = 0u64;
            let mut inf_count = 0u64;
            let active_channels = usize::from(spec.channel_count);

            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let rgba = decode_color_texel(format, px);
                    if x == cx && y == cy {
                        center_px = rgba;
                    }
                    let mut is_nonzero = false;
                    for c in 0..4 {
                        let v = rgba[c];
                        if c < active_channels {
                            if v.is_nan() {
                                nan_count += 1;
                                is_nonzero = true;
                                continue;
                            }
                            if v.is_infinite() {
                                inf_count += 1;
                                is_nonzero = true;
                                continue;
                            }
                        }
                        if c < active_channels && v != 0.0 {
                            is_nonzero = true;
                        }
                        if v < min[c] {
                            min[c] = v;
                        }
                        if v > max[c] {
                            max[c] = v;
                        }
                        sum[c] += f64::from(v);
                        finite_count[c] += 1;
                    }
                    if is_nonzero {
                        nonzero += 1;
                    }
                }
            }

            let mut mean = [f32::NAN; 4];
            for c in 0..4 {
                if finite_count[c] > 0 {
                    mean[c] = (sum[c] / finite_count[c] as f64) as f32;
                } else {
                    min[c] = f32::NAN;
                    max[c] = f32::NAN;
                }
            }

            Ok(DecodedStats::Color(ColorStats {
                pixel_count: total,
                min,
                max,
                mean,
                center_px,
                nonzero_pct: if total > 0 {
                    (nonzero as f64 * 100.0) / total as f64
                } else {
                    0.0
                },
                nan_count,
                inf_count,
            }))
        }
        FormatClass::Integer => {
            let mut min = [i64::MAX; 4];
            let mut max = [i64::MIN; 4];
            let mut sum = [0i128; 4];
            let mut center_px = [0i64; 4];
            let mut nonzero = 0u64;
            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let v = decode_integer_texel(format, px);
                    if x == cx && y == cy {
                        center_px = v;
                    }
                    let mut is_nonzero = false;
                    for c in 0..4 {
                        min[c] = min[c].min(v[c]);
                        max[c] = max[c].max(v[c]);
                        sum[c] += i128::from(v[c]);
                        is_nonzero |= v[c] != 0;
                    }
                    if is_nonzero {
                        nonzero += 1;
                    }
                }
            }
            let mut mean = [0.0f64; 4];
            for c in 0..4 {
                mean[c] = sum[c] as f64 / total as f64;
            }
            Ok(DecodedStats::Integer(IntegerStats {
                pixel_count: total,
                min,
                max,
                mean,
                center_px,
                nonzero_count: nonzero,
                nonzero_pct: (nonzero as f64 * 100.0) / total as f64,
            }))
        }
        FormatClass::Depth => {
            let mut min_d = f32::INFINITY;
            let mut max_d = f32::NEG_INFINITY;
            let mut center_depth = 0.0f32;
            let mut non_clear_0 = 0u64;
            let mut non_clear_1 = 0u64;
            let mut nan_count = 0u64;
            let mut inf_count = 0u64;
            let mut finite_count = 0u64;
            const CLEAR_EPS: f32 = 1e-6;

            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let d = decode_depth_texel(format, px);
                    if x == cx && y == cy {
                        center_depth = d;
                    }
                    if d.is_nan() {
                        nan_count += 1;
                        non_clear_0 += 1;
                        non_clear_1 += 1;
                        continue;
                    }
                    if d.is_infinite() {
                        inf_count += 1;
                        non_clear_0 += 1;
                        non_clear_1 += 1;
                        continue;
                    }
                    finite_count += 1;
                    if d < min_d {
                        min_d = d;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                    if d.abs() > CLEAR_EPS {
                        non_clear_0 += 1;
                    }
                    if (d - 1.0).abs() > CLEAR_EPS {
                        non_clear_1 += 1;
                    }
                }
            }

            if finite_count == 0 {
                min_d = f32::NAN;
                max_d = f32::NAN;
            }

            Ok(DecodedStats::Depth(DepthStats {
                pixel_count: total,
                min_depth: min_d,
                max_depth: max_d,
                center_depth,
                non_clear_vs_0_pct: if total > 0 {
                    (non_clear_0 as f64 * 100.0) / total as f64
                } else {
                    0.0
                },
                non_clear_vs_1_pct: if total > 0 {
                    (non_clear_1 as f64 * 100.0) / total as f64
                } else {
                    0.0
                },
                nan_count,
                inf_count,
            }))
        }
    }
}

/// Aggregate multiple [`DepthStats`] patches into one combined summary.
#[must_use]
pub(crate) fn merge_depth_stats(patches: &[&DepthStats]) -> Option<DepthStats> {
    if patches.is_empty() {
        return None;
    }
    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;
    let mut total_pixels = 0u64;
    let mut non_clear_0_weighted = 0.0f64;
    let mut non_clear_1_weighted = 0.0f64;
    let mut nan_count = 0u64;
    let mut inf_count = 0u64;
    let center_depth = patches[0].center_depth;

    for s in patches {
        if s.min_depth.is_finite() && s.min_depth < min_depth {
            min_depth = s.min_depth;
        }
        if s.max_depth.is_finite() && s.max_depth > max_depth {
            max_depth = s.max_depth;
        }
        let n = s.pixel_count as f64;
        non_clear_0_weighted += s.non_clear_vs_0_pct * n;
        non_clear_1_weighted += s.non_clear_vs_1_pct * n;
        total_pixels = total_pixels.saturating_add(s.pixel_count);
        nan_count = nan_count.saturating_add(s.nan_count);
        inf_count = inf_count.saturating_add(s.inf_count);
    }

    if !min_depth.is_finite() {
        min_depth = f32::NAN;
    }
    if !max_depth.is_finite() {
        max_depth = f32::NAN;
    }

    Some(DepthStats {
        pixel_count: total_pixels,
        min_depth,
        max_depth,
        center_depth,
        non_clear_vs_0_pct: if total_pixels > 0 {
            non_clear_0_weighted / total_pixels as f64
        } else {
            0.0
        },
        non_clear_vs_1_pct: if total_pixels > 0 {
            non_clear_1_weighted / total_pixels as f64
        } else {
            0.0
        },
        nan_count,
        inf_count,
    })
}

/// Aggregate multiple [`IntegerStats`] patches into one combined summary.
#[must_use]
pub(crate) fn merge_integer_stats(patches: &[&IntegerStats]) -> Option<IntegerStats> {
    let first = patches.first()?;
    let mut min = [i64::MAX; 4];
    let mut max = [i64::MIN; 4];
    let mut weighted = [0.0f64; 4];
    let mut total = 0u64;
    let mut nonzero = 0u64;
    for s in patches {
        for c in 0..4 {
            min[c] = min[c].min(s.min[c]);
            max[c] = max[c].max(s.max[c]);
            weighted[c] += s.mean[c] * s.pixel_count as f64;
        }
        total = total.saturating_add(s.pixel_count);
        nonzero = nonzero.saturating_add(s.nonzero_count);
    }
    let mut mean = [0.0f64; 4];
    if total > 0 {
        for c in 0..4 {
            mean[c] = weighted[c] / total as f64;
        }
    }
    Some(IntegerStats {
        pixel_count: total,
        min,
        max,
        mean,
        center_px: first.center_px,
        nonzero_count: nonzero,
        nonzero_pct: if total > 0 {
            (nonzero as f64 * 100.0) / total as f64
        } else {
            0.0
        },
    })
}

/// Reinhard tonemap a linear HDR channel to `[0, 255]` sRGB-like byte for viewable PNG export.
#[inline]
fn tonemap_hdr_channel(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let mapped = if v.is_infinite() { 1.0 } else { v / (1.0 + v) };
    let srgb = mapped.powf(1.0 / 2.2);
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Smallest PNG byte value given to a non-zero integer texel so it never vanishes next to a huge
/// observed maximum (zero stays exactly black).
const INTEGER_PNG_NONZERO_FLOOR: f32 = 16.0;

/// Log-scale one integer magnitude against the observed per-channel maximum into a PNG byte.
///
/// `ln(1 + |v|) / ln(1 + max_abs)` keeps zero black and lifts any non-zero value to at least
/// [`INTEGER_PNG_NONZERO_FLOOR`]; the sign of signed formats is not visualized.
#[inline]
fn log_scale_integer_channel(v: i64, max_abs: u64) -> u8 {
    let mag = v.unsigned_abs();
    if mag == 0 || max_abs == 0 {
        return 0;
    }
    let norm = ((1.0 + mag as f64).ln() / (1.0 + max_abs as f64).ln()).clamp(0.0, 1.0) as f32;
    (INTEGER_PNG_NONZERO_FLOOR + norm * (255.0 - INTEGER_PNG_NONZERO_FLOOR))
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn unit_to_u8(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Convert a row-pitch-aligned readback buffer into tightly-packed RGBA8 bytes suitable for PNG export.
///
/// - 8-bit RGBA/BGRA and RGB10A2 LDR formats preserve colors directly (swapping BGRA -> RGBA and
///   expanding RGB10A2). Other unorm/snorm formats decode to normalized floats (negative snorm
///   clamps to 0); single-channel formats export as opaque grayscale, `A8Unorm` as its alpha in
///   grayscale, and all other generic formats with opaque alpha.
/// - HDR float formats apply Reinhard tonemapping with approximate gamma and opaque alpha.
/// - Integer formats log-scale each channel's magnitude against `integer_max_abs` (the observed
///   full-frame per-channel maximum; computed from `raw` when `None`): 1-channel formats become
///   grayscale, 2-channel formats map R/G, 3/4-channel formats map R/G/B, alpha is opaque.
/// - Depth formats normalize grayscale between finite `min_depth` and `max_depth`.
pub(crate) fn convert_raw_to_export_rgba8(
    raw: &[u8],
    width: u32,
    height: u32,
    row_pitch: usize,
    format: Format,
    depth_range: Option<(f32, f32)>,
    integer_max_abs: Option<[u64; 4]>,
) -> Result<Vec<u8>, &'static str> {
    let spec = inspect_format_spec(format).ok_or("unsupported_format")?;
    let bpp = spec.bytes_per_texel as usize;
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Err("zero_dimensions");
    }
    let row_bytes = w.checked_mul(bpp).ok_or("row_overflow")?;
    if row_pitch < row_bytes {
        return Err("row_pitch_too_small");
    }
    let required = (h - 1)
        .checked_mul(row_pitch)
        .and_then(|s| s.checked_add(row_bytes))
        .ok_or("buffer_size_overflow")?;
    if raw.len() < required {
        return Err("short_readback_buffer");
    }

    let out_len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(4))
        .ok_or("output_size_overflow")?;
    let mut out = Vec::with_capacity(out_len);

    match spec.class {
        FormatClass::Ldr => {
            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                match format {
                    Format::R8G8B8A8Unorm | Format::R8G8B8A8UnormSrgb => {
                        out.extend_from_slice(row);
                    }
                    Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
                        for px in row.as_chunks::<4>().0 {
                            out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                        }
                    }
                    Format::R10G10B10A2Unorm => {
                        for px in row.as_chunks::<4>().0 {
                            let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                            let r = (((word & 0x3FF) * 255 + 511) / 1023) as u8;
                            let g = ((((word >> 10) & 0x3FF) * 255 + 511) / 1023) as u8;
                            let b = ((((word >> 20) & 0x3FF) * 255 + 511) / 1023) as u8;
                            let a = (((word >> 30) & 0x3) * 85) as u8;
                            out.extend_from_slice(&[r, g, b, a]);
                        }
                    }
                    _ => {
                        for x in 0..w {
                            let px = &row[x * bpp..(x + 1) * bpp];
                            let rgba = decode_color_texel(format, px);
                            if format == Format::A8Unorm {
                                let g = unit_to_u8(rgba[3]);
                                out.extend_from_slice(&[g, g, g, 255]);
                            } else if spec.channel_count == 1 {
                                let g = unit_to_u8(rgba[0]);
                                out.extend_from_slice(&[g, g, g, 255]);
                            } else {
                                out.extend_from_slice(&[
                                    unit_to_u8(rgba[0]),
                                    unit_to_u8(rgba[1]),
                                    unit_to_u8(rgba[2]),
                                    255,
                                ]);
                            }
                        }
                    }
                }
            }
        }
        FormatClass::HdrFloat => {
            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let rgba = decode_color_texel(format, px);
                    out.extend_from_slice(&[
                        tonemap_hdr_channel(rgba[0]),
                        tonemap_hdr_channel(rgba[1]),
                        tonemap_hdr_channel(rgba[2]),
                        255,
                    ]);
                }
            }
        }
        FormatClass::Integer => {
            let max_abs = match integer_max_abs {
                Some(m) => m,
                None => match decode_region_stats(raw, width, height, row_pitch, format)? {
                    DecodedStats::Integer(s) => s.max_abs(),
                    _ => [0; 4],
                },
            };
            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let v = decode_integer_texel(format, px);
                    let ch = |c: usize| log_scale_integer_channel(v[c], max_abs[c]);
                    let rgba = match spec.channel_count {
                        1 => {
                            let g = ch(0);
                            [g, g, g, 255]
                        }
                        2 => [ch(0), ch(1), 0, 255],
                        _ => [ch(0), ch(1), ch(2), 255],
                    };
                    out.extend_from_slice(&rgba);
                }
            }
        }
        FormatClass::Depth => {
            let (min_d, max_d) = depth_range
                .filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
                .unwrap_or((0.0, 1.0));
            let span = max_d - min_d;
            for y in 0..h {
                let row = &raw[y * row_pitch..y * row_pitch + row_bytes];
                for x in 0..w {
                    let px = &row[x * bpp..(x + 1) * bpp];
                    let d = decode_depth_texel(format, px);
                    let norm = if !d.is_finite() {
                        0.0
                    } else if span > 1e-7 {
                        ((d - min_d) / span).clamp(0.0, 1.0)
                    } else {
                        d.clamp(0.0, 1.0)
                    };
                    let g = (norm * 255.0).round() as u8;
                    out.extend_from_slice(&[g, g, g, 255]);
                }
            }
        }
    }

    Ok(out)
}
