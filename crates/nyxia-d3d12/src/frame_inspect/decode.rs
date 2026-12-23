//! Format classification, patch coordinates, pixel statistics decoders, and PNG conversion
//! for the opt-in native GPU frame inspector.

use gantry_host_api::command::{Extent3, Offset3};
use gantry_host_api::resource::{Format, TextureAspect};

/// Default edge length of sampled diagnostic patches in texels.
pub(crate) const PATCH_SIZE: u32 = 16;

/// Broad pixel interpretation used by stats decoders and PNG export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FormatClass {
    Ldr,
    HdrFloat,
    Depth,
}

/// Complete readback metadata for an inspectable format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InspectFormatSpec {
    pub(crate) class: FormatClass,
    pub(crate) aspect: TextureAspect,
    pub(crate) bytes_per_texel: u32,
}

/// Return the inspectable format spec (`class`, `aspect`, `bytes_per_texel`) or `None` if
/// unsupported by the v1 decoder.
#[must_use]
pub(crate) const fn inspect_format_spec(format: Format) -> Option<InspectFormatSpec> {
    match format {
        // LDR formats (4 bytes/texel).
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8UnormSrgb
        | Format::B8G8R8A8Unorm
        | Format::B8G8R8A8UnormSrgb
        | Format::R10G10B10A2Unorm => Some(InspectFormatSpec {
            class: FormatClass::Ldr,
            aspect: TextureAspect::Color,
            bytes_per_texel: 4,
        }),
        // HDR float formats.
        Format::R16G16B16A16Float => Some(InspectFormatSpec {
            class: FormatClass::HdrFloat,
            aspect: TextureAspect::Color,
            bytes_per_texel: 8,
        }),
        Format::R11G11B10Float | Format::R16G16Float | Format::R32Float => {
            Some(InspectFormatSpec {
                class: FormatClass::HdrFloat,
                aspect: TextureAspect::Color,
                bytes_per_texel: 4,
            })
        }
        Format::R32G32B32A32Float => Some(InspectFormatSpec {
            class: FormatClass::HdrFloat,
            aspect: TextureAspect::Color,
            bytes_per_texel: 16,
        }),
        Format::R16Float => Some(InspectFormatSpec {
            class: FormatClass::HdrFloat,
            aspect: TextureAspect::Color,
            bytes_per_texel: 2,
        }),
        // Depth formats (single-aspect depth plane copy).
        Format::D32Float | Format::D32FloatS8Uint | Format::D24UnormS8Uint => {
            Some(InspectFormatSpec {
                class: FormatClass::Depth,
                aspect: TextureAspect::Depth,
                bytes_per_texel: 4,
            })
        }
        Format::D16Unorm => Some(InspectFormatSpec {
            class: FormatClass::Depth,
            aspect: TextureAspect::Depth,
            bytes_per_texel: 2,
        }),
        _ => None,
    }
}

/// Stable short format token for JSON output and filenames.
#[must_use]
pub(crate) const fn format_token(format: Format) -> &'static str {
    match format {
        Format::R8G8B8A8Unorm => "R8G8B8A8Unorm",
        Format::R8G8B8A8UnormSrgb => "R8G8B8A8UnormSrgb",
        Format::B8G8R8A8Unorm => "B8G8R8A8Unorm",
        Format::B8G8R8A8UnormSrgb => "B8G8R8A8UnormSrgb",
        Format::R10G10B10A2Unorm => "R10G10B10A2Unorm",
        Format::R16G16B16A16Float => "R16G16B16A16Float",
        Format::R11G11B10Float => "R11G11B10Float",
        Format::R32G32B32A32Float => "R32G32B32A32Float",
        Format::R16G16Float => "R16G16Float",
        Format::R16Float => "R16Float",
        Format::R32Float => "R32Float",
        Format::D32Float => "D32Float",
        Format::D32FloatS8Uint => "D32FloatS8Uint",
        Format::D16Unorm => "D16Unorm",
        Format::D24UnormS8Uint => "D24UnormS8Uint",
        _ => "Other",
    }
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

/// Decoded patch statistics discriminated by format class.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DecodedStats {
    Color(ColorStats),
    Depth(DepthStats),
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
            let active_channels = match format {
                Format::R16Float | Format::R32Float => 1,
                Format::R16G16Float => 2,
                Format::R11G11B10Float => 3,
                _ => 4,
            };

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

/// Convert a row-pitch-aligned readback buffer into tightly-packed RGBA8 bytes suitable for PNG export.
///
/// - LDR formats preserve colors directly (swapping BGRA -> RGBA and expanding RGB10A2).
/// - HDR float formats apply Reinhard tonemapping with approximate gamma and opaque alpha.
/// - Depth formats normalize grayscale between finite `min_depth` and `max_depth`.
pub(crate) fn convert_raw_to_export_rgba8(
    raw: &[u8],
    width: u32,
    height: u32,
    row_pitch: usize,
    format: Format,
    depth_range: Option<(f32, f32)>,
) -> Result<Vec<u8>, &'static str> {
    let spec = inspect_format_spec(format).ok_or("unsupported_format")?;
    let bpp = spec.bytes_per_texel as usize;
    let w = width as usize;
    let h = height as usize;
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
                    _ => out.extend_from_slice(row),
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
