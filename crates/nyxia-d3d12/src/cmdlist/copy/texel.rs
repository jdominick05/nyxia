//! UAV clear staging constants, alignment helper, and texel packing helpers.

use gantry_host_api::resource::Format;

/// Hard cap on per-call staging allocation size for texture `ClearUAV` lowering (64 MiB).
pub(super) const MAX_UAV_CLEAR_STAGING_BYTES: u64 = 64 * 1024 * 1024;

/// Reusable upload staging buffer size for chunked buffer `ClearUAV` lowering (256 KiB).
pub(super) const UAV_BUFFER_CLEAR_CHUNK_BYTES: u64 = 256 * 1024;

pub(in crate::cmdlist) fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Convert an IEEE-754 `f32` to `f16` bits using round-to-nearest-even.
pub(in crate::cmdlist) fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = (mant >> 13).max(1) as u16;
        return sign | 0x7C00 | nan_mant;
    }
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u32) << 10;
        let round_bit = 0x0000_1000;
        let sticky = mant & 0x0000_0FFF;
        let half_mant = mant >> 13;
        let mut res = half_exp | half_mant;
        if (mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            res += 1;
            if res >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
        return sign | (res as u16);
    }
    if unbiased >= -25 {
        let shift = (-14 - unbiased) as u32;
        let sig = mant | 0x0080_0000;
        let right = shift + 13;
        let half_mant = sig >> right;
        let rem_mask = (1u32 << right) - 1;
        let rem = sig & rem_mask;
        let halfway = 1u32 << (right - 1);
        let mut res = half_mant;
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }
    sign
}

/// Convert a non-negative `f32` to an unsigned float with a 5-bit exponent (bias 15) and
/// `mant_bits` mantissa bits (6 for `R11G11B10Float` R/G, 5 for B).
pub(in crate::cmdlist) fn f32_to_ufloat_bits(f: f32, mant_bits: u32) -> u32 {
    if f.is_nan() {
        return (0x1F << mant_bits) | 1;
    }
    if f <= 0.0 {
        return 0;
    }
    let bits = f.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return 0x1F << mant_bits;
    }
    if exp == 0 {
        return 0;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return 0x1F << mant_bits;
    }
    let shift = 23 - mant_bits;
    if unbiased >= -14 {
        let u_exp = ((unbiased + 15) as u32) << mant_bits;
        let u_mant = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let mut res = u_exp | u_mant;
        if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
            res += 1;
            if res >= (0x1F << mant_bits) {
                return 0x1F << mant_bits;
            }
        }
        return res;
    }
    let right = (-14 - unbiased) as u32 + shift;
    if right >= 25 {
        return 0;
    }
    let sig = mant | 0x0080_0000;
    let u_mant = sig >> right;
    let rem_mask = (1u32 << right) - 1;
    let rem = sig & rem_mask;
    let halfway = 1u32 << (right - 1);
    let mut res = u_mant;
    if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
        res += 1;
    }
    res
}

fn float_to_unorm(f: f32, max_val: u32) -> u32 {
    if f.is_nan() || f <= 0.0 {
        0
    } else if f >= 1.0 {
        max_val
    } else {
        (f * max_val as f32 + 0.5).floor() as u32
    }
}

fn linear_to_srgb(f: f32) -> f32 {
    if f.is_nan() || f <= 0.0 {
        0.0
    } else if f >= 1.0 {
        1.0
    } else if f <= 0.003_130_8 {
        f * 12.92
    } else {
        1.055 * f.powf(1.0 / 2.4) - 0.055
    }
}

fn float_to_snorm(f: f32, max_mag: i32) -> i32 {
    if f.is_nan() || f == 0.0 {
        0
    } else if f >= 1.0 {
        max_mag
    } else if f <= -1.0 {
        -max_mag
    } else {
        let scaled = f * max_mag as f32;
        if scaled >= 0.0 {
            (scaled + 0.5).floor() as i32
        } else {
            (scaled - 0.5).ceil() as i32
        }
    }
}

/// Pack a `ClearUnorderedAccessViewUint` color value into one little-endian texel.
///
/// Returns `None` for depth/stencil, block-compressed, shared-exponent, or unmapped formats.
pub(in crate::cmdlist) fn pack_uav_clear_texel_uint(
    format: Format,
    v: [u32; 4],
) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float | Format::R32G32B32A32Uint | Format::R32G32B32A32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            12
        }
        Format::R32G32Float | Format::R32G32Uint | Format::R32G32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            8
        }
        Format::R32Float | Format::R32Uint | Format::R32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            4
        }
        Format::R16G16B16A16Float
        | Format::R16G16B16A16Unorm
        | Format::R16G16B16A16Snorm
        | Format::R16G16B16A16Uint
        | Format::R16G16B16A16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(v[2] as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(v[3] as u16).to_le_bytes());
            8
        }
        Format::R16G16Float
        | Format::R16G16Unorm
        | Format::R16G16Snorm
        | Format::R16G16Uint
        | Format::R16G16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            4
        }
        Format::R16Float
        | Format::R16Unorm
        | Format::R16Snorm
        | Format::R16Uint
        | Format::R16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8UnormSrgb
        | Format::R8G8B8A8Snorm
        | Format::R8G8B8A8Uint
        | Format::R8G8B8A8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            out[2] = v[2] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
            out[0] = v[2] as u8;
            out[1] = v[1] as u8;
            out[2] = v[0] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::R8G8Unorm | Format::R8G8Snorm | Format::R8G8Uint | Format::R8G8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            2
        }
        Format::R8Unorm | Format::R8Snorm | Format::R8Uint | Format::R8Sint => {
            out[0] = v[0] as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = v[3] as u8;
            1
        }
        Format::R10G10B10A2Unorm | Format::R10G10B10A2Uint => {
            let packed = (v[0] & 0x3FF)
                | ((v[1] & 0x3FF) << 10)
                | ((v[2] & 0x3FF) << 20)
                | ((v[3] & 0x3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = (v[0] & 0x7FF) | ((v[1] & 0x7FF) << 11) | ((v[2] & 0x3FF) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}

/// Pack a `ClearUnorderedAccessViewFloat` color value into one little-endian texel.
///
/// Returns `None` for integer, depth/stencil, block-compressed, shared-exponent, or unmapped
/// formats.
pub(in crate::cmdlist) fn pack_uav_clear_texel_float(
    format: Format,
    v: [f32; 4],
) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            12
        }
        Format::R32G32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            8
        }
        Format::R32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            4
        }
        Format::R16G16B16A16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            out[4..6].copy_from_slice(&f32_to_f16_bits(v[2]).to_le_bytes());
            out[6..8].copy_from_slice(&f32_to_f16_bits(v[3]).to_le_bytes());
            8
        }
        Format::R16G16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            4
        }
        Format::R16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            2
        }
        Format::R16G16B16A16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_unorm(v[2], 65535) as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_unorm(v[3], 65535) as u16).to_le_bytes());
            8
        }
        Format::R16G16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            4
        }
        Format::R16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            2
        }
        Format::R16G16B16A16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_snorm(v[2], 32767) as i16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_snorm(v[3], 32767) as i16).to_le_bytes());
            8
        }
        Format::R16G16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            4
        }
        Format::R16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[2], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8B8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8Unorm => {
            out[0] = float_to_unorm(v[2], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[0], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            2
        }
        Format::R8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = float_to_unorm(v[3], 255) as u8;
            1
        }
        Format::R8G8B8A8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            out[2] = (float_to_snorm(v[2], 127) as i8) as u8;
            out[3] = (float_to_snorm(v[3], 127) as i8) as u8;
            4
        }
        Format::R8G8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            2
        }
        Format::R8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            1
        }
        Format::R10G10B10A2Unorm => {
            let packed = float_to_unorm(v[0], 1023)
                | (float_to_unorm(v[1], 1023) << 10)
                | (float_to_unorm(v[2], 1023) << 20)
                | (float_to_unorm(v[3], 3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = f32_to_ufloat_bits(v[0], 6)
                | (f32_to_ufloat_bits(v[1], 6) << 11)
                | (f32_to_ufloat_bits(v[2], 5) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}
