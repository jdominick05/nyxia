//! Clean-room AMD GFX10/RDNA2 non-XOR texture swizzle addressing and detiling.
//!
//! Reimplemented from the public MIT-licensed AMD PAL `addrlib` specification
//! (`SW_256B_S`, `SW_256B_D`, `SW_4KB_S`, `SW_4KB_D`, `SW_64KB_S`, `SW_64KB_D`,
//! including 3D thick `S3` variants for `SW_4KB_S` and `SW_64KB_S`, and the
//! RDNA2/GFX10.3 `RbPlus` 4-byte display micro-tile bit order).
//!
//! All coordinates and dimensions in this module are expressed in **elements**
//! (texels for uncompressed formats, or 4x4 compressed blocks for BCn formats)
//! with `elem_bytes` in `{1, 2, 4, 8, 16}`.

use std::ops::Range;

use crate::types::{
    D3D12_TEXTURE_LAYOUT, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
    D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S,
    D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D, D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S,
};

/// Coordinate axis selector for a single address bit inside a GFX10 tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

/// One bit mapping: output address bit `out_bit` receives `(coord[axis] >> bit_index) & 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BitMap {
    out_bit: u8,
    axis: Axis,
    bit_index: u8,
}

const fn bx(out_bit: u8, bit_index: u8) -> BitMap {
    BitMap {
        out_bit,
        axis: Axis::X,
        bit_index,
    }
}

const fn by(out_bit: u8, bit_index: u8) -> BitMap {
    BitMap {
        out_bit,
        axis: Axis::Y,
        bit_index,
    }
}

const fn bz(out_bit: u8, bit_index: u8) -> BitMap {
    BitMap {
        out_bit,
        axis: Axis::Z,
        bit_index,
    }
}

/// Supported non-XOR AMD GFX10/RDNA2 swizzle modes (`0x100 + AddrSwizzleMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gfx10SwizzleMode {
    /// `0x101`: 2D micro-tiled standard (256-byte blocks).
    Sw256BS,
    /// `0x102`: 2D micro-tiled display (256-byte blocks).
    Sw256BD,
    /// `0x105`: 2D thin or 3D thick `S3` standard (4 KiB blocks).
    Sw4KBS,
    /// `0x106`: 2D thin display (4 KiB blocks).
    Sw4KBD,
    /// `0x109`: 2D thin or 3D thick `S3` standard (64 KiB blocks).
    Sw64KBS,
    /// `0x10A`: 2D thin display (64 KiB blocks).
    Sw64KBD,
}

/// Return `true` when `layout` falls in the Xbox GFX10 non-linear swizzle range (`0x101..=0x1FF`).
#[inline]
pub(crate) const fn is_xbox_tiled_layout(layout: D3D12_TEXTURE_LAYOUT) -> bool {
    layout >= 0x101 && layout <= 0x1FF
}

impl Gfx10SwizzleMode {
    /// Decode a supported non-XOR GFX10 swizzle mode from an Xbox `D3D12_TEXTURE_LAYOUT`.
    ///
    /// Returns `None` for linear, unknown, or unsupported swizzle modes (such as XOR variants).
    #[inline]
    pub(crate) const fn from_d3d12_layout(layout: D3D12_TEXTURE_LAYOUT) -> Option<Self> {
        match layout {
            D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S => Some(Self::Sw256BS),
            D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D => Some(Self::Sw256BD),
            D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S => Some(Self::Sw4KBS),
            D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D => Some(Self::Sw4KBD),
            D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S => Some(Self::Sw64KBS),
            D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D => Some(Self::Sw64KBD),
            _ => None,
        }
    }

    /// Log2 of the hardware tile/block size in bytes (`8`, `12`, or `16`).
    #[inline]
    pub(crate) const fn block_size_log2(self) -> u32 {
        match self {
            Self::Sw256BS | Self::Sw256BD => 8,
            Self::Sw4KBS | Self::Sw4KBD => 12,
            Self::Sw64KBS | Self::Sw64KBD => 16,
        }
    }

    /// Hardware tile/block size in bytes (`256`, `4096`, or `65536`).
    #[inline]
    pub(crate) const fn block_size(self) -> usize {
        1usize << self.block_size_log2()
    }

    /// Return `true` for 256-byte micro-tiled modes (`SW_256B_S` / `SW_256B_D`).
    #[inline]
    pub(crate) const fn is_micro_tiled(self) -> bool {
        matches!(self, Self::Sw256BS | Self::Sw256BD)
    }

    /// Return `(block_w, block_h, block_d)` in elements for `(elem_log2, is_3d)`.
    ///
    /// Returns `None` if `elem_log2 > 4` or if `is_3d` is requested on a 2D-only mode.
    #[inline]
    pub(crate) const fn block_dims(self, elem_log2: usize, is_3d: bool) -> Option<(u32, u32, u32)> {
        if elem_log2 > 4 {
            return None;
        }
        if is_3d {
            match self {
                Self::Sw4KBS => {
                    let (w, h, d) = BLOCK_4K_3D[elem_log2];
                    Some((w, h, d))
                }
                Self::Sw64KBS => {
                    let (w, h, d) = BLOCK_64K_3D[elem_log2];
                    Some((w, h, d))
                }
                _ => None,
            }
        } else {
            let (w, h) = match self {
                Self::Sw256BS | Self::Sw256BD => BLOCK_256_2D[elem_log2],
                Self::Sw4KBS | Self::Sw4KBD => BLOCK_4K_2D[elem_log2],
                Self::Sw64KBS | Self::Sw64KBD => BLOCK_64K_2D[elem_log2],
            };
            Some((w, h, 1))
        }
    }

    /// Return the bit-mapping slice describing address bits `elem_log2..block_size_log2`.
    fn bit_maps(self, elem_log2: usize, is_3d: bool) -> Option<&'static [BitMap]> {
        if elem_log2 > 4 {
            return None;
        }
        if is_3d {
            return match self {
                Self::Sw4KBS => Some(SW_4K_S3_BITS[elem_log2]),
                Self::Sw64KBS => Some(SW_64K_S3_BITS[elem_log2]),
                _ => None,
            };
        }
        Some(match self {
            Self::Sw256BS => SW_256_S_BITS[elem_log2],
            Self::Sw256BD => SW_256_D_BITS[elem_log2],
            Self::Sw4KBS => SW_4K_S_BITS[elem_log2],
            Self::Sw4KBD => SW_4K_D_BITS[elem_log2],
            Self::Sw64KBS => SW_64K_S_BITS[elem_log2],
            Self::Sw64KBD => SW_64K_D_BITS[elem_log2],
        })
    }
}

/// 256-byte 2D micro-block dimensions `(w, h)` indexed by `elem_log2 = 0..=4`.
const BLOCK_256_2D: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
/// 256-byte 3D micro-block dimensions `(w, h, d)` indexed by `elem_log2 = 0..=4`.
const BLOCK_256_3D: [(u32, u32, u32); 5] = [(8, 4, 8), (4, 4, 8), (4, 4, 4), (4, 2, 4), (2, 2, 4)];
/// 4 KiB 2D thin block dimensions `(w, h)` indexed by `elem_log2 = 0..=4`.
const BLOCK_4K_2D: [(u32, u32); 5] = [(64, 64), (64, 32), (32, 32), (32, 16), (16, 16)];
/// 64 KiB 2D thin block dimensions `(w, h)` indexed by `elem_log2 = 0..=4`.
const BLOCK_64K_2D: [(u32, u32); 5] = [(256, 256), (256, 128), (128, 128), (128, 64), (64, 64)];
/// 4 KiB 3D thick (`S3`) block dimensions `(w, h, d)` indexed by `elem_log2 = 0..=4`.
const BLOCK_4K_3D: [(u32, u32, u32); 5] =
    [(16, 16, 16), (8, 16, 16), (8, 16, 8), (8, 8, 8), (4, 8, 8)];
/// 64 KiB 3D thick (`S3`) block dimensions `(w, h, d)` indexed by `elem_log2 = 0..=4`.
const BLOCK_64K_3D: [(u32, u32, u32); 5] = [
    (64, 32, 32),
    (32, 32, 32),
    (32, 32, 16),
    (32, 16, 16),
    (16, 16, 16),
];

// --- SW_256B_S (2D, 8 bits total; bits 0..elem_log2 are intra-element byte offsets) ---
const SW_256_S_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    bx(3, 3),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    by(7, 3),
];
const SW_256_S_2B: &[BitMap] = &[
    bx(1, 0),
    bx(2, 1),
    bx(3, 2),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    bx(7, 3),
];
const SW_256_S_4B: &[BitMap] = &[bx(2, 0), bx(3, 1), by(4, 0), by(5, 1), by(6, 2), bx(7, 2)];
const SW_256_S_8B: &[BitMap] = &[bx(3, 0), by(4, 0), by(5, 1), bx(6, 1), bx(7, 2)];
const SW_256_S_16B: &[BitMap] = &[by(4, 0), by(5, 1), bx(6, 0), bx(7, 1)];
const SW_256_S_BITS: [&[BitMap]; 5] = [
    SW_256_S_1B,
    SW_256_S_2B,
    SW_256_S_4B,
    SW_256_S_8B,
    SW_256_S_16B,
];

// --- SW_256B_D (2D, 8 bits total; 4B uses GFX10.3/RDNA2 RbPlus order: [..., X2, Y2]) ---
const SW_256_D_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    by(3, 1),
    by(4, 0),
    by(5, 2),
    bx(6, 3),
    by(7, 3),
];
const SW_256_D_2B: &[BitMap] = SW_256_S_2B;
const SW_256_D_4B: &[BitMap] = &[bx(2, 0), bx(3, 1), by(4, 0), by(5, 1), bx(6, 2), by(7, 2)];
const SW_256_D_8B: &[BitMap] = &[bx(3, 0), by(4, 0), bx(5, 1), bx(6, 2), by(7, 1)];
const SW_256_D_16B: &[BitMap] = &[bx(4, 0), by(5, 0), bx(6, 1), by(7, 1)];
const SW_256_D_BITS: [&[BitMap]; 5] = [
    SW_256_D_1B,
    SW_256_D_2B,
    SW_256_D_4B,
    SW_256_D_8B,
    SW_256_D_16B,
];

// --- SW_4KB_S (2D, 12 bits total) ---
const SW_4K_S_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    bx(3, 3),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    by(7, 3),
    by(8, 4),
    bx(9, 4),
    by(10, 5),
    bx(11, 5),
];
const SW_4K_S_2B: &[BitMap] = &[
    bx(1, 0),
    bx(2, 1),
    bx(3, 2),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    bx(7, 3),
    by(8, 3),
    bx(9, 4),
    by(10, 4),
    bx(11, 5),
];
const SW_4K_S_4B: &[BitMap] = &[
    bx(2, 0),
    bx(3, 1),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    bx(7, 2),
    by(8, 3),
    bx(9, 3),
    by(10, 4),
    bx(11, 4),
];
const SW_4K_S_8B: &[BitMap] = &[
    bx(3, 0),
    by(4, 0),
    by(5, 1),
    bx(6, 1),
    bx(7, 2),
    by(8, 2),
    bx(9, 3),
    by(10, 3),
    bx(11, 4),
];
const SW_4K_S_16B: &[BitMap] = &[
    by(4, 0),
    by(5, 1),
    bx(6, 0),
    bx(7, 1),
    by(8, 2),
    bx(9, 2),
    by(10, 3),
    bx(11, 3),
];
const SW_4K_S_BITS: [&[BitMap]; 5] = [SW_4K_S_1B, SW_4K_S_2B, SW_4K_S_4B, SW_4K_S_8B, SW_4K_S_16B];

// --- SW_4KB_D (2D, 12 bits total; 4B uses RbPlus low 8 bits + shared high 4 bits) ---
const SW_4K_D_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    by(3, 1),
    by(4, 0),
    by(5, 2),
    bx(6, 3),
    by(7, 3),
    by(8, 4),
    bx(9, 4),
    by(10, 5),
    bx(11, 5),
];
const SW_4K_D_2B: &[BitMap] = SW_4K_S_2B;
const SW_4K_D_4B: &[BitMap] = &[
    bx(2, 0),
    bx(3, 1),
    by(4, 0),
    by(5, 1),
    bx(6, 2),
    by(7, 2),
    by(8, 3),
    bx(9, 3),
    by(10, 4),
    bx(11, 4),
];
const SW_4K_D_8B: &[BitMap] = &[
    bx(3, 0),
    by(4, 0),
    bx(5, 1),
    bx(6, 2),
    by(7, 1),
    by(8, 2),
    bx(9, 3),
    by(10, 3),
    bx(11, 4),
];
const SW_4K_D_16B: &[BitMap] = &[
    bx(4, 0),
    by(5, 0),
    bx(6, 1),
    by(7, 1),
    by(8, 2),
    bx(9, 2),
    by(10, 3),
    bx(11, 3),
];
const SW_4K_D_BITS: [&[BitMap]; 5] = [SW_4K_D_1B, SW_4K_D_2B, SW_4K_D_4B, SW_4K_D_8B, SW_4K_D_16B];

// --- SW_64KB_S (2D, 16 bits total) ---
const SW_64K_S_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    bx(3, 3),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    by(7, 3),
    by(8, 4),
    bx(9, 4),
    by(10, 5),
    bx(11, 5),
    by(12, 6),
    bx(13, 6),
    by(14, 7),
    bx(15, 7),
];
const SW_64K_S_2B: &[BitMap] = &[
    bx(1, 0),
    bx(2, 1),
    bx(3, 2),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    bx(7, 3),
    by(8, 3),
    bx(9, 4),
    by(10, 4),
    bx(11, 5),
    by(12, 5),
    bx(13, 6),
    by(14, 6),
    bx(15, 7),
];
const SW_64K_S_4B: &[BitMap] = &[
    bx(2, 0),
    bx(3, 1),
    by(4, 0),
    by(5, 1),
    by(6, 2),
    bx(7, 2),
    by(8, 3),
    bx(9, 3),
    by(10, 4),
    bx(11, 4),
    by(12, 5),
    bx(13, 5),
    by(14, 6),
    bx(15, 6),
];
const SW_64K_S_8B: &[BitMap] = &[
    bx(3, 0),
    by(4, 0),
    by(5, 1),
    bx(6, 1),
    bx(7, 2),
    by(8, 2),
    bx(9, 3),
    by(10, 3),
    bx(11, 4),
    by(12, 4),
    bx(13, 5),
    by(14, 5),
    bx(15, 6),
];
const SW_64K_S_16B: &[BitMap] = &[
    by(4, 0),
    by(5, 1),
    bx(6, 0),
    bx(7, 1),
    by(8, 2),
    bx(9, 2),
    by(10, 3),
    bx(11, 3),
    by(12, 4),
    bx(13, 4),
    by(14, 5),
    bx(15, 5),
];
const SW_64K_S_BITS: [&[BitMap]; 5] = [
    SW_64K_S_1B,
    SW_64K_S_2B,
    SW_64K_S_4B,
    SW_64K_S_8B,
    SW_64K_S_16B,
];

// --- SW_64KB_D (2D, 16 bits total; 4B uses RbPlus low 8 bits + shared high 8 bits) ---
const SW_64K_D_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bx(2, 2),
    by(3, 1),
    by(4, 0),
    by(5, 2),
    bx(6, 3),
    by(7, 3),
    by(8, 4),
    bx(9, 4),
    by(10, 5),
    bx(11, 5),
    by(12, 6),
    bx(13, 6),
    by(14, 7),
    bx(15, 7),
];
const SW_64K_D_2B: &[BitMap] = SW_64K_S_2B;
const SW_64K_D_4B: &[BitMap] = &[
    bx(2, 0),
    bx(3, 1),
    by(4, 0),
    by(5, 1),
    bx(6, 2),
    by(7, 2),
    by(8, 3),
    bx(9, 3),
    by(10, 4),
    bx(11, 4),
    by(12, 5),
    bx(13, 5),
    by(14, 6),
    bx(15, 6),
];
const SW_64K_D_8B: &[BitMap] = &[
    bx(3, 0),
    by(4, 0),
    bx(5, 1),
    bx(6, 2),
    by(7, 1),
    by(8, 2),
    bx(9, 3),
    by(10, 3),
    bx(11, 4),
    by(12, 4),
    bx(13, 5),
    by(14, 5),
    bx(15, 6),
];
const SW_64K_D_16B: &[BitMap] = &[
    bx(4, 0),
    by(5, 0),
    bx(6, 1),
    by(7, 1),
    by(8, 2),
    bx(9, 2),
    by(10, 3),
    bx(11, 3),
    by(12, 4),
    bx(13, 4),
    by(14, 5),
    bx(15, 5),
];
const SW_64K_D_BITS: [&[BitMap]; 5] = [
    SW_64K_D_1B,
    SW_64K_D_2B,
    SW_64K_D_4B,
    SW_64K_D_8B,
    SW_64K_D_16B,
];

// --- SW_4KB_S 3D thick S3 (12 bits total) ---
const SW_4K_S3_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bz(2, 0),
    by(3, 0),
    bz(4, 1),
    by(5, 1),
    bx(6, 2),
    bz(7, 2),
    by(8, 2),
    bx(9, 3),
    bz(10, 3),
    by(11, 3),
];
const SW_4K_S3_2B: &[BitMap] = &[
    bx(1, 0),
    bz(2, 0),
    by(3, 0),
    bz(4, 1),
    by(5, 1),
    bx(6, 1),
    bz(7, 2),
    by(8, 2),
    bx(9, 2),
    bz(10, 3),
    by(11, 3),
];
const SW_4K_S3_4B: &[BitMap] = &[
    bx(2, 0),
    by(3, 0),
    bz(4, 0),
    by(5, 1),
    bx(6, 1),
    bz(7, 1),
    by(8, 2),
    bx(9, 2),
    bz(10, 2),
    by(11, 3),
];
const SW_4K_S3_8B: &[BitMap] = &[
    bx(3, 0),
    bz(4, 0),
    by(5, 0),
    bx(6, 1),
    bz(7, 1),
    by(8, 1),
    bx(9, 2),
    bz(10, 2),
    by(11, 2),
];
const SW_4K_S3_16B: &[BitMap] = &[
    bz(4, 0),
    by(5, 0),
    bx(6, 0),
    bz(7, 1),
    by(8, 1),
    bx(9, 1),
    bz(10, 2),
    by(11, 2),
];
const SW_4K_S3_BITS: [&[BitMap]; 5] = [
    SW_4K_S3_1B,
    SW_4K_S3_2B,
    SW_4K_S3_4B,
    SW_4K_S3_8B,
    SW_4K_S3_16B,
];

// --- SW_64KB_S 3D thick S3 (16 bits total) ---
const SW_64K_S3_1B: &[BitMap] = &[
    bx(0, 0),
    bx(1, 1),
    bz(2, 0),
    by(3, 0),
    bz(4, 1),
    by(5, 1),
    bx(6, 2),
    bz(7, 2),
    by(8, 2),
    bx(9, 3),
    bz(10, 3),
    by(11, 3),
    bx(12, 4),
    bz(13, 4),
    by(14, 4),
    bx(15, 5),
];
const SW_64K_S3_2B: &[BitMap] = &[
    bx(1, 0),
    bz(2, 0),
    by(3, 0),
    bz(4, 1),
    by(5, 1),
    bx(6, 1),
    bz(7, 2),
    by(8, 2),
    bx(9, 2),
    bz(10, 3),
    by(11, 3),
    bx(12, 3),
    bz(13, 4),
    by(14, 4),
    bx(15, 4),
];
const SW_64K_S3_4B: &[BitMap] = &[
    bx(2, 0),
    by(3, 0),
    bz(4, 0),
    by(5, 1),
    bx(6, 1),
    bz(7, 1),
    by(8, 2),
    bx(9, 2),
    bz(10, 2),
    by(11, 3),
    bx(12, 3),
    bz(13, 3),
    by(14, 4),
    bx(15, 4),
];
const SW_64K_S3_8B: &[BitMap] = &[
    bx(3, 0),
    bz(4, 0),
    by(5, 0),
    bx(6, 1),
    bz(7, 1),
    by(8, 1),
    bx(9, 2),
    bz(10, 2),
    by(11, 2),
    bx(12, 3),
    bz(13, 3),
    by(14, 3),
    bx(15, 4),
];
const SW_64K_S3_16B: &[BitMap] = &[
    bz(4, 0),
    by(5, 0),
    bx(6, 0),
    bz(7, 1),
    by(8, 1),
    bx(9, 1),
    bz(10, 2),
    by(11, 2),
    bx(12, 2),
    bz(13, 3),
    by(14, 3),
    bx(15, 3),
];
const SW_64K_S3_BITS: [&[BitMap]; 5] = [
    SW_64K_S3_1B,
    SW_64K_S3_2B,
    SW_64K_S3_4B,
    SW_64K_S3_8B,
    SW_64K_S3_16B,
];

/// Return `elem_log2` for valid power-of-two element sizes `1, 2, 4, 8, 16`.
#[inline]
pub(crate) const fn elem_bytes_log2(elem_bytes: u32) -> Option<usize> {
    match elem_bytes {
        1 => Some(0),
        2 => Some(1),
        4 => Some(2),
        8 => Some(3),
        16 => Some(4),
        _ => None,
    }
}

/// Maximum number of mip levels that may reside inside a GFX10 packed mip tail.
#[inline]
pub(crate) const fn max_num_mips_in_tail(block_size_log2: u32, is_thin: bool) -> u32 {
    let mut effective_log2 = block_size_log2;
    if !is_thin {
        effective_log2 -= (block_size_log2 - 8) / 3;
    }
    if effective_log2 <= 11 {
        1 + (1u32 << (effective_log2 - 9))
    } else {
        effective_log2 - 4
    }
}

/// Maximum `(w, h, d)` dimensions (in elements) of the first mip eligible for the packed tail.
#[inline]
pub(crate) const fn mip_tail_dim(
    block_size_log2: u32,
    is_thin: bool,
    block_w: u32,
    block_h: u32,
    block_d: u32,
) -> (u32, u32, u32) {
    if is_thin {
        (block_w >> 1, block_h, block_d)
    } else {
        match block_size_log2 % 3 {
            0 => (block_w, block_h >> 1, block_d),
            1 => (block_w >> 1, block_h, block_d),
            _ => (block_w, block_h, block_d >> 1),
        }
    }
}

/// Return `true` when a mip level fits inside the packed mip tail.
#[inline]
pub(crate) const fn is_in_mip_tail(
    tail_max_w: u32,
    tail_max_h: u32,
    max_mips_in_tail: u32,
    mip_w_el: u32,
    mip_h_el: u32,
    mips_to_end: u32,
) -> bool {
    mip_w_el <= tail_max_w && mip_h_el <= tail_max_h && mips_to_end <= max_mips_in_tail
}

/// Compute `(coord_x, coord_y, coord_z, mip_tail_offset)` for a mip inside the packed tail.
#[inline]
pub(crate) const fn mip_tail_coords(
    block_size_log2: u32,
    elem_log2: usize,
    is_thin: bool,
    max_mips_in_tail: u32,
    mip_idx: u32,
    first_mip_in_tail: u32,
) -> (u32, u32, u32, u32) {
    let m = max_mips_in_tail - 1 - (mip_idx - first_mip_in_tail);
    let mip_offset = if m > 6 { 16u32 << m } else { m << 8 };
    let mut mip_x = ((mip_offset >> 9) & 1)
        | ((mip_offset >> 10) & 2)
        | ((mip_offset >> 11) & 4)
        | ((mip_offset >> 12) & 8)
        | ((mip_offset >> 13) & 16)
        | ((mip_offset >> 14) & 32);
    let mut mip_y = ((mip_offset >> 8) & 1)
        | ((mip_offset >> 9) & 2)
        | ((mip_offset >> 10) & 4)
        | ((mip_offset >> 11) & 8)
        | ((mip_offset >> 12) & 16)
        | ((mip_offset >> 13) & 32);
    if (block_size_log2 & 1) != 0 {
        let tmp = mip_x;
        mip_x = mip_y;
        mip_y = tmp;
        if (elem_log2 & 1) != 0 {
            mip_y = (mip_y << 1) | (mip_x & 1);
            mip_x >>= 1;
        }
    }
    if is_thin {
        let (bw, bh) = BLOCK_256_2D[elem_log2];
        (mip_x * bw, mip_y * bh, 0, mip_offset)
    } else {
        let (bw, bh, _) = BLOCK_256_3D[elem_log2];
        (mip_x * bw, mip_y * bh, 0, mip_offset)
    }
}

/// Per-mip addressing metadata produced by [`compute_gfx10_surface_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gfx10MipLayout {
    pub(crate) width_el: u32,
    pub(crate) height_el: u32,
    pub(crate) depth: u32,
    pub(crate) padded_width_el: u32,
    pub(crate) padded_height_el: u32,
    pub(crate) padded_depth: u32,
    /// Contiguous (non-interleaved) offset within slice 0 (informational).
    pub(crate) packed_offset: usize,
    /// Hardware macro-block offset added to `slice_id * slice_stride`.
    pub(crate) macro_block_offset: usize,
    pub(crate) mip_tail_coord_x: u32,
    pub(crate) mip_tail_coord_y: u32,
    pub(crate) mip_tail_coord_z: u32,
    pub(crate) in_mip_tail: bool,
    pub(crate) padded_size: usize,
}

/// Full GFX10 tiled surface layout metadata (in element/BCn-block coordinates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Gfx10SurfaceLayout {
    pub(crate) mode: Gfx10SwizzleMode,
    pub(crate) is_3d: bool,
    pub(crate) elem_bytes: u32,
    pub(crate) block_width: u32,
    pub(crate) block_height: u32,
    pub(crate) block_slices: u32,
    /// For thin surfaces: byte stride between array slices.
    /// For thick 3D surfaces: byte stride between `block_slices`-thick slice groups.
    pub(crate) slice_stride: usize,
    pub(crate) first_mip_in_tail: u32,
    pub(crate) total_size: usize,
    pub(crate) mips: Vec<Gfx10MipLayout>,
}

/// Compute the exact AMD GFX10 tiled layout for a surface in element (or BCn-block) units.
///
/// For BCn formats, pass `width_el = width_px.div_ceil(4)`, `height_el = height_px.div_ceil(4)`,
/// and `elem_bytes = block_bytes` (`8` for BC1/BC4, `16` for BC2/BC3/BC5/BC6H/BC7).
pub(crate) fn compute_gfx10_surface_layout(
    mode: Gfx10SwizzleMode,
    is_3d: bool,
    base_w_el: u32,
    base_h_el: u32,
    depth_or_array: u32,
    mip_levels: u32,
    elem_bytes: u32,
) -> Option<Gfx10SurfaceLayout> {
    if base_w_el == 0 || base_h_el == 0 || depth_or_array == 0 || mip_levels == 0 {
        return None;
    }
    let elem_log2 = elem_bytes_log2(elem_bytes)?;
    let (block_w, block_h, block_d) = mode.block_dims(elem_log2, is_3d)?;
    let block_size_log2 = mode.block_size_log2();
    let block_size = mode.block_size();
    let is_thin = !is_3d;
    let elem_bytes_u64 = u64::from(elem_bytes);

    let mip_dims_el = |mip: u32| -> (u32, u32, u32) {
        if mip >= 32 {
            (1, 1, 1)
        } else {
            (
                (base_w_el >> mip).max(1),
                (base_h_el >> mip).max(1),
                if is_3d {
                    (depth_or_array >> mip).max(1)
                } else {
                    1
                },
            )
        }
    };

    let num_slices_padded = if is_3d {
        depth_or_array.checked_next_multiple_of(block_d)?
    } else {
        depth_or_array
    };

    let mip_count = usize::try_from(mip_levels).ok()?;
    let mut mips = vec![
        Gfx10MipLayout {
            width_el: 1,
            height_el: 1,
            depth: 1,
            padded_width_el: block_w,
            padded_height_el: block_h,
            padded_depth: block_d,
            packed_offset: 0,
            macro_block_offset: 0,
            mip_tail_coord_x: 0,
            mip_tail_coord_y: 0,
            mip_tail_coord_z: 0,
            in_mip_tail: false,
            padded_size: 0,
        };
        mip_count
    ];

    if mode.is_micro_tiled() {
        let mut cursor = 0usize;
        for i in (0..mip_levels).rev() {
            let (mw, mh, md) = mip_dims_el(i);
            let pw = mw.checked_next_multiple_of(block_w)?;
            let ph = mh.checked_next_multiple_of(block_h)?;
            let mip_bytes = usize::try_from(
                u64::from(pw)
                    .checked_mul(u64::from(ph))?
                    .checked_mul(elem_bytes_u64)?,
            )
            .ok()?;
            mips[i as usize] = Gfx10MipLayout {
                width_el: mw,
                height_el: mh,
                depth: md,
                padded_width_el: pw,
                padded_height_el: ph,
                padded_depth: 1,
                packed_offset: cursor,
                macro_block_offset: cursor,
                mip_tail_coord_x: 0,
                mip_tail_coord_y: 0,
                mip_tail_coord_z: 0,
                in_mip_tail: false,
                padded_size: mip_bytes,
            };
            cursor = cursor.checked_add(mip_bytes)?;
        }
        let total_size = cursor.checked_mul(usize::try_from(num_slices_padded).ok()?)?;
        if total_size == 0 || total_size > isize::MAX as usize {
            return None;
        }
        return Some(Gfx10SurfaceLayout {
            mode,
            is_3d,
            elem_bytes,
            block_width: block_w,
            block_height: block_h,
            block_slices: 1,
            slice_stride: cursor,
            first_mip_in_tail: mip_levels,
            total_size,
            mips,
        });
    }

    if mip_levels == 1 {
        let pw = base_w_el.checked_next_multiple_of(block_w)?;
        let ph = base_h_el.checked_next_multiple_of(block_h)?;
        let slice_2d_bytes = usize::try_from(
            u64::from(pw)
                .checked_mul(u64::from(ph))?
                .checked_mul(elem_bytes_u64)?,
        )
        .ok()?;
        let total_size = slice_2d_bytes.checked_mul(usize::try_from(num_slices_padded).ok()?)?;
        if total_size == 0 || total_size > isize::MAX as usize {
            return None;
        }
        let slice_stride = if is_thin {
            slice_2d_bytes
        } else {
            slice_2d_bytes.checked_mul(usize::try_from(block_d).ok()?)?
        };
        mips[0] = Gfx10MipLayout {
            width_el: base_w_el,
            height_el: base_h_el,
            depth: if is_3d { depth_or_array } else { 1 },
            padded_width_el: pw,
            padded_height_el: ph,
            padded_depth: if is_3d { num_slices_padded } else { 1 },
            packed_offset: 0,
            macro_block_offset: 0,
            mip_tail_coord_x: 0,
            mip_tail_coord_y: 0,
            mip_tail_coord_z: 0,
            in_mip_tail: false,
            padded_size: if is_3d { total_size } else { slice_2d_bytes },
        };
        return Some(Gfx10SurfaceLayout {
            mode,
            is_3d,
            elem_bytes,
            block_width: block_w,
            block_height: block_h,
            block_slices: block_d,
            slice_stride,
            first_mip_in_tail: 1,
            total_size,
            mips,
        });
    }

    // Macro-tiled multi-mip surface: packed tail at offset 0, standalone mips in reverse order.
    let (tail_max_w, tail_max_h, _) =
        mip_tail_dim(block_size_log2, is_thin, block_w, block_h, block_d);
    let max_mips_in_tail = max_num_mips_in_tail(block_size_log2, is_thin);
    let mut first_mip_in_tail = mip_levels;
    let mut mip_chain_slice_size = 0u64;
    let mut mip_total_size = vec![0usize; mip_count];
    let mut mip_group_size = vec![0usize; mip_count];

    for i in 0..mip_levels {
        let (mw, mh, md) = mip_dims_el(i);
        if is_in_mip_tail(
            tail_max_w,
            tail_max_h,
            max_mips_in_tail,
            mw,
            mh,
            mip_levels - i,
        ) {
            first_mip_in_tail = i;
            mip_chain_slice_size =
                mip_chain_slice_size.checked_add((block_size / block_d as usize) as u64)?;
            break;
        }
        let pw = mw.checked_next_multiple_of(block_w)?;
        let ph = mh.checked_next_multiple_of(block_h)?;
        let pd = if is_3d {
            md.checked_next_multiple_of(block_d)?
        } else {
            1
        };
        let slice_bytes = u64::from(pw)
            .checked_mul(u64::from(ph))?
            .checked_mul(elem_bytes_u64)?;
        let total_mip = usize::try_from(slice_bytes.checked_mul(u64::from(pd))?).ok()?;
        let group_mip = usize::try_from(slice_bytes.checked_mul(u64::from(block_d))?).ok()?;
        mip_total_size[i as usize] = total_mip;
        mip_group_size[i as usize] = group_mip;
        mip_chain_slice_size = mip_chain_slice_size.checked_add(slice_bytes)?;

        mips[i as usize].width_el = mw;
        mips[i as usize].height_el = mh;
        mips[i as usize].depth = md;
        mips[i as usize].padded_width_el = pw;
        mips[i as usize].padded_height_el = ph;
        mips[i as usize].padded_depth = pd;
        mips[i as usize].padded_size = total_mip;
    }

    let total_size_u64 = mip_chain_slice_size.checked_mul(u64::from(num_slices_padded))?;
    let total_size = usize::try_from(total_size_u64).ok()?;
    if total_size == 0 || total_size > isize::MAX as usize {
        return None;
    }
    let slice_stride =
        usize::try_from(mip_chain_slice_size.checked_mul(u64::from(block_d))?).ok()?;

    let mut packed_cursor = 0usize;
    let mut macro_cursor = 0usize;
    let mut tail_depth_blocks = 1usize;

    if first_mip_in_tail < mip_levels {
        let (_, _, tail_d) = mip_dims_el(first_mip_in_tail);
        let tail_d_padded = if is_thin {
            1
        } else {
            tail_d.checked_next_multiple_of(block_d)?
        };
        packed_cursor = block_size
            .checked_mul(tail_d_padded as usize)?
            .checked_div(block_d as usize)?;
        macro_cursor = block_size;
        if !is_thin {
            let b256_d = BLOCK_256_3D[elem_log2].2;
            let aligned_d = tail_d.checked_next_multiple_of(b256_d)?;
            tail_depth_blocks = (aligned_d / b256_d) as usize;
        }
    }

    // Standalone mips in reverse order (coarsest -> mip 0).
    for i in (0..first_mip_in_tail).rev() {
        mips[i as usize].packed_offset = packed_cursor;
        mips[i as usize].macro_block_offset = macro_cursor;
        mips[i as usize].in_mip_tail = false;
        packed_cursor = packed_cursor.checked_add(mip_total_size[i as usize])?;
        macro_cursor = macro_cursor.checked_add(mip_group_size[i as usize])?;
    }

    // Packed tail mips share offset 0 (at distinct sub-block tail coordinates).
    let mut cur_tail_pitch = tail_max_w;
    let mut cur_tail_height = tail_max_h;
    let (b256_w, b256_h) = if is_thin {
        BLOCK_256_2D[elem_log2]
    } else {
        (BLOCK_256_3D[elem_log2].0, BLOCK_256_3D[elem_log2].1)
    };
    for i in first_mip_in_tail..mip_levels {
        let (mw, mh, md) = mip_dims_el(i);
        let (tx, ty, tz, tail_off) = mip_tail_coords(
            block_size_log2,
            elem_log2,
            is_thin,
            max_mips_in_tail,
            i,
            first_mip_in_tail,
        );
        let logical_bytes = usize::try_from(
            u64::from(mw)
                .checked_mul(u64::from(mh))?
                .checked_mul(u64::from(md))?
                .checked_mul(elem_bytes_u64)?,
        )
        .ok()?;
        mips[i as usize] = Gfx10MipLayout {
            width_el: mw,
            height_el: mh,
            depth: md,
            padded_width_el: cur_tail_pitch,
            padded_height_el: cur_tail_height,
            padded_depth: if is_3d {
                md.checked_next_multiple_of(BLOCK_256_3D[elem_log2].2)?
            } else {
                1
            },
            packed_offset: (tail_off as usize).checked_mul(tail_depth_blocks)?,
            macro_block_offset: 0,
            mip_tail_coord_x: tx,
            mip_tail_coord_y: ty,
            mip_tail_coord_z: tz,
            in_mip_tail: true,
            padded_size: logical_bytes,
        };
        cur_tail_pitch = (cur_tail_pitch >> 1).max(b256_w);
        cur_tail_height = (cur_tail_height >> 1).max(b256_h);
    }

    Some(Gfx10SurfaceLayout {
        mode,
        is_3d,
        elem_bytes,
        block_width: block_w,
        block_height: block_h,
        block_slices: block_d,
        slice_stride,
        first_mip_in_tail,
        total_size,
        mips,
    })
}

/// Build separable intra-block offset LUTs `(x_lut, y_lut, z_lut)` so any coordinate's offset
/// within a block is simply `x_lut[x] | y_lut[y] | z_lut[z]`.
///
/// Maximum block extents across all supported modes: `w <= 256`, `h <= 256`, `d <= 32`.
fn build_offset_luts(
    mode: Gfx10SwizzleMode,
    elem_log2: usize,
    is_3d: bool,
    x_lut: &mut [u16; 256],
    y_lut: &mut [u16; 256],
    z_lut: &mut [u16; 32],
) -> Option<(u32, u32, u32)> {
    let (bw, bh, bd) = mode.block_dims(elem_log2, is_3d)?;
    let maps = mode.bit_maps(elem_log2, is_3d)?;
    for x in 0..bw as usize {
        let mut acc = 0u16;
        for m in maps {
            if m.axis == Axis::X {
                acc |= (((x >> m.bit_index) & 1) as u16) << m.out_bit;
            }
        }
        x_lut[x] = acc;
    }
    for y in 0..bh as usize {
        let mut acc = 0u16;
        for m in maps {
            if m.axis == Axis::Y {
                acc |= (((y >> m.bit_index) & 1) as u16) << m.out_bit;
            }
        }
        y_lut[y] = acc;
    }
    for z in 0..bd as usize {
        let mut acc = 0u16;
        for m in maps {
            if m.axis == Axis::Z {
                acc |= (((z >> m.bit_index) & 1) as u16) << m.out_bit;
            }
        }
        z_lut[z] = acc;
    }
    Some((bw, bh, bd))
}

/// Compute the byte offset within a single hardware block for `(x, y, z)` (in elements).
#[cfg(test)]
pub(crate) fn compute_block_offset(
    mode: Gfx10SwizzleMode,
    elem_bytes: u32,
    is_3d: bool,
    x: u32,
    y: u32,
    z: u32,
) -> Option<usize> {
    let elem_log2 = elem_bytes_log2(elem_bytes)?;
    let maps = mode.bit_maps(elem_log2, is_3d)?;
    let mut off = 0usize;
    for m in maps {
        let coord = match m.axis {
            Axis::X => x,
            Axis::Y => y,
            Axis::Z => z,
        };
        off |= (((coord >> m.bit_index) & 1) as usize) << m.out_bit;
    }
    Some(off)
}

/// Parameters selecting a single subresource inside a GFX10 tiled guest buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetileParams2d {
    pub(crate) mode: Gfx10SwizzleMode,
    pub(crate) elem_bytes: u32,
    pub(crate) width_el: u32,
    pub(crate) height_el: u32,
    pub(crate) padded_width_el: u32,
    /// Byte base of this subresource's block region (`array_slice * slice_stride + macro_block_offset`).
    pub(crate) base_offset: usize,
    pub(crate) tail_coord_x: u32,
    pub(crate) tail_coord_y: u32,
}

/// Detile a 2D (or 1D / 2D-array slice) GFX10 swizzled subresource into tightly-packed linear rows.
///
/// Elements whose tiled byte address lies beyond `src.len()` are safely skipped (leaving zeroed
/// bytes in `dst`).
pub(crate) fn detile_subresource_2d(params: DetileParams2d, src: &[u8], dst: &mut [u8]) {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, _)) = build_offset_luts(
        params.mode,
        elem_log2,
        false,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let dst_row_bytes = (params.width_el as usize).saturating_mul(bpe);
    let src_len = src.len();
    let dst_len = dst.len();

    for y in 0..params.height_el as usize {
        let ty = y + params.tail_coord_y as usize;
        let yb = y >> bh_shift;
        let row_blk_base = params
            .base_offset
            .saturating_add(yb.saturating_mul(blocks_per_row).saturating_mul(block_size));
        let y_off = y_lut[ty & bh_mask];
        let dst_row_start = y.saturating_mul(dst_row_bytes);
        if dst_row_start.saturating_add(dst_row_bytes) > dst_len {
            break;
        }
        let dst_row = &mut dst[dst_row_start..dst_row_start + dst_row_bytes];
        for x in 0..params.width_el as usize {
            let tx = x + params.tail_coord_x as usize;
            let xb = x >> bw_shift;
            let blk_base = row_blk_base.saturating_add(xb.saturating_mul(block_size));
            let s_off = blk_base.saturating_add((x_lut[tx & bw_mask] | y_off) as usize);
            let Some(s_end) = s_off.checked_add(bpe) else {
                continue;
            };
            if s_end > src_len {
                continue;
            }
            let d_off = x * bpe;
            dst_row[d_off..d_off + bpe].copy_from_slice(&src[s_off..s_end]);
        }
    }
}

/// Swizzle tightly-packed linear rows into a 2D GFX10 tiled guest buffer (used in tests).
#[cfg(test)]
pub(crate) fn swizzle_subresource_2d(
    params: DetileParams2d,
    src_linear: &[u8],
    dst_tiled: &mut [u8],
) {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, _)) = build_offset_luts(
        params.mode,
        elem_log2,
        false,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let src_row_bytes = (params.width_el as usize).saturating_mul(bpe);
    let dst_len = dst_tiled.len();

    for y in 0..params.height_el as usize {
        let ty = y + params.tail_coord_y as usize;
        let yb = y >> bh_shift;
        let row_blk_base = params
            .base_offset
            .saturating_add(yb.saturating_mul(blocks_per_row).saturating_mul(block_size));
        let y_off = y_lut[ty & bh_mask];
        let src_row_start = y * src_row_bytes;
        let src_row = &src_linear[src_row_start..src_row_start + src_row_bytes];
        for x in 0..params.width_el as usize {
            let tx = x + params.tail_coord_x as usize;
            let xb = x >> bw_shift;
            let blk_base = row_blk_base + xb * block_size;
            let d_off = blk_base + (x_lut[tx & bw_mask] | y_off) as usize;
            let d_end = d_off + bpe;
            assert!(
                d_end <= dst_len,
                "swizzle_subresource_2d write out of bounds: {d_end} > {dst_len}"
            );
            let s_off = x * bpe;
            dst_tiled[d_off..d_end].copy_from_slice(&src_row[s_off..s_off + bpe]);
        }
    }
}

/// Compute a conservative contiguous byte range inside `0..src_len` that covers every byte
/// [`subresource_has_nonzero_2d`] may read.
///
/// Returns `Some(0..0)` when no readable bytes can be accessed (empty dims, invalid mode/element
/// size, or `base_offset >= src_len`), and `None` on arithmetic overflow so callers fall back to
/// the exact per-element scan.
pub(crate) fn covering_byte_range_2d(
    params: DetileParams2d,
    src_len: usize,
) -> Option<Range<usize>> {
    if params.width_el == 0 || params.height_el == 0 || src_len == 0 {
        return Some(0..0);
    }
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return Some(0..0);
    };
    let Some((bw, bh, _)) = params.mode.block_dims(elem_log2, false) else {
        return Some(0..0);
    };
    if params.base_offset >= src_len {
        return Some(0..0);
    }
    let block_size = params.mode.block_size();
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let max_yb = ((params.height_el - 1) as usize) >> bh_shift;
    let max_xb = ((params.width_el - 1) as usize) >> bw_shift;
    let max_blk_idx = max_yb.checked_mul(blocks_per_row)?.checked_add(max_xb)?;
    let span = max_blk_idx.checked_add(1)?.checked_mul(block_size)?;
    let end = params.base_offset.checked_add(span)?.min(src_len);
    Some(params.base_offset..end)
}

/// Return `true` if any readable element belonging to this 2D subresource contains a non-zero byte.
pub(crate) fn subresource_has_nonzero_2d(params: DetileParams2d, src: &[u8]) -> bool {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return false;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, _)) = build_offset_luts(
        params.mode,
        elem_log2,
        false,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return false;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let src_len = src.len();

    for y in 0..params.height_el as usize {
        let ty = y + params.tail_coord_y as usize;
        let yb = y >> bh_shift;
        let row_blk_base = params
            .base_offset
            .saturating_add(yb.saturating_mul(blocks_per_row).saturating_mul(block_size));
        let y_off = y_lut[ty & bh_mask];
        for x in 0..params.width_el as usize {
            let tx = x + params.tail_coord_x as usize;
            let xb = x >> bw_shift;
            let blk_base = row_blk_base.saturating_add(xb.saturating_mul(block_size));
            let s_off = blk_base.saturating_add((x_lut[tx & bw_mask] | y_off) as usize);
            let Some(s_end) = s_off.checked_add(bpe) else {
                continue;
            };
            if s_end > src_len {
                continue;
            }
            if src[s_off..s_end].iter().any(|&b| b != 0) {
                return true;
            }
        }
    }
    false
}

/// Parameters selecting a single 3D mip subresource inside a GFX10 thick (`S3`) guest buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetileParams3d {
    pub(crate) mode: Gfx10SwizzleMode,
    pub(crate) elem_bytes: u32,
    pub(crate) width_el: u32,
    pub(crate) height_el: u32,
    pub(crate) depth: u32,
    pub(crate) padded_width_el: u32,
    pub(crate) slice_stride: usize,
    pub(crate) macro_block_offset: usize,
    pub(crate) tail_coord_x: u32,
    pub(crate) tail_coord_y: u32,
    pub(crate) tail_coord_z: u32,
}

/// Detile a 3D GFX10 thick (`S3`) subresource into tightly-packed linear slices/rows.
///
/// Elements whose tiled byte address lies beyond `src.len()` are safely skipped (leaving zeroed
/// bytes in `dst`).
pub(crate) fn detile_subresource_3d(params: DetileParams3d, src: &[u8], dst: &mut [u8]) {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, bd)) = build_offset_luts(
        params.mode,
        elem_log2,
        true,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bd_mask = (bd - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let bd_shift = bd.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let dst_row_bytes = (params.width_el as usize).saturating_mul(bpe);
    let dst_slice_bytes = dst_row_bytes.saturating_mul(params.height_el as usize);
    let src_len = src.len();
    let dst_len = dst.len();

    for z in 0..params.depth as usize {
        let tz = z + params.tail_coord_z as usize;
        let slice_id = z >> bd_shift;
        let slice_base = slice_id
            .saturating_mul(params.slice_stride)
            .saturating_add(params.macro_block_offset);
        let z_off = z_lut[tz & bd_mask];
        let dst_slice_start = z.saturating_mul(dst_slice_bytes);
        if dst_slice_start.saturating_add(dst_slice_bytes) > dst_len {
            break;
        }
        for y in 0..params.height_el as usize {
            let ty = y + params.tail_coord_y as usize;
            let yb = y >> bh_shift;
            let row_blk_base = slice_base
                .saturating_add(yb.saturating_mul(blocks_per_row).saturating_mul(block_size));
            let yz_off = y_lut[ty & bh_mask] | z_off;
            let dst_row_start = dst_slice_start.saturating_add(y.saturating_mul(dst_row_bytes));
            let dst_row = &mut dst[dst_row_start..dst_row_start + dst_row_bytes];
            for x in 0..params.width_el as usize {
                let tx = x + params.tail_coord_x as usize;
                let xb = x >> bw_shift;
                let blk_base = row_blk_base.saturating_add(xb.saturating_mul(block_size));
                let s_off = blk_base.saturating_add((x_lut[tx & bw_mask] | yz_off) as usize);
                let Some(s_end) = s_off.checked_add(bpe) else {
                    continue;
                };
                if s_end > src_len {
                    continue;
                }
                let d_off = x * bpe;
                dst_row[d_off..d_off + bpe].copy_from_slice(&src[s_off..s_end]);
            }
        }
    }
}

/// Swizzle tightly-packed linear 3D slices/rows into a GFX10 thick (`S3`) guest buffer (tests).
#[cfg(test)]
pub(crate) fn swizzle_subresource_3d(
    params: DetileParams3d,
    src_linear: &[u8],
    dst_tiled: &mut [u8],
) {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, bd)) = build_offset_luts(
        params.mode,
        elem_log2,
        true,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bd_mask = (bd - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let bd_shift = bd.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let src_row_bytes = (params.width_el as usize).saturating_mul(bpe);
    let src_slice_bytes = src_row_bytes.saturating_mul(params.height_el as usize);
    let dst_len = dst_tiled.len();

    for z in 0..params.depth as usize {
        let tz = z + params.tail_coord_z as usize;
        let slice_id = z >> bd_shift;
        let slice_base = slice_id
            .saturating_mul(params.slice_stride)
            .saturating_add(params.macro_block_offset);
        let z_off = z_lut[tz & bd_mask];
        let src_slice_start = z * src_slice_bytes;
        for y in 0..params.height_el as usize {
            let ty = y + params.tail_coord_y as usize;
            let yb = y >> bh_shift;
            let row_blk_base = slice_base + yb * blocks_per_row * block_size;
            let yz_off = y_lut[ty & bh_mask] | z_off;
            let src_row_start = src_slice_start + y * src_row_bytes;
            let src_row = &src_linear[src_row_start..src_row_start + src_row_bytes];
            for x in 0..params.width_el as usize {
                let tx = x + params.tail_coord_x as usize;
                let xb = x >> bw_shift;
                let blk_base = row_blk_base + xb * block_size;
                let d_off = blk_base + (x_lut[tx & bw_mask] | yz_off) as usize;
                let d_end = d_off + bpe;
                assert!(
                    d_end <= dst_len,
                    "swizzle_subresource_3d write out of bounds: {d_end} > {dst_len}"
                );
                let s_off = x * bpe;
                dst_tiled[d_off..d_end].copy_from_slice(&src_row[s_off..s_off + bpe]);
            }
        }
    }
}

/// Compute a conservative contiguous byte range inside `0..src_len` that covers every byte
/// [`subresource_has_nonzero_3d`] may read across all depth slices.
///
/// Returns `Some(0..0)` when no readable bytes can be accessed (empty dims, invalid mode/element
/// size, or `macro_block_offset >= src_len`), and `None` on arithmetic overflow so callers fall
/// back to the exact per-element scan.
pub(crate) fn covering_byte_range_3d(
    params: DetileParams3d,
    src_len: usize,
) -> Option<Range<usize>> {
    if params.width_el == 0 || params.height_el == 0 || params.depth == 0 || src_len == 0 {
        return Some(0..0);
    }
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return Some(0..0);
    };
    let Some((bw, bh, bd)) = params.mode.block_dims(elem_log2, true) else {
        return Some(0..0);
    };
    if params.macro_block_offset >= src_len {
        return Some(0..0);
    }
    let block_size = params.mode.block_size();
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let bd_shift = bd.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let max_slice_id = ((params.depth - 1) as usize) >> bd_shift;
    let max_yb = ((params.height_el - 1) as usize) >> bh_shift;
    let max_xb = ((params.width_el - 1) as usize) >> bw_shift;
    let last_slice_base = max_slice_id
        .checked_mul(params.slice_stride)?
        .checked_add(params.macro_block_offset)?;
    let max_blk_idx = max_yb.checked_mul(blocks_per_row)?.checked_add(max_xb)?;
    let span = max_blk_idx.checked_add(1)?.checked_mul(block_size)?;
    let end = last_slice_base.checked_add(span)?.min(src_len);
    Some(params.macro_block_offset..end)
}

/// Return `true` if any readable element belonging to this 3D subresource contains a non-zero byte.
pub(crate) fn subresource_has_nonzero_3d(params: DetileParams3d, src: &[u8]) -> bool {
    let Some(elem_log2) = elem_bytes_log2(params.elem_bytes) else {
        return false;
    };
    let mut x_lut = [0u16; 256];
    let mut y_lut = [0u16; 256];
    let mut z_lut = [0u16; 32];
    let Some((bw, bh, bd)) = build_offset_luts(
        params.mode,
        elem_log2,
        true,
        &mut x_lut,
        &mut y_lut,
        &mut z_lut,
    ) else {
        return false;
    };
    let bpe = params.elem_bytes as usize;
    let block_size = params.mode.block_size();
    let bw_mask = (bw - 1) as usize;
    let bh_mask = (bh - 1) as usize;
    let bd_mask = (bd - 1) as usize;
    let bw_shift = bw.trailing_zeros();
    let bh_shift = bh.trailing_zeros();
    let bd_shift = bd.trailing_zeros();
    let blocks_per_row = (params.padded_width_el / bw) as usize;
    let src_len = src.len();

    for z in 0..params.depth as usize {
        let tz = z + params.tail_coord_z as usize;
        let slice_id = z >> bd_shift;
        let slice_base = slice_id
            .saturating_mul(params.slice_stride)
            .saturating_add(params.macro_block_offset);
        let z_off = z_lut[tz & bd_mask];
        for y in 0..params.height_el as usize {
            let ty = y + params.tail_coord_y as usize;
            let yb = y >> bh_shift;
            let row_blk_base = slice_base
                .saturating_add(yb.saturating_mul(blocks_per_row).saturating_mul(block_size));
            let yz_off = y_lut[ty & bh_mask] | z_off;
            for x in 0..params.width_el as usize {
                let tx = x + params.tail_coord_x as usize;
                let xb = x >> bw_shift;
                let blk_base = row_blk_base.saturating_add(xb.saturating_mul(block_size));
                let s_off = blk_base.saturating_add((x_lut[tx & bw_mask] | yz_off) as usize);
                let Some(s_end) = s_off.checked_add(bpe) else {
                    continue;
                };
                if s_end > src_len {
                    continue;
                }
                if src[s_off..s_end].iter().any(|&b| b != 0) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_pattern(len: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 16) as u8).max(1)
            })
            .collect()
    }

    #[test]
    fn all_swizzle_patterns_are_bijections() {
        let modes_2d = [
            Gfx10SwizzleMode::Sw256BS,
            Gfx10SwizzleMode::Sw256BD,
            Gfx10SwizzleMode::Sw4KBS,
            Gfx10SwizzleMode::Sw4KBD,
            Gfx10SwizzleMode::Sw64KBS,
            Gfx10SwizzleMode::Sw64KBD,
        ];
        for mode in modes_2d {
            for elem_log2 in 0..=4 {
                let bpe = 1u32 << elem_log2;
                let (bw, bh, bd) = mode.block_dims(elem_log2, false).unwrap();
                assert_eq!(bd, 1);
                let block_size = mode.block_size();
                assert_eq!((bw * bh * bpe) as usize, block_size);
                let mut seen = vec![false; block_size / bpe as usize];
                for y in 0..bh {
                    for x in 0..bw {
                        let off = compute_block_offset(mode, bpe, false, x, y, 0).unwrap();
                        assert_eq!(off % bpe as usize, 0);
                        let slot = off / bpe as usize;
                        assert!(
                            !seen[slot],
                            "{mode:?} bpe={bpe} duplicate offset {off} at ({x},{y})"
                        );
                        seen[slot] = true;
                    }
                }
                assert!(seen.iter().all(|&v| v));
            }
        }
        for mode in [Gfx10SwizzleMode::Sw4KBS, Gfx10SwizzleMode::Sw64KBS] {
            for elem_log2 in 0..=4 {
                let bpe = 1u32 << elem_log2;
                let (bw, bh, bd) = mode.block_dims(elem_log2, true).unwrap();
                let block_size = mode.block_size();
                assert_eq!((bw * bh * bd * bpe) as usize, block_size);
                let mut seen = vec![false; block_size / bpe as usize];
                for z in 0..bd {
                    for y in 0..bh {
                        for x in 0..bw {
                            let off = compute_block_offset(mode, bpe, true, x, y, z).unwrap();
                            assert_eq!(off % bpe as usize, 0);
                            let slot = off / bpe as usize;
                            assert!(
                                !seen[slot],
                                "{mode:?} 3D bpe={bpe} duplicate offset {off} at ({x},{y},{z})"
                            );
                            seen[slot] = true;
                        }
                    }
                }
                assert!(seen.iter().all(|&v| v));
            }
        }
    }

    #[test]
    fn rbplus_4b_display_pattern_matches_rdna2_spec() {
        // RDNA2/GFX10.3 (RbPlus) 4B SW_*_D swaps bits 6 and 7 relative to Navi1x: X2 at bit 6, Y2 at bit 7.
        for mode in [
            Gfx10SwizzleMode::Sw256BD,
            Gfx10SwizzleMode::Sw4KBD,
            Gfx10SwizzleMode::Sw64KBD,
        ] {
            assert_eq!(compute_block_offset(mode, 4, false, 4, 0, 0), Some(1 << 6));
            assert_eq!(compute_block_offset(mode, 4, false, 0, 4, 0), Some(1 << 7));
        }
    }

    #[test]
    fn round_trip_2d_all_modes_and_bpes_npot() {
        let modes = [
            Gfx10SwizzleMode::Sw256BS,
            Gfx10SwizzleMode::Sw256BD,
            Gfx10SwizzleMode::Sw4KBS,
            Gfx10SwizzleMode::Sw4KBD,
            Gfx10SwizzleMode::Sw64KBS,
            Gfx10SwizzleMode::Sw64KBD,
        ];
        let dims = [(13u32, 7u32), (37, 19), (100, 63)];
        for (mi, &mode) in modes.iter().enumerate() {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                for &(w, h) in &dims {
                    let layout = compute_gfx10_surface_layout(mode, false, w, h, 1, 1, bpe)
                        .expect("layout should succeed");
                    let mip = &layout.mips[0];
                    let params = DetileParams2d {
                        mode,
                        elem_bytes: bpe,
                        width_el: w,
                        height_el: h,
                        padded_width_el: mip.padded_width_el,
                        base_offset: 0,
                        tail_coord_x: 0,
                        tail_coord_y: 0,
                    };
                    let linear_len = (w * h * bpe) as usize;
                    let src = synthetic_pattern(linear_len, (mi as u32 + 1) * 100 + bpe + w * 7);
                    let mut tiled = vec![0u8; layout.total_size];
                    let mut out = vec![0u8; linear_len];
                    swizzle_subresource_2d(params, &src, &mut tiled);
                    detile_subresource_2d(params, &tiled, &mut out);
                    assert_eq!(out, src, "mismatch for {mode:?} bpe={bpe} {w}x{h}");
                    assert!(subresource_has_nonzero_2d(params, &tiled));
                }
            }
        }
    }

    #[test]
    fn round_trip_multi_mip_reverse_order_and_packed_tail_bc1() {
        // Test cases in BC1 (4x4 blocks, 8 BPE) under SW_4KB_S and SW_64KB_S.
        let cases = [
            // (width_px, height_px, mips, mode, expected_first_mip_in_tail)
            (512u32, 512u32, 8u32, Gfx10SwizzleMode::Sw4KBS, 3u32),
            (128, 1024, 6, Gfx10SwizzleMode::Sw4KBS, 4),
            (64, 64, 5, Gfx10SwizzleMode::Sw4KBS, 0),
            (256, 256, 7, Gfx10SwizzleMode::Sw4KBS, 2),
            (512, 512, 8, Gfx10SwizzleMode::Sw64KBS, 1),
            (256, 256, 7, Gfx10SwizzleMode::Sw64KBS, 0),
        ];

        for (ci, &(w_px, h_px, mips, mode, expected_tail)) in cases.iter().enumerate() {
            let w_el = w_px.div_ceil(4);
            let h_el = h_px.div_ceil(4);
            let bpe = 8u32;
            let layout = compute_gfx10_surface_layout(mode, false, w_el, h_el, 1, mips, bpe)
                .expect("layout");
            assert_eq!(
                layout.first_mip_in_tail, expected_tail,
                "first_mip_in_tail for {w_px}x{h_px} mips={mips} {mode:?}"
            );

            // Verify exact reverse-order offsets and total_size.
            let block_size = mode.block_size();
            let mut expected_size = block_size;
            for i in (0..expected_tail).rev() {
                let m = &layout.mips[i as usize];
                assert!(!m.in_mip_tail);
                assert_eq!(m.macro_block_offset, expected_size);
                expected_size += (m.padded_width_el * m.padded_height_el * bpe) as usize;
            }
            assert_eq!(layout.total_size, expected_size);

            // Verify all elements across all mips occupy mutually disjoint byte slots!
            let mut owner = vec![u8::MAX; layout.total_size / bpe as usize];
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                };
                for y in 0..m.height_el {
                    for x in 0..m.width_el {
                        let (bw, bh, _) = mode.block_dims(3, false).unwrap();
                        let tx = x + m.mip_tail_coord_x;
                        let ty = y + m.mip_tail_coord_y;
                        let blk_idx = (y / bh) * (m.padded_width_el / bw) + (x / bw);
                        let off = m.macro_block_offset
                            + (blk_idx as usize) * block_size
                            + compute_block_offset(mode, bpe, false, tx % bw, ty % bh, 0).unwrap();
                        let slot = off / bpe as usize;
                        assert_eq!(
                            owner[slot],
                            u8::MAX,
                            "overlap between mip {} and mip {mip_idx} at ({x},{y}) ({w_px}x{h_px} {mode:?})",
                            owner[slot]
                        );
                        owner[slot] = mip_idx as u8;
                    }
                }
                let _ = params;
            }

            // Round-trip every mip simultaneously inside the same tiled buffer.
            let mut tiled = vec![0u8; layout.total_size];
            let mut expected_mips = Vec::with_capacity(mips as usize);
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                };
                let len = (m.width_el * m.height_el * bpe) as usize;
                let data = synthetic_pattern(len, (ci as u32 + 1) * 1000 + mip_idx as u32);
                swizzle_subresource_2d(params, &data, &mut tiled);
                expected_mips.push(data);
            }
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                };
                let mut out = vec![0u8; expected_mips[mip_idx].len()];
                detile_subresource_2d(params, &tiled, &mut out);
                assert_eq!(out, expected_mips[mip_idx], "mip {mip_idx} mismatch");
            }
        }
    }

    #[test]
    fn round_trip_2d_array_multi_mip() {
        let mode = Gfx10SwizzleMode::Sw4KBS;
        let bpe = 16u32; // BC7
        let w_el = 64u32;
        let h_el = 32u32;
        let array_size = 3u32;
        let mips = 5u32;
        let layout = compute_gfx10_surface_layout(mode, false, w_el, h_el, array_size, mips, bpe)
            .expect("array layout");
        let mut tiled = vec![0u8; layout.total_size];
        let mut expected = Vec::new();
        for slice in 0..array_size {
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: (slice as usize) * layout.slice_stride + m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                };
                let len = (m.width_el * m.height_el * bpe) as usize;
                let data = synthetic_pattern(len, slice * 500 + mip_idx as u32 + 17);
                swizzle_subresource_2d(params, &data, &mut tiled);
                expected.push(data);
            }
        }
        let mut idx = 0;
        for slice in 0..array_size {
            for m in &layout.mips {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: (slice as usize) * layout.slice_stride + m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                };
                let mut out = vec![0u8; expected[idx].len()];
                detile_subresource_2d(params, &tiled, &mut out);
                assert_eq!(out, expected[idx]);
                idx += 1;
            }
        }
    }

    #[test]
    fn round_trip_3d_thick_lut_and_multi_mip() {
        // 17x17x17 RGBA16F (8 BPE) 3D LUT under SW_4KB_S (S3 thick).
        for &(mode, w, h, d, mips) in &[
            (Gfx10SwizzleMode::Sw4KBS, 17u32, 17u32, 17u32, 1u32),
            (Gfx10SwizzleMode::Sw4KBS, 17, 17, 17, 4),
            (Gfx10SwizzleMode::Sw64KBS, 33, 19, 17, 1),
            (Gfx10SwizzleMode::Sw64KBS, 33, 19, 17, 3),
        ] {
            let bpe = 8u32;
            let layout =
                compute_gfx10_surface_layout(mode, true, w, h, d, mips, bpe).expect("3D layout");
            let mut tiled = vec![0u8; layout.total_size];
            let mut expected = Vec::new();
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams3d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    depth: m.depth,
                    padded_width_el: m.padded_width_el,
                    slice_stride: layout.slice_stride,
                    macro_block_offset: m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                    tail_coord_z: m.mip_tail_coord_z,
                };
                let len = (m.width_el * m.height_el * m.depth * bpe) as usize;
                let data = synthetic_pattern(len, 777 + mip_idx as u32 * 31 + w);
                swizzle_subresource_3d(params, &data, &mut tiled);
                expected.push(data);
            }
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams3d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    depth: m.depth,
                    padded_width_el: m.padded_width_el,
                    slice_stride: layout.slice_stride,
                    macro_block_offset: m.macro_block_offset,
                    tail_coord_x: m.mip_tail_coord_x,
                    tail_coord_y: m.mip_tail_coord_y,
                    tail_coord_z: m.mip_tail_coord_z,
                };
                let mut out = vec![0u8; expected[mip_idx].len()];
                detile_subresource_3d(params, &tiled, &mut out);
                assert_eq!(
                    out, expected[mip_idx],
                    "3D {mode:?} {w}x{h}x{d} mip {mip_idx}"
                );
                assert!(subresource_has_nonzero_3d(params, &tiled));
            }
        }
    }

    #[test]
    fn micro_tiled_multi_mip_reverse_order() {
        let mode = Gfx10SwizzleMode::Sw256BS;
        let bpe = 4u32;
        let layout =
            compute_gfx10_surface_layout(mode, false, 32, 32, 2, 4, bpe).expect("micro layout");
        assert!(layout.mips[3].macro_block_offset < layout.mips[0].macro_block_offset);
        assert_eq!(layout.mips[3].macro_block_offset, 0);
        let mut tiled = vec![0u8; layout.total_size];
        let mut expected = Vec::new();
        for slice in 0..2u32 {
            for (mip_idx, m) in layout.mips.iter().enumerate() {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: slice as usize * layout.slice_stride + m.macro_block_offset,
                    tail_coord_x: 0,
                    tail_coord_y: 0,
                };
                let data = synthetic_pattern(
                    (m.width_el * m.height_el * bpe) as usize,
                    slice * 99 + mip_idx as u32,
                );
                swizzle_subresource_2d(params, &data, &mut tiled);
                expected.push(data);
            }
        }
        let mut i = 0;
        for slice in 0..2u32 {
            for m in &layout.mips {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: bpe,
                    width_el: m.width_el,
                    height_el: m.height_el,
                    padded_width_el: m.padded_width_el,
                    base_offset: slice as usize * layout.slice_stride + m.macro_block_offset,
                    tail_coord_x: 0,
                    tail_coord_y: 0,
                };
                let mut out = vec![0u8; expected[i].len()];
                detile_subresource_2d(params, &tiled, &mut out);
                assert_eq!(out, expected[i]);
                i += 1;
            }
        }
    }

    #[test]
    fn unsupported_modes_and_truncated_buffers_fail_safely() {
        assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x100), None);
        assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x115), None); // SW_4KB_S_X
        assert_eq!(Gfx10SwizzleMode::from_d3d12_layout(0x119), None); // SW_64KB_S_X
        assert!(is_xbox_tiled_layout(0x105));
        assert!(is_xbox_tiled_layout(0x119));
        assert!(!is_xbox_tiled_layout(0x100));
        assert!(!is_xbox_tiled_layout(1));

        // 3D only supports SW_4KB_S and SW_64KB_S.
        assert!(
            compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw256BS, true, 8, 8, 8, 1, 4).is_none()
        );
        assert!(
            compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw256BD, true, 8, 8, 8, 1, 4).is_none()
        );
        assert!(
            compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw4KBD, true, 8, 8, 8, 1, 4).is_none()
        );
        assert!(
            compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw64KBD, true, 8, 8, 8, 1, 4).is_none()
        );
        assert!(
            compute_gfx10_surface_layout(Gfx10SwizzleMode::Sw4KBS, false, 8, 8, 1, 1, 3).is_none()
        );

        // Truncated guest buffer must not panic; out-of-range elements remain zero.
        let params = DetileParams2d {
            mode: Gfx10SwizzleMode::Sw4KBS,
            elem_bytes: 4,
            width_el: 32,
            height_el: 32,
            padded_width_el: 32,
            base_offset: 0,
            tail_coord_x: 0,
            tail_coord_y: 0,
        };
        let short_src = vec![0xABu8; 64];
        let mut dst = vec![0u8; 32 * 32 * 4];
        detile_subresource_2d(params, &short_src, &mut dst);
        assert_eq!(&dst[0..4], &[0xAB; 4]);
        assert_eq!(&dst[dst.len() - 4..], &[0u8; 4]);
        assert!(subresource_has_nonzero_2d(params, &short_src));
        assert!(!subresource_has_nonzero_2d(params, &[]));
    }

    #[test]
    fn packed_tail_nonzero_check_is_per_mip() {
        // 64x64 BC1 (16x16 blocks, 8 BPE) with 5 mips fits entirely in one 4KB tail block.
        let mode = Gfx10SwizzleMode::Sw4KBS;
        let bpe = 8u32;
        let layout = compute_gfx10_surface_layout(mode, false, 16, 16, 1, 5, bpe).unwrap();
        assert_eq!(layout.first_mip_in_tail, 0);
        assert_eq!(layout.total_size, 4096);

        let mut tiled = vec![0u8; layout.total_size];
        // Write only to mip 2 (not mip 0 or mip 4!).
        let m2 = &layout.mips[2];
        let p2 = DetileParams2d {
            mode,
            elem_bytes: bpe,
            width_el: m2.width_el,
            height_el: m2.height_el,
            padded_width_el: m2.padded_width_el,
            base_offset: 0,
            tail_coord_x: m2.mip_tail_coord_x,
            tail_coord_y: m2.mip_tail_coord_y,
        };
        swizzle_subresource_2d(
            p2,
            &vec![0x55u8; (m2.width_el * m2.height_el * bpe) as usize],
            &mut tiled,
        );

        for (i, m) in layout.mips.iter().enumerate() {
            let p = DetileParams2d {
                mode,
                elem_bytes: bpe,
                width_el: m.width_el,
                height_el: m.height_el,
                padded_width_el: m.padded_width_el,
                base_offset: 0,
                tail_coord_x: m.mip_tail_coord_x,
                tail_coord_y: m.mip_tail_coord_y,
            };
            assert_eq!(subresource_has_nonzero_2d(p, &tiled), i == 2, "mip {i}");
        }
    }
}
