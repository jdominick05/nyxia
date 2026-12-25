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
pub(super) const BLOCK_256_2D: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
/// 256-byte 3D micro-block dimensions `(w, h, d)` indexed by `elem_log2 = 0..=4`.
pub(super) const BLOCK_256_3D: [(u32, u32, u32); 5] =
    [(8, 4, 8), (4, 4, 8), (4, 4, 4), (4, 2, 4), (2, 2, 4)];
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

/// Build separable intra-block offset LUTs `(x_lut, y_lut, z_lut)` so any coordinate's offset
/// within a block is simply `x_lut[x] | y_lut[y] | z_lut[z]`.
///
/// Maximum block extents across all supported modes: `w <= 256`, `h <= 256`, `d <= 32`.
pub(super) fn build_offset_luts(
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
