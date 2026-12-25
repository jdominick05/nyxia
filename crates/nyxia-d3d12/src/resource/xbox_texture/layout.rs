//! Subresource layout computation for linear and GFX10-tiled Xbox UMA textures.

use super::super::gfx10_swizzle::{
    Gfx10SwizzleMode, compute_gfx10_surface_layout, is_xbox_tiled_layout,
};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, dxgi_format_block_info, is_linear_texture_layout,
};

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(super) const fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    (a / gcd_u64(a, b)).checked_mul(b)
}

/// Return `true` if `bytes` contains at least one non-zero byte.
pub(crate) fn has_any_nonzero_byte(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    if chunks.any(|c| u64::from_ne_bytes(c.try_into().unwrap()) != 0) {
        return true;
    }
    chunks.remainder().iter().any(|&b| b != 0)
}

/// Per-subresource layout metadata for an Xbox UMA placed or committed texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureSubresourceLayout {
    pub(crate) mip: u32,
    pub(crate) array_slice: u32,
    pub(crate) offset: usize,
    pub(crate) row_pitch: u32,
    pub(crate) slice_2d_size: usize,
    pub(crate) size: usize,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    /// Padded width/height/depth in elements (or BCn blocks) for GFX10 tiled textures.
    pub(crate) padded_width: u32,
    pub(crate) padded_height: u32,
    pub(crate) padded_depth: u32,
    /// Byte stride between array slices (2D thin) or `block_slices`-thick groups (3D thick).
    pub(crate) slice_stride: usize,
    /// Hardware macro-block offset added to `slice_id * slice_stride` for GFX10 tiled textures.
    pub(crate) macro_block_offset: usize,
    pub(crate) mip_tail_coord_x: u32,
    pub(crate) mip_tail_coord_y: u32,
    pub(crate) mip_tail_coord_z: u32,
    pub(crate) in_mip_tail: bool,
    /// Tightly-packed linear snapshot offset and byte length (used for tiled dirty tracking).
    pub(crate) logical_offset: usize,
    pub(crate) logical_size: usize,
}

/// Full subresource layout table for an Xbox UMA placed or committed texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureLayout {
    pub(crate) mip_levels: u32,
    pub(crate) array_size: u32,
    pub(crate) total_size: usize,
    pub(crate) swizzle_mode: Option<Gfx10SwizzleMode>,
    pub(crate) is_3d: bool,
    pub(crate) block_dim: u32,
    pub(crate) block_bytes: u32,
    pub(crate) block_width: u32,
    pub(crate) block_height: u32,
    pub(crate) block_slices: u32,
    pub(crate) slice_stride: usize,
    pub(crate) first_mip_in_tail: u32,
    pub(crate) logical_total_size: usize,
    pub(crate) subresources: Vec<XboxTextureSubresourceLayout>,
}

impl XboxTextureLayout {
    /// Return `true` when this layout uses a supported GFX10 hardware swizzle mode.
    #[inline]
    pub(crate) const fn is_tiled(&self) -> bool {
        self.swizzle_mode.is_some()
    }
}

/// Compute the guest UMA subresource layout for a non-MSAA color texture descriptor.
///
/// Supports linear (`ROW_MAJOR`, `XBOX_LINEAR`, `UNKNOWN` tight-pitch fallback) and the six
/// non-XOR AMD GFX10/RDNA2 swizzle modes (`0x101`, `0x102`, `0x105`, `0x106`, `0x109`, `0x10A`).
/// Fails closed (returns `None`) for unsupported Xbox tiled layouts (`0x101..=0x1FF`),
/// non-texture dimensions, MSAA textures, depth-stencil/typeless formats, unknown DXGI formats,
/// or overflowing dimensions.
pub(crate) fn compute_xbox_texture_layout(rd: &D3D12_RESOURCE_DESC) -> Option<XboxTextureLayout> {
    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) || rd.width == 0
        || rd.sample_desc.count > 1
        || (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
        || crate::trace::is_typeless_or_depth_dxgi_format(rd.format)
    {
        return None;
    }
    let (block_dim, block_bytes) = dxgi_format_block_info(rd.format)?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = u32::try_from(rd.width).ok()?.max(1);
    let base_h = if is_1d { 1 } else { rd.height.max(1) };
    let base_d = if is_3d {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let array_size = if is_3d {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let mip_levels = if rd.mip_levels == 0 {
        32 - base_w.max(base_h).max(base_d).leading_zeros()
    } else {
        u32::from(rd.mip_levels)
    };

    if is_xbox_tiled_layout(rd.layout) {
        let mode = Gfx10SwizzleMode::from_d3d12_layout(rd.layout)?;
        let base_w_el = base_w.div_ceil(block_dim);
        let base_h_el = base_h.div_ceil(block_dim);
        let depth_or_array = if is_3d { base_d } else { array_size };
        let surf = compute_gfx10_surface_layout(
            mode,
            is_3d,
            base_w_el,
            base_h_el,
            depth_or_array,
            mip_levels,
            block_bytes,
        )?;
        let sub_count = usize::try_from(array_size)
            .ok()?
            .checked_mul(usize::try_from(mip_levels).ok()?)?;
        let mut subresources = Vec::with_capacity(sub_count);
        let mut logical_cursor = 0usize;
        for array_slice in 0..array_size {
            let slice_base = (array_slice as usize).checked_mul(surf.slice_stride)?;
            for mip in 0..mip_levels {
                let (width, height, depth) = if mip >= 32 {
                    (1, 1, 1)
                } else {
                    (
                        (base_w >> mip).max(1),
                        (base_h >> mip).max(1),
                        if is_3d { (base_d >> mip).max(1) } else { 1 },
                    )
                };
                let m = &surf.mips[mip as usize];
                let row_bytes = m.width_el.checked_mul(block_bytes)?;
                let rows = m.height_el;
                let slice_2d_size =
                    usize::try_from(u64::from(row_bytes).checked_mul(u64::from(rows))?).ok()?;
                let logical_size = slice_2d_size.checked_mul(usize::try_from(depth).ok()?)?;
                let logical_offset = logical_cursor;
                logical_cursor = logical_cursor.checked_add(logical_size)?;
                let offset = if is_3d {
                    m.macro_block_offset
                } else {
                    slice_base.checked_add(m.macro_block_offset)?
                };
                subresources.push(XboxTextureSubresourceLayout {
                    mip,
                    array_slice,
                    offset,
                    row_pitch: row_bytes,
                    slice_2d_size,
                    size: if m.in_mip_tail {
                        logical_size
                    } else {
                        m.padded_size
                    },
                    row_bytes,
                    rows,
                    width,
                    height,
                    depth,
                    padded_width: m.padded_width_el,
                    padded_height: m.padded_height_el,
                    padded_depth: m.padded_depth,
                    slice_stride: surf.slice_stride,
                    macro_block_offset: m.macro_block_offset,
                    mip_tail_coord_x: m.mip_tail_coord_x,
                    mip_tail_coord_y: m.mip_tail_coord_y,
                    mip_tail_coord_z: m.mip_tail_coord_z,
                    in_mip_tail: m.in_mip_tail,
                    logical_offset,
                    logical_size,
                });
            }
        }
        return Some(XboxTextureLayout {
            mip_levels,
            array_size,
            total_size: surf.total_size,
            swizzle_mode: Some(mode),
            is_3d,
            block_dim,
            block_bytes,
            block_width: surf.block_width,
            block_height: surf.block_height,
            block_slices: surf.block_slices,
            slice_stride: surf.slice_stride,
            first_mip_in_tail: surf.first_mip_in_tail,
            logical_total_size: logical_cursor,
            subresources,
        });
    }

    let linear = is_linear_texture_layout(rd.layout);

    struct MipEntry {
        mip: u32,
        mip_offset: usize,
        row_pitch: u32,
        slice_2d_size: usize,
        size: usize,
        row_bytes: u32,
        blocks_w: u32,
        rows: u32,
        width: u32,
        height: u32,
        depth: u32,
    }

    let mut mips = Vec::with_capacity(usize::try_from(mip_levels).ok()?);
    let mut mip_offset = 0usize;
    for mip in 0..mip_levels {
        let (width, height, depth) = if mip >= 32 {
            (1, 1, 1)
        } else {
            (
                (base_w >> mip).max(1),
                (base_h >> mip).max(1),
                if is_3d { (base_d >> mip).max(1) } else { 1 },
            )
        };
        let blocks_w = width.div_ceil(block_dim);
        let rows = height.div_ceil(block_dim);
        let row_bytes = blocks_w.checked_mul(block_bytes)?;
        let row_pitch = if linear {
            row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)?
        } else {
            row_bytes
        };
        let slice_2d_size =
            usize::try_from(u64::from(row_pitch).checked_mul(u64::from(rows))?).ok()?;
        let size = slice_2d_size.checked_mul(usize::try_from(depth).ok()?)?;
        mips.push(MipEntry {
            mip,
            mip_offset,
            row_pitch,
            slice_2d_size,
            size,
            row_bytes,
            blocks_w,
            rows,
            width,
            height,
            depth,
        });
        mip_offset = mip_offset.checked_add(size)?;
    }

    let slice_stride = mip_offset;
    let total_size = slice_stride.checked_mul(usize::try_from(array_size).ok()?)?;
    if total_size == 0 || total_size > isize::MAX as usize {
        return None;
    }

    let sub_count = usize::try_from(array_size)
        .ok()?
        .checked_mul(usize::try_from(mip_levels).ok()?)?;
    let mut subresources = Vec::with_capacity(sub_count);
    for array_slice in 0..array_size {
        let slice_base = (array_slice as usize).checked_mul(slice_stride)?;
        for entry in &mips {
            let offset = slice_base.checked_add(entry.mip_offset)?;
            subresources.push(XboxTextureSubresourceLayout {
                mip: entry.mip,
                array_slice,
                offset,
                row_pitch: entry.row_pitch,
                slice_2d_size: entry.slice_2d_size,
                size: entry.size,
                row_bytes: entry.row_bytes,
                rows: entry.rows,
                width: entry.width,
                height: entry.height,
                depth: entry.depth,
                padded_width: entry.blocks_w,
                padded_height: entry.rows,
                padded_depth: entry.depth,
                slice_stride,
                macro_block_offset: entry.mip_offset,
                mip_tail_coord_x: 0,
                mip_tail_coord_y: 0,
                mip_tail_coord_z: 0,
                in_mip_tail: false,
                logical_offset: offset,
                logical_size: entry.size,
            });
        }
    }

    Some(XboxTextureLayout {
        mip_levels,
        array_size,
        total_size,
        swizzle_mode: None,
        is_3d,
        block_dim,
        block_bytes,
        block_width: 1,
        block_height: 1,
        block_slices: 1,
        slice_stride,
        first_mip_in_tail: mip_levels,
        logical_total_size: total_size,
        subresources,
    })
}
