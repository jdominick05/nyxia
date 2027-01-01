use std::ops::Range;

use super::mode::{Gfx10SwizzleMode, build_offset_luts, elem_bytes_log2};
use super::sparse::SparseRunCursor;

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

/// Detile a 3D GFX10 thick (`S3`) subresource from sparse committed `(offset, bytes)` runs.
///
/// Bytes falling inside uncommitted gaps between runs are left zeroed in `dst`.
pub(crate) fn detile_subresource_3d_sparse(
    params: DetileParams3d,
    runs: &[(usize, &[u8])],
    dst: &mut [u8],
) {
    if runs.is_empty() {
        return;
    }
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
    let dst_len = dst.len();
    let mut cursor = SparseRunCursor::new(runs);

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
                let d_off = x * bpe;
                cursor.copy_into(s_off, &mut dst_row[d_off..d_off + bpe]);
            }
        }
    }
}

/// Return `true` if any committed byte belonging to this 3D subresource across `runs` is non-zero.
pub(crate) fn subresource_has_nonzero_3d_sparse(
    params: DetileParams3d,
    runs: &[(usize, &[u8])],
) -> bool {
    if runs.is_empty() {
        return false;
    }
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
    let mut cursor = SparseRunCursor::new(runs);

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
                if cursor.any_nonzero(s_off, bpe) {
                    return true;
                }
            }
        }
    }
    false
}
