use std::ops::Range;

use super::mode::{Gfx10SwizzleMode, build_offset_luts, elem_bytes_log2};
use super::sparse::SparseRunCursor;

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

/// Detile a 2D GFX10 swizzled subresource from sparse committed `(offset, bytes)` runs.
///
/// Bytes falling inside uncommitted gaps between runs are left zeroed in `dst`.
pub(crate) fn detile_subresource_2d_sparse(
    params: DetileParams2d,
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
    let dst_len = dst.len();
    let mut cursor = SparseRunCursor::new(runs);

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
            let d_off = x * bpe;
            cursor.copy_into(s_off, &mut dst_row[d_off..d_off + bpe]);
        }
    }
}

/// Return `true` if any committed byte belonging to this 2D subresource across `runs` is non-zero.
pub(crate) fn subresource_has_nonzero_2d_sparse(
    params: DetileParams2d,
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
    let mut cursor = SparseRunCursor::new(runs);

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
            if cursor.any_nonzero(s_off, bpe) {
                return true;
            }
        }
    }
    false
}
