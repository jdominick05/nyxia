use super::mode::{BLOCK_256_2D, BLOCK_256_3D, Gfx10SwizzleMode, elem_bytes_log2};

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
