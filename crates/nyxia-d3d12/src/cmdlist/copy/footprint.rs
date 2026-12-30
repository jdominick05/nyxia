//! Texture/buffer copy footprint arithmetic, block-compressed edge clamping, and staging pitches.

use crate::types::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
use gantry_host_api::GpuError;
use gantry_host_api::command::{Extent3, Offset3};
use gantry_host_api::resource::{Format, TextureAspect};

/// Bytes per copy unit for `format` and `aspect` (`block_bytes` for colour, texel bytes for
/// depth/stencil planes).
pub(super) const fn format_copy_unit_bytes(format: Format, aspect: TextureAspect) -> Option<u32> {
    match aspect {
        TextureAspect::Color => format.block_bytes(),
        TextureAspect::Depth | TextureAspect::Stencil => format.texel_size(aspect),
        TextureAspect::DepthStencil => None,
    }
}

/// Clamp a block-rounded copy extent to the texture subresource's mip dimensions when copying
/// a block-compressed texture whose mip width or height is not a multiple of the block size
/// (for example `6x6`, `3x3`, `2x2`, or `1x1` mips of a BC1-BC7 texture).
///
/// D3D12 `GetCopyableFootprints` and block-aligned `D3D12_BOX` arguments round dimensions up to
/// whole 4x4 blocks, whereas `HostGpu` validates `offset + extent <= mip_extent` while permitting
/// partial edge blocks when `offset + extent == mip_extent`. Genuinely out-of-bounds extents
/// exceeding the block-rounded mip ceiling are left untouched so the host still rejects them.
pub(super) fn clamp_bc_edge_extent(
    format: Format,
    mip_extent: Extent3,
    tex_offset: Offset3,
    extent: Extent3,
) -> Extent3 {
    let (bw, bh) = format.block_extent();
    if bw <= 1 && bh <= 1 {
        return extent;
    }
    let clamp_axis = |off: u32, ext: u32, mip_dim: u32, block: u32| -> u32 {
        if off >= mip_dim {
            return ext;
        }
        let avail = mip_dim - off;
        if ext <= avail {
            return ext;
        }
        let Some(end) = off.checked_add(ext) else {
            return ext;
        };
        let Some(rounded_dim) = mip_dim.checked_next_multiple_of(block) else {
            return ext;
        };
        if end <= rounded_dim { avail } else { ext }
    };
    Extent3::new(
        clamp_axis(tex_offset.x, extent.width, mip_extent.width, bw),
        clamp_axis(tex_offset.y, extent.height, mip_extent.height, bh),
        extent.depth,
    )
}

/// Compute the buffer `slice_pitch` (in bytes, measured in block rows of the placed footprint) and
/// the byte offset of `origin` (`DstX/DstY/DstZ` for texture-to-buffer copies, or `pSrcBox`
/// origin for buffer-to-texture copies) within `fp`.
pub(super) fn footprint_slice_pitch_and_origin_offset(
    format: Format,
    aspect: TextureAspect,
    fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    extent: Extent3,
    origin: Offset3,
) -> Result<(u32, u64), GpuError> {
    let (bw, bh) = format.block_extent();
    if !origin.x.is_multiple_of(bw) || !origin.y.is_multiple_of(bh) {
        return Err(GpuError::InvalidArgument(
            "block-compressed copy offset must be block-aligned",
        ));
    }
    let Some(unit) = format_copy_unit_bytes(format, aspect) else {
        return Err(GpuError::InvalidArgument("invalid texture copy aspect"));
    };
    // A copy of one slice from the front of the footprint never steps between slices: its pitch
    // is that of the rows copied, not of the whole footprint.
    let slice_rows = if extent.depth <= 1 && origin.z == 0 {
        extent.height
    } else {
        fp.height.max(extent.height)
    };
    let fp_block_rows = slice_rows.max(1).div_ceil(bh);
    let slice_pitch = fp
        .row_pitch
        .checked_mul(fp_block_rows)
        .ok_or(GpuError::OutOfRange)?;
    let origin_z_bytes = u64::from(origin.z)
        .checked_mul(u64::from(slice_pitch))
        .ok_or(GpuError::OutOfRange)?;
    let origin_y_bytes = u64::from(origin.y / bh)
        .checked_mul(u64::from(fp.row_pitch))
        .ok_or(GpuError::OutOfRange)?;
    let origin_x_bytes = u64::from(origin.x / bw)
        .checked_mul(u64::from(unit))
        .ok_or(GpuError::OutOfRange)?;
    let origin_off = origin_z_bytes
        .checked_add(origin_y_bytes)
        .and_then(|v| v.checked_add(origin_x_bytes))
        .ok_or(GpuError::OutOfRange)?;
    Ok((slice_pitch, origin_off))
}

/// Conservative buffer byte span covered by a `BufferTextureCopy` for shadow-arena tracking,
/// counting block rows for block-compressed formats instead of raw texel rows.
pub(super) fn buffer_texture_copy_byte_span(
    format: Format,
    row_pitch: u32,
    slice_pitch: u32,
    extent: Extent3,
) -> u64 {
    let (_, bh) = format.block_extent();
    let depth = u64::from(extent.depth.max(1));
    let block_rows = u64::from(extent.height.max(1).div_ceil(bh));
    let slice = u64::from(slice_pitch).max(u64::from(row_pitch).saturating_mul(block_rows));
    slice.saturating_mul(depth)
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Compute a staging `row_pitch` satisfying both D3D12's 256-byte pitch alignment and `HostGpu`'s
/// requirement that `row_pitch` be a multiple of `bpp` (matters for 12-byte `R32G32B32Float`).
pub(super) fn uav_staging_row_pitch(row_bytes: u64, bpp: u32) -> Option<u32> {
    let align_base = u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let bpp_u64 = u64::from(bpp);
    if bpp_u64 == 0 {
        return None;
    }
    let align = (align_base / gcd_u64(align_base, bpp_u64)).checked_mul(bpp_u64)?;
    let rem = row_bytes % align;
    let pitch = if rem == 0 {
        row_bytes
    } else {
        row_bytes.checked_add(align - rem)?
    };
    u32::try_from(pitch).ok()
}
