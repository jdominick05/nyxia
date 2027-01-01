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

mod detile2d;
mod detile3d;
mod layout;
mod mode;
mod sparse;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use detile2d::swizzle_subresource_2d;
pub(crate) use detile2d::{
    DetileParams2d, covering_byte_range_2d, detile_subresource_2d, detile_subresource_2d_sparse,
    subresource_has_nonzero_2d, subresource_has_nonzero_2d_sparse,
};
#[cfg(test)]
pub(crate) use detile3d::swizzle_subresource_3d;
pub(crate) use detile3d::{
    DetileParams3d, covering_byte_range_3d, detile_subresource_3d, detile_subresource_3d_sparse,
    subresource_has_nonzero_3d, subresource_has_nonzero_3d_sparse,
};
#[allow(unused_imports)]
pub(crate) use layout::{Gfx10MipLayout, Gfx10SurfaceLayout, is_in_mip_tail, mip_tail_coords};
pub(crate) use layout::{compute_gfx10_surface_layout, max_num_mips_in_tail, mip_tail_dim};
#[cfg(test)]
pub(crate) use mode::compute_block_offset;
pub(crate) use mode::{Gfx10SwizzleMode, elem_bytes_log2, is_xbox_tiled_layout};
