//! The size a console texture takes in memory.
//!
//! A title may compare what the allocation queries and the texture layout computer state with
//! what a creation really takes from its allocator, so all of them ask [`texture_2d_bytes`].
//!
//! A tiled surface is a whole number of blocks in each direction, with the block shapes of the
//! public AMD `addrlib` non-XOR swizzle modes.

/// `D3D12_TEXTURE_LAYOUT_UNKNOWN`: the driver chooses the tiling.
const LAYOUT_UNKNOWN: u32 = 0;
/// `D3D12_TEXTURE_LAYOUT_ROW_MAJOR`.
const LAYOUT_ROW_MAJOR: u32 = 1;
/// The console's linear layout.
const LAYOUT_CONSOLE_LINEAR: u32 = 0x100;
/// Public `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`.
const LINEAR_PITCH_ALIGNMENT: u64 = 256;

/// A single-sample colour 2D texture with one mip level.
#[derive(Clone, Copy, Debug)]
pub struct Texture2d {
    /// Width in elements: texels, or blocks of a block-compressed format.
    pub width: u64,
    /// Height in elements.
    pub height: u64,
    /// Array slices.
    pub layers: u64,
    /// Bytes per element.
    pub bytes_per_element: u64,
    /// `D3D12_TEXTURE_LAYOUT`, the console's swizzle modes included.
    pub layout: u32,
    /// Render target or unordered access.
    pub gpu_written: bool,
}

/// Bytes `texture` takes, before any placement alignment.
///
/// `None` for an empty texture, an element size that is not a power of two up to 16, a layout
/// without a known block shape, or overflow.
#[must_use]
pub fn texture_2d_bytes(texture: &Texture2d) -> Option<u64> {
    let element = texture.bytes_per_element;
    if texture.width == 0 || texture.height == 0 || !element.is_power_of_two() || element > 16 {
        return None;
    }
    let layers = texture.layers.max(1);
    // Log2 of the block size: 256 B, 4 KiB or 64 KiB.
    let block_log2 = match texture.layout {
        LAYOUT_ROW_MAJOR | LAYOUT_CONSOLE_LINEAR => {
            return texture
                .width
                .checked_mul(element)?
                .checked_next_multiple_of(LINEAR_PITCH_ALIGNMENT)?
                .checked_mul(texture.height)?
                .checked_mul(layers);
        }
        // What the GPU writes is tiled in the large blocks, what is only sampled in small ones.
        LAYOUT_UNKNOWN if texture.gpu_written => 16,
        LAYOUT_UNKNOWN | 0x105 | 0x106 => 12,
        0x101 | 0x102 => 8,
        0x109 | 0x10A => 16,
        _ => return None,
    };
    let element_bits = block_log2 - element.ilog2();
    let block_width = 1u64 << element_bits.div_ceil(2);
    let block_height = 1u64 << (element_bits / 2);
    texture
        .width
        .checked_next_multiple_of(block_width)?
        .checked_mul(texture.height.checked_next_multiple_of(block_height)?)?
        .checked_mul(element)?
        .checked_mul(layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba8(width: u64, height: u64, layout: u32, gpu_written: bool) -> Option<u64> {
        texture_2d_bytes(&Texture2d {
            width,
            height,
            layers: 1,
            bytes_per_element: 4,
            layout,
            gpu_written,
        })
    }

    #[test]
    fn a_tiled_surface_is_a_whole_number_of_blocks() {
        const BLOCK_64K: u64 = 0x1_0000;
        assert_eq!(rgba8(3840, 2160, 0, true), Some(30 * 17 * BLOCK_64K));
        assert_eq!(rgba8(1920, 1080, 0, true), Some(15 * 9 * BLOCK_64K));
        assert_eq!(rgba8(2560, 1440, 0x109, false), Some(20 * 12 * BLOCK_64K));
        assert_eq!(rgba8(1920, 1080, 0, false), Some(60 * 34 * 0x1000));
        assert_eq!(rgba8(1920, 1080, 0x102, true), Some(240 * 135 * 0x100));
    }

    #[test]
    fn a_linear_surface_has_aligned_rows() {
        assert_eq!(rgba8(40, 3, 1, true), Some(256 * 3));
        assert_eq!(rgba8(3840, 2160, 0x100, false), Some(3840 * 4 * 2160));
    }

    #[test]
    fn unknown_shapes_have_no_size() {
        assert_eq!(rgba8(64, 64, 0x11B, true), None);
        assert_eq!(rgba8(0, 64, 0, true), None);
        let three_floats = Texture2d {
            width: 64,
            height: 64,
            layers: 1,
            bytes_per_element: 12,
            layout: 0,
            gpu_written: false,
        };
        assert_eq!(texture_2d_bytes(&three_floats), None);
    }
}
