use std::ffi::c_void;

use super::{D3D12_GPU_VIRTUAL_ADDRESS, DXGI_FORMAT};

/// `D3D12_DESCRIPTOR_HEAP_TYPE`.
pub type D3D12_DESCRIPTOR_HEAP_TYPE = u32;
/// CBV / SRV / UAV heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: D3D12_DESCRIPTOR_HEAP_TYPE = 0;
/// Sampler heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: D3D12_DESCRIPTOR_HEAP_TYPE = 1;
/// Render target view heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: D3D12_DESCRIPTOR_HEAP_TYPE = 2;
/// Depth stencil view heap.
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: D3D12_DESCRIPTOR_HEAP_TYPE = 3;
/// Number of public `D3D12_DESCRIPTOR_HEAP_TYPE` values (`CBV_SRV_UAV`..=`DSV`).
///
/// Reference/test documentation only; descriptor handles always use the uniform
/// 32-byte stride in [`crate::heap::DESCRIPTOR_HANDLE_INCREMENT`].
pub const D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES: u32 = 4;

/// `D3D12_DESCRIPTOR_HEAP_FLAGS`.
pub type D3D12_DESCRIPTOR_HEAP_FLAGS = u32;
/// CPU-only heap.
pub const D3D12_DESCRIPTOR_HEAP_FLAG_NONE: D3D12_DESCRIPTOR_HEAP_FLAGS = 0;
/// Shader-visible heap.
pub const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: D3D12_DESCRIPTOR_HEAP_FLAGS = 1;

/// `D3D12_DESCRIPTOR_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_DESCRIPTOR_HEAP_DESC {
    /// Heap type.
    pub ty: D3D12_DESCRIPTOR_HEAP_TYPE,
    /// Slot count.
    pub num_descriptors: u32,
    /// Flags.
    pub flags: D3D12_DESCRIPTOR_HEAP_FLAGS,
    /// Node mask.
    pub node_mask: u32,
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_CONSTANT_BUFFER_VIEW_DESC {
    /// GPU virtual address of buffer.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` (subset for buffer and 2D texture SRVs).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_SHADER_RESOURCE_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`1` = Buffer, `4` = Texture2D).
    pub view_dimension: u32,
    /// Shader 4-component mapping (`0x1688` = identity).
    pub shader_4_component_mapping: u32,
    /// First element (Buffer) or most detailed mip (Texture2D).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or mip levels (Texture2D).
    pub num_elements_or_mips: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed).
    pub structure_byte_stride: u32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` (subset for buffer and 2D texture UAVs).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_UNORDERED_ACCESS_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`1` = Buffer, `4` = Texture2D).
    pub view_dimension: u32,
    /// First element (Buffer) or mip slice (Texture2D).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or plane slice (Texture2D).
    pub num_elements_or_plane: u32,
    /// Structure byte stride (Buffer).
    pub structure_byte_stride: u32,
}

/// `D3D12_SRV_DIMENSION_BUFFER` (`1`).
pub const D3D12_SRV_DIMENSION_BUFFER: u32 = 1;
/// `D3D12_SRV_DIMENSION_TEXTURE1D` (`2`).
pub const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
/// `D3D12_SRV_DIMENSION_TEXTURE1DARRAY`.
pub const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
/// `D3D12_SRV_DIMENSION_TEXTURE2D` (`4`).
pub const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
/// `D3D12_SRV_DIMENSION_TEXTURE2DARRAY` (`5`).
pub const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
/// `D3D12_SRV_DIMENSION_TEXTURE3D` (`8`).
pub const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
/// `D3D12_SRV_DIMENSION_TEXTURECUBE` (`9`).
pub const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
/// `D3D12_SRV_DIMENSION_TEXTURECUBEARRAY` (`10`).
pub const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (`11`).
pub const D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 11;
/// `D3D12_UAV_DIMENSION_BUFFER` (`1`).
pub const D3D12_UAV_DIMENSION_BUFFER: u32 = 1;
/// `D3D12_UAV_DIMENSION_TEXTURE1D` (`2`).
pub const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
/// `D3D12_UAV_DIMENSION_TEXTURE1DARRAY` (`3`).
pub const D3D12_UAV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
/// `D3D12_UAV_DIMENSION_TEXTURE2D` (`4`).
pub const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
/// `D3D12_UAV_DIMENSION_TEXTURE2DARRAY` (`5`).
pub const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
/// `D3D12_UAV_DIMENSION_TEXTURE3D` (`8`).
pub const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;
/// `D3D12_BUFFER_SRV_FLAG_RAW` (`1`).
pub const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 1;
/// `D3D12_BUFFER_UAV_FLAG_RAW` (`1`).
pub const D3D12_BUFFER_UAV_FLAG_RAW: u32 = 1;

/// Xbox-origin extended shader resource view descriptor (`ID3D12Device` slot 70).
///
/// Prefix `0x00..0x20` matches [`D3D12_SHADER_RESOURCE_VIEW_DESC`] byte-for-byte; total size is
/// `0x40` (64 bytes, `#[repr(C)]`, alignment 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_SHADER_RESOURCE_VIEW_DESC_X {
    /// Format (`+0x00`).
    pub format: DXGI_FORMAT,
    /// View dimension (`+0x04`: `1` = `D3D12_SRV_DIMENSION_BUFFER`).
    pub view_dimension: u32,
    /// Shader 4-component mapping (`+0x08`: `0x1688` = identity).
    pub shader_4_component_mapping: u32,
    /// Alignment padding before 8-byte `first_element_or_mip` (`+0x0C`).
    pub _pad0: u32,
    /// First element (Buffer) or most detailed mip (Texture) (`+0x10`).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or mip levels (Texture) (`+0x18`).
    pub num_elements_or_mips: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed) (`+0x1C`).
    pub structure_byte_stride: u32,
    /// Buffer SRV flags (`+0x20`: `1` = `D3D12_BUFFER_SRV_FLAG_RAW`).
    pub flags: u32,
    /// Alignment padding before 8-byte `gpu_virtual_address` (`+0x24`).
    pub _pad1: u32,
    /// Base GPU virtual address of the underlying resource (`+0x28`).
    pub gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Additional descriptor metadata word (`+0x30`).
    pub metadata: u32,
    /// Reserved trailing words (`+0x34..+0x40`).
    pub reserved: [u32; 3],
}

/// Xbox-origin extended unordered access view descriptor (`ID3D12Device` slot 71).
///
/// Prefix `0x00..0x18` matches [`D3D12_UNORDERED_ACCESS_VIEW_DESC`] byte-for-byte; total size is
/// `0x40` (64 bytes, `#[repr(C)]`, alignment 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
    /// Format (`+0x00`).
    pub format: DXGI_FORMAT,
    /// View dimension (`+0x04`: `1` = `D3D12_UAV_DIMENSION_BUFFER`).
    pub view_dimension: u32,
    /// First element (Buffer) or mip slice (Texture) (`+0x08`).
    pub first_element_or_mip: u64,
    /// Number of elements (Buffer) or plane slice (Texture) (`+0x10`).
    pub num_elements_or_plane: u32,
    /// Structure byte stride (Buffer, 0 for raw/typed) (`+0x14`).
    pub structure_byte_stride: u32,
    /// Counter byte offset inside the counter resource (`+0x18`).
    pub counter_offset_in_bytes: u64,
    /// Buffer UAV flags (`+0x20`: `1` = `D3D12_BUFFER_UAV_FLAG_RAW`).
    pub flags: u32,
    /// Alignment padding before 8-byte `gpu_virtual_address` (`+0x24`).
    pub _pad1: u32,
    /// Base GPU virtual address of the underlying resource (`+0x28`).
    pub gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Optional GPU virtual address of the counter resource (`+0x30`).
    pub counter_gpu_virtual_address: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Reserved trailing words (`+0x38..+0x40`).
    pub reserved: [u32; 2],
}

/// `D3D12_RENDER_TARGET_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RENDER_TARGET_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`4` = Texture2D).
    pub view_dimension: u32,
    /// Mip slice.
    pub mip_slice: u32,
    /// Plane slice.
    pub plane_slice: u32,
}

/// `D3D12_DSV_DIMENSION_UNKNOWN` (`0`).
pub const D3D12_DSV_DIMENSION_UNKNOWN: u32 = 0;
/// `D3D12_DSV_DIMENSION_TEXTURE1D` (`1`).
pub const D3D12_DSV_DIMENSION_TEXTURE1D: u32 = 1;
/// `D3D12_DSV_DIMENSION_TEXTURE1DARRAY` (`2`).
pub const D3D12_DSV_DIMENSION_TEXTURE1DARRAY: u32 = 2;
/// `D3D12_DSV_DIMENSION_TEXTURE2D` (`3`).
pub const D3D12_DSV_DIMENSION_TEXTURE2D: u32 = 3;
/// `D3D12_DSV_DIMENSION_TEXTURE2DARRAY` (`4`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DARRAY: u32 = 4;
/// `D3D12_DSV_DIMENSION_TEXTURE2DMS` (`5`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;
/// `D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY` (`6`).
pub const D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY: u32 = 6;

/// `D3D12_DEPTH_STENCIL_VIEW_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_DEPTH_STENCIL_VIEW_DESC {
    /// Format.
    pub format: DXGI_FORMAT,
    /// View dimension (`3` = Texture2D, `4` = Texture2DArray).
    pub view_dimension: u32,
    /// Flags.
    pub flags: u32,
    /// Mip slice (or `FirstArraySlice` for `Texture2DMSArray`).
    pub mip_slice: u32,
    /// First array slice (or `ArraySize` for `Texture2DMSArray`).
    pub first_array_slice: u32,
    /// Array size for `Texture1DArray` / `Texture2DArray`.
    pub array_size: u32,
}

/// `D3D12_CLEAR_FLAGS` for `ClearDepthStencilView`.
pub type D3D12_CLEAR_FLAGS = u32;
/// Clear depth plane.
pub const D3D12_CLEAR_FLAG_DEPTH: D3D12_CLEAR_FLAGS = 0x1;
/// Clear stencil plane.
pub const D3D12_CLEAR_FLAG_STENCIL: D3D12_CLEAR_FLAGS = 0x2;

/// `D3D12_SHADER_BYTECODE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_SHADER_BYTECODE {
    /// Pointer to shader bytecode (SPIR-V words or `NYXS` blob).
    pub shader_bytecode: *const c_void,
    /// Byte length of shader bytecode.
    pub byte_length: usize,
}

impl Default for D3D12_SHADER_BYTECODE {
    fn default() -> Self {
        Self {
            shader_bytecode: std::ptr::null(),
            byte_length: 0,
        }
    }
}

/// `ResourceMinLODClamp` of a texture SRV, or 0 for a dimension without one. The union starts
/// at byte 16, and the field's place in it depends on the view dimension.
///
/// # Safety
/// `desc` points to a whole `D3D12_SHADER_RESOURCE_VIEW_DESC` or the longer Xbox one: at least
/// 40 bytes, which is more than the Rust struct of the first name declares.
pub(crate) unsafe fn srv_resource_min_lod(desc: *const u8, view_dimension: u32) -> f32 {
    let word = match view_dimension {
        D3D12_SRV_DIMENSION_TEXTURE1D
        | D3D12_SRV_DIMENSION_TEXTURE3D
        | D3D12_SRV_DIMENSION_TEXTURECUBE => 2,
        D3D12_SRV_DIMENSION_TEXTURE2D => 3,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => 4,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => 5,
        _ => return 0.0,
    };
    // SAFETY: the caller's descriptor covers the 24 bytes of the union.
    unsafe { desc.add(16 + 4 * word).cast::<f32>().read_unaligned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_minimum_lod_is_read_where_each_dimension_keeps_it() {
        // The 40 bytes of a descriptor, with each union word holding its own index.
        let mut desc = [0u32; 10];
        for (index, word) in desc[4..].iter_mut().enumerate() {
            *word = (index as f32).to_bits();
        }
        for (dimension, expected) in [
            (D3D12_SRV_DIMENSION_BUFFER, 0.0),
            (D3D12_SRV_DIMENSION_TEXTURE1D, 2.0),
            (D3D12_SRV_DIMENSION_TEXTURE1DARRAY, 4.0),
            (D3D12_SRV_DIMENSION_TEXTURE2D, 3.0),
            (D3D12_SRV_DIMENSION_TEXTURE2DARRAY, 5.0),
            (D3D12_SRV_DIMENSION_TEXTURE3D, 2.0),
            (D3D12_SRV_DIMENSION_TEXTURECUBE, 2.0),
            (D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, 4.0),
        ] {
            // SAFETY: the array is as long as a whole descriptor.
            let found = unsafe { srv_resource_min_lod(desc.as_ptr().cast(), dimension) };
            assert_eq!(found, expected, "dimension {dimension}");
        }
    }
}
