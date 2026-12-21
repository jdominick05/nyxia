// ============================================================================
// Command signatures (`ID3D12CommandSignature`) & query heaps (`ID3D12QueryHeap`)
// ============================================================================

/// Indirect argument kind (`D3D12_INDIRECT_ARGUMENT_TYPE`).
pub type D3D12_INDIRECT_ARGUMENT_TYPE = u32;

/// Indirect `DrawInstanced` arguments (`D3D12_DRAW_ARGUMENTS`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: D3D12_INDIRECT_ARGUMENT_TYPE = 0;
/// Indirect `DrawIndexedInstanced` arguments (`D3D12_DRAW_INDEXED_ARGUMENTS`, 20 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: D3D12_INDIRECT_ARGUMENT_TYPE = 1;
/// Indirect `Dispatch` arguments (`D3D12_DISPATCH_ARGUMENTS`, 12 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: D3D12_INDIRECT_ARGUMENT_TYPE = 2;
/// Indirect `IASetVertexBuffers` view (`D3D12_VERTEX_BUFFER_VIEW`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 3;
/// Indirect `IASetIndexBuffer` view (`D3D12_INDEX_BUFFER_VIEW`, 16 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 4;
/// Indirect root 32-bit constants.
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: D3D12_INDIRECT_ARGUMENT_TYPE = 5;
/// Indirect root CBV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 6;
/// Indirect root SRV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 7;
/// Indirect root UAV GPU virtual address (8 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: D3D12_INDIRECT_ARGUMENT_TYPE = 8;
/// Indirect `DispatchRays` arguments (`D3D12_DISPATCH_RAYS_DESC`, 104 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: D3D12_INDIRECT_ARGUMENT_TYPE = 9;
/// Indirect `DispatchMesh` arguments (`D3D12_DISPATCH_MESH_ARGUMENTS`, 12 bytes).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: D3D12_INDIRECT_ARGUMENT_TYPE = 10;
/// Indirect incrementing root constant (0 bytes in indirect argument buffer).
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT: D3D12_INDIRECT_ARGUMENT_TYPE = 11;
/// Nyxia-owned Xbox device extended indirect action discriminant (`0x69` / `105`).
///
/// Only accepted on [`crate::device::DeviceOrigin::Xbox`] devices as a terminal 12-byte indirect
/// action; Windows-origin devices reject it with `E_INVALIDARG`. No official Xbox enum name is
/// claimed.
pub const D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105: D3D12_INDIRECT_ARGUMENT_TYPE = 0x69;

/// Vertex buffer payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER {
    /// Input assembler slot index.
    pub slot: u32,
}

/// Root constant payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_CONSTANT {
    /// Root parameter index.
    pub root_parameter_index: u32,
    /// Destination offset in 32-bit values.
    pub dest_offset_in_32bit_values: u32,
    /// Number of 32-bit values to set.
    pub num_32bit_values_to_set: u32,
}

/// Root descriptor payload (CBV/SRV/UAV) for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
    /// Root parameter index.
    pub root_parameter_index: u32,
}

/// Incrementing root constant payload for [`D3D12_INDIRECT_ARGUMENT_DESC`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
    /// Root parameter index.
    pub root_parameter_index: u32,
    /// Destination offset in 32-bit values.
    pub dest_offset_in_32bit_values: u32,
}

/// Union payload of [`D3D12_INDIRECT_ARGUMENT_DESC`] (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_INDIRECT_ARGUMENT_UNION {
    /// `VertexBuffer`.
    pub vertex_buffer: D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER,
    /// `Constant`.
    pub constant: D3D12_INDIRECT_ARGUMENT_CONSTANT,
    /// `ConstantBufferView`.
    pub constant_buffer_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `ShaderResourceView`.
    pub shader_resource_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `UnorderedAccessView`.
    pub unordered_access_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    /// `IncrementingConstant`.
    pub incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT,
}

impl Default for D3D12_INDIRECT_ARGUMENT_UNION {
    fn default() -> Self {
        Self {
            constant: D3D12_INDIRECT_ARGUMENT_CONSTANT::default(),
        }
    }
}

/// Indirect argument descriptor (`D3D12_INDIRECT_ARGUMENT_DESC`, 16 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_INDIRECT_ARGUMENT_DESC {
    /// Argument kind (`D3D12_INDIRECT_ARGUMENT_TYPE`).
    pub ty: D3D12_INDIRECT_ARGUMENT_TYPE,
    /// Type-specific payload union.
    pub data: D3D12_INDIRECT_ARGUMENT_UNION,
}

impl Default for D3D12_INDIRECT_ARGUMENT_DESC {
    fn default() -> Self {
        Self {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        }
    }
}

/// Command signature descriptor (`D3D12_COMMAND_SIGNATURE_DESC`, 24 bytes, align 8 on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_COMMAND_SIGNATURE_DESC {
    /// Stride in bytes between consecutive command entries in the indirect argument buffer.
    pub byte_stride: u32,
    /// Number of entries in `p_argument_descs`.
    pub num_argument_descs: u32,
    /// Pointer to `num_argument_descs` [`D3D12_INDIRECT_ARGUMENT_DESC`] entries.
    pub p_argument_descs: *const D3D12_INDIRECT_ARGUMENT_DESC,
    /// Node mask (0 or 1 for single-GPU operation).
    pub node_mask: u32,
}

impl Default for D3D12_COMMAND_SIGNATURE_DESC {
    fn default() -> Self {
        Self {
            byte_stride: 0,
            num_argument_descs: 0,
            p_argument_descs: std::ptr::null(),
            node_mask: 0,
        }
    }
}

/// Query heap kind (`D3D12_QUERY_HEAP_TYPE`).
pub type D3D12_QUERY_HEAP_TYPE = u32;

/// Occlusion / binary occlusion query heap.
pub const D3D12_QUERY_HEAP_TYPE_OCCLUSION: D3D12_QUERY_HEAP_TYPE = 0;
/// Timestamp query heap.
pub const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: D3D12_QUERY_HEAP_TYPE = 1;
/// Pipeline statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS: D3D12_QUERY_HEAP_TYPE = 2;
/// Stream-output statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_SO_STATISTICS: D3D12_QUERY_HEAP_TYPE = 3;
/// Video decode statistics query heap.
pub const D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS: D3D12_QUERY_HEAP_TYPE = 4;
/// Copy-queue timestamp query heap.
pub const D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP: D3D12_QUERY_HEAP_TYPE = 5;
/// Pipeline statistics v1 query heap (`6` is unassigned in `d3d12.h`).
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1: D3D12_QUERY_HEAP_TYPE = 7;

/// Query heap descriptor (`D3D12_QUERY_HEAP_DESC`, 12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_QUERY_HEAP_DESC {
    /// Query heap kind (`D3D12_QUERY_HEAP_TYPE`).
    pub ty: D3D12_QUERY_HEAP_TYPE,
    /// Number of queries contained in the heap.
    pub count: u32,
    /// Node mask (0 or 1 for single-GPU operation).
    pub node_mask: u32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<D3D12_INDIRECT_ARGUMENT_UNION>() == 12);
    assert!(align_of::<D3D12_INDIRECT_ARGUMENT_UNION>() == 4);
    assert!(size_of::<D3D12_INDIRECT_ARGUMENT_DESC>() == 16);
    assert!(align_of::<D3D12_INDIRECT_ARGUMENT_DESC>() == 4);
    assert!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, ty) == 0);
    assert!(offset_of!(D3D12_INDIRECT_ARGUMENT_DESC, data) == 4);
    assert!(size_of::<D3D12_COMMAND_SIGNATURE_DESC>() == 24);
    assert!(align_of::<D3D12_COMMAND_SIGNATURE_DESC>() == 8);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, byte_stride) == 0);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, num_argument_descs) == 4);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, p_argument_descs) == 8);
    assert!(offset_of!(D3D12_COMMAND_SIGNATURE_DESC, node_mask) == 16);
    assert!(size_of::<D3D12_QUERY_HEAP_DESC>() == 12);
    assert!(align_of::<D3D12_QUERY_HEAP_DESC>() == 4);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, ty) == 0);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, count) == 4);
    assert!(offset_of!(D3D12_QUERY_HEAP_DESC, node_mask) == 8);
};
