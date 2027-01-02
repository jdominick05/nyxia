//! Public DirectX 12 Enhanced Barriers C-ABI definitions and Gantry lowering helpers.
//!
//! Layout, enum discriminants, and flag bits follow the public Windows SDK 10.0.26100.0
//! `um/d3d12.h` Enhanced Barriers specification (`D3D12_BARRIER_GROUP`, `D3D12_GLOBAL_BARRIER`,
//! `D3D12_TEXTURE_BARRIER`, `D3D12_BUFFER_BARRIER`, and `D3D12_BARRIER_SUBRESOURCE_RANGE`).
//! `D3D12_BARRIER_LAYOUT` constants are re-exported from [`crate::types`] without duplicating or
//! modifying `types.rs`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::ResourceState;

pub use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_RESOLVE_DEST, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ, D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ, D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ, D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE,
    D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
};

/// `D3D12_BARRIER_TYPE` (public Windows SDK `um/d3d12.h`).
pub type D3D12_BARRIER_TYPE = u32;
/// Global memory barrier group.
pub const D3D12_BARRIER_TYPE_GLOBAL: D3D12_BARRIER_TYPE = 0;
/// Texture layout/access barrier group.
pub const D3D12_BARRIER_TYPE_TEXTURE: D3D12_BARRIER_TYPE = 1;
/// Buffer access barrier group.
pub const D3D12_BARRIER_TYPE_BUFFER: D3D12_BARRIER_TYPE = 2;

/// `D3D12_BARRIER_SYNC` bitmask (public Windows SDK `um/d3d12.h`).
pub type D3D12_BARRIER_SYNC = u32;
/// No synchronization scope.
pub const D3D12_BARRIER_SYNC_NONE: D3D12_BARRIER_SYNC = 0x0;
/// All GPU work.
pub const D3D12_BARRIER_SYNC_ALL: D3D12_BARRIER_SYNC = 0x1;
/// Draw work.
pub const D3D12_BARRIER_SYNC_DRAW: D3D12_BARRIER_SYNC = 0x2;
/// Index buffer input assembly.
pub const D3D12_BARRIER_SYNC_INDEX_INPUT: D3D12_BARRIER_SYNC = 0x4;
/// Vertex/hull/domain/geometry shading stages.
pub const D3D12_BARRIER_SYNC_VERTEX_SHADING: D3D12_BARRIER_SYNC = 0x8;
/// Pixel shading stage.
pub const D3D12_BARRIER_SYNC_PIXEL_SHADING: D3D12_BARRIER_SYNC = 0x10;
/// Depth/stencil reads and writes.
pub const D3D12_BARRIER_SYNC_DEPTH_STENCIL: D3D12_BARRIER_SYNC = 0x20;
/// Render target reads and writes.
pub const D3D12_BARRIER_SYNC_RENDER_TARGET: D3D12_BARRIER_SYNC = 0x40;
/// Compute shading stage.
pub const D3D12_BARRIER_SYNC_COMPUTE_SHADING: D3D12_BARRIER_SYNC = 0x80;
/// Copy operations.
pub const D3D12_BARRIER_SYNC_COPY: D3D12_BARRIER_SYNC = 0x100;
/// Resolve operations.
pub const D3D12_BARRIER_SYNC_RESOLVE: D3D12_BARRIER_SYNC = 0x200;
/// Indirect command execution.
pub const D3D12_BARRIER_SYNC_EXECUTE_INDIRECT: D3D12_BARRIER_SYNC = 0x400;
/// Predication reads.
pub const D3D12_BARRIER_SYNC_PREDICATION: D3D12_BARRIER_SYNC = 0x800;
/// All shading stages.
pub const D3D12_BARRIER_SYNC_ALL_SHADING: D3D12_BARRIER_SYNC = 0x1000;
/// Non-pixel shading stages.
pub const D3D12_BARRIER_SYNC_NON_PIXEL_SHADING: D3D12_BARRIER_SYNC = 0x2000;
/// Raytracing acceleration structure postbuild info emission.
pub const D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO:
    D3D12_BARRIER_SYNC = 0x4000;
/// Unordered access view clears.
pub const D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW: D3D12_BARRIER_SYNC = 0x8000;
/// Video decode operations.
pub const D3D12_BARRIER_SYNC_VIDEO_DECODE: D3D12_BARRIER_SYNC = 0x0010_0000;
/// Video process operations.
pub const D3D12_BARRIER_SYNC_VIDEO_PROCESS: D3D12_BARRIER_SYNC = 0x0020_0000;
/// Video encode operations.
pub const D3D12_BARRIER_SYNC_VIDEO_ENCODE: D3D12_BARRIER_SYNC = 0x0040_0000;
/// Raytracing acceleration structure builds.
pub const D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE: D3D12_BARRIER_SYNC =
    0x0080_0000;
/// Raytracing acceleration structure copies.
pub const D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE: D3D12_BARRIER_SYNC =
    0x0100_0000;
/// Split barrier marker.
pub const D3D12_BARRIER_SYNC_SPLIT: D3D12_BARRIER_SYNC = 0x8000_0000;

/// `D3D12_BARRIER_ACCESS` bitmask (public Windows SDK `um/d3d12.h`).
pub type D3D12_BARRIER_ACCESS = u32;
/// Common access.
pub const D3D12_BARRIER_ACCESS_COMMON: D3D12_BARRIER_ACCESS = 0x0;
/// Vertex buffer reads.
pub const D3D12_BARRIER_ACCESS_VERTEX_BUFFER: D3D12_BARRIER_ACCESS = 0x1;
/// Constant buffer reads.
pub const D3D12_BARRIER_ACCESS_CONSTANT_BUFFER: D3D12_BARRIER_ACCESS = 0x2;
/// Index buffer reads.
pub const D3D12_BARRIER_ACCESS_INDEX_BUFFER: D3D12_BARRIER_ACCESS = 0x4;
/// Render target access.
pub const D3D12_BARRIER_ACCESS_RENDER_TARGET: D3D12_BARRIER_ACCESS = 0x8;
/// Unordered access reads/writes.
pub const D3D12_BARRIER_ACCESS_UNORDERED_ACCESS: D3D12_BARRIER_ACCESS = 0x10;
/// Depth/stencil writes.
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE: D3D12_BARRIER_ACCESS = 0x20;
/// Depth/stencil reads.
pub const D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ: D3D12_BARRIER_ACCESS = 0x40;
/// Shader resource reads.
pub const D3D12_BARRIER_ACCESS_SHADER_RESOURCE: D3D12_BARRIER_ACCESS = 0x80;
/// Stream output writes.
pub const D3D12_BARRIER_ACCESS_STREAM_OUTPUT: D3D12_BARRIER_ACCESS = 0x100;
/// Indirect argument reads.
pub const D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT: D3D12_BARRIER_ACCESS = 0x200;
/// Predication reads (alias of [`D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT`]).
pub const D3D12_BARRIER_ACCESS_PREDICATION: D3D12_BARRIER_ACCESS = 0x200;
/// Copy destination writes.
pub const D3D12_BARRIER_ACCESS_COPY_DEST: D3D12_BARRIER_ACCESS = 0x400;
/// Copy source reads.
pub const D3D12_BARRIER_ACCESS_COPY_SOURCE: D3D12_BARRIER_ACCESS = 0x800;
/// Resolve destination writes.
pub const D3D12_BARRIER_ACCESS_RESOLVE_DEST: D3D12_BARRIER_ACCESS = 0x1000;
/// Resolve source reads.
pub const D3D12_BARRIER_ACCESS_RESOLVE_SOURCE: D3D12_BARRIER_ACCESS = 0x2000;
/// Raytracing acceleration structure reads.
pub const D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ: D3D12_BARRIER_ACCESS =
    0x4000;
/// Raytracing acceleration structure writes.
pub const D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE: D3D12_BARRIER_ACCESS =
    0x8000;
/// Shading-rate source reads.
pub const D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE: D3D12_BARRIER_ACCESS = 0x1_0000;
/// Video decode reads.
pub const D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ: D3D12_BARRIER_ACCESS = 0x2_0000;
/// Video decode writes.
pub const D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE: D3D12_BARRIER_ACCESS = 0x4_0000;
/// Video process reads.
pub const D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ: D3D12_BARRIER_ACCESS = 0x8_0000;
/// Video process writes.
pub const D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE: D3D12_BARRIER_ACCESS = 0x10_0000;
/// Video encode reads.
pub const D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ: D3D12_BARRIER_ACCESS = 0x20_0000;
/// Video encode writes.
pub const D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE: D3D12_BARRIER_ACCESS = 0x40_0000;
/// No resource access.
pub const D3D12_BARRIER_ACCESS_NO_ACCESS: D3D12_BARRIER_ACCESS = 0x8000_0000;

/// `D3D12_TEXTURE_BARRIER_FLAGS` (public Windows SDK `um/d3d12.h`).
pub type D3D12_TEXTURE_BARRIER_FLAGS = u32;
/// No texture barrier flags.
pub const D3D12_TEXTURE_BARRIER_FLAG_NONE: D3D12_TEXTURE_BARRIER_FLAGS = 0x0;
/// Discard existing subresource contents across the transition.
pub const D3D12_TEXTURE_BARRIER_FLAG_DISCARD: D3D12_TEXTURE_BARRIER_FLAGS = 0x1;

/// `D3D12_BARRIER_SUBRESOURCE_RANGE` (24 bytes, public Windows SDK `um/d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_BARRIER_SUBRESOURCE_RANGE {
    /// Linear subresource index (when `num_mip_levels == 0`) or first mip level.
    pub index_or_first_mip_level: u32,
    /// Number of mip levels, or `0` to select a single subresource or all subresources.
    pub num_mip_levels: u32,
    /// First array slice index when `num_mip_levels > 0`.
    pub first_array_slice: u32,
    /// Number of array slices when `num_mip_levels > 0`.
    pub num_array_slices: u32,
    /// First plane index when `num_mip_levels > 0`.
    pub first_plane: u32,
    /// Number of planes when `num_mip_levels > 0`.
    pub num_planes: u32,
}

/// `D3D12_GLOBAL_BARRIER` (16 bytes, public Windows SDK `um/d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_GLOBAL_BARRIER {
    /// Sync scope before the barrier.
    pub sync_before: D3D12_BARRIER_SYNC,
    /// Sync scope after the barrier.
    pub sync_after: D3D12_BARRIER_SYNC,
    /// Access mask before the barrier.
    pub access_before: D3D12_BARRIER_ACCESS,
    /// Access mask after the barrier.
    pub access_after: D3D12_BARRIER_ACCESS,
}

/// `D3D12_TEXTURE_BARRIER` (64 bytes, public Windows SDK `um/d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_TEXTURE_BARRIER {
    /// Sync scope before the barrier.
    pub sync_before: D3D12_BARRIER_SYNC,
    /// Sync scope after the barrier.
    pub sync_after: D3D12_BARRIER_SYNC,
    /// Access mask before the barrier.
    pub access_before: D3D12_BARRIER_ACCESS,
    /// Access mask after the barrier.
    pub access_after: D3D12_BARRIER_ACCESS,
    /// Layout before the barrier.
    pub layout_before: D3D12_BARRIER_LAYOUT,
    /// Layout after the barrier.
    pub layout_after: D3D12_BARRIER_LAYOUT,
    /// Target `ID3D12Resource` COM pointer.
    pub p_resource: *mut c_void,
    /// Affected subresource range.
    pub subresources: D3D12_BARRIER_SUBRESOURCE_RANGE,
    /// Texture barrier flags.
    pub flags: D3D12_TEXTURE_BARRIER_FLAGS,
}

/// `D3D12_BUFFER_BARRIER` (40 bytes, public Windows SDK `um/d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_BUFFER_BARRIER {
    /// Sync scope before the barrier.
    pub sync_before: D3D12_BARRIER_SYNC,
    /// Sync scope after the barrier.
    pub sync_after: D3D12_BARRIER_SYNC,
    /// Access mask before the barrier.
    pub access_before: D3D12_BARRIER_ACCESS,
    /// Access mask after the barrier.
    pub access_after: D3D12_BARRIER_ACCESS,
    /// Target `ID3D12Resource` COM pointer.
    pub p_resource: *mut c_void,
    /// Byte offset into the buffer.
    pub offset: u64,
    /// Byte length of the barrier range (or `u64::MAX` for the remainder).
    pub size: u64,
}

/// Payload pointer union inside [`D3D12_BARRIER_GROUP`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_BARRIER_GROUP_UNION {
    /// Pointer to `num_barriers` global barriers when `ty == D3D12_BARRIER_TYPE_GLOBAL`.
    pub p_global_barriers: *const D3D12_GLOBAL_BARRIER,
    /// Pointer to `num_barriers` texture barriers when `ty == D3D12_BARRIER_TYPE_TEXTURE`.
    pub p_texture_barriers: *const D3D12_TEXTURE_BARRIER,
    /// Pointer to `num_barriers` buffer barriers when `ty == D3D12_BARRIER_TYPE_BUFFER`.
    pub p_buffer_barriers: *const D3D12_BUFFER_BARRIER,
}

/// `D3D12_BARRIER_GROUP` (16 bytes, public Windows SDK `um/d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_BARRIER_GROUP {
    /// Barrier kind (`GLOBAL`, `TEXTURE`, or `BUFFER`).
    pub ty: D3D12_BARRIER_TYPE,
    /// Number of barrier entries in the pointed-to array.
    pub num_barriers: u32,
    /// Pointer to the typed barrier array.
    pub u: D3D12_BARRIER_GROUP_UNION,
}

const _: () = {
    assert!(size_of::<D3D12_BARRIER_SUBRESOURCE_RANGE>() == 24);
    assert!(align_of::<D3D12_BARRIER_SUBRESOURCE_RANGE>() == 4);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, index_or_first_mip_level) == 0);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, num_mip_levels) == 4);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, first_array_slice) == 8);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, num_array_slices) == 12);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, first_plane) == 16);
    assert!(offset_of!(D3D12_BARRIER_SUBRESOURCE_RANGE, num_planes) == 20);

    assert!(size_of::<D3D12_GLOBAL_BARRIER>() == 16);
    assert!(align_of::<D3D12_GLOBAL_BARRIER>() == 4);
    assert!(offset_of!(D3D12_GLOBAL_BARRIER, sync_before) == 0);
    assert!(offset_of!(D3D12_GLOBAL_BARRIER, sync_after) == 4);
    assert!(offset_of!(D3D12_GLOBAL_BARRIER, access_before) == 8);
    assert!(offset_of!(D3D12_GLOBAL_BARRIER, access_after) == 12);

    assert!(size_of::<D3D12_TEXTURE_BARRIER>() == 64);
    assert!(align_of::<D3D12_TEXTURE_BARRIER>() == 8);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, sync_before) == 0);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, sync_after) == 4);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, access_before) == 8);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, access_after) == 12);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, layout_before) == 16);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, layout_after) == 20);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, p_resource) == 24);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, subresources) == 32);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, flags) == 56);

    assert!(size_of::<D3D12_BUFFER_BARRIER>() == 40);
    assert!(align_of::<D3D12_BUFFER_BARRIER>() == 8);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, sync_before) == 0);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, sync_after) == 4);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, access_before) == 8);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, access_after) == 12);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, p_resource) == 16);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, offset) == 24);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, size) == 32);

    assert!(size_of::<D3D12_BARRIER_GROUP_UNION>() == 8);
    assert!(size_of::<D3D12_BARRIER_GROUP>() == 16);
    assert!(align_of::<D3D12_BARRIER_GROUP>() == 8);
    assert!(offset_of!(D3D12_BARRIER_GROUP, ty) == 0);
    assert!(offset_of!(D3D12_BARRIER_GROUP, num_barriers) == 4);
    assert!(offset_of!(D3D12_BARRIER_GROUP, u) == 8);
};

/// Decoded, bounds-checked subresource window for a [`D3D12_TEXTURE_BARRIER`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedSubresourceRange {
    pub(crate) base_mip: u32,
    pub(crate) mip_count: u32,
    pub(crate) base_layer: u32,
    pub(crate) layer_count: u32,
    /// True when the decoded window covers every mip and array slice of the texture.
    pub(crate) is_whole: bool,
    /// Linear subresource index (for tracing/state tracking) when a single subresource is selected.
    pub(crate) single_subresource: Option<u32>,
}

/// Map a public [`D3D12_BARRIER_LAYOUT`] (including direct/compute queue-specific layouts) to a
/// Gantry [`ResourceState`].
///
/// Video decode/process/encode and shading-rate layouts have no Gantry representation and return
/// `None`.
#[must_use]
pub const fn barrier_layout_to_resource_state(
    layout: D3D12_BARRIER_LAYOUT,
) -> Option<ResourceState> {
    if let Some(state) = crate::types::d3d12_barrier_layout_to_gantry(layout) {
        return Some(state);
    }
    match layout {
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON
        | D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON => Some(ResourceState::Common),
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => Some(ResourceState::ShaderResource),
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => {
            Some(ResourceState::UnorderedAccess)
        }
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE => Some(ResourceState::CopySource),
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST => Some(ResourceState::CopyDest),
        _ => None,
    }
}

/// Map a [`D3D12_BARRIER_SYNC`] bitmask to Gantry [`SyncStages`].
///
/// Every bit with a Gantry equivalent is translated precisely. `D3D12_BARRIER_SYNC_ALL` and any
/// unmapped sync bit (raytracing build/copy/postbuild-info, clear-UAV, video, split barriers, or
/// unknown bits) widen conservatively to [`SyncStages::ALL`] so ordering is never dropped.
#[must_use]
pub const fn d3d12_barrier_sync_to_gantry(sync: D3D12_BARRIER_SYNC) -> SyncStages {
    const MAPPED_SYNC_MASK: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC_ALL
        | D3D12_BARRIER_SYNC_DRAW
        | D3D12_BARRIER_SYNC_INDEX_INPUT
        | D3D12_BARRIER_SYNC_VERTEX_SHADING
        | D3D12_BARRIER_SYNC_PIXEL_SHADING
        | D3D12_BARRIER_SYNC_DEPTH_STENCIL
        | D3D12_BARRIER_SYNC_RENDER_TARGET
        | D3D12_BARRIER_SYNC_COMPUTE_SHADING
        | D3D12_BARRIER_SYNC_COPY
        | D3D12_BARRIER_SYNC_RESOLVE
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
        | D3D12_BARRIER_SYNC_PREDICATION
        | D3D12_BARRIER_SYNC_ALL_SHADING
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING;

    if sync == D3D12_BARRIER_SYNC_NONE {
        return SyncStages::NONE;
    }
    if (sync & D3D12_BARRIER_SYNC_ALL) != 0 || (sync & !MAPPED_SYNC_MASK) != 0 {
        return SyncStages::ALL;
    }

    let mut stages = SyncStages::NONE;
    if (sync & D3D12_BARRIER_SYNC_DRAW) != 0 {
        stages = stages
            .union(SyncStages::INDEX_INPUT)
            .union(SyncStages::VERTEX_SHADING)
            .union(SyncStages::PIXEL_SHADING)
            .union(SyncStages::DEPTH_STENCIL)
            .union(SyncStages::RENDER_TARGET);
    }
    if (sync & D3D12_BARRIER_SYNC_INDEX_INPUT) != 0 {
        stages = stages.union(SyncStages::INDEX_INPUT);
    }
    if (sync & D3D12_BARRIER_SYNC_VERTEX_SHADING) != 0 {
        stages = stages.union(SyncStages::VERTEX_SHADING);
    }
    if (sync & D3D12_BARRIER_SYNC_PIXEL_SHADING) != 0 {
        stages = stages.union(SyncStages::PIXEL_SHADING);
    }
    if (sync & D3D12_BARRIER_SYNC_DEPTH_STENCIL) != 0 {
        stages = stages.union(SyncStages::DEPTH_STENCIL);
    }
    if (sync & D3D12_BARRIER_SYNC_RENDER_TARGET) != 0 {
        stages = stages.union(SyncStages::RENDER_TARGET);
    }
    if (sync & D3D12_BARRIER_SYNC_COMPUTE_SHADING) != 0 {
        stages = stages.union(SyncStages::COMPUTE_SHADING);
    }
    if (sync & (D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_RESOLVE)) != 0 {
        stages = stages.union(SyncStages::COPY);
    }
    if (sync & (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT | D3D12_BARRIER_SYNC_PREDICATION)) != 0 {
        stages = stages.union(SyncStages::INDIRECT);
    }
    if (sync & D3D12_BARRIER_SYNC_ALL_SHADING) != 0 {
        stages = stages
            .union(SyncStages::VERTEX_SHADING)
            .union(SyncStages::PIXEL_SHADING)
            .union(SyncStages::COMPUTE_SHADING);
    }
    if (sync & D3D12_BARRIER_SYNC_NON_PIXEL_SHADING) != 0 {
        stages = stages
            .union(SyncStages::VERTEX_SHADING)
            .union(SyncStages::COMPUTE_SHADING);
    }
    stages
}

/// Map a [`D3D12_BARRIER_ACCESS`] bitmask to Gantry [`MemoryAccess`].
///
/// `D3D12_BARRIER_ACCESS_NO_ACCESS` maps to [`MemoryAccess::NONE`]. `D3D12_BARRIER_ACCESS_COMMON`
/// (`0`) represents all compatible accesses and widens to `ANY_READ | ANY_WRITE`. Raytracing
/// acceleration structure reads and writes map to [`MemoryAccess::SHADER_READ`] and
/// [`MemoryAccess::SHADER_WRITE`]; unmapped read/write bits widen to `ANY_READ`/`ANY_WRITE`.
#[must_use]
pub const fn d3d12_barrier_access_to_gantry(access: D3D12_BARRIER_ACCESS) -> MemoryAccess {
    const KNOWN_ACCESS_MASK: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS_VERTEX_BUFFER
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER
        | D3D12_BARRIER_ACCESS_RENDER_TARGET
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
        | D3D12_BARRIER_ACCESS_COPY_DEST
        | D3D12_BARRIER_ACCESS_COPY_SOURCE
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
        | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE
        | D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ
        | D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE
        | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ
        | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE
        | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ
        | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE
        | D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (access & D3D12_BARRIER_ACCESS_NO_ACCESS) != 0 {
        return MemoryAccess::NONE;
    }
    if access == D3D12_BARRIER_ACCESS_COMMON {
        return MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE);
    }

    let mut out = MemoryAccess::NONE;
    if (access & D3D12_BARRIER_ACCESS_VERTEX_BUFFER) != 0 {
        out = out.union(MemoryAccess::VERTEX_READ);
    }
    if (access & D3D12_BARRIER_ACCESS_CONSTANT_BUFFER) != 0 {
        out = out.union(MemoryAccess::CONSTANT_READ);
    }
    if (access & D3D12_BARRIER_ACCESS_INDEX_BUFFER) != 0 {
        out = out.union(MemoryAccess::INDEX_READ);
    }
    if (access & D3D12_BARRIER_ACCESS_RENDER_TARGET) != 0 {
        out = out
            .union(MemoryAccess::RENDER_TARGET_READ)
            .union(MemoryAccess::RENDER_TARGET_WRITE);
    }
    if (access & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) != 0 {
        out = out
            .union(MemoryAccess::SHADER_READ)
            .union(MemoryAccess::SHADER_WRITE);
    }
    if (access & D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE) != 0 {
        out = out.union(MemoryAccess::DEPTH_STENCIL_WRITE);
    }
    if (access & D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ) != 0 {
        out = out.union(MemoryAccess::DEPTH_STENCIL_READ);
    }
    if (access
        & (D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ))
        != 0
    {
        out = out.union(MemoryAccess::SHADER_READ);
    }
    if (access & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE) != 0 {
        out = out.union(MemoryAccess::SHADER_WRITE);
    }
    if (access & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT) != 0 {
        out = out.union(MemoryAccess::INDIRECT_READ);
    }
    if (access & (D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_RESOLVE_DEST)) != 0 {
        out = out.union(MemoryAccess::COPY_WRITE);
    }
    if (access & (D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE)) != 0 {
        out = out.union(MemoryAccess::COPY_READ);
    }
    if (access
        & (D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE
            | D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ
            | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ
            | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ))
        != 0
    {
        out = out.union(MemoryAccess::ANY_READ);
    }
    if (access
        & (D3D12_BARRIER_ACCESS_STREAM_OUTPUT
            | D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE
            | D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE
            | D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE))
        != 0
    {
        out = out.union(MemoryAccess::ANY_WRITE);
    }
    if (access & !KNOWN_ACCESS_MASK) != 0 {
        out = out
            .union(MemoryAccess::ANY_READ)
            .union(MemoryAccess::ANY_WRITE);
    }
    out
}

/// Whether `stages` contains a performing stage for every access bit in `access` under Gantry's
/// `GlobalBarrier::check` rules.
const fn stages_perform_access(stages: SyncStages, access: MemoryAccess) -> bool {
    if stages.contains(SyncStages::ALL) || access.is_empty() {
        return true;
    }
    if stages.is_empty() {
        return false;
    }
    const SHADING: SyncStages = SyncStages::VERTEX_SHADING
        .union(SyncStages::PIXEL_SHADING)
        .union(SyncStages::COMPUTE_SHADING);

    if access.contains(MemoryAccess::INDIRECT_READ) && !stages.contains(SyncStages::INDIRECT) {
        return false;
    }
    if access.contains(MemoryAccess::INDEX_READ) && !stages.contains(SyncStages::INDEX_INPUT) {
        return false;
    }
    if access.contains(MemoryAccess::VERTEX_READ) && !stages.contains(SyncStages::VERTEX_SHADING) {
        return false;
    }
    if (access.contains(MemoryAccess::CONSTANT_READ)
        || access.contains(MemoryAccess::SHADER_READ)
        || access.contains(MemoryAccess::SHADER_WRITE))
        && (stages.bits() & SHADING.bits()) == 0
    {
        return false;
    }
    if (access.contains(MemoryAccess::RENDER_TARGET_READ)
        || access.contains(MemoryAccess::RENDER_TARGET_WRITE))
        && !stages.contains(SyncStages::RENDER_TARGET)
    {
        return false;
    }
    if (access.contains(MemoryAccess::DEPTH_STENCIL_READ)
        || access.contains(MemoryAccess::DEPTH_STENCIL_WRITE))
        && !stages.contains(SyncStages::DEPTH_STENCIL)
    {
        return false;
    }
    if (access.contains(MemoryAccess::COPY_READ) || access.contains(MemoryAccess::COPY_WRITE))
        && !stages.contains(SyncStages::COPY)
    {
        return false;
    }
    true
}

/// Translate a [`D3D12_GLOBAL_BARRIER`] into a Gantry [`GlobalBarrier`].
///
/// If either side has memory accesses without a performing stage in its translated [`SyncStages`],
/// that side widens conservatively to [`SyncStages::ALL`] so `VkHost::global_barriers` never
/// refuses the barrier.
#[must_use]
pub const fn translate_global_barrier(barrier: D3D12_GLOBAL_BARRIER) -> GlobalBarrier {
    let before_access = d3d12_barrier_access_to_gantry(barrier.access_before);
    let after_access = d3d12_barrier_access_to_gantry(barrier.access_after);

    let raw_before = d3d12_barrier_sync_to_gantry(barrier.sync_before);
    let before = if stages_perform_access(raw_before, before_access) {
        raw_before
    } else {
        SyncStages::ALL
    };

    let raw_after = d3d12_barrier_sync_to_gantry(barrier.sync_after);
    let after = if stages_perform_access(raw_after, after_access) {
        raw_after
    } else {
        SyncStages::ALL
    };

    GlobalBarrier::new(before, before_access, after, after_access)
}

/// Widen either side of a [`GlobalBarrier`] to [`SyncStages::ALL`] when `kind` cannot perform one
/// of its stage bits (for example, graphics stages emitted onto an active compute segment of a
/// `DIRECT` command list).
#[must_use]
pub const fn adapt_global_barrier_for_kind(
    barrier: GlobalBarrier,
    kind: CommandListKind,
) -> GlobalBarrier {
    let allowed = match kind {
        CommandListKind::Graphics | CommandListKind::Direct => return barrier,
        CommandListKind::Compute => SyncStages::INDIRECT
            .union(SyncStages::COMPUTE_SHADING)
            .union(SyncStages::COPY)
            .union(SyncStages::ALL),
        CommandListKind::Copy => SyncStages::COPY.union(SyncStages::ALL),
    };
    let before = if allowed.contains(barrier.before) {
        barrier.before
    } else {
        SyncStages::ALL
    };
    let after = if allowed.contains(barrier.after) {
        barrier.after
    } else {
        SyncStages::ALL
    };
    GlobalBarrier::new(before, barrier.before_access, after, barrier.after_access)
}

/// Map a [`D3D12_BARRIER_ACCESS`] bitmask to a buffer-compatible Gantry [`ResourceState`].
///
/// Only buffer-legal states are ever returned so `VkHost::buffer_state` never rejects a lowered
/// buffer barrier.
#[must_use]
pub const fn barrier_access_to_buffer_state(access: D3D12_BARRIER_ACCESS) -> ResourceState {
    if access == D3D12_BARRIER_ACCESS_COMMON || access == D3D12_BARRIER_ACCESS_NO_ACCESS {
        ResourceState::Common
    } else if access
        & (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE)
        != 0
    {
        ResourceState::UnorderedAccess
    } else if access & (D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_RESOLVE_DEST) != 0 {
        ResourceState::CopyDest
    } else if access & (D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE) != 0
    {
        ResourceState::CopySource
    } else if access & D3D12_BARRIER_ACCESS_INDEX_BUFFER != 0 {
        ResourceState::IndexBuffer
    } else if access & (D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER)
        != 0
    {
        ResourceState::VertexBuffer
    } else if access & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT != 0 {
        ResourceState::IndirectArgument
    } else if access
        & (D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
        != 0
    {
        ResourceState::ShaderResource
    } else {
        ResourceState::Common
    }
}

/// Decode a [`D3D12_BARRIER_SUBRESOURCE_RANGE`] against a texture's mip and array-layer counts.
///
/// Returns `None` for out-of-range starting indices or zero slice counts without panicking.
/// For explicit mip/layer windows, counts extending past the resource bounds are clamped cleanly.
#[must_use]
pub(crate) fn decode_barrier_subresource_range(
    range: D3D12_BARRIER_SUBRESOURCE_RANGE,
    mip_levels: u32,
    array_layers: u32,
    has_stencil: bool,
) -> Option<DecodedSubresourceRange> {
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    let plane_size = mips.checked_mul(layers)?;

    if range.num_mip_levels == 0 {
        if range.index_or_first_mip_level == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
            return Some(DecodedSubresourceRange {
                base_mip: 0,
                mip_count: mips,
                base_layer: 0,
                layer_count: layers,
                is_whole: true,
                single_subresource: None,
            });
        }
        let idx = range.index_or_first_mip_level;
        let total_subresources = if has_stencil {
            plane_size.checked_mul(2)?
        } else {
            plane_size
        };
        if idx >= total_subresources {
            return None;
        }
        let in_plane = idx % plane_size;
        let base_mip = in_plane % mips;
        let base_layer = in_plane / mips;
        return Some(DecodedSubresourceRange {
            base_mip,
            mip_count: 1,
            base_layer,
            layer_count: 1,
            is_whole: mips == 1 && layers == 1,
            single_subresource: Some(in_plane),
        });
    }

    if range.index_or_first_mip_level >= mips
        || range.first_array_slice >= layers
        || range.num_array_slices == 0
    {
        return None;
    }
    let base_mip = range.index_or_first_mip_level;
    let base_layer = range.first_array_slice;
    let mip_count = range.num_mip_levels.min(mips - base_mip);
    let layer_count = range.num_array_slices.min(layers - base_layer);
    let is_whole = base_mip == 0 && mip_count == mips && base_layer == 0 && layer_count == layers;
    let single_subresource = if mip_count == 1 && layer_count == 1 {
        Some(base_layer * mips + base_mip)
    } else {
        None
    };
    Some(DecodedSubresourceRange {
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        is_whole,
        single_subresource,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_layout_mapping_covers_standard_and_queue_layouts() {
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_UNDEFINED),
            Some(ResourceState::Undefined)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMMON),
            Some(ResourceState::Common)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_PRESENT),
            Some(ResourceState::Common)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_GENERIC_READ),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_RENDER_TARGET),
            Some(ResourceState::RenderTarget)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS),
            Some(ResourceState::UnorderedAccess)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE),
            Some(ResourceState::DepthStencilWrite)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ),
            Some(ResourceState::DepthStencilRead)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COPY_SOURCE),
            Some(ResourceState::CopySource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COPY_DEST),
            Some(ResourceState::CopyDest)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE),
            Some(ResourceState::CopySource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_RESOLVE_DEST),
            Some(ResourceState::CopyDest)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON),
            Some(ResourceState::Common)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS),
            Some(ResourceState::UnorderedAccess)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE),
            Some(ResourceState::CopySource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST),
            Some(ResourceState::CopyDest)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON),
            Some(ResourceState::Common)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS),
            Some(ResourceState::UnorderedAccess)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE),
            Some(ResourceState::ShaderResource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE),
            Some(ResourceState::CopySource)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST),
            Some(ResourceState::CopyDest)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON),
            Some(ResourceState::Common)
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE),
            None
        );
        assert_eq!(
            barrier_layout_to_resource_state(D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ),
            None
        );
        assert_eq!(barrier_layout_to_resource_state(0x7FFF_0000), None);
    }

    #[test]
    fn buffer_access_mapping_returns_only_buffer_compatible_states() {
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_COMMON),
            ResourceState::Common
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_NO_ACCESS),
            ResourceState::Common
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            ResourceState::UnorderedAccess
        );
        assert_eq!(
            barrier_access_to_buffer_state(
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            ),
            ResourceState::UnorderedAccess
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_COPY_DEST),
            ResourceState::CopyDest
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_COPY_SOURCE),
            ResourceState::CopySource
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_INDEX_BUFFER),
            ResourceState::IndexBuffer
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_VERTEX_BUFFER),
            ResourceState::VertexBuffer
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_CONSTANT_BUFFER),
            ResourceState::VertexBuffer
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
            ResourceState::IndirectArgument
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            ResourceState::ShaderResource
        );
        assert_eq!(
            barrier_access_to_buffer_state(
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            ),
            ResourceState::UnorderedAccess
        );
        assert_eq!(
            barrier_access_to_buffer_state(
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            ),
            ResourceState::ShaderResource
        );
        assert_eq!(
            barrier_access_to_buffer_state(
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            ),
            ResourceState::UnorderedAccess
        );
        assert_eq!(
            barrier_access_to_buffer_state(D3D12_BARRIER_ACCESS_RENDER_TARGET),
            ResourceState::Common
        );
    }

    #[test]
    fn barrier_sync_mapping_covers_gantry_bits_and_widens_unmapped() {
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_NONE),
            SyncStages::NONE
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_ALL),
            SyncStages::ALL
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_DRAW),
            SyncStages::INDEX_INPUT
                | SyncStages::VERTEX_SHADING
                | SyncStages::PIXEL_SHADING
                | SyncStages::DEPTH_STENCIL
                | SyncStages::RENDER_TARGET
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_INDEX_INPUT),
            SyncStages::INDEX_INPUT
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_VERTEX_SHADING),
            SyncStages::VERTEX_SHADING
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_PIXEL_SHADING),
            SyncStages::PIXEL_SHADING
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_DEPTH_STENCIL),
            SyncStages::DEPTH_STENCIL
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_RENDER_TARGET),
            SyncStages::RENDER_TARGET
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_COMPUTE_SHADING),
            SyncStages::COMPUTE_SHADING
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_COPY),
            SyncStages::COPY
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_RESOLVE),
            SyncStages::COPY
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT),
            SyncStages::INDIRECT
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_PREDICATION),
            SyncStages::INDIRECT
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_ALL_SHADING),
            SyncStages::VERTEX_SHADING | SyncStages::PIXEL_SHADING | SyncStages::COMPUTE_SHADING
        );
        assert_eq!(
            d3d12_barrier_sync_to_gantry(D3D12_BARRIER_SYNC_NON_PIXEL_SHADING),
            SyncStages::VERTEX_SHADING | SyncStages::COMPUTE_SHADING
        );

        for unmapped in [
            D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
            D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
            D3D12_BARRIER_SYNC_VIDEO_DECODE,
            D3D12_BARRIER_SYNC_VIDEO_PROCESS,
            D3D12_BARRIER_SYNC_VIDEO_ENCODE,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_SPLIT,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            0x0400_0000,
        ] {
            assert_eq!(
                d3d12_barrier_sync_to_gantry(unmapped),
                SyncStages::ALL,
                "unmapped sync mask {unmapped:#x} must widen to SyncStages::ALL"
            );
        }
    }

    #[test]
    fn barrier_access_mapping_covers_gantry_and_rt_bits() {
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_NO_ACCESS),
            MemoryAccess::NONE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_COMMON),
            MemoryAccess::ANY_READ | MemoryAccess::ANY_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_VERTEX_BUFFER),
            MemoryAccess::VERTEX_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_CONSTANT_BUFFER),
            MemoryAccess::CONSTANT_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_INDEX_BUFFER),
            MemoryAccess::INDEX_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_RENDER_TARGET),
            MemoryAccess::RENDER_TARGET_READ | MemoryAccess::RENDER_TARGET_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE),
            MemoryAccess::DEPTH_STENCIL_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ),
            MemoryAccess::DEPTH_STENCIL_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
            MemoryAccess::SHADER_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
            MemoryAccess::INDIRECT_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_COPY_DEST),
            MemoryAccess::COPY_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_COPY_SOURCE),
            MemoryAccess::COPY_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_RESOLVE_DEST),
            MemoryAccess::COPY_WRITE
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(D3D12_BARRIER_ACCESS_RESOLVE_SOURCE),
            MemoryAccess::COPY_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            ),
            MemoryAccess::SHADER_READ
        );
        assert_eq!(
            d3d12_barrier_access_to_gantry(
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            ),
            MemoryAccess::SHADER_WRITE
        );
    }

    #[test]
    fn translate_global_barrier_widens_unperformed_sides_and_passes_check() {
        // Compute -> compute UAV keeps narrow Compute stages.
        let cs_uav = translate_global_barrier(D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        });
        assert_eq!(
            cs_uav,
            GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            )
        );
        assert!(cs_uav.check(CommandListKind::Graphics).is_ok());
        assert!(cs_uav.check(CommandListKind::Compute).is_ok());

        // RT build write -> compute RT read widens unmapped build sync to ALL and maps RT accesses.
        let rt_wr = translate_global_barrier(D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            access_after: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        });
        assert_eq!(
            rt_wr,
            GlobalBarrier::new(
                SyncStages::ALL,
                MemoryAccess::SHADER_WRITE,
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_READ,
            )
        );
        assert!(rt_wr.check(CommandListKind::Graphics).is_ok());
        assert!(rt_wr.check(CommandListKind::Compute).is_ok());

        // Access with no performing stage on its side widens that side to ALL so VkHost accepts it.
        let mismatched = translate_global_barrier(D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_COPY,
            sync_after: D3D12_BARRIER_SYNC_NONE,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        });
        assert_eq!(mismatched.before, SyncStages::ALL);
        assert_eq!(mismatched.after, SyncStages::ALL);
        assert!(mismatched.check(CommandListKind::Graphics).is_ok());
        assert!(mismatched.check(CommandListKind::Compute).is_ok());
        assert!(mismatched.check(CommandListKind::Copy).is_ok());

        // NONE sync with NO_ACCESS remains a valid Gantry no-op side.
        let noop_side = translate_global_barrier(D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_NONE,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        });
        assert_eq!(noop_side.before, SyncStages::NONE);
        assert_eq!(noop_side.before_access, MemoryAccess::NONE);
        assert!(noop_side.is_noop());
        assert!(noop_side.check(CommandListKind::Compute).is_ok());

        // Graphics-only stages adapt cleanly to ALL on Compute and Copy segments.
        let gfx_only = translate_global_barrier(D3D12_GLOBAL_BARRIER {
            sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
            sync_after: D3D12_BARRIER_SYNC_ALL_SHADING,
            access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        });
        for kind in [
            CommandListKind::Graphics,
            CommandListKind::Compute,
            CommandListKind::Copy,
        ] {
            let adapted = adapt_global_barrier_for_kind(gfx_only, kind);
            assert!(
                adapted.check(kind).is_ok(),
                "adapted global barrier must pass GlobalBarrier::check({kind:?})"
            );
        }
    }

    #[test]
    fn decode_subresource_range_handles_all_single_window_and_invalid() {
        // All subresources sentinel.
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                4,
                3,
                false,
            ),
            Some(DecodedSubresourceRange {
                base_mip: 0,
                mip_count: 4,
                base_layer: 0,
                layer_count: 3,
                is_whole: true,
                single_subresource: None,
            })
        );

        // Single subresource index (mip 2, layer 1 on 4 mips x 3 layers -> idx = 6).
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 6,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                4,
                3,
                false,
            ),
            Some(DecodedSubresourceRange {
                base_mip: 2,
                mip_count: 1,
                base_layer: 1,
                layer_count: 1,
                is_whole: false,
                single_subresource: Some(6),
            })
        );

        // Single subresource out of bounds on color texture is rejected.
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 12,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                4,
                3,
                false,
            ),
            None
        );

        // Depth/stencil plane 1 single subresource folds cleanly onto in-plane index.
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 13,
                    num_mip_levels: 0,
                    ..Default::default()
                },
                4,
                3,
                true,
            ),
            Some(DecodedSubresourceRange {
                base_mip: 1,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
                is_whole: false,
                single_subresource: Some(1),
            })
        );

        // Explicit window clamped to resource bounds.
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 2,
                    num_mip_levels: 10,
                    first_array_slice: 1,
                    num_array_slices: 10,
                    first_plane: 0,
                    num_planes: 1,
                },
                4,
                3,
                false,
            ),
            Some(DecodedSubresourceRange {
                base_mip: 2,
                mip_count: 2,
                base_layer: 1,
                layer_count: 2,
                is_whole: false,
                single_subresource: None,
            })
        );

        // Invalid explicit window (start OOB or zero slices).
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 4,
                    num_mip_levels: 1,
                    first_array_slice: 0,
                    num_array_slices: 1,
                    ..Default::default()
                },
                4,
                3,
                false,
            ),
            None
        );
        assert_eq!(
            decode_barrier_subresource_range(
                D3D12_BARRIER_SUBRESOURCE_RANGE {
                    index_or_first_mip_level: 0,
                    num_mip_levels: 1,
                    first_array_slice: 0,
                    num_array_slices: 0,
                    ..Default::default()
                },
                4,
                3,
                false,
            ),
            None
        );
    }
}
