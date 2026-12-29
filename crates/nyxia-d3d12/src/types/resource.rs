use std::ffi::c_void;

use gantry_host_api::resource::{MemoryClass, ResourceState};

use super::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// `D3D12_COMMAND_LIST_TYPE`.
pub type D3D12_COMMAND_LIST_TYPE = u32;
/// Direct (graphics + compute + copy).
pub const D3D12_COMMAND_LIST_TYPE_DIRECT: D3D12_COMMAND_LIST_TYPE = 0;
/// Bundle.
pub const D3D12_COMMAND_LIST_TYPE_BUNDLE: D3D12_COMMAND_LIST_TYPE = 1;
/// Compute.
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: D3D12_COMMAND_LIST_TYPE = 2;
/// Copy.
pub const D3D12_COMMAND_LIST_TYPE_COPY: D3D12_COMMAND_LIST_TYPE = 3;

/// `D3D12_COMMAND_QUEUE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_COMMAND_QUEUE_DESC {
    /// Command list type.
    pub ty: D3D12_COMMAND_LIST_TYPE,
    /// Priority.
    pub priority: i32,
    /// Flags.
    pub flags: u32,
    /// Node mask.
    pub node_mask: u32,
}

/// `D3D12_HEAP_TYPE`.
pub type D3D12_HEAP_TYPE = u32;
/// Device-local default heap.
pub const D3D12_HEAP_TYPE_DEFAULT: D3D12_HEAP_TYPE = 1;
/// Host-visible upload heap.
pub const D3D12_HEAP_TYPE_UPLOAD: D3D12_HEAP_TYPE = 2;
/// Host-visible readback heap.
pub const D3D12_HEAP_TYPE_READBACK: D3D12_HEAP_TYPE = 3;
/// Custom heap.
pub const D3D12_HEAP_TYPE_CUSTOM: D3D12_HEAP_TYPE = 4;

/// `D3D12_CPU_PAGE_PROPERTY_UNKNOWN`: CPU page property not specified.
pub const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
/// `D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE`: CPU cannot access the heap.
pub const D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE: u32 = 1;
/// `D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE`: CPU-accessible write-combined memory.
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE: u32 = 2;
/// `D3D12_CPU_PAGE_PROPERTY_WRITE_BACK`: CPU-accessible write-back cached memory.
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_BACK: u32 = 3;

/// `D3D12_MEMORY_POOL_UNKNOWN`: memory pool preference not specified.
pub const D3D12_MEMORY_POOL_UNKNOWN: u32 = 0;
/// `D3D12_MEMORY_POOL_L0`: system memory pool.
pub const D3D12_MEMORY_POOL_L0: u32 = 1;
/// `D3D12_MEMORY_POOL_L1`: device-local memory pool.
pub const D3D12_MEMORY_POOL_L1: u32 = 2;

/// `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT` (`65536` bytes / 64 KiB).
pub const D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 64 * 1024;

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_HEAP_PROPERTIES {
    /// Heap type.
    pub ty: D3D12_HEAP_TYPE,
    /// CPU page property.
    pub cpu_page_property: u32,
    /// Memory pool preference.
    pub memory_pool_preference: u32,
    /// Creation node mask.
    pub creation_node_mask: u32,
    /// Visible node mask.
    pub visible_node_mask: u32,
}

impl D3D12_HEAP_PROPERTIES {
    /// Convenience constructor for a standard heap type.
    pub const fn new(ty: D3D12_HEAP_TYPE) -> Self {
        Self {
            ty,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        }
    }

    /// Convert to Gantry [`MemoryClass`].
    pub const fn to_memory_class(&self) -> Option<MemoryClass> {
        match self.ty {
            D3D12_HEAP_TYPE_DEFAULT => Some(MemoryClass::Device),
            D3D12_HEAP_TYPE_UPLOAD => Some(MemoryClass::Upload),
            D3D12_HEAP_TYPE_READBACK => Some(MemoryClass::Readback),
            _ => None,
        }
    }
}

/// `D3D12_HEAP_FLAGS`.
pub type D3D12_HEAP_FLAGS = u32;
/// No heap flags.
pub const D3D12_HEAP_FLAG_NONE: D3D12_HEAP_FLAGS = 0;
/// Heap is shared across adapters/processes.
pub const D3D12_HEAP_FLAG_SHARED: D3D12_HEAP_FLAGS = 0x1;
/// Implicit heap denies buffers.
pub const D3D12_HEAP_FLAG_DENY_BUFFERS: D3D12_HEAP_FLAGS = 0x4;
/// Heap is displayable; public docs restrict this to committed DEFAULT-heap 2D textures.
pub const D3D12_HEAP_FLAG_ALLOW_DISPLAY: D3D12_HEAP_FLAGS = 0x8;
/// Heap is shared across adapters (cross-adapter system-memory heap).
pub const D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER: D3D12_HEAP_FLAGS = 0x20;
/// Implicit heap denies render-target/depth-stencil textures.
pub const D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x40;
/// Implicit heap denies non-render-target/depth-stencil textures.
pub const D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x80;
/// Heap requires hardware-protected resource sessions.
pub const D3D12_HEAP_FLAG_HARDWARE_PROTECTED: D3D12_HEAP_FLAGS = 0x100;
/// Heap supports write-watch tracking.
pub const D3D12_HEAP_FLAG_ALLOW_WRITE_WATCH: D3D12_HEAP_FLAGS = 0x200;
/// Heap supports shader atomics on committed resources.
pub const D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS: D3D12_HEAP_FLAGS = 0x400;
/// Heap may be created non-resident.
pub const D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT: D3D12_HEAP_FLAGS = 0x800;
/// Heap contents need not be zeroed by the OS.
pub const D3D12_HEAP_FLAG_CREATE_NOT_ZEROED: D3D12_HEAP_FLAGS = 0x1000;
/// Heap uses tools manual write tracking.
pub const D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING: D3D12_HEAP_FLAGS = 0x2000;
/// Alias of [`D3D12_HEAP_FLAG_NONE`]: all buffers and textures allowed.
pub const D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES: D3D12_HEAP_FLAGS = 0;
/// Alias allowing only buffers (`DENY_RT_DS_TEXTURES | DENY_NON_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS: D3D12_HEAP_FLAGS = 0xc0;
/// Alias allowing only non-RT/DS textures (`DENY_BUFFERS | DENY_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x44;
/// Alias allowing only RT/DS textures (`DENY_BUFFERS | DENY_NON_RT_DS_TEXTURES`).
pub const D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES: D3D12_HEAP_FLAGS = 0x84;
/// Union of all documented public `D3D12_HEAP_FLAGS` bits (SDK 10.0.26100.0).
pub const D3D12_HEAP_FLAGS_DOCUMENTED_MASK: D3D12_HEAP_FLAGS = 0x3fed;
/// Committed-resource heap flags accepted/ignored by the Xbox slot-127 handler.
pub const D3D12_HEAP_FLAGS_ACCEPTED_MASK: D3D12_HEAP_FLAGS = 0x10cc;
/// Documented heap flags refused with `E_NOTIMPL` by the Xbox slot-127 handler.
pub const D3D12_HEAP_FLAGS_REFUSED_MASK: D3D12_HEAP_FLAGS = 0x2f21;

/// `D3D12_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_HEAP_DESC {
    /// Size of the heap in bytes.
    pub size_in_bytes: u64,
    /// Heap properties.
    pub properties: D3D12_HEAP_PROPERTIES,
    /// Heap alignment in bytes (0 defaults to 64 KiB).
    pub alignment: u64,
    /// Heap flags.
    pub flags: D3D12_HEAP_FLAGS,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_ALLOCATION_INFO {
    /// Required size in bytes.
    pub size_in_bytes: u64,
    /// Required alignment in bytes.
    pub alignment: u64,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_ALLOCATION_INFO1 {
    /// Byte offset from the start of the combined allocation.
    pub offset: u64,
    /// Required alignment in bytes.
    pub alignment: u64,
    /// Required size in bytes.
    pub size_in_bytes: u64,
}

/// `D3D12_RESOURCE_DIMENSION`.
pub type D3D12_RESOURCE_DIMENSION = u32;
/// Unknown.
pub const D3D12_RESOURCE_DIMENSION_UNKNOWN: D3D12_RESOURCE_DIMENSION = 0;
/// Buffer.
pub const D3D12_RESOURCE_DIMENSION_BUFFER: D3D12_RESOURCE_DIMENSION = 1;
/// 1D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE1D: D3D12_RESOURCE_DIMENSION = 2;
/// 2D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: D3D12_RESOURCE_DIMENSION = 3;
/// 3D Texture.
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: D3D12_RESOURCE_DIMENSION = 4;

/// `D3D12_TEXTURE_LAYOUT`.
pub type D3D12_TEXTURE_LAYOUT = u32;
/// Unknown layout.
pub const D3D12_TEXTURE_LAYOUT_UNKNOWN: D3D12_TEXTURE_LAYOUT = 0;
/// Row-major (buffers).
pub const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: D3D12_TEXTURE_LAYOUT = 1;
/// 64 KiB undefined swizzle (required layout for reserved/tiled textures).
pub const D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: D3D12_TEXTURE_LAYOUT = 2;
/// 64 KiB standard swizzle.
pub const D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE: D3D12_TEXTURE_LAYOUT = 3;
/// Console-specific linear texture layout (256-byte row-pitch aligned per mip).
pub const D3D12_TEXTURE_LAYOUT_XBOX_LINEAR: D3D12_TEXTURE_LAYOUT = 0x100;
/// Xbox GFX10/RDNA2 `SW_256B_S` (2D micro-tiled standard, 256-byte blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_S: D3D12_TEXTURE_LAYOUT = 0x101;
/// Xbox GFX10/RDNA2 `SW_256B_D` (2D micro-tiled display, 256-byte blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_256B_D: D3D12_TEXTURE_LAYOUT = 0x102;
/// Xbox GFX10/RDNA2 `SW_4KB_S` (2D thin / 3D thick `S3`, 4 KiB blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S: D3D12_TEXTURE_LAYOUT = 0x105;
/// Xbox GFX10/RDNA2 `SW_4KB_D` (2D thin display, 4 KiB blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_D: D3D12_TEXTURE_LAYOUT = 0x106;
/// Xbox GFX10/RDNA2 `SW_64KB_S` (2D thin / 3D thick `S3`, 64 KiB blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_S: D3D12_TEXTURE_LAYOUT = 0x109;
/// Xbox GFX10/RDNA2 `SW_64KB_D` (2D thin display, 64 KiB blocks).
pub const D3D12_TEXTURE_LAYOUT_XBOX_SW_64KB_D: D3D12_TEXTURE_LAYOUT = 0x10A;

/// Return `true` when `layout` stores texels in linear row-major order requiring 256-byte
/// row-pitch alignment per mip level (`ROW_MAJOR` or [`D3D12_TEXTURE_LAYOUT_XBOX_LINEAR`]).
#[must_use]
pub const fn is_linear_texture_layout(layout: D3D12_TEXTURE_LAYOUT) -> bool {
    layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR || layout == D3D12_TEXTURE_LAYOUT_XBOX_LINEAR
}

/// `D3D12_RESOURCE_FLAGS`.
pub type D3D12_RESOURCE_FLAGS = u32;
/// No flags.
pub const D3D12_RESOURCE_FLAG_NONE: D3D12_RESOURCE_FLAGS = 0;
/// Allow render target.
pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: D3D12_RESOURCE_FLAGS = 0x1;
/// Allow depth stencil.
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: D3D12_RESOURCE_FLAGS = 0x2;
/// Allow unordered access.
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: D3D12_RESOURCE_FLAGS = 0x4;
/// Deny shader resource.
pub const D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE: D3D12_RESOURCE_FLAGS = 0x8;
/// Allow cross-adapter sharing (`ID3D12Device10` flag; outside the Gantry resource model).
pub const D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER: D3D12_RESOURCE_FLAGS = 0x10;
/// Allow simultaneous access.
pub const D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS: D3D12_RESOURCE_FLAGS = 0x20;
/// Video decode reference-only resource.
pub const D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY: D3D12_RESOURCE_FLAGS = 0x40;
/// Video encode reference-only resource.
pub const D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY: D3D12_RESOURCE_FLAGS = 0x80;
/// Raytracing acceleration structure resource.
pub const D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE: D3D12_RESOURCE_FLAGS = 0x100;

/// Observed Xbox-origin console-only resource flag bits accepted by the Xbox slot-127
/// committed-resource handler.
///
/// `0x0030_0000 == 0x0010_0000 | 0x0020_0000`. These bits are not part of the public Win32
/// `D3D12_RESOURCE_FLAGS` bits modeled by Nyxia and have no assumed individual semantics: Xbox
/// slot 127 accepts, stores, and preserves them verbatim in `GetDesc` while mapping only public
/// resource bits into host usage. Unknown bits outside this mask remain `E_INVALIDARG`.
pub const XBOX_CONSOLE_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = 0x0030_0000;

/// `D3D12_RESOURCE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RESOURCE_DESC {
    /// Resource dimension.
    pub dimension: D3D12_RESOURCE_DIMENSION,
    /// Alignment (0 for default).
    pub alignment: u64,
    /// Width in bytes (Buffer) or texels (Texture).
    pub width: u64,
    /// Height in texels (1 for Buffer/1D).
    pub height: u32,
    /// Depth or array size.
    pub depth_or_array_size: u16,
    /// Mip levels.
    pub mip_levels: u16,
    /// DXGI format.
    pub format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Texture layout.
    pub layout: D3D12_TEXTURE_LAYOUT,
    /// Resource flags.
    pub flags: D3D12_RESOURCE_FLAGS,
}

impl D3D12_RESOURCE_DESC {
    /// Create a buffer description.
    pub const fn buffer(size: u64, flags: D3D12_RESOURCE_FLAGS) -> Self {
        Self {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: size,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags,
        }
    }

    /// Create a 2D texture description.
    pub const fn texture_2d(
        format: DXGI_FORMAT,
        width: u64,
        height: u32,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> Self {
        Self {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags,
        }
    }
}

/// `D3D12_MIP_REGION`: sampler-feedback mip region (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_MIP_REGION {
    /// Region width in texels.
    pub width: u32,
    /// Region height in texels.
    pub height: u32,
    /// Region depth in texels.
    pub depth: u32,
}

/// `D3D12_RESOURCE_DESC1`: 64-byte extension of [`D3D12_RESOURCE_DESC`] with the
/// `SamplerFeedbackMipRegion` tail at byte offset 52.
///
/// The common field prefix through `flags` occupies bytes `0..52` with the same field
/// order and offsets as the 56-byte [`D3D12_RESOURCE_DESC`]. Both public `Create*Resource2/3`
/// slots and Xbox slot 127 read the full 64-byte descriptor and refuse any nonzero
/// `sampler_feedback_mip_region` tail with `E_NOTIMPL` (matching `sampler_feedback_tier: 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3D12_RESOURCE_DESC1 {
    /// Resource dimension.
    pub dimension: D3D12_RESOURCE_DIMENSION,
    /// Alignment (0 for default).
    pub alignment: u64,
    /// Width in bytes (Buffer) or texels (Texture).
    pub width: u64,
    /// Height in texels (1 for Buffer/1D).
    pub height: u32,
    /// Depth or array size.
    pub depth_or_array_size: u16,
    /// Mip levels.
    pub mip_levels: u16,
    /// DXGI format.
    pub format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Texture layout.
    pub layout: D3D12_TEXTURE_LAYOUT,
    /// Resource flags.
    pub flags: D3D12_RESOURCE_FLAGS,
    /// Sampler-feedback mip region tail (offset 52..64; must be all zeros while
    /// `sampler_feedback_tier == 0`).
    pub sampler_feedback_mip_region: D3D12_MIP_REGION,
}

impl D3D12_RESOURCE_DESC1 {
    /// Promote a 56-byte [`D3D12_RESOURCE_DESC`] prefix to a 64-byte [`D3D12_RESOURCE_DESC1`]
    /// with a zeroed `sampler_feedback_mip_region` tail.
    #[must_use]
    pub const fn from_prefix(prefix: D3D12_RESOURCE_DESC) -> Self {
        Self {
            dimension: prefix.dimension,
            alignment: prefix.alignment,
            width: prefix.width,
            height: prefix.height,
            depth_or_array_size: prefix.depth_or_array_size,
            mip_levels: prefix.mip_levels,
            format: prefix.format,
            sample_desc: prefix.sample_desc,
            layout: prefix.layout,
            flags: prefix.flags,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }

    /// Return the 56-byte common-prefix [`D3D12_RESOURCE_DESC`] (tail excluded).
    #[must_use]
    pub const fn prefix(&self) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_desc: self.sample_desc,
            layout: self.layout,
            flags: self.flags,
        }
    }

    /// Create a 2D texture `DESC1` with aligned common fields and a zeroed tail.
    pub const fn texture_2d(
        format: DXGI_FORMAT,
        width: u64,
        height: u32,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> Self {
        let prefix = D3D12_RESOURCE_DESC::texture_2d(format, width, height, flags);
        Self {
            dimension: prefix.dimension,
            alignment: prefix.alignment,
            width: prefix.width,
            height: prefix.height,
            depth_or_array_size: prefix.depth_or_array_size,
            mip_levels: prefix.mip_levels,
            format: prefix.format,
            sample_desc: prefix.sample_desc,
            layout: prefix.layout,
            flags: prefix.flags,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }

    /// Create a buffer `DESC1` with aligned common fields and a zeroed tail.
    pub const fn buffer(size: u64, flags: D3D12_RESOURCE_FLAGS) -> Self {
        let prefix = D3D12_RESOURCE_DESC::buffer(size, flags);
        Self {
            dimension: prefix.dimension,
            alignment: prefix.alignment,
            width: prefix.width,
            height: prefix.height,
            depth_or_array_size: prefix.depth_or_array_size,
            mip_levels: prefix.mip_levels,
            format: prefix.format,
            sample_desc: prefix.sample_desc,
            layout: prefix.layout,
            flags: prefix.flags,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }
}

/// `D3D12_RESOURCE_STATES`.
pub type D3D12_RESOURCE_STATES = u32;
/// Common state.
pub const D3D12_RESOURCE_STATE_COMMON: D3D12_RESOURCE_STATES = 0;
/// Vertex and constant buffer.
pub const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: D3D12_RESOURCE_STATES = 0x1;
/// Index buffer.
pub const D3D12_RESOURCE_STATE_INDEX_BUFFER: D3D12_RESOURCE_STATES = 0x2;
/// Render target.
pub const D3D12_RESOURCE_STATE_RENDER_TARGET: D3D12_RESOURCE_STATES = 0x4;
/// Unordered access.
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: D3D12_RESOURCE_STATES = 0x8;
/// Depth write.
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: D3D12_RESOURCE_STATES = 0x10;
/// Depth read.
pub const D3D12_RESOURCE_STATE_DEPTH_READ: D3D12_RESOURCE_STATES = 0x20;
/// Non-pixel shader resource.
pub const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: D3D12_RESOURCE_STATES = 0x40;
/// Pixel shader resource.
pub const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: D3D12_RESOURCE_STATES = 0x80;
/// Indirect argument.
pub const D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT: D3D12_RESOURCE_STATES = 0x200;
/// Copy destination.
pub const D3D12_RESOURCE_STATE_COPY_DEST: D3D12_RESOURCE_STATES = 0x400;
/// Copy source.
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: D3D12_RESOURCE_STATES = 0x800;
/// Resolve destination.
pub const D3D12_RESOURCE_STATE_RESOLVE_DEST: D3D12_RESOURCE_STATES = 0x1000;
/// Resolve source.
pub const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: D3D12_RESOURCE_STATES = 0x2000;
/// Raytracing acceleration structure.
pub const D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE: D3D12_RESOURCE_STATES =
    0x0040_0000;
/// Generic read (`0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800`).
pub const D3D12_RESOURCE_STATE_GENERIC_READ: D3D12_RESOURCE_STATES = 0xAC3;
/// Present.
pub const D3D12_RESOURCE_STATE_PRESENT: D3D12_RESOURCE_STATES = 0;

/// Convert `D3D12_RESOURCE_STATES` to Gantry [`ResourceState`].
pub const fn d3d12_state_to_gantry(state: D3D12_RESOURCE_STATES) -> ResourceState {
    if state == D3D12_RESOURCE_STATE_COMMON {
        ResourceState::Common
    } else if state & D3D12_RESOURCE_STATE_RENDER_TARGET != 0 {
        ResourceState::RenderTarget
    } else if state
        & (D3D12_RESOURCE_STATE_UNORDERED_ACCESS
            | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
        != 0
    {
        ResourceState::UnorderedAccess
    } else if state & D3D12_RESOURCE_STATE_DEPTH_WRITE != 0 {
        ResourceState::DepthStencilWrite
    } else if state & D3D12_RESOURCE_STATE_DEPTH_READ != 0 {
        ResourceState::DepthStencilRead
    } else if state & (D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_RESOLVE_DEST) != 0 {
        ResourceState::CopyDest
    } else if state & (D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_RESOLVE_SOURCE) != 0
    {
        ResourceState::CopySource
    } else if state & D3D12_RESOURCE_STATE_INDEX_BUFFER != 0 {
        ResourceState::IndexBuffer
    } else if state & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER != 0 {
        ResourceState::VertexBuffer
    } else if state & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT != 0 {
        ResourceState::IndirectArgument
    } else if state
        & (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
        != 0
    {
        ResourceState::ShaderResource
    } else {
        ResourceState::Common
    }
}

/// `D3D12_BARRIER_LAYOUT` (public Windows SDK 10.0.26100.0 `um/d3d12.h`).
pub type D3D12_BARRIER_LAYOUT = u32;
/// No barrier layout is defined (`0xffff_ffff`).
pub const D3D12_BARRIER_LAYOUT_UNDEFINED: D3D12_BARRIER_LAYOUT = 0xffff_ffff;
/// Common layout (alias of [`D3D12_BARRIER_LAYOUT_PRESENT`]).
pub const D3D12_BARRIER_LAYOUT_COMMON: D3D12_BARRIER_LAYOUT = 0;
/// Present layout (alias of [`D3D12_BARRIER_LAYOUT_COMMON`]).
pub const D3D12_BARRIER_LAYOUT_PRESENT: D3D12_BARRIER_LAYOUT = 0;
/// Generic read layout.
pub const D3D12_BARRIER_LAYOUT_GENERIC_READ: D3D12_BARRIER_LAYOUT = 1;
/// Render target layout.
pub const D3D12_BARRIER_LAYOUT_RENDER_TARGET: D3D12_BARRIER_LAYOUT = 2;
/// Unordered access layout.
pub const D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 3;
/// Depth/stencil write layout.
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE: D3D12_BARRIER_LAYOUT = 4;
/// Depth/stencil read layout.
pub const D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ: D3D12_BARRIER_LAYOUT = 5;
/// Shader resource layout.
pub const D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 6;
/// Copy source layout.
pub const D3D12_BARRIER_LAYOUT_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 7;
/// Copy destination layout.
pub const D3D12_BARRIER_LAYOUT_COPY_DEST: D3D12_BARRIER_LAYOUT = 8;
/// Resolve source layout.
pub const D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE: D3D12_BARRIER_LAYOUT = 9;
/// Resolve destination layout.
pub const D3D12_BARRIER_LAYOUT_RESOLVE_DEST: D3D12_BARRIER_LAYOUT = 10;
/// Shading-rate source layout.
pub const D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE: D3D12_BARRIER_LAYOUT = 11;
/// Video decode read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_READ: D3D12_BARRIER_LAYOUT = 12;
/// Video decode write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_DECODE_WRITE: D3D12_BARRIER_LAYOUT = 13;
/// Video process read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_READ: D3D12_BARRIER_LAYOUT = 14;
/// Video process write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_PROCESS_WRITE: D3D12_BARRIER_LAYOUT = 15;
/// Video encode read layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ: D3D12_BARRIER_LAYOUT = 16;
/// Video encode write layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE: D3D12_BARRIER_LAYOUT = 17;
/// Direct queue common layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 18;
/// Direct queue generic read layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ: D3D12_BARRIER_LAYOUT = 19;
/// Direct queue unordered access layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 20;
/// Direct queue shader resource layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 21;
/// Direct queue copy source layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 22;
/// Direct queue copy destination layout.
pub const D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST: D3D12_BARRIER_LAYOUT = 23;
/// Compute queue common layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 24;
/// Compute queue generic read layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ: D3D12_BARRIER_LAYOUT = 25;
/// Compute queue unordered access layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS: D3D12_BARRIER_LAYOUT = 26;
/// Compute queue shader resource layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE: D3D12_BARRIER_LAYOUT = 27;
/// Compute queue copy source layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE: D3D12_BARRIER_LAYOUT = 28;
/// Compute queue copy destination layout.
pub const D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST: D3D12_BARRIER_LAYOUT = 29;
/// Video queue common layout.
pub const D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON: D3D12_BARRIER_LAYOUT = 30;

/// Map a supported public [`D3D12_BARRIER_LAYOUT`] to the nearest Gantry [`ResourceState`].
///
/// Documented-but-unsupported layouts (`SHADING_RATE_SOURCE`, video and queue-specific layouts)
/// and unknown numeric values return `None`; handlers distinguish `E_NOTIMPL` from `E_INVALIDARG`
/// separately.
pub const fn d3d12_barrier_layout_to_gantry(layout: D3D12_BARRIER_LAYOUT) -> Option<ResourceState> {
    match layout {
        D3D12_BARRIER_LAYOUT_UNDEFINED => Some(ResourceState::Undefined),
        D3D12_BARRIER_LAYOUT_COMMON => Some(ResourceState::Common),
        D3D12_BARRIER_LAYOUT_GENERIC_READ => Some(ResourceState::ShaderResource),
        D3D12_BARRIER_LAYOUT_RENDER_TARGET => Some(ResourceState::RenderTarget),
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS => Some(ResourceState::UnorderedAccess),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => Some(ResourceState::DepthStencilWrite),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => Some(ResourceState::DepthStencilRead),
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE => Some(ResourceState::ShaderResource),
        D3D12_BARRIER_LAYOUT_COPY_SOURCE | D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE => {
            Some(ResourceState::CopySource)
        }
        D3D12_BARRIER_LAYOUT_COPY_DEST | D3D12_BARRIER_LAYOUT_RESOLVE_DEST => {
            Some(ResourceState::CopyDest)
        }
        _ => None,
    }
}

/// `D3D12_RESOURCE_BARRIER_TYPE`.
pub type D3D12_RESOURCE_BARRIER_TYPE = u32;
/// State transition barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: D3D12_RESOURCE_BARRIER_TYPE = 0;
/// Aliasing barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_ALIASING: D3D12_RESOURCE_BARRIER_TYPE = 1;
/// UAV barrier.
pub const D3D12_RESOURCE_BARRIER_TYPE_UAV: D3D12_RESOURCE_BARRIER_TYPE = 2;

/// `D3D12_RESOURCE_BARRIER_FLAGS`.
pub type D3D12_RESOURCE_BARRIER_FLAGS = u32;
/// No flags.
pub const D3D12_RESOURCE_BARRIER_FLAG_NONE: D3D12_RESOURCE_BARRIER_FLAGS = 0;

/// All subresources sentinel (`0xFFFF_FFFF`).
pub const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = u32::MAX;

/// `D3D12_RESOURCE_TRANSITION_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RESOURCE_TRANSITION_BARRIER {
    /// Target `ID3D12Resource` pointer.
    pub resource: *mut c_void,
    /// Subresource index or `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`.
    pub subresource: u32,
    /// Before state.
    pub state_before: D3D12_RESOURCE_STATES,
    /// After state.
    pub state_after: D3D12_RESOURCE_STATES,
}

/// `D3D12_RESOURCE_ALIASING_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RESOURCE_ALIASING_BARRIER {
    /// Resource using the aliased memory before the barrier (or null).
    pub resource_before: *mut c_void,
    /// Resource using the aliased memory after the barrier (or null).
    pub resource_after: *mut c_void,
}

/// `D3D12_RESOURCE_UAV_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RESOURCE_UAV_BARRIER {
    /// Target `ID3D12Resource` pointer (or null).
    pub resource: *mut c_void,
}

/// Union payload of `D3D12_RESOURCE_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_RESOURCE_BARRIER_UNION {
    /// Transition barrier payload.
    pub transition: D3D12_RESOURCE_TRANSITION_BARRIER,
    /// Aliasing barrier payload.
    pub aliasing: D3D12_RESOURCE_ALIASING_BARRIER,
    /// UAV barrier payload.
    pub uav: D3D12_RESOURCE_UAV_BARRIER,
}

/// `D3D12_RESOURCE_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_RESOURCE_BARRIER {
    /// Barrier type.
    pub ty: D3D12_RESOURCE_BARRIER_TYPE,
    /// Flags.
    pub flags: D3D12_RESOURCE_BARRIER_FLAGS,
    /// Payload union.
    pub u: D3D12_RESOURCE_BARRIER_UNION,
}

const _: () = {
    assert!(std::mem::size_of::<D3D12_RESOURCE_ALIASING_BARRIER>() == 16);
    assert!(std::mem::align_of::<D3D12_RESOURCE_ALIASING_BARRIER>() == 8);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_ALIASING_BARRIER, resource_before) == 0);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_ALIASING_BARRIER, resource_after) == 8);
    assert!(std::mem::size_of::<D3D12_RESOURCE_BARRIER_UNION>() == 24);
    assert!(std::mem::size_of::<D3D12_RESOURCE_BARRIER>() == 32);
    assert!(std::mem::align_of::<D3D12_RESOURCE_BARRIER>() == 8);
};

impl D3D12_RESOURCE_BARRIER {
    /// Construct a transition barrier.
    pub const fn transition(
        resource: *mut c_void,
        subresource: u32,
        state_before: D3D12_RESOURCE_STATES,
        state_after: D3D12_RESOURCE_STATES,
    ) -> Self {
        Self {
            ty: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                transition: D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource,
                    subresource,
                    state_before,
                    state_after,
                },
            },
        }
    }

    /// Construct an aliasing barrier.
    pub const fn aliasing(resource_before: *mut c_void, resource_after: *mut c_void) -> Self {
        Self {
            ty: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                aliasing: D3D12_RESOURCE_ALIASING_BARRIER {
                    resource_before,
                    resource_after,
                },
            },
        }
    }

    /// Construct a UAV barrier.
    pub const fn uav(resource: *mut c_void) -> Self {
        Self {
            ty: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            u: D3D12_RESOURCE_BARRIER_UNION {
                uav: D3D12_RESOURCE_UAV_BARRIER { resource },
            },
        }
    }
}
