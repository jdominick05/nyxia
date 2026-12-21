/// `D3D_ROOT_SIGNATURE_VERSION`.
pub type D3D_ROOT_SIGNATURE_VERSION = u32;
/// Root signature version 1.0.
pub const D3D_ROOT_SIGNATURE_VERSION_1: D3D_ROOT_SIGNATURE_VERSION = 1;
/// Root signature version 1.0 alias.
pub const D3D_ROOT_SIGNATURE_VERSION_1_0: D3D_ROOT_SIGNATURE_VERSION = 1;
/// Root signature version 1.1.
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: D3D_ROOT_SIGNATURE_VERSION = 2;

/// `D3D12_SHADER_VISIBILITY`.
pub type D3D12_SHADER_VISIBILITY = u32;
/// Visible to all shader stages.
pub const D3D12_SHADER_VISIBILITY_ALL: D3D12_SHADER_VISIBILITY = 0;

/// `D3D12_ROOT_PARAMETER_TYPE`.
pub type D3D12_ROOT_PARAMETER_TYPE = u32;
/// Descriptor table.
pub const D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: D3D12_ROOT_PARAMETER_TYPE = 0;
/// Inline 32-bit constants.
pub const D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: D3D12_ROOT_PARAMETER_TYPE = 1;
/// Root CBV.
pub const D3D12_ROOT_PARAMETER_TYPE_CBV: D3D12_ROOT_PARAMETER_TYPE = 2;
/// Root SRV.
pub const D3D12_ROOT_PARAMETER_TYPE_SRV: D3D12_ROOT_PARAMETER_TYPE = 3;
/// Root UAV.
pub const D3D12_ROOT_PARAMETER_TYPE_UAV: D3D12_ROOT_PARAMETER_TYPE = 4;

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
pub type D3D12_DESCRIPTOR_RANGE_TYPE = u32;
/// Shader resource view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SRV: D3D12_DESCRIPTOR_RANGE_TYPE = 0;
/// Unordered access view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_UAV: D3D12_DESCRIPTOR_RANGE_TYPE = 1;
/// Constant buffer view range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_CBV: D3D12_DESCRIPTOR_RANGE_TYPE = 2;
/// Sampler range.
pub const D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER: D3D12_DESCRIPTOR_RANGE_TYPE = 3;

/// `D3D12_DESCRIPTOR_RANGE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_DESCRIPTOR_RANGE {
    /// Range type (`SRV`, `UAV`, `CBV`, or `SAMPLER`).
    pub range_type: D3D12_DESCRIPTOR_RANGE_TYPE,
    /// Number of descriptors (`u32::MAX` for unbounded).
    pub num_descriptors: u32,
    /// Base shader register (`t#`, `u#`, `b#`, `s#`).
    pub base_shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Offset in descriptors from table start.
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_DESCRIPTOR_RANGE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_DESCRIPTOR_RANGE1 {
    /// Range type.
    pub range_type: D3D12_DESCRIPTOR_RANGE_TYPE,
    /// Number of descriptors.
    pub num_descriptors: u32,
    /// Base shader register.
    pub base_shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Range flags.
    pub flags: u32,
    /// Offset in descriptors from table start.
    pub offset_in_descriptors_from_table_start: u32,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_DESCRIPTOR_TABLE {
    /// Number of ranges.
    pub num_descriptor_ranges: u32,
    /// Pointer to ranges.
    pub p_descriptor_ranges: *const D3D12_DESCRIPTOR_RANGE,
}

/// `D3D12_ROOT_DESCRIPTOR_TABLE1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_DESCRIPTOR_TABLE1 {
    /// Number of ranges.
    pub num_descriptor_ranges: u32,
    /// Pointer to ranges.
    pub p_descriptor_ranges: *const D3D12_DESCRIPTOR_RANGE1,
}

/// `D3D12_ROOT_CONSTANTS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_CONSTANTS {
    /// Shader register (`b#`).
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Number of 32-bit values.
    pub num_32bit_values: u32,
}

/// `D3D12_ROOT_DESCRIPTOR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_DESCRIPTOR {
    /// Shader register.
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
}

/// `D3D12_ROOT_DESCRIPTOR1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_ROOT_DESCRIPTOR1 {
    /// Shader register.
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Descriptor flags.
    pub flags: u32,
}

/// Union payload of [`D3D12_ROOT_PARAMETER`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_ROOT_PARAMETER_UNION {
    /// Descriptor table.
    pub descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE,
    /// Inline 32-bit constants.
    pub constants: D3D12_ROOT_CONSTANTS,
    /// Root CBV/SRV/UAV descriptor.
    pub descriptor: D3D12_ROOT_DESCRIPTOR,
}

/// `D3D12_ROOT_PARAMETER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_ROOT_PARAMETER {
    /// Parameter type.
    pub parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    /// Parameter payload.
    pub u: D3D12_ROOT_PARAMETER_UNION,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// Union payload of [`D3D12_ROOT_PARAMETER1`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_ROOT_PARAMETER1_UNION {
    /// Descriptor table.
    pub descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1,
    /// Inline 32-bit constants.
    pub constants: D3D12_ROOT_CONSTANTS,
    /// Root CBV/SRV/UAV descriptor.
    pub descriptor: D3D12_ROOT_DESCRIPTOR1,
}

/// `D3D12_ROOT_PARAMETER1`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_ROOT_PARAMETER1 {
    /// Parameter type.
    pub parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    /// Parameter payload.
    pub u: D3D12_ROOT_PARAMETER1_UNION,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// `D3D12_STATIC_SAMPLER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_STATIC_SAMPLER_DESC {
    /// Filter mode (`D3D12_FILTER`).
    pub filter: u32,
    /// U address mode.
    pub address_u: u32,
    /// V address mode.
    pub address_v: u32,
    /// W address mode.
    pub address_w: u32,
    /// Mip LOD bias.
    pub mip_lod_bias: f32,
    /// Max anisotropy.
    pub max_anisotropy: u32,
    /// Comparison function.
    pub comparison_func: u32,
    /// Static border color (`0` transparent black, `1` opaque black, `2` opaque white).
    pub border_color: u32,
    /// Min LOD.
    pub min_lod: f32,
    /// Max LOD.
    pub max_lod: f32,
    /// Shader register (`s#`).
    pub shader_register: u32,
    /// Register space.
    pub register_space: u32,
    /// Shader visibility.
    pub shader_visibility: D3D12_SHADER_VISIBILITY,
}

/// `D3D12_ROOT_SIGNATURE_FLAGS`.
pub type D3D12_ROOT_SIGNATURE_FLAGS = u32;
/// No root signature flags.
pub const D3D12_ROOT_SIGNATURE_FLAG_NONE: D3D12_ROOT_SIGNATURE_FLAGS = 0;
/// Allow input assembler input layout.
pub const D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT: D3D12_ROOT_SIGNATURE_FLAGS =
    0x1;
/// Allow `ResourceDescriptorHeap[]` direct indexing (SM 6.6).
pub const D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS =
    0x400;
/// Allow `SamplerDescriptorHeap[]` direct indexing (SM 6.6).
pub const D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS =
    0x800;

/// `D3D12_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_SIGNATURE_DESC {
    /// Number of root parameters.
    pub num_parameters: u32,
    /// Pointer to root parameters.
    pub p_parameters: *const D3D12_ROOT_PARAMETER,
    /// Number of static samplers.
    pub num_static_samplers: u32,
    /// Pointer to static samplers.
    pub p_static_samplers: *const D3D12_STATIC_SAMPLER_DESC,
    /// Root signature flags.
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
}

/// `D3D12_ROOT_SIGNATURE_DESC1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_ROOT_SIGNATURE_DESC1 {
    /// Number of root parameters.
    pub num_parameters: u32,
    /// Pointer to root parameters.
    pub p_parameters: *const D3D12_ROOT_PARAMETER1,
    /// Number of static samplers.
    pub num_static_samplers: u32,
    /// Pointer to static samplers.
    pub p_static_samplers: *const D3D12_STATIC_SAMPLER_DESC,
    /// Root signature flags.
    pub flags: D3D12_ROOT_SIGNATURE_FLAGS,
}

/// Union payload of [`D3D12_VERSIONED_ROOT_SIGNATURE_DESC`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
    /// Version 1.0 description.
    pub desc_1_0: D3D12_ROOT_SIGNATURE_DESC,
    /// Version 1.1 description.
    pub desc_1_1: D3D12_ROOT_SIGNATURE_DESC1,
}

/// `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
    /// Root signature version (`1` for 1.0, `2` for 1.1).
    pub version: D3D_ROOT_SIGNATURE_VERSION,
    /// Versioned description union.
    pub u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
}
