use std::ffi::c_void;

use super::{
    D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCILOP_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_RASTERIZER_DESC, D3D12_RENDER_TARGET_BLEND_DESC,
    D3D12_SHADER_BYTECODE, DXGI_FORMAT, DXGI_SAMPLE_DESC,
};

/// `D3D12_PIPELINE_STATE_STREAM_DESC` (16 bytes, align 8 on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_PIPELINE_STATE_STREAM_DESC {
    /// Size of the subobject stream buffer in bytes.
    pub size_in_bytes: usize,
    /// Pointer to the pointer-aligned (`align_of::<*mut c_void>()`) subobject stream.
    pub p_pipeline_state_subobject_stream: *mut c_void,
}

/// `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` discriminant.
pub type D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = u32;
/// Root signature subobject (`*mut c_void`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    0;
/// Vertex shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 1;
/// Pixel shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 2;
/// Domain shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 3;
/// Hull shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 4;
/// Geometry shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 5;
/// Compute shader bytecode subobject (`D3D12_SHADER_BYTECODE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 6;
/// Stream output descriptor subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    7;
/// Blend state subobject (`D3D12_BLEND_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 8;
/// Sample mask subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 9;
/// Rasterizer state subobject (`D3D12_RASTERIZER_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 10;
/// Depth-stencil state subobject (`D3D12_DEPTH_STENCIL_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    11;
/// Input layout descriptor subobject (`D3D12_INPUT_LAYOUT_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    12;
/// Index-buffer strip-cut value subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 13;
/// Primitive topology type subobject (`D3D12_PRIMITIVE_TOPOLOGY_TYPE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 14;
/// Render-target format array subobject (`D3D12_RT_FORMAT_ARRAY`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 15;
/// Depth-stencil format subobject (`DXGI_FORMAT`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 16;
/// Multisample descriptor subobject (`DXGI_SAMPLE_DESC`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 17;
/// Node mask subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 18;
/// Cached PSO blob subobject (`D3D12_CACHED_PIPELINE_STATE`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 19;
/// Pipeline state flags subobject (`u32`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 20;
/// Depth-stencil state v1 subobject (`D3D12_DEPTH_STENCIL_DESC1`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    21;
/// View instancing descriptor subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    22;
/// Amplification shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
///
/// Note: value `23` is intentionally unassigned/reserved in the public D3D12 enum.
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 24;
/// Mesh shader bytecode subobject (`D3D12_SHADER_BYTECODE`; unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 25;
/// Depth-stencil state v2 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE =
    26;
/// Rasterizer state v1 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 27;
/// Rasterizer state v2 subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 28;
/// Serialized root signature subobject (unsupported).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE:
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 29;
/// Exclusive upper bound for valid `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` discriminants (`30`).
pub const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = 30;

/// `D3D12_RT_FORMAT_ARRAY` (36 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RT_FORMAT_ARRAY {
    /// Array of up to 8 render target formats.
    pub rt_formats: [DXGI_FORMAT; 8],
    /// Number of valid entries in `rt_formats` (`0..=8`).
    pub num_render_targets: u32,
}

/// `D3D12_CACHED_PIPELINE_STATE` (16 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_CACHED_PIPELINE_STATE {
    /// Pointer to cached pipeline blob bytes (ignored during creation).
    pub p_cached_blob: *const c_void,
    /// Size of `p_cached_blob` in bytes.
    pub cached_blob_size_in_bytes: usize,
}

impl Default for D3D12_CACHED_PIPELINE_STATE {
    fn default() -> Self {
        Self {
            p_cached_blob: std::ptr::null(),
            cached_blob_size_in_bytes: 0,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC1` (56 bytes, align 4).
///
/// The first 52 bytes match [`D3D12_DEPTH_STENCIL_DESC`] field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCIL_DESC1 {
    /// Depth test enable.
    pub depth_enable: i32,
    /// Depth write mask (`0` = Zero, `1` = All).
    pub depth_write_mask: u32,
    /// Depth comparison func.
    pub depth_func: u32,
    /// Stencil test enable.
    pub stencil_enable: i32,
    /// Stencil read mask.
    pub stencil_read_mask: u8,
    /// Stencil write mask.
    pub stencil_write_mask: u8,
    /// Front face stencil op.
    pub front_face: D3D12_DEPTH_STENCILOP_DESC,
    /// Back face stencil op.
    pub back_face: D3D12_DEPTH_STENCILOP_DESC,
    /// Depth bounds test enable (`0` = disabled; non-zero requires host `depth_bounds` support
    /// and a valid depth attachment format).
    pub depth_bounds_test_enable: i32,
}

impl Default for D3D12_DEPTH_STENCIL_DESC1 {
    fn default() -> Self {
        let base = D3D12_DEPTH_STENCIL_DESC::default();
        Self {
            depth_enable: base.depth_enable,
            depth_write_mask: base.depth_write_mask,
            depth_func: base.depth_func,
            stencil_enable: base.stencil_enable,
            stencil_read_mask: base.stencil_read_mask,
            stencil_write_mask: base.stencil_write_mask,
            front_face: base.front_face,
            back_face: base.back_face,
            depth_bounds_test_enable: 0,
        }
    }
}

impl D3D12_DEPTH_STENCIL_DESC1 {
    /// Lower this descriptor to its matching 52-byte [`D3D12_DEPTH_STENCIL_DESC`] prefix.
    #[must_use]
    pub const fn prefix(&self) -> D3D12_DEPTH_STENCIL_DESC {
        D3D12_DEPTH_STENCIL_DESC {
            depth_enable: self.depth_enable,
            depth_write_mask: self.depth_write_mask,
            depth_func: self.depth_func,
            stencil_enable: self.stencil_enable,
            stencil_read_mask: self.stencil_read_mask,
            stencil_write_mask: self.stencil_write_mask,
            front_face: self.front_face,
            back_face: self.back_face,
        }
    }
}

// Compile-time Win64 ABI layout guards for pipeline state stream subobjects.
const _: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<D3D12_PIPELINE_STATE_STREAM_DESC>() == 16);
    assert!(align_of::<D3D12_PIPELINE_STATE_STREAM_DESC>() == 8);
    assert!(size_of::<D3D12_RT_FORMAT_ARRAY>() == 36);
    assert!(align_of::<D3D12_RT_FORMAT_ARRAY>() == 4);
    assert!(size_of::<D3D12_CACHED_PIPELINE_STATE>() == 16);
    assert!(align_of::<D3D12_CACHED_PIPELINE_STATE>() == 8);
    assert!(size_of::<D3D12_DEPTH_STENCIL_DESC>() == 52);
    assert!(align_of::<D3D12_DEPTH_STENCIL_DESC>() == 4);
    assert!(size_of::<D3D12_DEPTH_STENCIL_DESC1>() == 56);
    assert!(align_of::<D3D12_DEPTH_STENCIL_DESC1>() == 4);
    assert!(size_of::<D3D12_BLEND_DESC>() == 328);
    assert!(align_of::<D3D12_BLEND_DESC>() == 4);
    assert!(size_of::<D3D12_RENDER_TARGET_BLEND_DESC>() == 40);
    assert!(align_of::<D3D12_RENDER_TARGET_BLEND_DESC>() == 4);
    assert!(size_of::<D3D12_RASTERIZER_DESC>() == 44);
    assert!(align_of::<D3D12_RASTERIZER_DESC>() == 4);
    assert!(size_of::<D3D12_SHADER_BYTECODE>() == 16);
    assert!(align_of::<D3D12_SHADER_BYTECODE>() == 8);
    assert!(size_of::<D3D12_INPUT_LAYOUT_DESC>() == 16);
    assert!(align_of::<D3D12_INPUT_LAYOUT_DESC>() == 8);
    assert!(size_of::<DXGI_SAMPLE_DESC>() == 8);
    assert!(align_of::<DXGI_SAMPLE_DESC>() == 4);
};
