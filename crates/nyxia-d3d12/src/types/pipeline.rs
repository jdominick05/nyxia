use std::ffi::c_void;

use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, CullMode, DepthState, FillMode, FrontFace,
    PrimitiveTopology, RasterState, StencilFaceState, StencilOp, StencilState,
};

use super::{
    D3D12_CACHED_PIPELINE_STATE, D3D12_GPU_VIRTUAL_ADDRESS, D3D12_SHADER_BYTECODE, DXGI_FORMAT,
    DXGI_SAMPLE_DESC, d3d12_compare_op,
};

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_COMPUTE_PIPELINE_STATE_DESC {
    /// Root signature pointer.
    pub root_signature: *mut c_void,
    /// Compute shader bytecode.
    pub cs: D3D12_SHADER_BYTECODE,
    /// Node mask.
    pub node_mask: u32,
    /// Cached PSO pointer (ignored).
    pub cached_pso: *const c_void,
    /// Cached PSO size (ignored).
    pub cached_pso_size: usize,
    /// Pipeline flags.
    pub flags: u32,
}

/// `D3D12_INPUT_ELEMENT_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_INPUT_ELEMENT_DESC {
    /// Semantic name pointer (UTF-8/ASCII C string).
    pub semantic_name: *const u8,
    /// Semantic index.
    pub semantic_index: u32,
    /// Attribute format.
    pub format: DXGI_FORMAT,
    /// Input slot (vertex buffer binding).
    pub input_slot: u32,
    /// Byte offset inside vertex.
    pub aligned_byte_offset: u32,
    /// Input slot class (`0` = per-vertex, `1` = per-instance).
    pub input_slot_class: u32,
    /// Instance data step rate.
    pub instance_data_step_rate: u32,
}

/// `D3D12_INPUT_LAYOUT_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_INPUT_LAYOUT_DESC {
    /// Pointer to input element array.
    pub input_element_descs: *const D3D12_INPUT_ELEMENT_DESC,
    /// Number of elements.
    pub num_elements: u32,
}

impl Default for D3D12_INPUT_LAYOUT_DESC {
    fn default() -> Self {
        Self {
            input_element_descs: std::ptr::null(),
            num_elements: 0,
        }
    }
}

/// `D3D12_RENDER_TARGET_BLEND_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RENDER_TARGET_BLEND_DESC {
    /// Enable blending (`0` = false, non-zero = true).
    pub blend_enable: i32,
    /// Enable logic op (unsupported if non-zero).
    pub logic_op_enable: i32,
    /// Source color blend factor.
    pub src_blend: u32,
    /// Dest color blend factor.
    pub dest_blend: u32,
    /// Color blend op.
    pub blend_op: u32,
    /// Source alpha blend factor.
    pub src_blend_alpha: u32,
    /// Dest alpha blend factor.
    pub dest_blend_alpha: u32,
    /// Alpha blend op.
    pub blend_op_alpha: u32,
    /// Logic op.
    pub logic_op: u32,
    /// 4-bit write mask.
    pub render_target_write_mask: u8,
}

impl Default for D3D12_RENDER_TARGET_BLEND_DESC {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            logic_op_enable: 0,
            src_blend: 2,        // ONE
            dest_blend: 1,       // ZERO
            blend_op: 1,         // ADD
            src_blend_alpha: 2,  // ONE
            dest_blend_alpha: 1, // ZERO
            blend_op_alpha: 1,   // ADD
            logic_op: 4,
            render_target_write_mask: 0xF,
        }
    }
}

/// `D3D12_BLEND_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_BLEND_DESC {
    /// Alpha-to-coverage enable.
    pub alpha_to_coverage_enable: i32,
    /// Independent blend enable.
    pub independent_blend_enable: i32,
    /// Render target blend descs.
    pub render_target: [D3D12_RENDER_TARGET_BLEND_DESC; 8],
}

/// `D3D12_RASTERIZER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_RASTERIZER_DESC {
    /// Fill mode (`2` = Wireframe, `3` = Solid).
    pub fill_mode: u32,
    /// Cull mode (`1` = None, `2` = Front, `3` = Back).
    pub cull_mode: u32,
    /// Front counter-clockwise (`0` = false, non-zero = true).
    pub front_counter_clockwise: i32,
    /// Depth bias.
    pub depth_bias: i32,
    /// Depth bias clamp.
    pub depth_bias_clamp: f32,
    /// Slope-scaled depth bias.
    pub slope_scaled_depth_bias: f32,
    /// Depth clip enable.
    pub depth_clip_enable: i32,
    /// Multisample enable.
    pub multisample_enable: i32,
    /// Antialiased line enable.
    pub antialiased_line_enable: i32,
    /// Forced sample count.
    pub forced_sample_count: u32,
    /// Conservative raster mode.
    pub conservative_raster: u32,
}

impl Default for D3D12_RASTERIZER_DESC {
    fn default() -> Self {
        Self {
            fill_mode: 3, // SOLID
            cull_mode: 3, // BACK
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            multisample_enable: 0,
            antialiased_line_enable: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
        }
    }
}

/// `D3D12_DEPTH_STENCILOP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCILOP_DESC {
    /// Stencil fail op.
    pub stencil_fail_op: u32,
    /// Stencil depth fail op.
    pub stencil_depth_fail_op: u32,
    /// Stencil pass op.
    pub stencil_pass_op: u32,
    /// Stencil func.
    pub stencil_func: u32,
}

impl Default for D3D12_DEPTH_STENCILOP_DESC {
    fn default() -> Self {
        Self {
            stencil_fail_op: 1,       // KEEP
            stencil_depth_fail_op: 1, // KEEP
            stencil_pass_op: 1,       // KEEP
            stencil_func: 8,          // ALWAYS
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCIL_DESC {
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
}

impl Default for D3D12_DEPTH_STENCIL_DESC {
    fn default() -> Self {
        Self {
            depth_enable: 0,
            depth_write_mask: 1,
            depth_func: 4, // LESS_EQUAL
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: D3D12_DEPTH_STENCILOP_DESC::default(),
            back_face: D3D12_DEPTH_STENCILOP_DESC::default(),
        }
    }
}

/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
pub type D3D12_PRIMITIVE_TOPOLOGY_TYPE = u32;
/// Undefined (accepted on Xbox-origin pipeline state streams; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 0;
/// Point.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 1;
/// Line.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 2;
/// Triangle.
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 3;
/// Patch (tessellation; unsupported).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 4;
/// Console rectangle primitive topology type (Xbox-origin; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_RECTANGLE: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 19;
/// Console quad primitive topology type (Xbox-origin; mapped to triangle list on host).
pub const D3D12_PRIMITIVE_TOPOLOGY_TYPE_XBOX_QUAD: D3D12_PRIMITIVE_TOPOLOGY_TYPE = 32;

/// `D3D_PRIMITIVE_TOPOLOGY`.
pub type D3D_PRIMITIVE_TOPOLOGY = u32;
/// Point list.
pub const D3D_PRIMITIVE_TOPOLOGY_POINTLIST: D3D_PRIMITIVE_TOPOLOGY = 1;
/// Line list.
pub const D3D_PRIMITIVE_TOPOLOGY_LINELIST: D3D_PRIMITIVE_TOPOLOGY = 2;
/// Line strip.
pub const D3D_PRIMITIVE_TOPOLOGY_LINESTRIP: D3D_PRIMITIVE_TOPOLOGY = 3;
/// Triangle list.
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: D3D_PRIMITIVE_TOPOLOGY = 4;
/// Triangle strip.
pub const D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: D3D_PRIMITIVE_TOPOLOGY = 5;
/// Console rectangle list (Xbox-origin).
///
/// Supplies 3 corners `(v0, v1, v2)` per rectangle; the 4th corner is inferred as
/// `v3 = v0 + v2 - v1` and expanded to 6 triangle-list vertices `(v0, v1, v2, v0, v2, v3)`.
pub const D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST: D3D_PRIMITIVE_TOPOLOGY = 17;
/// Console quad list (Xbox-origin).
///
/// Supplies 4 corners `(v0, v1, v2, v3)` per quad, triangulated as `(v0, v1, v2, v0, v2, v3)`.
pub const D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST: D3D_PRIMITIVE_TOPOLOGY = 19;

/// `D3D12_STREAM_OUTPUT_DESC` (32 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_STREAM_OUTPUT_DESC {
    /// Stream output declaration entries.
    pub p_so_declaration: *const c_void,
    /// Number of entries in `p_so_declaration`.
    pub num_entries: u32,
    /// Buffer strides.
    pub p_buffer_strides: *const u32,
    /// Number of entries in `p_buffer_strides`.
    pub num_strides: u32,
    /// Stream sent to the rasterizer.
    pub rasterized_stream: u32,
}

impl Default for D3D12_STREAM_OUTPUT_DESC {
    fn default() -> Self {
        Self {
            p_so_declaration: std::ptr::null(),
            num_entries: 0,
            p_buffer_strides: std::ptr::null(),
            num_strides: 0,
            rasterized_stream: 0,
        }
    }
}

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (656 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    /// Root signature pointer.
    pub root_signature: *mut c_void,
    /// Vertex shader bytecode.
    pub vs: D3D12_SHADER_BYTECODE,
    /// Pixel (fragment) shader bytecode.
    pub ps: D3D12_SHADER_BYTECODE,
    /// Domain shader bytecode. Not supported: a non-empty one is refused.
    pub ds: D3D12_SHADER_BYTECODE,
    /// Hull shader bytecode. Not supported: a non-empty one is refused.
    pub hs: D3D12_SHADER_BYTECODE,
    /// Geometry shader bytecode. Not supported: a non-empty one is refused.
    pub gs: D3D12_SHADER_BYTECODE,
    /// Stream output. Not supported: a description with entries or strides is refused.
    pub stream_output: D3D12_STREAM_OUTPUT_DESC,
    /// Blend state.
    pub blend_state: D3D12_BLEND_DESC,
    /// Sample mask.
    pub sample_mask: u32,
    /// Rasterizer state.
    pub rasterizer_state: D3D12_RASTERIZER_DESC,
    /// Depth-stencil state.
    pub depth_stencil_state: D3D12_DEPTH_STENCIL_DESC,
    /// Input layout.
    pub input_layout: D3D12_INPUT_LAYOUT_DESC,
    /// `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`. Only disabled (0) is supported.
    pub ib_strip_cut_value: u32,
    /// Primitive topology type.
    pub primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    /// Number of render targets.
    pub num_render_targets: u32,
    /// Render target formats.
    pub rtv_formats: [DXGI_FORMAT; 8],
    /// Depth-stencil format.
    pub dsv_format: DXGI_FORMAT,
    /// Multisample settings.
    pub sample_desc: DXGI_SAMPLE_DESC,
    /// Node mask.
    pub node_mask: u32,
    /// Cached pipeline blob (ignored).
    pub cached_pso: D3D12_CACHED_PIPELINE_STATE,
    /// Flags.
    pub flags: u32,
}

/// `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_VERTEX_BUFFER_VIEW {
    /// GPU virtual address.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
    /// Stride in bytes.
    pub stride_in_bytes: u32,
}

/// `D3D12_INDEX_BUFFER_VIEW`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_INDEX_BUFFER_VIEW {
    /// GPU virtual address.
    pub buffer_location: D3D12_GPU_VIRTUAL_ADDRESS,
    /// Size in bytes.
    pub size_in_bytes: u32,
    /// Index format (`R16_UINT` or `R32_UINT`).
    pub format: DXGI_FORMAT,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    /// Byte offset inside buffer.
    pub offset: u64,
    /// Format.
    pub format: DXGI_FORMAT,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth in texels.
    pub depth: u32,
    /// Row pitch in bytes.
    pub row_pitch: u32,
}

/// `D3D12_TEXTURE_COPY_TYPE`.
pub type D3D12_TEXTURE_COPY_TYPE = u32;
/// Subresource index (texture).
pub const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: D3D12_TEXTURE_COPY_TYPE = 0;
/// Placed footprint (buffer).
pub const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: D3D12_TEXTURE_COPY_TYPE = 1;

/// Payload union for `D3D12_TEXTURE_COPY_LOCATION`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3D12_TEXTURE_COPY_LOCATION_UNION {
    /// Placed footprint (when `ty == PLACED_FOOTPRINT`).
    pub placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Subresource index (when `ty == SUBRESOURCE_INDEX`).
    pub subresource_index: u32,
}

/// `D3D12_TEXTURE_COPY_LOCATION`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3D12_TEXTURE_COPY_LOCATION {
    /// Target `ID3D12Resource` pointer.
    pub resource: *mut c_void,
    /// Copy location type.
    pub ty: D3D12_TEXTURE_COPY_TYPE,
    /// Payload union.
    pub u: D3D12_TEXTURE_COPY_LOCATION_UNION,
}

impl D3D12_TEXTURE_COPY_LOCATION {
    /// Construct a subresource-index texture location.
    pub const fn subresource(resource: *mut c_void, subresource_index: u32) -> Self {
        Self {
            resource,
            ty: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION { subresource_index },
        }
    }

    /// Construct a placed-footprint buffer location.
    pub const fn placed_footprint(
        resource: *mut c_void,
        placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Self {
        Self {
            resource,
            ty: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3D12_TEXTURE_COPY_LOCATION_UNION { placed_footprint },
        }
    }
}

/// `D3D12_FENCE_FLAGS`.
pub type D3D12_FENCE_FLAGS = u32;
/// No fence flags.
pub const D3D12_FENCE_FLAG_NONE: D3D12_FENCE_FLAGS = 0;

/// Convert `D3D12_PRIMITIVE_TOPOLOGY_TYPE` to Gantry [`PrimitiveTopology`].
pub const fn d3d12_topology_type_to_gantry(ty: D3D12_PRIMITIVE_TOPOLOGY_TYPE) -> PrimitiveTopology {
    match ty {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT => PrimitiveTopology::PointList,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE => PrimitiveTopology::LineList,
        _ => PrimitiveTopology::TriangleList,
    }
}

/// Convert `D3D_PRIMITIVE_TOPOLOGY` to Gantry [`PrimitiveTopology`].
pub const fn d3d_topology_to_gantry(topo: D3D_PRIMITIVE_TOPOLOGY) -> PrimitiveTopology {
    match topo {
        D3D_PRIMITIVE_TOPOLOGY_POINTLIST => PrimitiveTopology::PointList,
        D3D_PRIMITIVE_TOPOLOGY_LINELIST => PrimitiveTopology::LineList,
        D3D_PRIMITIVE_TOPOLOGY_LINESTRIP => PrimitiveTopology::LineStrip,
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP => PrimitiveTopology::TriangleStrip,
        _ => PrimitiveTopology::TriangleList,
    }
}

/// Convert D3D12 blend factor (`1..=19`) to Gantry [`BlendFactor`].
pub const fn d3d12_blend_factor(v: u32) -> BlendFactor {
    match v {
        1 => BlendFactor::Zero,
        2 => BlendFactor::One,
        3 => BlendFactor::SrcColor,
        4 => BlendFactor::OneMinusSrcColor,
        5 => BlendFactor::SrcAlpha,
        6 => BlendFactor::OneMinusSrcAlpha,
        7 => BlendFactor::DstAlpha,
        8 => BlendFactor::OneMinusDstAlpha,
        9 => BlendFactor::DstColor,
        10 => BlendFactor::OneMinusDstColor,
        11 => BlendFactor::SrcAlphaSaturate,
        14 => BlendFactor::ConstantColor,
        15 => BlendFactor::OneMinusConstantColor,
        16 => BlendFactor::Src1Color,
        17 => BlendFactor::OneMinusSrc1Color,
        18 => BlendFactor::Src1Alpha,
        19 => BlendFactor::OneMinusSrc1Alpha,
        _ => BlendFactor::One,
    }
}

/// Convert D3D12 blend op (`1..=5`) to Gantry [`BlendOp`].
pub const fn d3d12_blend_op(v: u32) -> BlendOp {
    match v {
        1 => BlendOp::Add,
        2 => BlendOp::Subtract,
        3 => BlendOp::ReverseSubtract,
        4 => BlendOp::Min,
        5 => BlendOp::Max,
        _ => BlendOp::Add,
    }
}

/// Convert [`D3D12_RENDER_TARGET_BLEND_DESC`] to Gantry [`BlendState`] and [`ColorWriteMask`].
pub fn d3d12_rt_blend_to_gantry(
    desc: &D3D12_RENDER_TARGET_BLEND_DESC,
) -> (BlendState, ColorWriteMask) {
    let write_mask = ColorWriteMask::from_bits(desc.render_target_write_mask & 0xF)
        .unwrap_or(ColorWriteMask::ALL);
    if desc.blend_enable == 0 {
        return (BlendState::replace(), write_mask);
    }
    let blend = BlendState::separate(
        d3d12_blend_factor(desc.src_blend),
        d3d12_blend_factor(desc.dest_blend),
        d3d12_blend_op(desc.blend_op),
        d3d12_blend_factor(desc.src_blend_alpha),
        d3d12_blend_factor(desc.dest_blend_alpha),
        d3d12_blend_op(desc.blend_op_alpha),
    );
    (blend, write_mask)
}

/// Convert [`D3D12_RASTERIZER_DESC`] to Gantry [`RasterState`].
pub fn d3d12_raster_to_gantry(desc: &D3D12_RASTERIZER_DESC) -> RasterState {
    RasterState {
        fill: if desc.fill_mode == 2 {
            FillMode::Wireframe
        } else {
            FillMode::Solid
        },
        cull: match desc.cull_mode {
            1 => CullMode::None,
            2 => CullMode::Front,
            _ => CullMode::Back,
        },
        front_face: if desc.front_counter_clockwise != 0 {
            FrontFace::CounterClockwise
        } else {
            FrontFace::Clockwise
        },
        depth_clip: desc.depth_clip_enable != 0,
        ..RasterState::default()
    }
}

/// Convert D3D12 stencil op (`1..=8`) to Gantry [`StencilOp`].
pub const fn d3d12_stencil_op(v: u32) -> StencilOp {
    match v {
        2 => StencilOp::Zero,
        3 => StencilOp::Replace,
        4 => StencilOp::IncrementClamp,
        5 => StencilOp::DecrementClamp,
        6 => StencilOp::Invert,
        7 => StencilOp::IncrementWrap,
        8 => StencilOp::DecrementWrap,
        _ => StencilOp::Keep,
    }
}

/// Convert [`D3D12_DEPTH_STENCIL_DESC`] to Gantry [`DepthState`].
pub fn d3d12_depth_to_gantry(desc: &D3D12_DEPTH_STENCIL_DESC) -> DepthState {
    let stencil = if desc.stencil_enable != 0 {
        let map_face = |f: D3D12_DEPTH_STENCILOP_DESC| StencilFaceState {
            compare: d3d12_compare_op(f.stencil_func),
            fail: d3d12_stencil_op(f.stencil_fail_op),
            pass: d3d12_stencil_op(f.stencil_pass_op),
            depth_fail: d3d12_stencil_op(f.stencil_depth_fail_op),
        };
        Some(
            StencilState::new(map_face(desc.front_face))
                .with_faces(map_face(desc.front_face), map_face(desc.back_face))
                .with_masks(desc.stencil_read_mask, desc.stencil_write_mask),
        )
    } else {
        None
    };
    DepthState {
        test: desc.depth_enable != 0,
        write: desc.depth_write_mask != 0,
        compare: d3d12_compare_op(desc.depth_func),
        stencil,
        depth_bounds_test: false,
    }
}
