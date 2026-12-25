//! Native GPU-resident Vulkan swapchain presentation over `Arc<dyn HostGpu>`.
//!
//! [`NativeSwapchainPresenter`] consumes Gantry's platform-neutral swapchain surface
//! ([`SurfaceTarget`], [`SwapchainDesc`], [`PresentMode`], [`SwapchainId`]) with zero OS/Win32
//! types in `nyxia-d3d12`.
//!
//! Presentation paths:
//! 1. **1:1 direct copy fast path**: when the source texture matches the swapchain's extent and
//!    format and both support copy usages (`copy_source` / `copy_dest`), copies directly on the
//!    GPU with zero shader overhead.
//! 2. **Fullscreen textured blit path**: draws a vertex-buffer-free fullscreen triangle sampling
//!    the guest texture with bilinear filtering into an aspect-ratio-preserving letterboxed
//!    viewport over a pure-black cleared swapchain image. When the guest texture lacks
//!    `TextureUsage::sampled` (e.g. RT-only backbuffer) but supports `copy_source`, copies it
//!    GPU-to-GPU into a single reusable sampled staging texture first.
//!
//! Neither path performs any GPU-to-CPU readback or synchronous per-frame fence wait.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DescriptorTable, DrawArgs,
    Extent3, LoadOp, RenderPassDesc, ScissorRect, StoreOp, SubmitDesc, TextureCopy,
    TextureSubresource, Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    BlendState, CullMode, DepthState, FillMode, FrontFace, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage, StaticSampler, TableRange,
};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{
    PresentMode, PresentResult, SurfaceTarget, SwapchainDesc, SwapchainInfo,
};
use gantry_host_api::{
    BufferId, CommandListId, DescriptorHeapId, FenceId, GpuAddress, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, QueryHeapId, RootSignatureId, SwapchainId, TextureId,
    TextureViewId,
};

/// Preferred swapchain image count (falls back to 2 if the surface caps `max_image_count` at 2).
const PREFERRED_IMAGE_COUNT: u32 = 3;

/// Preferred swapchain format matching the public `VkHost` single-plane swapchain default.
const PREFERRED_FORMAT: Format = Format::B8G8R8A8Unorm;

/// Bounded SRV descriptor heap / source-view cache capacity.
///
/// Rotating guest double-/triple-buffered backbuffers each keep their own heap slot so
/// steady-state frames perform zero view churn, zero descriptor overwrites of in-flight slots,
/// and zero `wait_idle()` calls.
const MAX_CACHED_SRC_VIEWS: usize = 8;

/// Clear color for swapchain render passes (pure opaque black for letterbox bars).
const BLACK_CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Maximum number of simultaneous GPU-composited overlay layers (e.g. F3 HUD + compilation pill).
pub const MAX_NATIVE_OVERLAY_LAYERS: usize = 2;

/// Number of SRV descriptor slots reserved for grow-only overlay textures so texture growth can
/// retire previous textures/views/slots asynchronously without calling `wait_idle()`.
const OVERLAY_SRV_HEAP_SLOTS: u32 = 16;

/// Byte alignment between packed overlay layers inside a shared upload staging buffer.
const OVERLAY_UPLOAD_ALIGN: u64 = 256;

/// Minimum allocation size for a per-ring-slot overlay upload staging buffer (256 KiB).
const OVERLAY_UPLOAD_MIN_BYTES: u64 = 256 * 1024;

/// Maximum overlay texture / viewport coordinate magnitude accepted before clamping/skipping.
const MAX_OVERLAY_DIM: u32 = 16_384;

/// CPU-rasterized straight-alpha RGBA8 overlay subrect composited directly onto the native Vulkan
/// swapchain by [`NativeSwapchainPresenter`].
#[derive(Clone, Debug)]
pub struct NativeOverlayLayer {
    /// Horizontal offset in swapchain physical pixels (left edge).
    pub x: i32,
    /// Vertical offset in swapchain physical pixels (top edge).
    pub y: i32,
    /// Active pixel width of `rgba8`.
    pub width: u32,
    /// Active pixel height of `rgba8`.
    pub height: u32,
    /// Tightly packed straight-alpha RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba8: Arc<[u8]>,
    /// Monotonic content generation; GPU upload is skipped whenever unchanged for a slot.
    pub generation: u64,
}

/// Map an sRGB colour format to its same-channel-order linear UNORM counterpart so raw encoded
/// bytes are copied/sampled without hardware sRGB-to-linear decode when presenting into a
/// non-sRGB swapchain surface.
#[inline]
const fn linear_partner_format(fmt: Format) -> Format {
    match fmt {
        Format::R8G8B8A8UnormSrgb => Format::R8G8B8A8Unorm,
        Format::B8G8R8A8UnormSrgb => Format::B8G8R8A8Unorm,
        other => other,
    }
}

/// Choose the byte-preserving view/staging format for `src_fmt` when rendering into `dst_fmt`.
#[inline]
const fn blit_sample_format(src_fmt: Format, dst_fmt: Format) -> Format {
    if !dst_fmt.is_srgb() {
        linear_partner_format(src_fmt)
    } else {
        src_fmt
    }
}

// SPIR-V 1.6 encoding constants (public Khronos SPIR-V specification).
const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_BITCAST: u32 = 124;
const OP_F_MUL: u32 = 133;
const OP_F_SUB: u32 = 131;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const IMAGE_OPERAND_LOD: u32 = 2;
const MEMORY_ACCESS_ALIGNED: u32 = 2;

const DIM_2D: u32 = 1;
const IMAGE_FORMAT_UNKNOWN: u32 = 0;

/// Compute an aspect-ratio-preserving letterbox/pillarbox [`Viewport`] fitting
/// `(src_w, src_h)` inside `(dst_w, dst_h)` without distortion or overflow.
///
/// Returns `None` if any dimension is `0`.
#[must_use]
pub fn compute_letterbox_viewport(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<Viewport> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let lhs = u128::from(src_w) * u128::from(dst_h);
    let rhs = u128::from(dst_w) * u128::from(src_h);
    let (vp_w, vp_h) = if lhs == rhs {
        (f64::from(dst_w), f64::from(dst_h))
    } else if lhs > rhs {
        // Source is wider than destination -> letterbox (black bars top & bottom).
        let h = (f64::from(dst_w) * f64::from(src_h)) / f64::from(src_w);
        (f64::from(dst_w), h.clamp(1.0, f64::from(dst_h)))
    } else {
        // Source is taller than destination -> pillarbox (black bars left & right).
        let w = (f64::from(dst_h) * f64::from(src_w)) / f64::from(src_h);
        (w.clamp(1.0, f64::from(dst_w)), f64::from(dst_h))
    };
    let x = ((f64::from(dst_w) - vp_w) * 0.5).max(0.0);
    let y = ((f64::from(dst_h) - vp_h) * 0.5).max(0.0);
    Some(Viewport {
        x: x as f32,
        y: y as f32,
        width: vp_w as f32,
        height: vp_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    })
}

/// Compute the 1:1 texel-to-pixel `(Viewport, ScissorRect)` pair for drawing an overlay subrect
/// uploaded at `(0, 0)..(layer_w, layer_h)` inside a grow-only `(tex_w, tex_h)` texture onto a
/// `(dst_w, dst_h)` swapchain image.
///
/// The viewport spans `(x, y, tex_w, tex_h)` so the fullscreen triangle's `[0, 1]^2` UVs map 1:1
/// onto texel centers of the backing texture, while the scissor clips strictly to the intersection
/// of `[x, x + layer_w) x [y, y + layer_h)` with `[0, dst_w) x [0, dst_h)`. Returns `None` when
/// empty, completely off-screen, or out of safe viewport bounds.
#[allow(clippy::too_many_arguments)]
fn compute_overlay_draw_rects(
    x: i32,
    y: i32,
    layer_w: u32,
    layer_h: u32,
    tex_w: u32,
    tex_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<(Viewport, ScissorRect)> {
    if layer_w == 0
        || layer_h == 0
        || tex_w == 0
        || tex_h == 0
        || dst_w == 0
        || dst_h == 0
        || tex_w < layer_w
        || tex_h < layer_h
        || tex_w > MAX_OVERLAY_DIM
        || tex_h > MAX_OVERLAY_DIM
    {
        return None;
    }
    let max_coord = MAX_OVERLAY_DIM as i32;
    if x < -max_coord || y < -max_coord || x > max_coord || y > max_coord {
        return None;
    }
    let x0 = i64::from(x).clamp(0, i64::from(dst_w));
    let y0 = i64::from(y).clamp(0, i64::from(dst_h));
    let x1 = (i64::from(x) + i64::from(layer_w)).clamp(0, i64::from(dst_w));
    let y1 = (i64::from(y) + i64::from(layer_h)).clamp(0, i64::from(dst_h));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let viewport = Viewport {
        x: x as f32,
        y: y as f32,
        width: tex_w as f32,
        height: tex_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = ScissorRect {
        x: x0 as i32,
        y: y0 as i32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    Some((viewport, scissor))
}

/// Convert a letterbox [`Viewport`] into an integer [`ScissorRect`] clamped inside `(dst_w, dst_h)`.
fn scissor_for_viewport(vp: Viewport, dst_w: u32, dst_h: u32) -> ScissorRect {
    if dst_w == 0 || dst_h == 0 {
        return ScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
    }
    let x = (vp.x.floor().max(0.0) as u32).min(dst_w.saturating_sub(1));
    let y = (vp.y.floor().max(0.0) as u32).min(dst_h.saturating_sub(1));
    let max_w = dst_w.saturating_sub(x).max(1);
    let max_h = dst_h.saturating_sub(y).max(1);
    let width = (vp.width.ceil().max(1.0) as u32).clamp(1, max_w);
    let height = (vp.height.ceil().max(1.0) as u32).clamp(1, max_h);
    ScissorRect {
        x: x as i32,
        y: y as i32,
        width,
        height,
    }
}

/// Minimal clean-room SPIR-V 1.6 instruction builder.
struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_6, 0, 0, 0],
            next_id: 1,
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u32, operands: &[u32]) {
        let count = (operands.len() + 1) as u32;
        self.words.push((count << 16) | opcode);
        self.words.extend_from_slice(operands);
    }

    fn emit_string(&mut self, s: &str, mut prefix: Vec<u32>, opcode: u32, suffix: &[u32]) {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        for chunk in bytes.chunks_exact(4) {
            prefix.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        prefix.extend_from_slice(suffix);
        self.emit(opcode, &prefix);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Build the clean-room SPIR-V 1.6 fullscreen-triangle vertex shader (`main`).
///
/// Emits a single oversized triangle covering `[-1, 1]^2` from `gl_VertexIndex` with UVs mapped
/// `(0, 0)` at top-left `(-1, -1)` to `(1, 1)` at bottom-right `(1, 1)` (matching Vulkan NDC Y
/// and top-down image layout). Declares the exact push-constant root block expected by Gantry's
/// `VkHost` (`{ uvec2 @ 0, uvec2 @ 8 }`).
#[must_use]
pub(crate) fn blit_vertex_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    // Capabilities & memory model
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    let glsl_ext = b.alloc();
    b.emit_string("GLSL.std.450", vec![glsl_ext], OP_EXT_INST_IMPORT, &[]);
    b.emit(
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
    );

    // Pre-allocate interface and entry ids
    let main_fn = b.alloc();
    let v_idx_in = b.alloc();
    let pos_out = b.alloc();
    let uv_out = b.alloc();
    let root_var = b.alloc();
    let root_struct = b.alloc();

    b.emit_string(
        "main",
        vec![EXEC_MODEL_VERTEX, main_fn],
        OP_ENTRY_POINT,
        &[v_idx_in, pos_out, uv_out, root_var],
    );

    // Decorations
    b.emit(OP_DECORATE, &[v_idx_in, DEC_BUILT_IN, BUILTIN_VERTEX_INDEX]);
    b.emit(OP_DECORATE, &[pos_out, DEC_BUILT_IN, BUILTIN_POSITION]);
    b.emit(OP_DECORATE, &[uv_out, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[root_struct, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 0, DEC_OFFSET, 0]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 1, DEC_OFFSET, 8]);

    // Types
    let void_ty = b.alloc();
    let fn_ty = b.alloc();
    let u32_ty = b.alloc();
    let f32_ty = b.alloc();
    let vec2_ty = b.alloc();
    let vec4_ty = b.alloc();
    let uvec2_ty = b.alloc();

    b.emit(OP_TYPE_VOID, &[void_ty]);
    b.emit(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.emit(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.emit(OP_TYPE_VECTOR, &[vec2_ty, f32_ty, 2]);
    b.emit(OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
    b.emit(OP_TYPE_VECTOR, &[uvec2_ty, u32_ty, 2]);
    b.emit(OP_TYPE_STRUCT, &[root_struct, uvec2_ty, uvec2_ty]);

    // Pointer types
    let ptr_in_u32 = b.alloc();
    let ptr_out_vec4 = b.alloc();
    let ptr_out_vec2 = b.alloc();
    let ptr_pc_root = b.alloc();
    b.emit(OP_TYPE_POINTER, &[ptr_in_u32, SC_INPUT, u32_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_out_vec4, SC_OUTPUT, vec4_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_out_vec2, SC_OUTPUT, vec2_ty]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_pc_root, SC_PUSH_CONSTANT, root_struct],
    );

    // Constants
    let c_u32_1 = b.alloc();
    let c_u32_2 = b.alloc();
    let c_f32_0 = b.alloc();
    let c_f32_1 = b.alloc();
    let c_f32_2 = b.alloc();
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_2, 2]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_1, 1.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_2, 2.0f32.to_bits()]);

    // Global variables
    b.emit(OP_VARIABLE, &[ptr_in_u32, v_idx_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec4, pos_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec2, uv_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_pc_root, root_var, SC_PUSH_CONSTANT]);

    // Function body
    b.emit(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    let entry_lbl = b.alloc();
    b.emit(OP_LABEL, &[entry_lbl]);

    let idx = b.alloc();
    let idx_shl1 = b.alloc();
    let u_int = b.alloc();
    let v_int = b.alloc();
    let u_flt = b.alloc();
    let v_flt = b.alloc();
    let uv = b.alloc();
    let x2 = b.alloc();
    let pos_x = b.alloc();
    let y2 = b.alloc();
    let pos_y = b.alloc();
    let pos = b.alloc();

    b.emit(OP_LOAD, &[u32_ty, idx, v_idx_in]);
    b.emit(OP_SHIFT_LEFT_LOGICAL, &[u32_ty, idx_shl1, idx, c_u32_1]);
    b.emit(OP_BITWISE_AND, &[u32_ty, u_int, idx_shl1, c_u32_2]);
    b.emit(OP_BITWISE_AND, &[u32_ty, v_int, idx, c_u32_2]);
    b.emit(OP_CONVERT_U_TO_F, &[f32_ty, u_flt, u_int]);
    b.emit(OP_CONVERT_U_TO_F, &[f32_ty, v_flt, v_int]);
    b.emit(OP_COMPOSITE_CONSTRUCT, &[vec2_ty, uv, u_flt, v_flt]);
    b.emit(OP_F_MUL, &[f32_ty, x2, u_flt, c_f32_2]);
    b.emit(OP_F_SUB, &[f32_ty, pos_x, x2, c_f32_1]);
    b.emit(OP_F_MUL, &[f32_ty, y2, v_flt, c_f32_2]);
    b.emit(OP_F_SUB, &[f32_ty, pos_y, y2, c_f32_1]);
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[vec4_ty, pos, pos_x, pos_y, c_f32_0, c_f32_1],
    );
    b.emit(OP_STORE, &[uv_out, uv]);
    b.emit(OP_STORE, &[pos_out, pos]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);

    b.finish()
}

/// Build the clean-room SPIR-V 1.6 textured-blit fragment shader (`main`).
///
/// Matches Gantry's `VkHost` descriptor ABI exactly:
/// - Push constant block `{ uvec2 srv_table_addr @ 0, uvec2 sampler_table_addr @ 8 }`.
/// - `DescriptorSet 0, Binding 0`: runtime array of sampled 2D float images.
/// - `DescriptorSet 0, Binding 1`: runtime array of samplers.
/// Reads the RFC 0005 image slot (word 0 of T#) and sampler slot (word 0 of S#) via
/// `PhysicalStorageBuffer64` and samples mip 0 (`Lod 0.0`) with interpolated UVs.
#[must_use]
pub(crate) fn blit_fragment_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    // Capabilities & memory model
    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    b.emit(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    let glsl_ext = b.alloc();
    b.emit_string("GLSL.std.450", vec![glsl_ext], OP_EXT_INST_IMPORT, &[]);
    b.emit(
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
    );

    // Pre-allocate interface and entry ids
    let main_fn = b.alloc();
    let uv_in = b.alloc();
    let color_out = b.alloc();
    let root_var = b.alloc();
    let images_var = b.alloc();
    let samplers_var = b.alloc();
    let root_struct = b.alloc();

    b.emit_string(
        "main",
        vec![EXEC_MODEL_FRAGMENT, main_fn],
        OP_ENTRY_POINT,
        &[uv_in, color_out, root_var, images_var, samplers_var],
    );
    b.emit(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);

    // Decorations
    b.emit(OP_DECORATE, &[uv_in, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[color_out, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[images_var, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[images_var, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[samplers_var, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[samplers_var, DEC_BINDING, 1]);
    b.emit(OP_DECORATE, &[root_struct, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 0, DEC_OFFSET, 0]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 1, DEC_OFFSET, 8]);

    // Types
    let void_ty = b.alloc();
    let fn_ty = b.alloc();
    let u32_ty = b.alloc();
    let f32_ty = b.alloc();
    let vec2_ty = b.alloc();
    let vec4_ty = b.alloc();
    let uvec2_ty = b.alloc();
    let img_ty = b.alloc();
    let samp_ty = b.alloc();
    let sampled_img_ty = b.alloc();
    let img_arr_ty = b.alloc();
    let samp_arr_ty = b.alloc();

    b.emit(OP_TYPE_VOID, &[void_ty]);
    b.emit(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.emit(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.emit(OP_TYPE_VECTOR, &[vec2_ty, f32_ty, 2]);
    b.emit(OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
    b.emit(OP_TYPE_VECTOR, &[uvec2_ty, u32_ty, 2]);
    b.emit(OP_TYPE_STRUCT, &[root_struct, uvec2_ty, uvec2_ty]);
    b.emit(
        OP_TYPE_IMAGE,
        &[img_ty, f32_ty, DIM_2D, 0, 0, 0, 1, IMAGE_FORMAT_UNKNOWN],
    );
    b.emit(OP_TYPE_SAMPLER, &[samp_ty]);
    b.emit(OP_TYPE_SAMPLED_IMAGE, &[sampled_img_ty, img_ty]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[img_arr_ty, img_ty]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[samp_arr_ty, samp_ty]);

    // Pointer types
    let ptr_in_vec2 = b.alloc();
    let ptr_out_vec4 = b.alloc();
    let ptr_pc_root = b.alloc();
    let ptr_pc_uvec2 = b.alloc();
    let ptr_psb_u32 = b.alloc();
    let ptr_uc_img_arr = b.alloc();
    let ptr_uc_img = b.alloc();
    let ptr_uc_samp_arr = b.alloc();
    let ptr_uc_samp = b.alloc();

    b.emit(OP_TYPE_POINTER, &[ptr_in_vec2, SC_INPUT, vec2_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_out_vec4, SC_OUTPUT, vec4_ty]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_pc_root, SC_PUSH_CONSTANT, root_struct],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_pc_uvec2, SC_PUSH_CONSTANT, uvec2_ty]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_psb_u32, SC_PHYSICAL_STORAGE_BUFFER, u32_ty],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_uc_img_arr, SC_UNIFORM_CONSTANT, img_arr_ty],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_uc_img, SC_UNIFORM_CONSTANT, img_ty]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_uc_samp_arr, SC_UNIFORM_CONSTANT, samp_arr_ty],
    );
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_uc_samp, SC_UNIFORM_CONSTANT, samp_ty],
    );

    // Constants
    let c_u32_0 = b.alloc();
    let c_u32_1 = b.alloc();
    let c_f32_0 = b.alloc();
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_0, 0.0f32.to_bits()]);

    // Global variables
    b.emit(OP_VARIABLE, &[ptr_in_vec2, uv_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec4, color_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_pc_root, root_var, SC_PUSH_CONSTANT]);
    b.emit(
        OP_VARIABLE,
        &[ptr_uc_img_arr, images_var, SC_UNIFORM_CONSTANT],
    );
    b.emit(
        OP_VARIABLE,
        &[ptr_uc_samp_arr, samplers_var, SC_UNIFORM_CONSTANT],
    );

    // Function body
    b.emit(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    let entry_lbl = b.alloc();
    b.emit(OP_LABEL, &[entry_lbl]);

    let uv = b.alloc();
    let t_addr_ptr = b.alloc();
    let t_addr = b.alloc();
    let t_psb_ptr = b.alloc();
    let img_slot = b.alloc();
    let s_addr_ptr = b.alloc();
    let s_addr = b.alloc();
    let s_psb_ptr = b.alloc();
    let samp_slot = b.alloc();
    let img_elem_ptr = b.alloc();
    let img = b.alloc();
    let samp_elem_ptr = b.alloc();
    let samp = b.alloc();
    let sampled = b.alloc();
    let color = b.alloc();

    b.emit(OP_LOAD, &[vec2_ty, uv, uv_in]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_uvec2, t_addr_ptr, root_var, c_u32_0],
    );
    b.emit(OP_LOAD, &[uvec2_ty, t_addr, t_addr_ptr]);
    b.emit(OP_BITCAST, &[ptr_psb_u32, t_psb_ptr, t_addr]);
    b.emit(
        OP_LOAD,
        &[u32_ty, img_slot, t_psb_ptr, MEMORY_ACCESS_ALIGNED, 4],
    );

    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_uvec2, s_addr_ptr, root_var, c_u32_1],
    );
    b.emit(OP_LOAD, &[uvec2_ty, s_addr, s_addr_ptr]);
    b.emit(OP_BITCAST, &[ptr_psb_u32, s_psb_ptr, s_addr]);
    b.emit(
        OP_LOAD,
        &[u32_ty, samp_slot, s_psb_ptr, MEMORY_ACCESS_ALIGNED, 4],
    );

    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_uc_img, img_elem_ptr, images_var, img_slot],
    );
    b.emit(OP_LOAD, &[img_ty, img, img_elem_ptr]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_uc_samp, samp_elem_ptr, samplers_var, samp_slot],
    );
    b.emit(OP_LOAD, &[samp_ty, samp, samp_elem_ptr]);
    b.emit(OP_SAMPLED_IMAGE, &[sampled_img_ty, sampled, img, samp]);
    b.emit(
        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
        &[vec4_ty, color, sampled, uv, IMAGE_OPERAND_LOD, c_f32_0],
    );
    b.emit(OP_STORE, &[color_out, color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);

    b.finish()
}

/// Cached SRV view mapped to a fixed slot inside the presenter's shader-visible SRV heap.
struct CachedSrcView {
    texture: TextureId,
    format: Format,
    view: TextureViewId,
    heap_slot: u32,
}

/// Single reusable GPU-local sampled staging texture used only when a guest backbuffer lacks
/// `TextureUsage::sampled` and cannot use the 1:1 `copy_texture` fast path.
struct StagingBlitTexture {
    texture: TextureId,
    view: TextureViewId,
    width: u32,
    height: u32,
    format: Format,
    heap_slot: u32,
    state: ResourceState,
}

/// Lazily initialized GPU-resident blit pipeline state.
struct BlitPipelineState {
    root_sig: RootSignatureId,
    pipeline: GraphicsPipelineId,
    pipeline_format: Format,
    srv_heap: DescriptorHeapId,
    /// Slot indices `0..MAX_CACHED_SRC_VIEWS` hold guest source views; slot `MAX_CACHED_SRC_VIEWS`
    /// is reserved for the optional non-sampled staging blit texture.
    next_evict_slot: usize,
    src_views: Vec<CachedSrcView>,
    staging: Option<StagingBlitTexture>,
}

impl BlitPipelineState {
    fn destroy(self, host: &Arc<dyn HostGpu>) {
        if let Some(staging) = self.staging {
            host.destroy_texture_view(staging.view);
            host.destroy_texture(staging.texture);
        }
        for entry in self.src_views {
            host.destroy_texture_view(entry.view);
        }
        host.destroy_graphics_pipeline(self.pipeline);
        host.destroy_root_signature(self.root_sig);
        host.destroy_descriptor_heap(self.srv_heap);
    }
}

const PRESENTER_CMD_RING_SLOTS: usize = 3;

struct PresenterCmdSlot {
    cmd_list: CommandListId,
    fence: FenceId,
    submit_value: u64,
}

impl PresenterCmdSlot {
    fn create(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let cmd_list = host.create_command_list(CommandListKind::Graphics)?;
        let fence = match host.create_fence(0) {
            Ok(f) => f,
            Err(err) => {
                host.destroy_command_list(cmd_list);
                return Err(err);
            }
        };
        Ok(Self {
            cmd_list,
            fence,
            submit_value: 0,
        })
    }

    fn is_retired(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.submit_value == 0
            || host
                .fence_value(self.fence)
                .is_ok_and(|v| v >= self.submit_value)
    }

    fn is_overflow_reapable(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.submit_value == 0
            || match host.fence_value(self.fence) {
                Ok(v) => v >= self.submit_value,
                Err(GpuError::InvalidHandle | GpuError::DeviceLost) => true,
                Err(_) => false,
            }
    }

    fn destroy(self, host: &Arc<dyn HostGpu>) {
        host.destroy_command_list(self.cmd_list);
        host.destroy_fence(self.fence);
    }
}

enum AcquiredCmdSlot {
    Ring {
        index: usize,
        cmd_list: CommandListId,
        fence: FenceId,
        signal_value: u64,
    },
    Overflow {
        slot: PresenterCmdSlot,
        signal_value: u64,
    },
}

impl AcquiredCmdSlot {
    fn cmd_list(&self) -> CommandListId {
        match self {
            Self::Ring { cmd_list, .. } => *cmd_list,
            Self::Overflow { slot, .. } => slot.cmd_list,
        }
    }

    fn fence(&self) -> FenceId {
        match self {
            Self::Ring { fence, .. } => *fence,
            Self::Overflow { slot, .. } => slot.fence,
        }
    }

    fn signal_value(&self) -> u64 {
        match self {
            Self::Ring { signal_value, .. } | Self::Overflow { signal_value, .. } => *signal_value,
        }
    }

    fn ring_index(&self) -> Option<usize> {
        match self {
            Self::Ring { index, .. } => Some(*index),
            Self::Overflow { .. } => None,
        }
    }
}

struct PresenterCmdRing {
    slots: Vec<PresenterCmdSlot>,
    next_idx: usize,
    fence_seq: u64,
    overflow: Vec<PresenterCmdSlot>,
}

impl PresenterCmdRing {
    fn new(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let mut slots = Vec::with_capacity(PRESENTER_CMD_RING_SLOTS);
        for _ in 0..PRESENTER_CMD_RING_SLOTS {
            match PresenterCmdSlot::create(host) {
                Ok(slot) => slots.push(slot),
                Err(err) => {
                    for s in slots.drain(..) {
                        s.destroy(host);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            slots,
            next_idx: 0,
            fence_seq: 0,
            overflow: Vec::new(),
        })
    }

    fn next_signal_value(&mut self) -> u64 {
        loop {
            self.fence_seq = self.fence_seq.wrapping_add(1);
            if self.fence_seq != 0 {
                return self.fence_seq;
            }
        }
    }

    fn reap_overflow(&mut self, host: &Arc<dyn HostGpu>) {
        let mut i = 0;
        while i < self.overflow.len() {
            if self.overflow[i].is_overflow_reapable(host) {
                let retired = self.overflow.swap_remove(i);
                retired.destroy(host);
            } else {
                i += 1;
            }
        }
    }

    fn acquire(&mut self, host: &Arc<dyn HostGpu>) -> GpuResult<AcquiredCmdSlot> {
        self.reap_overflow(host);
        let len = self.slots.len();
        for offset in 0..len {
            let idx = (self.next_idx + offset) % len;
            if self.slots[idx].is_retired(host) {
                self.next_idx = (idx + 1) % len;
                let signal_value = self.next_signal_value();
                let slot = &self.slots[idx];
                return Ok(AcquiredCmdSlot::Ring {
                    index: idx,
                    cmd_list: slot.cmd_list,
                    fence: slot.fence,
                    signal_value,
                });
            }
        }
        let fresh = PresenterCmdSlot::create(host)?;
        let signal_value = self.next_signal_value();
        Ok(AcquiredCmdSlot::Overflow {
            slot: fresh,
            signal_value,
        })
    }

    fn commit(&mut self, acquired: AcquiredCmdSlot) {
        match acquired {
            AcquiredCmdSlot::Ring {
                index,
                signal_value,
                ..
            } => {
                self.slots[index].submit_value = signal_value;
            }
            AcquiredCmdSlot::Overflow {
                mut slot,
                signal_value,
            } => {
                slot.submit_value = signal_value;
                self.overflow.push(slot);
            }
        }
    }

    fn abort(&mut self, host: &Arc<dyn HostGpu>, acquired: AcquiredCmdSlot) {
        match acquired {
            AcquiredCmdSlot::Ring { cmd_list, .. } => {
                let _ = host.reset_command_list(cmd_list);
            }
            AcquiredCmdSlot::Overflow { slot, .. } => {
                let _ = host.reset_command_list(slot.cmd_list);
                slot.destroy(host);
            }
        }
    }

    fn slot_retired_submit_value(&self, host: &Arc<dyn HostGpu>, index: usize) -> Option<u64> {
        let slot = self.slots.get(index)?;
        if slot.submit_value != 0
            && host
                .fence_value(slot.fence)
                .is_ok_and(|v| v >= slot.submit_value)
        {
            Some(slot.submit_value)
        } else {
            None
        }
    }

    fn in_flight_fences(&self, host: &Arc<dyn HostGpu>) -> Vec<(FenceId, u64)> {
        let mut fences = Vec::with_capacity(self.slots.len() + self.overflow.len());
        for slot in &self.slots {
            if !slot.is_retired(host) {
                fences.push((slot.fence, slot.submit_value));
            }
        }
        for slot in &self.overflow {
            if !slot.is_overflow_reapable(host) {
                fences.push((slot.fence, slot.submit_value));
            }
        }
        fences
    }

    fn destroy_all(&mut self, host: &Arc<dyn HostGpu>) {
        for s in self.overflow.drain(..) {
            s.destroy(host);
        }
        for s in self.slots.drain(..) {
            s.destroy(host);
        }
    }
}

const TIMESTAMP_QUERIES_PER_SLOT: u32 = 2;
const TIMESTAMP_SLOT_BYTES: u64 = (TIMESTAMP_QUERIES_PER_SLOT as u64) * QueryRange::RESULT_BYTES;
/// Sentinel bit pattern (`u32::MAX`, a quiet NaN) indicating no valid GPU frame time yet.
const NO_GPU_FRAME_MS_BITS: u32 = u32::MAX;

/// Convert a `(start_ticks, end_ticks)` GPU timestamp pair and `timestamp_frequency` (ticks/sec)
/// into elapsed milliseconds.
///
/// Returns `None` when `timestamp_frequency == 0`, `end_ticks < start_ticks` (clock wrap or
/// reversed ticks), or the converted `f32` value is non-finite.
#[must_use]
pub(crate) fn timestamp_delta_to_ms(
    start_ticks: u64,
    end_ticks: u64,
    timestamp_frequency: u64,
) -> Option<f32> {
    if timestamp_frequency == 0 || end_ticks < start_ticks {
        return None;
    }
    let delta = end_ticks.saturating_sub(start_ticks);
    let ms = ((delta as f64) / (timestamp_frequency as f64) * 1000.0) as f32;
    (ms.is_finite() && ms >= 0.0).then_some(ms)
}

#[derive(Clone, Copy)]
struct TimestampRecordSlot {
    heap: QueryHeapId,
    first_query: u32,
    readback_buf: BufferId,
    dst_addr: GpuAddress,
    buf_before: ResourceState,
}

/// Asynchronous per-ring-slot GPU timestamp query ring.
///
/// Allocates `2 * PRESENTER_CMD_RING_SLOTS` timestamp queries and one small `MemoryClass::Readback`
/// buffer (16 bytes per slot plus alignment padding). Completed slots are harvested only after
/// their owning [`PresenterCmdSlot`] fence has retired, so presentation never blocks on the GPU.
struct TimestampQueryRing {
    heap: QueryHeapId,
    readback_buf: BufferId,
    base_offset: u64,
    readback_addr: GpuAddress,
    frequency: u64,
    slot_pending: [bool; PRESENTER_CMD_RING_SLOTS],
    buf_initialized: bool,
}

impl TimestampQueryRing {
    fn try_new(host: &Arc<dyn HostGpu>) -> Option<Self> {
        let features = *host.features();
        if !features.timestamps || features.timestamp_frequency == 0 {
            return None;
        }
        let query_count = (PRESENTER_CMD_RING_SLOTS as u32) * TIMESTAMP_QUERIES_PER_SLOT;
        let heap = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, query_count))
            .ok()?;

        let buf_size =
            (PRESENTER_CMD_RING_SLOTS as u64) * TIMESTAMP_SLOT_BYTES + QueryRange::RESULT_BYTES;
        let buf_desc = BufferDesc::new(
            buf_size,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Readback);
        let readback_buf = match host.create_buffer(&buf_desc) {
            Ok(buf) => buf,
            Err(_) => {
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let raw_addr = match host.buffer_address(readback_buf) {
            Ok(addr) => addr,
            Err(_) => {
                host.destroy_buffer(readback_buf);
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let rem = raw_addr % QueryRange::RESULT_BYTES;
        let base_offset = if rem == 0 {
            0
        } else {
            QueryRange::RESULT_BYTES - rem
        };
        let Some(readback_addr) = raw_addr.checked_add(base_offset) else {
            host.destroy_buffer(readback_buf);
            host.destroy_query_heap(heap);
            return None;
        };

        Some(Self {
            heap,
            readback_buf,
            base_offset,
            readback_addr,
            frequency: features.timestamp_frequency,
            slot_pending: [false; PRESENTER_CMD_RING_SLOTS],
            buf_initialized: false,
        })
    }

    fn record_slot(&self, index: usize) -> TimestampRecordSlot {
        let slot_u64 = index as u64;
        TimestampRecordSlot {
            heap: self.heap,
            first_query: (index as u32) * TIMESTAMP_QUERIES_PER_SLOT,
            readback_buf: self.readback_buf,
            dst_addr: self.readback_addr + slot_u64 * TIMESTAMP_SLOT_BYTES,
            buf_before: if self.buf_initialized {
                ResourceState::CopyDest
            } else {
                ResourceState::Common
            },
        }
    }

    fn mark_submitted(&mut self, index: usize) {
        if let Some(flag) = self.slot_pending.get_mut(index) {
            *flag = true;
        }
        self.buf_initialized = true;
    }

    fn read_slot_ms(&self, host: &Arc<dyn HostGpu>, index: usize) -> Option<f32> {
        let byte_offset = self.base_offset + (index as u64) * TIMESTAMP_SLOT_BYTES;
        let mut mapped = host
            .map_buffer(self.readback_buf, byte_offset, TIMESTAMP_SLOT_BYTES)
            .ok()?;
        let mut raw = [0u8; TIMESTAMP_SLOT_BYTES as usize];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res.ok()?;
        let t_start = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let t_end = u64::from_le_bytes(raw[8..16].try_into().ok()?);
        timestamp_delta_to_ms(t_start, t_end, self.frequency)
    }

    fn destroy(self, host: &Arc<dyn HostGpu>) {
        host.destroy_query_heap(self.heap);
        host.destroy_buffer(self.readback_buf);
    }
}

/// GPU-resident grow-only RGBA8 texture backing one active overlay slot.
struct OverlaySlotGpu {
    texture: TextureId,
    view: TextureViewId,
    tex_w: u32,
    tex_h: u32,
    heap_slot: u32,
    state: ResourceState,
    has_uploaded: bool,
    uploaded_generation: u64,
    uploaded_width: u32,
    uploaded_height: u32,
}

/// Reusable grow-only `MemoryClass::Upload` staging buffer owned by one cmd-ring slot.
struct OverlayUploadBuf {
    buffer: BufferId,
    capacity: u64,
}

/// Overlay texture/view/SRV-slot or upload buffer awaiting GPU fence retirement before destruction.
struct RetiredOverlayResource {
    texture: Option<TextureId>,
    view: Option<TextureViewId>,
    heap_slot: Option<u32>,
    buffer: Option<BufferId>,
    wait_fences: Vec<(FenceId, u64)>,
}

impl RetiredOverlayResource {
    fn is_reapable(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.wait_fences.iter().all(|&(fence, val)| {
            val == 0
                || match host.fence_value(fence) {
                    Ok(v) => v >= val,
                    Err(GpuError::InvalidHandle | GpuError::DeviceLost) => true,
                    Err(_) => false,
                }
        })
    }

    fn destroy(self, host: &Arc<dyn HostGpu>, free_slots: &mut Vec<u32>) {
        if let Some(view) = self.view {
            host.destroy_texture_view(view);
        }
        if let Some(tex) = self.texture {
            host.destroy_texture(tex);
        }
        if let Some(buf) = self.buffer {
            host.destroy_buffer(buf);
        }
        if let Some(slot) = self.heap_slot {
            free_slots.push(slot);
        }
    }
}

/// Alpha-blended fullscreen-triangle overlay compositor state owned by [`NativeSwapchainPresenter`].
struct OverlayCompositorState {
    root_sig: RootSignatureId,
    pipeline: GraphicsPipelineId,
    pipeline_format: Format,
    srv_heap: DescriptorHeapId,
    free_slots: Vec<u32>,
    slots: [Option<OverlaySlotGpu>; MAX_NATIVE_OVERLAY_LAYERS],
    ring_upload_bufs: [Option<OverlayUploadBuf>; PRESENTER_CMD_RING_SLOTS],
    retired: Vec<RetiredOverlayResource>,
}

impl OverlayCompositorState {
    fn try_new(host: &Arc<dyn HostGpu>, dst_format: Format) -> GpuResult<Self> {
        let srv_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            OVERLAY_SRV_HEAP_SLOTS,
        ))?;

        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let params = [RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        }];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Nearest,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                address_v: AddressMode::Clamp,
                address_w: AddressMode::Clamp,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                compare: None,
                min_lod: 0.0,
                max_lod: 0.0,
                border_color: BorderColor::TransparentBlack,
            },
        }];
        let root_sig = match host.create_root_signature(
            &RootSignatureDesc::new(&params).with_static_samplers(&static_samplers),
        ) {
            Ok(rs) => rs,
            Err(err) => {
                host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let vs_words = blit_vertex_spirv();
        let ps_words = blit_fragment_spirv();
        let rts = [RenderTargetState::new(dst_format).with_blend(BlendState::alpha())];
        let pso_desc = GraphicsPipelineDesc {
            root_signature: root_sig,
            vertex: ShaderDesc {
                stage: ShaderStage::Vertex,
                code: ShaderCode::Spirv(&vs_words),
                entry_point: "main",
            },
            fragment: ShaderDesc {
                stage: ShaderStage::Fragment,
                code: ShaderCode::Spirv(&ps_words),
                entry_point: "main",
            },
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &rts,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState {
                fill: FillMode::Solid,
                cull: CullMode::None,
                front_face: FrontFace::Clockwise,
                depth_clip: false,
                conservative_raster: Default::default(),
            },
            sample_count: 1,
        };
        let pipeline = match host.create_graphics_pipeline(&pso_desc) {
            Ok(p) => p,
            Err(err) => {
                host.destroy_root_signature(root_sig);
                host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let free_slots = (0..OVERLAY_SRV_HEAP_SLOTS).rev().collect();
        Ok(Self {
            root_sig,
            pipeline,
            pipeline_format: dst_format,
            srv_heap,
            free_slots,
            slots: std::array::from_fn(|_| None),
            ring_upload_bufs: std::array::from_fn(|_| None),
            retired: Vec::new(),
        })
    }

    fn reap_retired(&mut self, host: &Arc<dyn HostGpu>) {
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].is_reapable(host) {
                let entry = self.retired.swap_remove(i);
                entry.destroy(host, &mut self.free_slots);
            } else {
                i += 1;
            }
        }
    }

    fn force_reap_all_after_idle(&mut self, host: &Arc<dyn HostGpu>) {
        for entry in self.retired.drain(..) {
            entry.destroy(host, &mut self.free_slots);
        }
    }

    fn alloc_srv_slot(&mut self, host: &Arc<dyn HostGpu>) -> GpuResult<u32> {
        self.reap_retired(host);
        if let Some(slot) = self.free_slots.pop() {
            return Ok(slot);
        }
        // Only reached if OVERLAY_SRV_HEAP_SLOTS growths happened before any frame retired.
        let _ = host.wait_idle();
        self.force_reap_all_after_idle(host);
        self.free_slots.pop().ok_or(GpuError::OutOfMemory)
    }

    fn retire_resource(&mut self, host: &Arc<dyn HostGpu>, entry: RetiredOverlayResource) {
        if entry.is_reapable(host) {
            entry.destroy(host, &mut self.free_slots);
        } else {
            self.retired.push(entry);
        }
    }

    fn destroy(mut self, host: &Arc<dyn HostGpu>) {
        self.force_reap_all_after_idle(host);
        for slot in &mut self.slots {
            if let Some(s) = slot.take() {
                host.destroy_texture_view(s.view);
                host.destroy_texture(s.texture);
            }
        }
        for buf in &mut self.ring_upload_bufs {
            if let Some(b) = buf.take() {
                host.destroy_buffer(b.buffer);
            }
        }
        host.destroy_graphics_pipeline(self.pipeline);
        host.destroy_root_signature(self.root_sig);
        host.destroy_descriptor_heap(self.srv_heap);
    }
}

struct PreparedOverlayUpload {
    slot_index: usize,
    texture: TextureId,
    state_before: ResourceState,
    copy: BufferTextureCopy,
    generation: u64,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
struct PreparedOverlayDraw {
    srv_slot: u32,
    viewport: Viewport,
    scissor: ScissorRect,
}

struct PreparedOverlayFrame {
    pipeline: GraphicsPipelineId,
    srv_heap: DescriptorHeapId,
    uploads: Vec<PreparedOverlayUpload>,
    draws: Vec<PreparedOverlayDraw>,
    overflow_upload_buf: Option<BufferId>,
}

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

struct PresenterInner {
    swapchain: SwapchainId,
    info: SwapchainInfo,
    last_nonzero_extent: (u32, u32),
    cmd_ring: PresenterCmdRing,
    timestamps: Option<TimestampQueryRing>,
    swapchain_views: Vec<(TextureId, TextureViewId)>,
    blit: Option<BlitPipelineState>,
    overlay: Option<OverlayCompositorState>,
    needs_resize: bool,
}

/// GPU-resident single-plane Vulkan swapchain presenter over `Arc<dyn HostGpu>`.
///
/// Created once per presentation window and attached to [`crate::dxgi::FrameSink`] (or directly
/// to a [`crate::queue::CommandQueueState`]). Presents guest textures directly on the GPU with
/// zero CPU readback and zero synchronous per-frame fence waits.
pub struct NativeSwapchainPresenter {
    host: Arc<dyn HostGpu>,
    inner: Mutex<PresenterInner>,
    overlay_staging: Mutex<Vec<NativeOverlayLayer>>,
    overlay_compositor_ready: AtomicBool,
    resize_pending: AtomicBool,
    pending_extent: AtomicU64,
    last_gpu_frame_ms_bits: AtomicU32,
}

impl NativeSwapchainPresenter {
    /// Create a native GPU-resident presenter targeting `target`.
    ///
    /// Fails closed with [`GpuError::Unsupported`] when `host.features().single_plane_swapchain`
    /// is `false`.
    pub fn new(
        host: Arc<dyn HostGpu>,
        target: SurfaceTarget,
        width: u32,
        height: u32,
        present_mode: PresentMode,
    ) -> GpuResult<Self> {
        if !host.features().single_plane_swapchain {
            return Err(GpuError::Unsupported("single_plane_swapchain"));
        }
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidArgument("zero swapchain extent"));
        }

        let base_desc = SwapchainDesc::new(target, width, height, PREFERRED_FORMAT)
            .with_images(PREFERRED_IMAGE_COUNT)
            .with_present_mode(present_mode);
        let swapchain = match host.create_swapchain(&base_desc) {
            Ok(sc) => sc,
            Err(GpuError::Unsupported("swapchain image count")) => {
                host.create_swapchain(&base_desc.with_images(2))?
            }
            Err(err) => return Err(err),
        };

        let info = match host.swapchain_info(swapchain) {
            Ok(info) => info,
            Err(err) => {
                host.destroy_swapchain(swapchain);
                return Err(err);
            }
        };
        let cmd_ring = match PresenterCmdRing::new(&host) {
            Ok(ring) => ring,
            Err(err) => {
                host.destroy_swapchain(swapchain);
                return Err(err);
            }
        };
        let timestamps = TimestampQueryRing::try_new(&host);
        let overlay = OverlayCompositorState::try_new(&host, info.format).ok();
        let overlay_ready = overlay.is_some();

        Ok(Self {
            host,
            inner: Mutex::new(PresenterInner {
                swapchain,
                info,
                last_nonzero_extent: (info.width.max(width), info.height.max(height)),
                cmd_ring,
                timestamps,
                swapchain_views: Vec::new(),
                blit: None,
                overlay,
                needs_resize: false,
            }),
            overlay_staging: Mutex::new(Vec::new()),
            overlay_compositor_ready: AtomicBool::new(overlay_ready),
            resize_pending: AtomicBool::new(false),
            pending_extent: AtomicU64::new(0),
            last_gpu_frame_ms_bits: AtomicU32::new(NO_GPU_FRAME_MS_BITS),
        })
    }

    /// Return `true` when the GPU overlay compositor pipeline is initialized and ready to blend
    /// non-interactive overlay layers directly onto presented swapchain frames.
    ///
    /// Lock-free and non-blocking; clears automatically to `false` on any overlay pipeline or
    /// upload error so the UI gate falls back cleanly to egui readback.
    #[must_use]
    pub fn overlay_compositor_ready(&self) -> bool {
        self.overlay_compositor_ready.load(Ordering::Acquire)
    }

    /// Replace the active GPU-composited overlay layers (up to [`MAX_NATIVE_OVERLAY_LAYERS`]).
    ///
    /// Non-blocking: never contends with `present_texture` on the swapchain mutex, and pixel
    /// uploads occur on the GPU only when a layer's `generation` changes.
    pub fn set_overlay_layers(&self, mut layers: Vec<NativeOverlayLayer>) {
        layers.truncate(MAX_NATIVE_OVERLAY_LAYERS);
        let mut staging = self
            .overlay_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *staging = layers;
    }

    /// Return the latest asynchronously measured GPU presentation pass duration in milliseconds,
    /// or `None` when GPU timestamps are unsupported or no submitted slot has retired yet.
    ///
    /// Note: this measures the presenter's GPU copy/blit pass only, not guest work submitted on
    /// other queues. Lock-free and non-blocking.
    #[must_use]
    pub fn last_gpu_frame_ms(&self) -> Option<f32> {
        let bits = self.last_gpu_frame_ms_bits.load(Ordering::Acquire);
        if bits == NO_GPU_FRAME_MS_BITS {
            return None;
        }
        let ms = f32::from_bits(bits);
        (ms.is_finite() && ms >= 0.0).then_some(ms)
    }

    /// Queue a non-blocking swapchain resize to `(width, height)` applied before the next acquire.
    ///
    /// Passing `0` for either dimension marks the window minimized until a subsequent non-zero
    /// resize arrives.
    pub fn request_resize(&self, width: u32, height: u32) {
        let packed = (u64::from(width) << 32) | u64::from(height);
        self.pending_extent.store(packed, Ordering::Release);
        self.resize_pending.store(true, Ordering::Release);
    }

    /// Return the presenter's current cached [`SwapchainInfo`].
    #[must_use]
    pub fn info(&self) -> SwapchainInfo {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).info
    }

    /// Present `src_tex` directly to the swapchain with zero CPU readback.
    ///
    /// Handles pending resizes and `out_of_date` / `suboptimal` transparently.
    pub fn present_texture(
        &self,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_state: ResourceState,
    ) -> GpuResult<PresentResult> {
        let (res, _transitioned) =
            self.present_texture_with_barrier_flag(src_tex, src_w, src_h, src_fmt, src_state)?;
        Ok(res)
    }

    /// Present `src_tex` and report whether a layout transition on `src_tex` was submitted.
    ///
    /// Callers tracking subresource-0 state promote [`ResourceState::Undefined`] to
    /// [`ResourceState::Common`] only when the returned `bool` is `true`.
    pub(crate) fn present_texture_with_barrier_flag(
        &self,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_state: ResourceState,
    ) -> GpuResult<(PresentResult, bool)> {
        if src_w == 0 || src_h == 0 {
            return Err(GpuError::InvalidArgument(
                "presented texture dimensions must be non-zero",
            ));
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());

        // Apply any queued resize request before acquiring.
        if self.resize_pending.swap(false, Ordering::AcqRel) {
            let packed = self.pending_extent.load(Ordering::Acquire);
            let req_w = (packed >> 32) as u32;
            let req_h = packed as u32;
            self.resize_locked(&mut inner, req_w, req_h)?;
        } else if inner.needs_resize
            && inner.last_nonzero_extent.0 > 0
            && inner.last_nonzero_extent.1 > 0
        {
            let (w, h) = inner.last_nonzero_extent;
            self.resize_locked(&mut inner, w, h)?;
        }

        if inner.info.is_empty() {
            return Ok((
                PresentResult {
                    out_of_date: true,
                    suboptimal: false,
                },
                false,
            ));
        }

        // Acquire the next swapchain image, recovering once from `OutOfDate`.
        let acquired = match self.host.acquire_next_image(inner.swapchain, None) {
            Ok(img) => img,
            Err(GpuError::OutOfDate) => {
                let (w, h) = if self.resize_pending.swap(false, Ordering::AcqRel) {
                    let packed = self.pending_extent.load(Ordering::Acquire);
                    ((packed >> 32) as u32, packed as u32)
                } else {
                    inner.last_nonzero_extent
                };
                if w == 0 || h == 0 {
                    return Ok((
                        PresentResult {
                            out_of_date: true,
                            suboptimal: false,
                        },
                        false,
                    ));
                }
                self.resize_locked(&mut inner, w, h)?;
                if inner.info.is_empty() {
                    return Ok((
                        PresentResult {
                            out_of_date: true,
                            suboptimal: false,
                        },
                        false,
                    ));
                }
                match self.host.acquire_next_image(inner.swapchain, None) {
                    Ok(img) => img,
                    Err(GpuError::OutOfDate) => {
                        return Ok((
                            PresentResult {
                                out_of_date: true,
                                suboptimal: false,
                            },
                            false,
                        ));
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(err) => return Err(err),
        };

        let dst_w = inner.info.width;
        let dst_h = inner.info.height;
        let dst_fmt = inner.info.format;
        let src_desc = self.host.texture_desc(src_tex);
        let dst_desc = self.host.texture_desc(acquired.texture);
        let (src_desc, dst_desc) = match (src_desc, dst_desc) {
            (Ok(s), Ok(d)) => (s, d),
            (Err(e), _) | (_, Err(e)) => {
                // Force recreate on the next call so the acquired image cannot wedge the swapchain.
                inner.needs_resize = true;
                return Err(e);
            }
        };

        let same_copy_layout =
            src_fmt == dst_fmt || linear_partner_format(src_fmt) == linear_partner_format(dst_fmt);
        let use_direct_copy = src_w == dst_w
            && src_h == dst_h
            && same_copy_layout
            && src_desc.usage.copy_source
            && dst_desc.usage.copy_dest;

        // Reap any retired overlay textures/views/buffers whose fences have completed.
        if let Some(ref mut overlay) = inner.overlay {
            overlay.reap_retired(&self.host);
        }

        let overlay_layers = self
            .overlay_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();

        let acquired_slot = match inner.cmd_ring.acquire(&self.host) {
            Ok(slot) => slot,
            Err(err) => {
                inner.needs_resize = true;
                return Err(err);
            }
        };
        // Harvest any retired timestamp ring slots (including the newly acquired ring slot before
        // we overwrite its queries/readback slice) with zero synchronous GPU waits.
        self.harvest_completed_timestamps(&mut inner);
        let ring_index = acquired_slot.ring_index();
        let ts_slot =
            ring_index.and_then(|idx| inner.timestamps.as_ref().map(|ts| ts.record_slot(idx)));
        let cmd_list = acquired_slot.cmd_list();
        let fence = acquired_slot.fence();
        let signal_value = acquired_slot.signal_value();

        let mut prepared_overlays = self.prepare_overlays(
            &mut inner,
            &overlay_layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
        );

        let record_result = if use_direct_copy {
            let direct_dst_view = if prepared_overlays.is_some() {
                match self.get_or_create_swapchain_view(&mut inner, acquired.texture, dst_fmt) {
                    Ok(view) => Some(view),
                    Err(_) => {
                        self.discard_prepared_overlays(prepared_overlays.take());
                        self.overlay_compositor_ready
                            .store(false, Ordering::Release);
                        None
                    }
                }
            } else {
                None
            };
            match self.record_direct_copy(
                cmd_list,
                ts_slot,
                src_tex,
                src_w,
                src_h,
                src_state,
                acquired.texture,
                direct_dst_view,
                prepared_overlays.as_ref(),
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.discard_prepared_overlays(prepared_overlays.take());
                    self.overlay_compositor_ready
                        .store(false, Ordering::Release);
                    self.record_direct_copy(
                        cmd_list,
                        ts_slot,
                        src_tex,
                        src_w,
                        src_h,
                        src_state,
                        acquired.texture,
                        None,
                        None,
                    )
                    .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        } else {
            let prepared_blit = match self.prepare_blit(
                &mut inner,
                src_tex,
                src_w,
                src_h,
                src_fmt,
                src_desc.usage,
                src_state,
                acquired.texture,
                dst_w,
                dst_h,
                dst_fmt,
            ) {
                Ok(b) => b,
                Err(err) => {
                    self.discard_prepared_overlays(prepared_overlays.take());
                    inner.cmd_ring.abort(&self.host, acquired_slot);
                    inner.needs_resize = true;
                    return Err(err);
                }
            };
            match self.record_blit(
                cmd_list,
                ts_slot,
                &prepared_blit,
                prepared_overlays.as_ref(),
            ) {
                Ok(()) => Ok(()),
                Err(RecordError::Overlay(_)) => {
                    let _ = self.host.reset_command_list(cmd_list);
                    self.discard_prepared_overlays(prepared_overlays.take());
                    self.overlay_compositor_ready
                        .store(false, Ordering::Release);
                    self.record_blit(cmd_list, ts_slot, &prepared_blit, None)
                        .map_err(RecordError::into_gpu_error)
                }
                Err(RecordError::Guest(err)) => Err(err),
            }
        };

        if let Err(err) = record_result {
            self.discard_prepared_overlays(prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        if let Err(err) = self
            .host
            .submit(&SubmitDesc::new(&[cmd_list]).signalling(fence, signal_value))
        {
            self.discard_prepared_overlays(prepared_overlays.take());
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }

        inner.cmd_ring.commit(acquired_slot);
        if let (Some(idx), Some(ts)) = (ring_index, inner.timestamps.as_mut()) {
            ts.mark_submitted(idx);
        }
        if let Some(prepared) = prepared_overlays {
            self.commit_prepared_overlays(&mut inner, prepared, fence, signal_value);
        }
        if !use_direct_copy
            && let Some(ref mut blit) = inner.blit
            && let Some(ref mut st) = blit.staging
        {
            st.state = ResourceState::ShaderResource;
        }

        let present_res = match self.host.present(inner.swapchain, acquired) {
            Ok(res) => res,
            Err(err) => {
                // If the host did not release the acquired image on failure, force recreate on
                // the next call rather than wedging subsequent acquires.
                inner.needs_resize = true;
                return Err(err);
            }
        };
        if present_res.out_of_date || present_res.suboptimal || acquired.suboptimal {
            inner.needs_resize = true;
        }
        Ok((
            PresentResult {
                out_of_date: present_res.out_of_date,
                suboptimal: present_res.suboptimal || acquired.suboptimal,
            },
            true,
        ))
    }

    fn harvest_completed_timestamps(&self, inner: &mut PresenterInner) {
        let Some(ref mut ts) = inner.timestamps else {
            return;
        };
        let mut ready: [Option<(usize, u64)>; PRESENTER_CMD_RING_SLOTS] =
            [None; PRESENTER_CMD_RING_SLOTS];
        let mut ready_len = 0usize;
        for idx in 0..PRESENTER_CMD_RING_SLOTS {
            if ts.slot_pending[idx]
                && let Some(submit_val) = inner.cmd_ring.slot_retired_submit_value(&self.host, idx)
            {
                ready[ready_len] = Some((idx, submit_val));
                ready_len += 1;
            }
        }
        if ready_len == 0 {
            return;
        }
        // Harvest oldest-to-newest so the most recently completed frame wins.
        let slice = &mut ready[..ready_len];
        slice.sort_unstable_by_key(|entry| entry.map_or(0, |(_, val)| val));
        for entry in slice.iter().flatten() {
            let (idx, _) = *entry;
            ts.slot_pending[idx] = false;
            if let Some(ms) = ts.read_slot_ms(&self.host, idx) {
                self.last_gpu_frame_ms_bits
                    .store(ms.to_bits(), Ordering::Release);
            }
        }
    }

    fn resize_locked(&self, inner: &mut PresenterInner, width: u32, height: u32) -> GpuResult<()> {
        let _ = self.host.wait_idle();
        self.harvest_completed_timestamps(inner);
        if let Some(ref mut overlay) = inner.overlay {
            overlay.force_reap_all_after_idle(&self.host);
        }
        self.clear_swapchain_views(inner);
        let new_info = self.host.resize_swapchain(inner.swapchain, width, height)?;
        let format_changed = new_info.format != inner.info.format;
        inner.info = new_info;
        if new_info.width > 0 && new_info.height > 0 {
            inner.last_nonzero_extent = (new_info.width, new_info.height);
        }
        inner.needs_resize = false;
        if format_changed {
            if let Some(blit) = inner.blit.take() {
                blit.destroy(&self.host);
            }
            if let Some(old_overlay) = inner.overlay.take() {
                old_overlay.destroy(&self.host);
            }
            let new_overlay = OverlayCompositorState::try_new(&self.host, new_info.format).ok();
            let ready = new_overlay.is_some();
            inner.overlay = new_overlay;
            self.overlay_compositor_ready
                .store(ready, Ordering::Release);
        }
        Ok(())
    }

    fn clear_swapchain_views(&self, inner: &mut PresenterInner) {
        for (_, view) in inner.swapchain_views.drain(..) {
            self.host.destroy_texture_view(view);
        }
    }

    fn get_or_create_swapchain_view(
        &self,
        inner: &mut PresenterInner,
        texture: TextureId,
        format: Format,
    ) -> GpuResult<TextureViewId> {
        if let Some(&(_, view)) = inner.swapchain_views.iter().find(|&&(t, _)| t == texture) {
            return Ok(view);
        }
        let view = self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        inner.swapchain_views.push((texture, view));
        Ok(view)
    }

    fn discard_prepared_overlays(&self, prepared: Option<PreparedOverlayFrame>) {
        if let Some(p) = prepared
            && let Some(buf) = p.overflow_upload_buf
        {
            self.host.destroy_buffer(buf);
        }
    }

    fn commit_prepared_overlays(
        &self,
        inner: &mut PresenterInner,
        prepared: PreparedOverlayFrame,
        fence: FenceId,
        signal_value: u64,
    ) {
        let Some(ref mut overlay) = inner.overlay else {
            if let Some(buf) = prepared.overflow_upload_buf {
                self.host.destroy_buffer(buf);
            }
            return;
        };
        for upload in prepared.uploads {
            if let Some(Some(slot)) = overlay.slots.get_mut(upload.slot_index) {
                slot.state = ResourceState::ShaderResource;
                slot.has_uploaded = true;
                slot.uploaded_generation = upload.generation;
                slot.uploaded_width = upload.width;
                slot.uploaded_height = upload.height;
            }
        }
        if let Some(buf) = prepared.overflow_upload_buf {
            overlay.retire_resource(
                &self.host,
                RetiredOverlayResource {
                    texture: None,
                    view: None,
                    heap_slot: None,
                    buffer: Some(buf),
                    wait_fences: vec![(fence, signal_value)],
                },
            );
        }
    }

    fn prepare_overlays(
        &self,
        inner: &mut PresenterInner,
        layers: &[NativeOverlayLayer],
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> Option<PreparedOverlayFrame> {
        if layers.is_empty() || !self.overlay_compositor_ready.load(Ordering::Acquire) {
            return None;
        }
        let in_flight_fences = inner.cmd_ring.in_flight_fences(&self.host);
        match self.try_prepare_overlays(
            inner,
            layers,
            ring_index,
            dst_w,
            dst_h,
            dst_fmt,
            &in_flight_fences,
        ) {
            Ok(frame) => frame,
            Err(_) => {
                self.overlay_compositor_ready
                    .store(false, Ordering::Release);
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_prepare_overlays(
        &self,
        inner: &mut PresenterInner,
        layers: &[NativeOverlayLayer],
        ring_index: Option<usize>,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
        in_flight_fences: &[(FenceId, u64)],
    ) -> GpuResult<Option<PreparedOverlayFrame>> {
        if inner
            .overlay
            .as_ref()
            .is_none_or(|ov| ov.pipeline_format != dst_fmt)
        {
            if let Some(old) = inner.overlay.take() {
                let _ = self.host.wait_idle();
                old.destroy(&self.host);
            }
            inner.overlay = Some(OverlayCompositorState::try_new(&self.host, dst_fmt)?);
        }
        let overlay = inner
            .overlay
            .as_mut()
            .ok_or(GpuError::InvalidArgument("overlay compositor unavailable"))?;

        let mut active_indices: Vec<(usize, &NativeOverlayLayer)> =
            Vec::with_capacity(MAX_NATIVE_OVERLAY_LAYERS);
        for (slot_idx, layer) in layers.iter().take(MAX_NATIVE_OVERLAY_LAYERS).enumerate() {
            let expected_len = (layer.width as usize)
                .checked_mul(layer.height as usize)
                .and_then(|px| px.checked_mul(4));
            let Some(expected_len) = expected_len else {
                continue;
            };
            if layer.width == 0 || layer.height == 0 || layer.rgba8.len() != expected_len {
                continue;
            }
            let (cur_w, cur_h) = overlay.slots[slot_idx]
                .as_ref()
                .map_or((0, 0), |s| (s.tex_w, s.tex_h));
            let target_w = cur_w.max(layer.width);
            let target_h = cur_h.max(layer.height);
            if compute_overlay_draw_rects(
                layer.x,
                layer.y,
                layer.width,
                layer.height,
                target_w,
                target_h,
                dst_w,
                dst_h,
            )
            .is_none()
            {
                continue;
            }
            active_indices.push((slot_idx, layer));
        }
        if active_indices.is_empty() {
            return Ok(None);
        }

        // First pass: ensure grow-only backing textures exist for each active slot and compute
        // dirty upload byte layout.
        let mut dirty_entries: Vec<(usize, &NativeOverlayLayer, u64)> =
            Vec::with_capacity(active_indices.len());
        let mut total_upload_bytes: u64 = 0;

        for &(slot_idx, layer) in &active_indices {
            let needs_grow = overlay.slots[slot_idx]
                .as_ref()
                .is_none_or(|s| s.tex_w < layer.width || s.tex_h < layer.height);
            if needs_grow {
                let (prev_w, prev_h) = overlay.slots[slot_idx]
                    .as_ref()
                    .map_or((0, 0), |s| (s.tex_w, s.tex_h));
                let new_w = prev_w.max(layer.width);
                let new_h = prev_h.max(layer.height);
                let tex_desc = TextureDesc::texture_2d(
                    new_w,
                    new_h,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Undefined);
                let texture = self.host.create_texture(&tex_desc)?;
                let view = match self.host.create_texture_view(&TextureViewDesc::level_zero(
                    texture,
                    Format::R8G8B8A8Unorm,
                )) {
                    Ok(v) => v,
                    Err(err) => {
                        self.host.destroy_texture(texture);
                        return Err(err);
                    }
                };
                let heap_slot = match overlay.alloc_srv_slot(&self.host) {
                    Ok(s) => s,
                    Err(err) => {
                        self.host.destroy_texture_view(view);
                        self.host.destroy_texture(texture);
                        return Err(err);
                    }
                };
                if let Err(err) = self.host.write_descriptors(
                    overlay.srv_heap,
                    heap_slot,
                    &[Descriptor::Texture(view)],
                ) {
                    overlay.free_slots.push(heap_slot);
                    self.host.destroy_texture_view(view);
                    self.host.destroy_texture(texture);
                    return Err(err);
                }
                self.host.descriptors_written(DescriptorRange {
                    heap: overlay.srv_heap,
                    first: heap_slot,
                    count: 1,
                });

                if let Some(old) = overlay.slots[slot_idx].take() {
                    overlay.retire_resource(
                        &self.host,
                        RetiredOverlayResource {
                            texture: Some(old.texture),
                            view: Some(old.view),
                            heap_slot: Some(old.heap_slot),
                            buffer: None,
                            wait_fences: in_flight_fences.to_vec(),
                        },
                    );
                }
                overlay.slots[slot_idx] = Some(OverlaySlotGpu {
                    texture,
                    view,
                    tex_w: new_w,
                    tex_h: new_h,
                    heap_slot,
                    state: ResourceState::Undefined,
                    has_uploaded: false,
                    uploaded_generation: 0,
                    uploaded_width: 0,
                    uploaded_height: 0,
                });
            }

            let slot = overlay.slots[slot_idx]
                .as_ref()
                .expect("overlay slot created above");
            let needs_upload = !slot.has_uploaded
                || slot.uploaded_generation != layer.generation
                || slot.uploaded_width != layer.width
                || slot.uploaded_height != layer.height;
            if needs_upload {
                let offset = align_up_u64(total_upload_bytes, OVERLAY_UPLOAD_ALIGN)
                    .ok_or(GpuError::OutOfRange)?;
                let byte_len = layer.rgba8.len() as u64;
                total_upload_bytes = offset.checked_add(byte_len).ok_or(GpuError::OutOfRange)?;
                dirty_entries.push((slot_idx, layer, offset));
            }
        }

        let mut uploads = Vec::with_capacity(dirty_entries.len());
        let mut overflow_upload_buf = None;
        if !dirty_entries.is_empty() {
            let upload_buf = if let Some(idx) = ring_index {
                let needs_buf = overlay.ring_upload_bufs[idx]
                    .as_ref()
                    .is_none_or(|b| b.capacity < total_upload_bytes);
                if needs_buf {
                    let alloc_bytes = total_upload_bytes
                        .checked_next_power_of_two()
                        .unwrap_or(total_upload_bytes)
                        .max(OVERLAY_UPLOAD_MIN_BYTES);
                    let desc = BufferDesc::new(
                        alloc_bytes,
                        BufferUsage {
                            copy_source: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload);
                    let buffer = self.host.create_buffer(&desc)?;
                    if let Some(old) = overlay.ring_upload_bufs[idx].replace(OverlayUploadBuf {
                        buffer,
                        capacity: alloc_bytes,
                    }) {
                        // Ring slot `idx` just retired before acquisition, so `old.buffer` is
                        // idle on the GPU.
                        self.host.destroy_buffer(old.buffer);
                    }
                }
                overlay.ring_upload_bufs[idx]
                    .as_ref()
                    .expect("ring upload buffer initialized")
                    .buffer
            } else {
                let alloc_bytes = total_upload_bytes.max(4096);
                let desc = BufferDesc::new(
                    alloc_bytes,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let buffer = self.host.create_buffer(&desc)?;
                overflow_upload_buf = Some(buffer);
                buffer
            };

            let map_res = self.host.map_buffer(upload_buf, 0, total_upload_bytes);
            let mut mapped = match map_res {
                Ok(m) => m,
                Err(err) => {
                    if let Some(buf) = overflow_upload_buf.take() {
                        self.host.destroy_buffer(buf);
                    }
                    return Err(err);
                }
            };
            let mut write_err = None;
            for &(slot_idx, layer, offset) in &dirty_entries {
                if let Err(err) = mapped.write(offset, &layer.rgba8) {
                    write_err = Some(err);
                    break;
                }
                let slot = overlay.slots[slot_idx]
                    .as_ref()
                    .expect("overlay slot present");
                let row_pitch = layer.width.saturating_mul(4);
                let slice_pitch = row_pitch.saturating_mul(layer.height);
                uploads.push(PreparedOverlayUpload {
                    slot_index: slot_idx,
                    texture: slot.texture,
                    state_before: slot.state,
                    copy: BufferTextureCopy {
                        buffer: upload_buf,
                        buffer_offset: offset,
                        row_pitch,
                        slice_pitch,
                        texture: TextureSubresource::whole(slot.texture, TextureAspect::Color),
                        extent: Extent3::texture_2d(layer.width, layer.height),
                    },
                    generation: layer.generation,
                    width: layer.width,
                    height: layer.height,
                });
            }
            self.host.unmap_buffer(mapped);
            if let Some(err) = write_err {
                if let Some(buf) = overflow_upload_buf.take() {
                    self.host.destroy_buffer(buf);
                }
                return Err(err);
            }
        }

        let mut draws = Vec::with_capacity(active_indices.len());
        for &(slot_idx, layer) in &active_indices {
            let slot = overlay.slots[slot_idx]
                .as_ref()
                .expect("overlay slot present");
            if let Some((viewport, scissor)) = compute_overlay_draw_rects(
                layer.x,
                layer.y,
                layer.width,
                layer.height,
                slot.tex_w,
                slot.tex_h,
                dst_w,
                dst_h,
            ) {
                draws.push(PreparedOverlayDraw {
                    srv_slot: slot.heap_slot,
                    viewport,
                    scissor,
                });
            }
        }
        if draws.is_empty() {
            if let Some(buf) = overflow_upload_buf.take() {
                self.host.destroy_buffer(buf);
            }
            return Ok(None);
        }

        Ok(Some(PreparedOverlayFrame {
            pipeline: overlay.pipeline,
            srv_heap: overlay.srv_heap,
            uploads,
            draws,
            overflow_upload_buf,
        }))
    }

    fn record_overlay_draws(
        &self,
        cmd: CommandListId,
        overlays: &PreparedOverlayFrame,
    ) -> GpuResult<()> {
        self.host.bind_graphics_pipeline(cmd, overlays.pipeline)?;
        for draw in &overlays.draws {
            let srv_ranges = [DescriptorRange {
                heap: overlays.srv_heap,
                first: draw.srv_slot,
                count: 1,
            }];
            self.host
                .set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))?;
            self.host.set_viewports(cmd, &[draw.viewport])?;
            self.host.set_scissors(cmd, &[draw.scissor])?;
            self.host.draw(cmd, DrawArgs::new(3))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_direct_copy(
        &self,
        cmd: CommandListId,
        ts_slot: Option<TimestampRecordSlot>,
        src_tex: TextureId,
        width: u32,
        height: u32,
        src_state: ResourceState,
        dst_tex: TextureId,
        dst_view: Option<TextureViewId>,
        overlays: Option<&PreparedOverlayFrame>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| !ov.draws.is_empty() && dst_view.is_some());
        let restore_state = if src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            src_state
        };

        let mut pre = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
        if src_state != ResourceState::CopySource {
            pre.push(Barrier::texture(
                src_tex,
                whole,
                src_state,
                ResourceState::CopySource,
            ));
        }
        pre.push(Barrier::texture(
            dst_tex,
            whole,
            ResourceState::Present,
            ResourceState::CopyDest,
        ));
        if let Some(ov) = active_overlays {
            for up in &ov.uploads {
                pre.push(Barrier::texture(
                    up.texture,
                    whole,
                    up.state_before,
                    ResourceState::CopyDest,
                ));
            }
        }

        let copy = TextureCopy {
            src: TextureSubresource::whole(src_tex, TextureAspect::Color),
            dst: TextureSubresource::whole(dst_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(width, height),
        };

        self.host
            .begin_command_list(cmd)
            .map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .reset_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                )
                .map_err(RecordError::Guest)?;
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query)
                .map_err(RecordError::Guest)?;
        }
        self.host
            .barriers(cmd, &pre)
            .map_err(if active_overlays.is_some() {
                RecordError::Overlay
            } else {
                RecordError::Guest
            })?;
        self.host
            .copy_texture(cmd, &copy)
            .map_err(RecordError::Guest)?;

        if let (Some(ov), Some(view)) = (active_overlays, dst_view) {
            for up in &ov.uploads {
                self.host
                    .copy_buffer_to_texture(cmd, &up.copy)
                    .map_err(RecordError::Overlay)?;
            }
            let mut mid = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
            if src_state != ResourceState::CopySource {
                mid.push(Barrier::texture(
                    src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_state,
                ));
            }
            mid.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::RenderTarget,
            ));
            for up in &ov.uploads {
                mid.push(Barrier::texture(
                    up.texture,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource,
                ));
            }
            self.host
                .barriers(cmd, &mid)
                .map_err(RecordError::Overlay)?;

            let colors = [ColorAttachment::load(view)];
            let pass = RenderPassDesc {
                colors: &colors,
                depth: None,
                area: None,
            };
            self.host
                .begin_render_pass(cmd, &pass)
                .map_err(RecordError::Overlay)?;
            self.record_overlay_draws(cmd, ov)
                .map_err(RecordError::Overlay)?;
            self.host
                .end_render_pass(cmd)
                .map_err(RecordError::Overlay)?;

            let mut post = Vec::with_capacity(2);
            post.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::RenderTarget,
                ResourceState::Present,
            ));
            if let Some(ts) = ts_slot {
                post.push(Barrier::buffer(
                    ts.readback_buf,
                    ts.buf_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host
                .barriers(cmd, &post)
                .map_err(RecordError::Overlay)?;
        } else {
            let mut post = Vec::with_capacity(3);
            if src_state != ResourceState::CopySource {
                post.push(Barrier::texture(
                    src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_state,
                ));
            }
            post.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::Present,
            ));
            if let Some(ts) = ts_slot {
                post.push(Barrier::buffer(
                    ts.readback_buf,
                    ts.buf_before,
                    ResourceState::CopyDest,
                ));
            }
            self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        }

        if let Some(ts) = ts_slot {
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query + 1)
                .map_err(RecordError::Guest)?;
            self.host
                .resolve_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                    ts.dst_addr,
                )
                .map_err(RecordError::Guest)?;
        }
        self.host
            .end_command_list(cmd)
            .map_err(RecordError::Guest)?;
        Ok(())
    }

    fn ensure_blit_pipeline(
        &self,
        inner: &mut PresenterInner,
        dst_format: Format,
    ) -> GpuResult<()> {
        if let Some(ref blit) = inner.blit {
            if blit.pipeline_format == dst_format {
                return Ok(());
            }
            let _ = self.host.wait_idle();
            if let Some(old) = inner.blit.take() {
                old.destroy(&self.host);
            }
        }

        let srv_heap = self.host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            (MAX_CACHED_SRC_VIEWS + 1) as u32,
        ))?;

        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let params = [RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        }];
        let static_samplers = [StaticSampler {
            shader_register: 0,
            register_space: 0,
            desc: SamplerDesc {
                filter: Filter::Linear,
                mip_filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                address_v: AddressMode::Clamp,
                address_w: AddressMode::Clamp,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                compare: None,
                min_lod: 0.0,
                max_lod: 0.0,
                border_color: BorderColor::OpaqueBlack,
            },
        }];
        let root_sig = match self.host.create_root_signature(
            &RootSignatureDesc::new(&params).with_static_samplers(&static_samplers),
        ) {
            Ok(rs) => rs,
            Err(err) => {
                self.host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        let vs_words = blit_vertex_spirv();
        let ps_words = blit_fragment_spirv();
        let rts = [RenderTargetState::new(dst_format)];
        let pso_desc = GraphicsPipelineDesc {
            root_signature: root_sig,
            vertex: ShaderDesc {
                stage: ShaderStage::Vertex,
                code: ShaderCode::Spirv(&vs_words),
                entry_point: "main",
            },
            fragment: ShaderDesc {
                stage: ShaderStage::Fragment,
                code: ShaderCode::Spirv(&ps_words),
                entry_point: "main",
            },
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &rts,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState {
                fill: FillMode::Solid,
                cull: CullMode::None,
                front_face: FrontFace::Clockwise,
                depth_clip: false,
                conservative_raster: Default::default(),
            },
            sample_count: 1,
        };
        let pipeline = match self.host.create_graphics_pipeline(&pso_desc) {
            Ok(p) => p,
            Err(err) => {
                self.host.destroy_root_signature(root_sig);
                self.host.destroy_descriptor_heap(srv_heap);
                return Err(err);
            }
        };

        inner.blit = Some(BlitPipelineState {
            root_sig,
            pipeline,
            pipeline_format: dst_format,
            srv_heap,
            next_evict_slot: 0,
            src_views: Vec::with_capacity(MAX_CACHED_SRC_VIEWS),
            staging: None,
        });
        Ok(())
    }

    fn get_or_create_src_view_slot(
        &self,
        blit: &mut BlitPipelineState,
        texture: TextureId,
        format: Format,
    ) -> GpuResult<u32> {
        if let Some(entry) = blit
            .src_views
            .iter()
            .find(|e| e.texture == texture && e.format == format)
        {
            return Ok(entry.heap_slot);
        }

        // Create the replacement view before evicting or assigning a slot so a failed
        // `create_texture_view` leaves the cache intact and never creates slot collisions.
        let view = self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))?;

        let (slot, evict_idx) = if blit.src_views.len() < MAX_CACHED_SRC_VIEWS {
            let free_slot = (0..MAX_CACHED_SRC_VIEWS as u32)
                .find(|s| blit.src_views.iter().all(|e| e.heap_slot != *s))
                .expect("free SRV heap slot when src_views.len() < MAX_CACHED_SRC_VIEWS");
            (free_slot, None)
        } else {
            let evict_idx = blit.next_evict_slot % MAX_CACHED_SRC_VIEWS;
            let slot = blit.src_views[evict_idx].heap_slot;
            // Evicting a cached slot could touch an in-flight view or descriptor; wait once here
            // (never on steady-state frames).
            let _ = self.host.wait_idle();
            (slot, Some(evict_idx))
        };

        if let Err(err) =
            self.host
                .write_descriptors(blit.srv_heap, slot, &[Descriptor::Texture(view)])
        {
            self.host.destroy_texture_view(view);
            return Err(err);
        }
        self.host.descriptors_written(DescriptorRange {
            heap: blit.srv_heap,
            first: slot,
            count: 1,
        });

        if let Some(evict_idx) = evict_idx {
            let old = blit.src_views.remove(evict_idx);
            self.host.destroy_texture_view(old.view);
            blit.next_evict_slot = (evict_idx + 1) % MAX_CACHED_SRC_VIEWS;
        }
        blit.src_views.push(CachedSrcView {
            texture,
            format,
            view,
            heap_slot: slot,
        });
        Ok(slot)
    }

    fn ensure_staging_texture(
        &self,
        blit: &mut BlitPipelineState,
        width: u32,
        height: u32,
        format: Format,
    ) -> GpuResult<(TextureId, u32, ResourceState)> {
        if let Some(ref staging) = blit.staging {
            if staging.width == width && staging.height == height && staging.format == format {
                return Ok((staging.texture, staging.heap_slot, staging.state));
            }
            let _ = self.host.wait_idle();
            if let Some(old) = blit.staging.take() {
                self.host.destroy_texture_view(old.view);
                self.host.destroy_texture(old.texture);
            }
        }

        let heap_slot = MAX_CACHED_SRC_VIEWS as u32;
        let tex_desc = TextureDesc::texture_2d(
            width,
            height,
            format,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device)
        .starting_in(ResourceState::ShaderResource);
        let texture = self.host.create_texture(&tex_desc)?;
        let view = match self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))
        {
            Ok(v) => v,
            Err(err) => {
                self.host.destroy_texture(texture);
                return Err(err);
            }
        };
        if let Err(err) =
            self.host
                .write_descriptors(blit.srv_heap, heap_slot, &[Descriptor::Texture(view)])
        {
            self.host.destroy_texture_view(view);
            self.host.destroy_texture(texture);
            return Err(err);
        }
        self.host.descriptors_written(DescriptorRange {
            heap: blit.srv_heap,
            first: heap_slot,
            count: 1,
        });
        blit.staging = Some(StagingBlitTexture {
            texture,
            view,
            width,
            height,
            format,
            heap_slot,
            state: ResourceState::ShaderResource,
        });
        Ok((texture, heap_slot, ResourceState::ShaderResource))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_blit(
        &self,
        inner: &mut PresenterInner,
        src_tex: TextureId,
        src_w: u32,
        src_h: u32,
        src_fmt: Format,
        src_usage: TextureUsage,
        src_state: ResourceState,
        dst_tex: TextureId,
        dst_w: u32,
        dst_h: u32,
        dst_fmt: Format,
    ) -> GpuResult<PreparedBlit> {
        let viewport = compute_letterbox_viewport(src_w, src_h, dst_w, dst_h)
            .ok_or(GpuError::InvalidArgument("zero blit viewport extent"))?;
        let scissor = scissor_for_viewport(viewport, dst_w, dst_h);

        self.ensure_blit_pipeline(inner, dst_fmt)?;
        let dst_view = self.get_or_create_swapchain_view(inner, dst_tex, dst_fmt)?;

        let sample_fmt = blit_sample_format(src_fmt, dst_fmt);
        let use_staging = !src_usage.sampled;
        if use_staging && !src_usage.copy_source {
            return Err(GpuError::Unsupported(
                "presented texture lacks sampled and copy_source usage",
            ));
        }

        let blit = inner
            .blit
            .as_mut()
            .ok_or(GpuError::InvalidArgument("blit pipeline unavailable"))?;

        let (srv_heap, pipeline, srv_slot, staging_info) = if use_staging {
            let (st_tex, st_slot, st_state) =
                self.ensure_staging_texture(blit, src_w, src_h, sample_fmt)?;
            (
                blit.srv_heap,
                blit.pipeline,
                st_slot,
                Some((st_tex, st_state)),
            )
        } else {
            match self.get_or_create_src_view_slot(blit, src_tex, sample_fmt) {
                Ok(slot) => (blit.srv_heap, blit.pipeline, slot, None),
                // If a host forbids sRGB->linear view reinterpretation on a sampled texture,
                // preserve raw encoded bytes via a linear-partner staging texture copy.
                Err(_) if src_fmt.is_srgb() && sample_fmt != src_fmt && src_usage.copy_source => {
                    let (st_tex, st_slot, st_state) =
                        self.ensure_staging_texture(blit, src_w, src_h, sample_fmt)?;
                    (
                        blit.srv_heap,
                        blit.pipeline,
                        st_slot,
                        Some((st_tex, st_state)),
                    )
                }
                Err(err) => return Err(err),
            }
        };

        Ok(PreparedBlit {
            viewport,
            scissor,
            dst_tex,
            dst_view,
            src_tex,
            src_w,
            src_h,
            src_state,
            srv_heap,
            pipeline,
            srv_slot,
            staging_info,
        })
    }

    fn record_blit(
        &self,
        cmd: CommandListId,
        ts_slot: Option<TimestampRecordSlot>,
        blit: &PreparedBlit,
        overlays: Option<&PreparedOverlayFrame>,
    ) -> Result<(), RecordError> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let active_overlays = overlays.filter(|ov| !ov.draws.is_empty());
        let restore_src = if blit.src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            blit.src_state
        };

        self.host
            .begin_command_list(cmd)
            .map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .reset_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                )
                .map_err(RecordError::Guest)?;
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query)
                .map_err(RecordError::Guest)?;
        }

        if let Some((st_tex, st_state)) = blit.staging_info {
            let mut pre = Vec::with_capacity(3 + MAX_NATIVE_OVERLAY_LAYERS);
            if blit.src_state != ResourceState::CopySource {
                pre.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    blit.src_state,
                    ResourceState::CopySource,
                ));
            }
            pre.push(Barrier::texture(
                st_tex,
                whole,
                st_state,
                ResourceState::CopyDest,
            ));
            pre.push(Barrier::texture(
                blit.dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    pre.push(Barrier::texture(
                        up.texture,
                        whole,
                        up.state_before,
                        ResourceState::CopyDest,
                    ));
                }
            }
            self.host
                .barriers(cmd, &pre)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;

            let copy = TextureCopy {
                src: TextureSubresource::whole(blit.src_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(st_tex, TextureAspect::Color),
                extent: Extent3::texture_2d(blit.src_w, blit.src_h),
            };
            self.host
                .copy_texture(cmd, &copy)
                .map_err(RecordError::Guest)?;

            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    self.host
                        .copy_buffer_to_texture(cmd, &up.copy)
                        .map_err(RecordError::Overlay)?;
                }
            }

            let mut mid = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
            mid.push(Barrier::texture(
                st_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ));
            if blit.src_state != ResourceState::CopySource {
                mid.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_src,
                ));
            }
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    mid.push(Barrier::texture(
                        up.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    ));
                }
            }
            self.host
                .barriers(cmd, &mid)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;
        } else {
            let mut pre = Vec::with_capacity(2 + MAX_NATIVE_OVERLAY_LAYERS);
            if blit.src_state != ResourceState::ShaderResource {
                pre.push(Barrier::texture(
                    blit.src_tex,
                    whole,
                    blit.src_state,
                    ResourceState::ShaderResource,
                ));
            }
            pre.push(Barrier::texture(
                blit.dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            if let Some(ov) = active_overlays {
                for up in &ov.uploads {
                    pre.push(Barrier::texture(
                        up.texture,
                        whole,
                        up.state_before,
                        ResourceState::CopyDest,
                    ));
                }
            }
            self.host
                .barriers(cmd, &pre)
                .map_err(if active_overlays.is_some() {
                    RecordError::Overlay
                } else {
                    RecordError::Guest
                })?;

            if let Some(ov) = active_overlays
                && !ov.uploads.is_empty()
            {
                for up in &ov.uploads {
                    self.host
                        .copy_buffer_to_texture(cmd, &up.copy)
                        .map_err(RecordError::Overlay)?;
                }
                let mut mid = Vec::with_capacity(ov.uploads.len());
                for up in &ov.uploads {
                    mid.push(Barrier::texture(
                        up.texture,
                        whole,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    ));
                }
                self.host
                    .barriers(cmd, &mid)
                    .map_err(RecordError::Overlay)?;
            }
        }

        let colors = [ColorAttachment {
            view: blit.dst_view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: BLACK_CLEAR,
        }];
        let pass = RenderPassDesc {
            colors: &colors,
            depth: None,
            area: None,
        };
        self.host
            .begin_render_pass(cmd, &pass)
            .map_err(RecordError::Guest)?;
        self.host
            .bind_graphics_pipeline(cmd, blit.pipeline)
            .map_err(RecordError::Guest)?;
        let srv_ranges = [DescriptorRange {
            heap: blit.srv_heap,
            first: blit.srv_slot,
            count: 1,
        }];
        self.host
            .set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))
            .map_err(RecordError::Guest)?;
        self.host
            .set_viewports(cmd, &[blit.viewport])
            .map_err(RecordError::Guest)?;
        self.host
            .set_scissors(cmd, &[blit.scissor])
            .map_err(RecordError::Guest)?;
        self.host
            .draw(cmd, DrawArgs::new(3))
            .map_err(RecordError::Guest)?;
        if let Some(ov) = active_overlays {
            self.record_overlay_draws(cmd, ov)
                .map_err(RecordError::Overlay)?;
        }
        self.host.end_render_pass(cmd).map_err(RecordError::Guest)?;

        let mut post = Vec::with_capacity(3);
        if blit.staging_info.is_none() && blit.src_state != ResourceState::ShaderResource {
            post.push(Barrier::texture(
                blit.src_tex,
                whole,
                ResourceState::ShaderResource,
                restore_src,
            ));
        }
        post.push(Barrier::texture(
            blit.dst_tex,
            whole,
            ResourceState::RenderTarget,
            ResourceState::Present,
        ));
        if let Some(ts) = ts_slot {
            post.push(Barrier::buffer(
                ts.readback_buf,
                ts.buf_before,
                ResourceState::CopyDest,
            ));
        }
        self.host.barriers(cmd, &post).map_err(RecordError::Guest)?;
        if let Some(ts) = ts_slot {
            self.host
                .write_timestamp(cmd, ts.heap, ts.first_query + 1)
                .map_err(RecordError::Guest)?;
            self.host
                .resolve_queries(
                    cmd,
                    QueryRange::new(ts.heap, ts.first_query, TIMESTAMP_QUERIES_PER_SLOT),
                    ts.dst_addr,
                )
                .map_err(RecordError::Guest)?;
        }
        self.host
            .end_command_list(cmd)
            .map_err(RecordError::Guest)?;
        Ok(())
    }
}

enum RecordError {
    Guest(GpuError),
    Overlay(GpuError),
}

impl RecordError {
    fn into_gpu_error(self) -> GpuError {
        match self {
            Self::Guest(e) | Self::Overlay(e) => e,
        }
    }
}

struct PreparedBlit {
    viewport: Viewport,
    scissor: ScissorRect,
    dst_tex: TextureId,
    dst_view: TextureViewId,
    src_tex: TextureId,
    src_w: u32,
    src_h: u32,
    src_state: ResourceState,
    srv_heap: DescriptorHeapId,
    pipeline: GraphicsPipelineId,
    srv_slot: u32,
    staging_info: Option<(TextureId, ResourceState)>,
}

impl Drop for NativeSwapchainPresenter {
    fn drop(&mut self) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let _ = self.host.wait_idle();
        self.clear_swapchain_views(&mut inner);
        if let Some(overlay) = inner.overlay.take() {
            overlay.destroy(&self.host);
        }
        if let Some(blit) = inner.blit.take() {
            blit.destroy(&self.host);
        }
        if let Some(ts) = inner.timestamps.take() {
            ts.destroy(&self.host);
        }
        inner.cmd_ring.destroy_all(&self.host);
        self.host.destroy_swapchain(inner.swapchain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::process::Command;
    use std::sync::atomic::AtomicU32;

    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::swapchain::AcquiredImage;
    use gantry_host_api::{BufferId, ComputePipelineId, FenceId, QueryHeapId, TilePoolId};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum RecordedQueryOp {
        Reset {
            heap: QueryHeapId,
            first: u32,
            count: u32,
        },
        WriteTimestamp {
            heap: QueryHeapId,
            index: u32,
        },
        Resolve {
            heap: QueryHeapId,
            first: u32,
            count: u32,
            destination: GpuAddress,
        },
    }

    /// Test stub wrapping [`MockHost`] with a working single-plane swapchain and call counters.
    struct StubSwapchainHost {
        mock: MockHost,
        features: Features,
        state: Mutex<StubState>,
        map_calls: AtomicU32,
        wait_fence_calls: AtomicU32,
        wait_idle_calls: AtomicU32,
        copy_texture_calls: AtomicU32,
        copy_buffer_to_texture_calls: AtomicU32,
        draw_calls: AtomicU32,
        acquire_calls: AtomicU32,
        present_calls: AtomicU32,
        resize_calls: AtomicU32,
        destroy_swapchain_calls: AtomicU32,
        create_query_heap_calls: AtomicU32,
        reset_queries_calls: AtomicU32,
        write_timestamp_calls: AtomicU32,
        resolve_queries_calls: AtomicU32,
        live_buffers: AtomicU32,
        live_query_heaps: AtomicU32,
        live_views: AtomicU32,
        live_pipelines: AtomicU32,
        live_root_sigs: AtomicU32,
        live_heaps: AtomicU32,
        live_cmd_lists: AtomicU32,
        live_fences: AtomicU32,
        live_textures: AtomicU32,
        live_swapchains: AtomicU32,
        manual_fences: Mutex<Option<HashMap<FenceId, u64>>>,
        next_acquire_out_of_date: AtomicBool,
        next_present_out_of_date: AtomicBool,
        next_present_suboptimal: AtomicBool,
        next_present_error: AtomicBool,
        fail_next_view_create: AtomicBool,
        fail_create_query_heap: AtomicBool,
        fail_create_buffer: AtomicBool,
        fail_create_graphics_pipeline: AtomicBool,
        fail_copy_buffer_to_texture: AtomicBool,
        reject_srgb_reinterpret_view: AtomicBool,
        created_view_formats: Mutex<Vec<Format>>,
        created_texture_formats: Mutex<Vec<Format>>,
        recorded_barriers: Mutex<Vec<(TextureId, ResourceState, ResourceState)>>,
        recorded_render_pass_loads: Mutex<Vec<LoadOp>>,
        recorded_blend_states: Mutex<Vec<BlendState>>,
        recorded_viewports: Mutex<Vec<Viewport>>,
        recorded_scissors: Mutex<Vec<ScissorRect>>,
    }

    struct StubSwapchain {
        info: SwapchainInfo,
        images: Vec<TextureId>,
        next_idx: u32,
        acquired: Option<u32>,
    }

    struct StubState {
        next_sc_idx: u32,
        swapchains: HashMap<u32, StubSwapchain>,
        max_images: u32,
        next_qh_idx: u32,
        query_heaps: HashMap<u32, QueryHeapDesc>,
        buffers: HashMap<BufferId, (GpuAddress, u64)>,
        in_render_pass: HashMap<CommandListId, bool>,
        recorded_query_ops: Vec<RecordedQueryOp>,
        pending_timestamp_pairs: VecDeque<(u64, u64)>,
        submitted_signals: Vec<(FenceId, u64)>,
    }

    impl StubSwapchainHost {
        fn new(single_plane_swapchain: bool) -> Arc<Self> {
            Self::with_timestamps(single_plane_swapchain, false, 0)
        }

        fn with_timestamps(
            single_plane_swapchain: bool,
            timestamps: bool,
            timestamp_frequency: u64,
        ) -> Arc<Self> {
            let mut features = Features::default();
            features.single_plane_swapchain = single_plane_swapchain;
            features.timestamps = timestamps;
            features.timestamp_frequency = timestamp_frequency;
            Arc::new(Self {
                mock: MockHost::new(),
                features,
                state: Mutex::new(StubState {
                    next_sc_idx: 1,
                    swapchains: HashMap::new(),
                    max_images: 4,
                    next_qh_idx: 1,
                    query_heaps: HashMap::new(),
                    buffers: HashMap::new(),
                    in_render_pass: HashMap::new(),
                    recorded_query_ops: Vec::new(),
                    pending_timestamp_pairs: VecDeque::new(),
                    submitted_signals: Vec::new(),
                }),
                map_calls: AtomicU32::new(0),
                wait_fence_calls: AtomicU32::new(0),
                wait_idle_calls: AtomicU32::new(0),
                copy_texture_calls: AtomicU32::new(0),
                copy_buffer_to_texture_calls: AtomicU32::new(0),
                draw_calls: AtomicU32::new(0),
                acquire_calls: AtomicU32::new(0),
                present_calls: AtomicU32::new(0),
                resize_calls: AtomicU32::new(0),
                destroy_swapchain_calls: AtomicU32::new(0),
                create_query_heap_calls: AtomicU32::new(0),
                reset_queries_calls: AtomicU32::new(0),
                write_timestamp_calls: AtomicU32::new(0),
                resolve_queries_calls: AtomicU32::new(0),
                live_buffers: AtomicU32::new(0),
                live_query_heaps: AtomicU32::new(0),
                live_views: AtomicU32::new(0),
                live_pipelines: AtomicU32::new(0),
                live_root_sigs: AtomicU32::new(0),
                live_heaps: AtomicU32::new(0),
                live_cmd_lists: AtomicU32::new(0),
                live_fences: AtomicU32::new(0),
                live_textures: AtomicU32::new(0),
                live_swapchains: AtomicU32::new(0),
                manual_fences: Mutex::new(None),
                next_acquire_out_of_date: AtomicBool::new(false),
                next_present_out_of_date: AtomicBool::new(false),
                next_present_suboptimal: AtomicBool::new(false),
                next_present_error: AtomicBool::new(false),
                fail_next_view_create: AtomicBool::new(false),
                fail_create_query_heap: AtomicBool::new(false),
                fail_create_buffer: AtomicBool::new(false),
                fail_create_graphics_pipeline: AtomicBool::new(false),
                fail_copy_buffer_to_texture: AtomicBool::new(false),
                reject_srgb_reinterpret_view: AtomicBool::new(false),
                created_view_formats: Mutex::new(Vec::new()),
                created_texture_formats: Mutex::new(Vec::new()),
                recorded_barriers: Mutex::new(Vec::new()),
                recorded_render_pass_loads: Mutex::new(Vec::new()),
                recorded_blend_states: Mutex::new(Vec::new()),
                recorded_viewports: Mutex::new(Vec::new()),
                recorded_scissors: Mutex::new(Vec::new()),
            })
        }

        fn create_sc_images(
            &self,
            width: u32,
            height: u32,
            format: Format,
            count: u32,
        ) -> Vec<TextureId> {
            let mut imgs = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let desc = TextureDesc::texture_2d(
                    width,
                    height,
                    format,
                    TextureUsage {
                        render_target: true,
                        copy_source: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Present);
                imgs.push(self.mock.create_texture(&desc).expect("create sc image"));
            }
            imgs
        }
    }

    impl HostGpu for StubSwapchainHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.mock.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.mock.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_buffer(
            &self,
            desc: &gantry_host_api::resource::BufferDesc,
        ) -> GpuResult<BufferId> {
            if self.fail_create_buffer.load(Ordering::Acquire) {
                return Err(GpuError::OutOfMemory);
            }
            let id = self.mock.create_buffer(desc)?;
            let addr = self.mock.buffer_address(id)?;
            self.live_buffers.fetch_add(1, Ordering::AcqRel);
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .buffers
                .insert(id, (addr, desc.size));
            Ok(id)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            if self
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .buffers
                .remove(&buffer)
                .is_some()
            {
                self.live_buffers.fetch_sub(1, Ordering::AcqRel);
            }
            self.mock.destroy_buffer(buffer);
        }
        fn buffer_desc(
            &self,
            buffer: BufferId,
        ) -> GpuResult<gantry_host_api::resource::BufferDesc> {
            self.mock.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<u64> {
            self.mock.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.map_calls.fetch_add(1, Ordering::AcqRel);
            self.mock.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.mock.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            let id = self.mock.create_texture(desc)?;
            self.live_textures.fetch_add(1, Ordering::AcqRel);
            self.created_texture_formats
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(desc.format);
            Ok(id)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.live_textures.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.mock.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            if self.fail_next_view_create.swap(false, Ordering::AcqRel) {
                return Err(GpuError::OutOfMemory);
            }
            if self.reject_srgb_reinterpret_view.load(Ordering::Acquire) {
                let tex_fmt = self.mock.texture_desc(desc.texture)?.format;
                if tex_fmt.is_srgb() && desc.format != tex_fmt {
                    return Err(GpuError::Unsupported("srgb view reinterpretation"));
                }
            }
            let id = self.mock.create_texture_view(desc)?;
            self.live_views.fetch_add(1, Ordering::AcqRel);
            self.created_view_formats
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(desc.format);
            Ok(id)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.live_views.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            let id = self.mock.create_descriptor_heap(desc)?;
            self.live_heaps.fetch_add(1, Ordering::AcqRel);
            Ok(id)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.live_heaps.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.mock.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.mock.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.mock.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            let id = self.mock.create_root_signature(desc)?;
            self.live_root_sigs.fetch_add(1, Ordering::AcqRel);
            Ok(id)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.live_root_sigs.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            if self.fail_create_graphics_pipeline.load(Ordering::Acquire) {
                return Err(GpuError::Unsupported("injected graphics pipeline failure"));
            }
            let id = self.mock.create_graphics_pipeline(desc)?;
            self.live_pipelines.fetch_add(1, Ordering::AcqRel);
            if let Some(rt) = desc.render_targets.first() {
                self.recorded_blend_states
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(rt.blend);
            }
            Ok(id)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.live_pipelines.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.mock.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.mock.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            let id = self.mock.create_command_list(kind)?;
            self.live_cmd_lists.fetch_add(1, Ordering::AcqRel);
            Ok(id)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.live_cmd_lists.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .in_render_pass
                .insert(list, false);
            self.mock.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.mock.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .in_render_pass
                .insert(list, false);
            self.mock.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            {
                let mut rec = self
                    .recorded_barriers
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                for b in barriers {
                    if let gantry_host_api::command::BarrierTarget::Texture { texture, .. } =
                        b.target
                    {
                        rec.push((texture, b.before, b.after));
                    }
                }
            }
            self.mock.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> GpuResult<()> {
            self.mock.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.copy_texture_calls.fetch_add(1, Ordering::AcqRel);
            self.mock.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            if self.fail_copy_buffer_to_texture.load(Ordering::Acquire) {
                return Err(GpuError::OutOfMemory);
            }
            self.copy_buffer_to_texture_calls
                .fetch_add(1, Ordering::AcqRel);
            self.mock.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> GpuResult<()> {
            self.mock.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.mock.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.mock.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            if let Some(c) = desc.colors.first() {
                self.recorded_render_pass_loads
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(c.load);
            }
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .in_render_pass
                .insert(list, true);
            self.mock.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .in_render_pass
                .insert(list, false);
            self.mock.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.recorded_viewports
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend_from_slice(viewports);
            self.mock.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.recorded_scissors
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend_from_slice(scissors);
            self.mock.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.mock.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.mock.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> GpuResult<()> {
            self.mock.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> GpuResult<()> {
            self.mock.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.mock.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> GpuResult<()> {
            self.mock.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(
            &self,
            list: CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> GpuResult<()> {
            self.mock.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.draw_calls.fetch_add(1, Ordering::AcqRel);
            self.mock.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> GpuResult<()> {
            self.mock.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> GpuResult<()> {
            self.mock.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            let id = self.mock.create_fence(initial_value)?;
            self.live_fences.fetch_add(1, Ordering::AcqRel);
            if let Some(map) = self
                .manual_fences
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_mut()
            {
                map.insert(id, initial_value);
            }
            Ok(id)
        }
        fn destroy_fence(&self, fence: FenceId) {
            if let Some(map) = self
                .manual_fences
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_mut()
            {
                map.remove(&fence);
            }
            self.live_fences.fetch_sub(1, Ordering::AcqRel);
            self.mock.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            if let Some(map) = self
                .manual_fences
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
            {
                return Ok(*map.get(&fence).unwrap_or(&0));
            }
            self.mock.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.mock.submit(desc)?;
            if let Some(signal) = desc.signal {
                self.state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .submitted_signals
                    .push((signal.fence, signal.value));
            }
            Ok(())
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.wait_fence_calls.fetch_add(1, Ordering::AcqRel);
            self.mock.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::AcqRel);
            self.mock.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            if !self.features.single_plane_swapchain {
                return Err(GpuError::Unsupported("swapchain"));
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if desc.image_count > st.max_images {
                return Err(GpuError::Unsupported("swapchain image count"));
            }
            let idx = st.next_sc_idx;
            st.next_sc_idx += 1;
            let images =
                self.create_sc_images(desc.width, desc.height, desc.format, desc.image_count);
            let info = SwapchainInfo {
                width: desc.width,
                height: desc.height,
                format: desc.format,
                image_count: desc.image_count,
                generation: 0,
            };
            st.swapchains.insert(
                idx,
                StubSwapchain {
                    info,
                    images,
                    next_idx: 0,
                    acquired: None,
                },
            );
            self.live_swapchains.fetch_add(1, Ordering::AcqRel);
            Ok(SwapchainId::new(idx, 0))
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(sc) = st.swapchains.remove(&swapchain.index()) {
                for img in sc.images {
                    self.mock.destroy_texture(img);
                }
                self.live_swapchains.fetch_sub(1, Ordering::AcqRel);
                self.destroy_swapchain_calls.fetch_add(1, Ordering::AcqRel);
            }
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.swapchains
                .get(&swapchain.index())
                .map(|s| s.info)
                .ok_or(GpuError::InvalidHandle)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.acquire_calls.fetch_add(1, Ordering::AcqRel);
            if self.next_acquire_out_of_date.swap(false, Ordering::AcqRel) {
                return Err(GpuError::OutOfDate);
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sc = st
                .swapchains
                .get_mut(&swapchain.index())
                .ok_or(GpuError::InvalidHandle)?;
            if sc.info.is_empty() {
                return Err(GpuError::OutOfDate);
            }
            if sc.acquired.is_some() {
                return Err(GpuError::InvalidArgument("an image is still acquired"));
            }
            let idx = sc.next_idx % sc.info.image_count;
            sc.next_idx = sc.next_idx.wrapping_add(1);
            sc.acquired = Some(idx);
            Ok(AcquiredImage {
                index: idx,
                texture: sc.images[idx as usize],
                suboptimal: false,
            })
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.present_calls.fetch_add(1, Ordering::AcqRel);
            if self.next_present_error.swap(false, Ordering::AcqRel) {
                // Intentionally leave `sc.acquired` set to simulate a host that did not release.
                return Err(GpuError::OutOfMemory);
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sc = st
                .swapchains
                .get_mut(&swapchain.index())
                .ok_or(GpuError::InvalidHandle)?;
            if sc.acquired != Some(image.index) {
                return Err(GpuError::InvalidArgument("image is not currently acquired"));
            }
            sc.acquired = None;
            Ok(PresentResult {
                out_of_date: self.next_present_out_of_date.swap(false, Ordering::AcqRel),
                suboptimal: self.next_present_suboptimal.swap(false, Ordering::AcqRel),
            })
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.resize_calls.fetch_add(1, Ordering::AcqRel);
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sc = st
                .swapchains
                .get_mut(&swapchain.index())
                .ok_or(GpuError::InvalidHandle)?;
            if width == 0 || height == 0 {
                sc.info.width = 0;
                sc.info.height = 0;
                return Ok(sc.info);
            }
            let old_imgs = std::mem::take(&mut sc.images);
            for img in old_imgs {
                self.mock.destroy_texture(img);
            }
            sc.images = self.create_sc_images(width, height, sc.info.format, sc.info.image_count);
            sc.info.width = width;
            sc.info.height = height;
            sc.info.generation = sc.info.generation.wrapping_add(1);
            sc.acquired = None;
            Ok(sc.info)
        }
        fn create_query_heap(
            &self,
            desc: &gantry_host_api::query::QueryHeapDesc,
        ) -> GpuResult<QueryHeapId> {
            self.create_query_heap_calls.fetch_add(1, Ordering::AcqRel);
            if self.fail_create_query_heap.load(Ordering::Acquire) {
                return Err(GpuError::OutOfMemory);
            }
            if desc.kind == QueryKind::Timestamp && !self.features.timestamps {
                return Err(GpuError::Unsupported("timestamps"));
            }
            if desc.count == 0 {
                return Err(GpuError::InvalidArgument("empty query heap"));
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let idx = st.next_qh_idx;
            st.next_qh_idx += 1;
            st.query_heaps.insert(idx, *desc);
            self.live_query_heaps.fetch_add(1, Ordering::AcqRel);
            Ok(QueryHeapId::new(idx, 0))
        }
        fn destroy_query_heap(&self, heap: QueryHeapId) {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.query_heaps.remove(&heap.index()).is_some() {
                self.live_query_heaps.fetch_sub(1, Ordering::AcqRel);
            }
        }
        fn reset_queries(&self, list: CommandListId, range: QueryRange) -> GpuResult<()> {
            self.reset_queries_calls.fetch_add(1, Ordering::AcqRel);
            if !self.features.timestamps {
                return Err(GpuError::Unsupported("queries"));
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if *st.in_render_pass.get(&list).unwrap_or(&false) {
                return Err(GpuError::InvalidArgument(
                    "query reset inside a render pass",
                ));
            }
            let desc = *st
                .query_heaps
                .get(&range.heap.index())
                .ok_or(GpuError::InvalidHandle)?;
            if range.end() > desc.count {
                return Err(GpuError::OutOfRange);
            }
            st.recorded_query_ops.push(RecordedQueryOp::Reset {
                heap: range.heap,
                first: range.first,
                count: range.count,
            });
            Ok(())
        }
        fn write_timestamp(
            &self,
            _list: CommandListId,
            heap: QueryHeapId,
            index: u32,
        ) -> GpuResult<()> {
            self.write_timestamp_calls.fetch_add(1, Ordering::AcqRel);
            if !self.features.timestamps {
                return Err(GpuError::Unsupported("timestamps"));
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let desc = *st
                .query_heaps
                .get(&heap.index())
                .ok_or(GpuError::InvalidHandle)?;
            if desc.kind != QueryKind::Timestamp {
                return Err(GpuError::InvalidArgument(
                    "query heap is not a timestamp heap",
                ));
            }
            if index >= desc.count {
                return Err(GpuError::OutOfRange);
            }
            st.recorded_query_ops
                .push(RecordedQueryOp::WriteTimestamp { heap, index });
            Ok(())
        }
        fn resolve_queries(
            &self,
            list: CommandListId,
            range: QueryRange,
            destination: GpuAddress,
        ) -> GpuResult<()> {
            self.resolve_queries_calls.fetch_add(1, Ordering::AcqRel);
            if !self.features.timestamps {
                return Err(GpuError::Unsupported("queries"));
            }
            if destination % QueryRange::RESULT_BYTES != 0 {
                return Err(GpuError::InvalidArgument(
                    "query resolve destination alignment",
                ));
            }
            let (target_buf, target_offset, pair) = {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if *st.in_render_pass.get(&list).unwrap_or(&false) {
                    return Err(GpuError::InvalidArgument(
                        "query resolve inside a render pass",
                    ));
                }
                let desc = *st
                    .query_heaps
                    .get(&range.heap.index())
                    .ok_or(GpuError::InvalidHandle)?;
                if range.end() > desc.count {
                    return Err(GpuError::OutOfRange);
                }
                let found = st.buffers.iter().find_map(|(&id, &(base, size))| {
                    if destination >= base && destination + range.resolved_bytes() <= base + size {
                        Some((id, destination - base))
                    } else {
                        None
                    }
                });
                let (buf_id, offset) =
                    found.ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
                st.recorded_query_ops.push(RecordedQueryOp::Resolve {
                    heap: range.heap,
                    first: range.first,
                    count: range.count,
                    destination,
                });
                let pair = st.pending_timestamp_pairs.pop_front();
                (buf_id, offset, pair)
            };
            if let Some((t0, t1)) = pair {
                let mut bytes = [0u8; 16];
                bytes[0..8].copy_from_slice(&t0.to_le_bytes());
                bytes[8..16].copy_from_slice(&t1.to_le_bytes());
                let mut mapped = self.mock.map_buffer(target_buf, target_offset, 16)?;
                let write_res = mapped.write(0, &bytes);
                self.mock.unmap_buffer(mapped);
                write_res?;
            }
            Ok(())
        }
        fn create_tile_pool(
            &self,
            desc: &gantry_host_api::sparse::TilePoolDesc,
        ) -> GpuResult<TilePoolId> {
            self.mock.create_tile_pool(desc)
        }
    }

    fn make_src_tex(
        host: &Arc<StubSwapchainHost>,
        w: u32,
        h: u32,
        fmt: Format,
        sampled: bool,
    ) -> TextureId {
        host.create_texture(
            &TextureDesc::texture_2d(
                w,
                h,
                fmt,
                TextureUsage {
                    sampled,
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Common),
        )
        .expect("create src texture")
    }

    #[test]
    fn letterbox_viewport_aspect_ratios_and_zero_dims() {
        assert_eq!(compute_letterbox_viewport(0, 1080, 1920, 1080), None);
        assert_eq!(compute_letterbox_viewport(1920, 0, 1920, 1080), None);
        assert_eq!(compute_letterbox_viewport(1920, 1080, 0, 1080), None);
        assert_eq!(compute_letterbox_viewport(1920, 1080, 1920, 0), None);

        // 4K -> 1440p exact 16:9 fit.
        let vp = compute_letterbox_viewport(3840, 2160, 2560, 1440).unwrap();
        assert!((vp.x - 0.0).abs() < 1e-3);
        assert!((vp.y - 0.0).abs() < 1e-3);
        assert!((vp.width - 2560.0).abs() < 1e-3);
        assert!((vp.height - 1440.0).abs() < 1e-3);

        // 4K (16:9) -> ultrawide 3440x1440 (pillarbox left & right).
        let vp = compute_letterbox_viewport(3840, 2160, 3440, 1440).unwrap();
        assert!((vp.y - 0.0).abs() < 1e-3);
        assert!((vp.height - 1440.0).abs() < 1e-3);
        assert!((vp.width - 2560.0).abs() < 1.0);
        assert!((vp.x - 440.0).abs() < 1.0);

        // 4K (16:9) -> 4:3 1024x768 (letterbox top & bottom).
        let vp = compute_letterbox_viewport(3840, 2160, 1024, 768).unwrap();
        assert!((vp.x - 0.0).abs() < 1e-3);
        assert!((vp.width - 1024.0).abs() < 1e-3);
        assert!((vp.height - 576.0).abs() < 1e-2);
        assert!((vp.y - 96.0).abs() < 1e-2);

        // 16:9 -> tall 900x1600 (letterbox top & bottom).
        let vp = compute_letterbox_viewport(1920, 1080, 900, 1600).unwrap();
        assert!((vp.x - 0.0).abs() < 1e-3);
        assert!((vp.width - 900.0).abs() < 1e-3);
        assert!((vp.height - 506.25).abs() < 1e-2);
        assert!((vp.y - 546.875).abs() < 1e-2);
    }

    #[test]
    fn fails_closed_without_single_plane_swapchain_feature() {
        let host = StubSwapchainHost::new(false);
        let res = NativeSwapchainPresenter::new(
            host,
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        );
        assert!(matches!(
            res,
            Err(GpuError::Unsupported("single_plane_swapchain"))
        ));
    }

    #[test]
    fn zero_readback_direct_copy_and_blit_and_clean_drop() {
        let host = StubSwapchainHost::new(true);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let presenter = NativeSwapchainPresenter::new(
            host_dyn,
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Mailbox,
        )
        .expect("create presenter");

        // 1:1 matching extent + format -> direct copy fast path.
        let src_exact = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
        let res = presenter
            .present_texture(
                src_exact,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("direct copy present");
        assert!(!res.out_of_date);
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

        // Scaled / format-converted 4K RGBA8 -> 720p BGRA8 -> fullscreen blit shader path.
        let src_4k = make_src_tex(&host, 3840, 2160, Format::R8G8B8A8Unorm, true);
        for _ in 0..3 {
            let res = presenter
                .present_texture(
                    src_4k,
                    3840,
                    2160,
                    Format::R8G8B8A8Unorm,
                    ResourceState::Common,
                )
                .expect("blit present");
            assert!(!res.out_of_date);
        }
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 3);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

        // Non-sampled RT-only texture at different resolution -> GPU staging copy + blit draw.
        let src_rt_only = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, false);
        let res = presenter
            .present_texture(
                src_rt_only,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::RenderTarget,
            )
            .expect("staging blit present");
        assert!(!res.out_of_date);
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 4);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);

        host.destroy_texture(src_exact);
        host.destroy_texture(src_4k);
        host.destroy_texture(src_rt_only);
        drop(presenter);

        // Zero leaked host handles after Drop.
        assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
        assert_eq!(host.live_cmd_lists.load(Ordering::Acquire), 0);
        assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
        assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
        assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.destroy_swapchain_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn resize_and_out_of_date_recovery_and_minimize() {
        let host = StubSwapchainHost::new(true);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");
        let src = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);

        // Explicit resize before next present.
        presenter.request_resize(2560, 1440);
        let res = presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("present after resize");
        assert!(!res.out_of_date);
        assert_eq!(presenter.info().width, 2560);
        assert_eq!(presenter.info().height, 1440);
        assert_eq!(presenter.info().generation, 1);

        // Minimize (0x0) returns out_of_date without acquiring or stalling.
        let acq_before = host.acquire_calls.load(Ordering::Acquire);
        presenter.request_resize(0, 0);
        let res = presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("present while minimized");
        assert!(res.out_of_date);
        assert_eq!(host.acquire_calls.load(Ordering::Acquire), acq_before);

        // Restore from minimize.
        presenter.request_resize(1920, 1080);
        let res = presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("present after restore");
        assert!(!res.out_of_date);
        assert_eq!(presenter.info().width, 1920);
        assert_eq!(presenter.info().height, 1080);

        // OutOfDate on acquire recovers transparently in one retry.
        host.next_acquire_out_of_date.store(true, Ordering::Release);
        let res = presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("out_of_date recovery");
        assert!(!res.out_of_date);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);

        // Suboptimal on present schedules resize on the next frame.
        let resizes_before = host.resize_calls.load(Ordering::Acquire);
        host.next_present_suboptimal.store(true, Ordering::Release);
        let res = presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("suboptimal present");
        assert!(res.suboptimal);
        presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("present after suboptimal");
        assert!(host.resize_calls.load(Ordering::Acquire) > resizes_before);

        host.destroy_texture(src);
        drop(presenter);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    }

    #[test]
    fn blit_spirv_matches_gantry_root_and_descriptor_abi() {
        let vs = blit_vertex_spirv();
        let fs = blit_fragment_spirv();

        // Verify SPIR-V magic/version and structural invariants matching Gantry's `Module::scan`.
        for (name, words, expected_model) in [
            ("vs", &vs, EXEC_MODEL_VERTEX),
            ("fs", &fs, EXEC_MODEL_FRAGMENT),
        ] {
            assert!(words.len() >= 5, "{name} too short");
            assert_eq!(words[0], SPIRV_MAGIC, "{name} magic");
            assert!(
                words[1] <= SPIRV_VERSION_1_6 && (words[1] & 0xFF00_00FF) == 0,
                "{name} version"
            );

            let mut at = 5usize;
            let mut found_entry = false;
            let mut push_blocks: Vec<u32> = Vec::new();
            let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
            let mut sets: HashMap<u32, u32> = HashMap::new();
            let mut bindings: HashMap<u32, u32> = HashMap::new();
            let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut u32_ty = None;
            let mut uvec2_ty = None;
            let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
            let mut vars: Vec<(u32, u32, u32)> = Vec::new();
            let mut blocks: Vec<u32> = Vec::new();

            while at < words.len() {
                let count = (words[at] >> 16) as usize;
                let op = words[at] & 0xFFFF;
                assert!(
                    count > 0 && at + count <= words.len(),
                    "{name} truncated op"
                );
                let ops = &words[at + 1..at + count];
                match op {
                    OP_ENTRY_POINT => {
                        if ops[0] == expected_model {
                            found_entry = true;
                        }
                    }
                    OP_DECORATE => match ops[1] {
                        DEC_BLOCK => blocks.push(ops[0]),
                        DEC_DESCRIPTOR_SET => {
                            sets.insert(ops[0], ops[2]);
                        }
                        DEC_BINDING => {
                            bindings.insert(ops[0], ops[2]);
                        }
                        _ => {}
                    },
                    OP_MEMBER_DECORATE => {
                        if ops[2] == DEC_OFFSET {
                            offsets.insert((ops[0], ops[1]), ops[3]);
                        }
                    }
                    OP_TYPE_INT => {
                        if ops[1] == 32 && ops[2] == 0 {
                            u32_ty = Some(ops[0]);
                        }
                    }
                    OP_TYPE_VECTOR => {
                        if Some(ops[1]) == u32_ty && ops[2] == 2 {
                            uvec2_ty = Some(ops[0]);
                        }
                    }
                    OP_TYPE_STRUCT => {
                        structs.insert(ops[0], ops[1..].to_vec());
                    }
                    OP_TYPE_POINTER => {
                        pointers.insert(ops[0], (ops[1], ops[2]));
                    }
                    OP_VARIABLE => {
                        vars.push((ops[1], ops[0], ops[2]));
                        if ops[2] == SC_PUSH_CONSTANT {
                            push_blocks.push(ops[0]);
                        }
                    }
                    _ => {}
                }
                at += count;
            }
            assert!(
                found_entry,
                "{name} missing entry point for model {expected_model}"
            );
            assert_eq!(
                push_blocks.len(),
                1,
                "{name} must have exactly one PushConstant block"
            );
            let (_, block_ty) = pointers[&push_blocks[0]];
            assert!(
                blocks.contains(&block_ty),
                "{name} push struct must be decorated Block"
            );
            let members = &structs[&block_ty];
            assert_eq!(
                members.len(),
                2,
                "{name} push block must have 2 uvec2 members"
            );
            assert_eq!(Some(members[0]), uvec2_ty, "{name} member 0 must be uvec2");
            assert_eq!(Some(members[1]), uvec2_ty, "{name} member 1 must be uvec2");
            assert_eq!(
                offsets.get(&(block_ty, 0)),
                Some(&0),
                "{name} member 0 offset 0"
            );
            assert_eq!(
                offsets.get(&(block_ty, 1)),
                Some(&8),
                "{name} member 1 offset 8"
            );

            if expected_model == EXEC_MODEL_FRAGMENT {
                let mut pairs: Vec<(u32, u32)> = sets
                    .iter()
                    .map(|(&var_id, &set)| (set, bindings[&var_id]))
                    .collect();
                pairs.sort_unstable();
                assert_eq!(
                    pairs,
                    vec![(0, 0), (0, 1)],
                    "fragment must bind set 0 bindings 0 & 1"
                );
            } else {
                assert!(
                    sets.is_empty() && bindings.is_empty(),
                    "vertex must have no descriptor bindings"
                );
            }
        }
    }

    #[test]
    fn frame_sink_and_queue_present_with_native_presenter_zero_readback_and_opt_in_dump() {
        use crate::com::ComImpl;
        use crate::device::{DeviceOrigin, create_device_with_callbacks_and_origin};
        use crate::dxgi::{DXGI_SWAP_CHAIN_DESC1, FrameSink, create_dxgi_factory4};
        use crate::queue::CommandQueueState;
        use crate::resource::{ResourceHandle, UploadTracker, new_resource};
        use crate::types::{
            D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let host = StubSwapchainHost::new(true);
        let host_dyn: Arc<dyn HostGpu> = host.clone();
        let presenter = Arc::new(
            NativeSwapchainPresenter::new(
                Arc::clone(&host_dyn),
                SurfaceTarget::win32(0x1000, 0x2000),
                1280,
                720,
                PresentMode::Fifo,
            )
            .expect("create presenter"),
        );

        let sink = Arc::new(FrameSink::new());
        sink.set_native_presenter(Some(Arc::clone(&presenter)));

        // 1) CommandQueueState::present_resource with needs_readback() == false -> 0 map_buffer/wait_fence.
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host_dyn),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Windows,
        );
        let mut q_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let q_desc = D3D12_COMMAND_QUEUE_DESC::default();
        let hr = unsafe {
            ((*dev.vtbl).create_command_queue)(
                dev.as_void_ptr(),
                &q_desc,
                &crate::com::IID_ID3D12COMMAND_QUEUE,
                &mut q_ptr,
            )
        };
        assert_eq!(hr, crate::com::S_OK);
        let queue = unsafe {
            crate::com::ComPtr::<crate::queue::ID3D12CommandQueue>::from_raw_owned(
                q_ptr.cast::<crate::queue::ID3D12CommandQueue>(),
            )
        };
        let queue_state: &CommandQueueState = &queue.state;
        queue_state.set_frame_sink(Some(Arc::clone(&sink)));

        let tex_id = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
        let tracker = Arc::new(UploadTracker::default());
        let res = new_resource(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                1920,
                1080,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
        );

        assert_eq!(queue_state.present_resource(&res), crate::com::S_OK);
        assert_eq!(host.present_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(sink.frame_count(), 1);
        assert!(sink.latest_frame().is_none());

        // 2) One-shot readback demand (FIRST_FRAME) runs alongside native present.
        let sink_dump = Arc::new(FrameSink::new());
        sink_dump.set_native_presenter(Some(Arc::clone(&presenter)));
        sink_dump.enable_first_frame_capture();
        queue_state.set_frame_sink(Some(Arc::clone(&sink_dump)));
        assert_eq!(queue_state.present_resource(&res), crate::com::S_OK);
        assert_eq!(host.present_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
        assert!(sink_dump.first_frame().is_some());

        // 3) IDXGISwapChain3::Present with needs_readback() == false -> native present, 0 readback.
        let factory = create_dxgi_factory4(Arc::clone(&host_dyn), Arc::clone(&sink), 0);
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            width: 1280,
            height: 720,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            buffer_count: 2,
            ..Default::default()
        };
        let mut sc_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*factory.vtbl).create_swap_chain_for_hwnd)(
                factory.as_void_ptr(),
                queue.as_void_ptr(),
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_ptr,
            )
        };
        assert_eq!(hr, crate::com::S_OK);
        let sc = unsafe {
            crate::com::ComPtr::<crate::dxgi::IDXGISwapChain3>::from_raw_owned(
                sc_ptr.cast::<crate::dxgi::IDXGISwapChain3>(),
            )
        };
        let maps_before = host.map_calls.load(Ordering::Acquire);
        let waits_before = host.wait_fence_calls.load(Ordering::Acquire);
        let presents_before = host.present_calls.load(Ordering::Acquire);
        let hr = unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) };
        assert_eq!(hr, crate::com::S_OK);
        assert_eq!(
            host.present_calls.load(Ordering::Acquire),
            presents_before + 1
        );
        assert_eq!(host.map_calls.load(Ordering::Acquire), maps_before);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), waits_before);

        // 4) IDXGISwapChain3::Present with opt-in FIRST_FRAME capture runs native present + readback.
        let sink_dump2 = Arc::new(FrameSink::new());
        sink_dump2.set_native_presenter(Some(Arc::clone(&presenter)));
        sink_dump2.enable_first_frame_capture();
        let factory_dump = create_dxgi_factory4(Arc::clone(&host_dyn), Arc::clone(&sink_dump2), 0);
        let mut sc_dump_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*factory_dump.vtbl).create_swap_chain_for_hwnd)(
                factory_dump.as_void_ptr(),
                queue.as_void_ptr(),
                std::ptr::null_mut(),
                &sc_desc,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut sc_dump_ptr,
            )
        };
        assert_eq!(hr, crate::com::S_OK);
        let sc_dump = unsafe {
            crate::com::ComPtr::<crate::dxgi::IDXGISwapChain3>::from_raw_owned(
                sc_dump_ptr.cast::<crate::dxgi::IDXGISwapChain3>(),
            )
        };
        let presents_before = host.present_calls.load(Ordering::Acquire);
        let hr = unsafe { ((*sc_dump.vtbl).present)(sc_dump.as_void_ptr(), 0, 0) };
        assert_eq!(hr, crate::com::S_OK);
        assert_eq!(
            host.present_calls.load(Ordering::Acquire),
            presents_before + 1
        );
        assert_eq!(host.map_calls.load(Ordering::Acquire), maps_before + 1);
        assert!(sink_dump2.first_frame().is_some());

        let _ = <crate::queue::CommandQueueState as ComImpl>::IIDS;
        drop(sc_dump);
        drop(factory_dump);
        drop(sc);
        drop(factory);
        drop(res);
        drop(queue);
        drop(dev);
        drop(sink_dump2);
        drop(sink_dump);
        drop(sink);
        drop(presenter);
        assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
    }

    #[test]
    fn srgb_sources_use_linear_unorm_partner_on_blit_and_staging_paths() {
        let host = StubSwapchainHost::new(true);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");

        // 1) 1:1 B8G8R8A8UnormSrgb -> B8G8R8A8Unorm uses byte-preserving direct copy.
        let src_bgra_srgb_1to1 = make_src_tex(&host, 1280, 720, Format::B8G8R8A8UnormSrgb, true);
        let res = presenter
            .present_texture(
                src_bgra_srgb_1to1,
                1280,
                720,
                Format::B8G8R8A8UnormSrgb,
                ResourceState::Common,
            )
            .expect("1:1 bgra srgb present");
        assert!(!res.out_of_date);
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);

        // 2) Scaled sampled R8G8B8A8UnormSrgb creates a linear R8G8B8A8Unorm view.
        host.created_view_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        let src_rgba_srgb = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8UnormSrgb, true);
        presenter
            .present_texture(
                src_rgba_srgb,
                1920,
                1080,
                Format::R8G8B8A8UnormSrgb,
                ResourceState::Common,
            )
            .expect("sampled rgba srgb blit");
        let view_fmts = host
            .created_view_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert!(view_fmts.contains(&Format::R8G8B8A8Unorm));
        assert!(!view_fmts.contains(&Format::R8G8B8A8UnormSrgb));

        // 3) Sampled sRGB when host forbids sRGB->linear view reinterpretation falls back to a
        // linear UNORM staging texture copy.
        host.reject_srgb_reinterpret_view
            .store(true, Ordering::Release);
        let src_bgra_srgb_scaled = make_src_tex(&host, 2560, 1440, Format::B8G8R8A8UnormSrgb, true);
        host.created_texture_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        presenter
            .present_texture(
                src_bgra_srgb_scaled,
                2560,
                1440,
                Format::B8G8R8A8UnormSrgb,
                ResourceState::Common,
            )
            .expect("fallback staging bgra srgb blit");
        let tex_fmts = host
            .created_texture_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(tex_fmts, vec![Format::B8G8R8A8Unorm]);
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 2);

        // 4) Non-sampled RT-only R8G8B8A8UnormSrgb stages into R8G8B8A8Unorm.
        let src_rt_srgb = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8UnormSrgb, false);
        host.created_texture_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        presenter
            .present_texture(
                src_rt_srgb,
                1920,
                1080,
                Format::R8G8B8A8UnormSrgb,
                ResourceState::RenderTarget,
            )
            .expect("non-sampled srgb staging blit");
        let tex_fmts = host
            .created_texture_formats
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(tex_fmts, vec![Format::R8G8B8A8Unorm]);

        host.destroy_texture(src_bgra_srgb_1to1);
        host.destroy_texture(src_rgba_srgb);
        host.destroy_texture(src_bgra_srgb_scaled);
        host.destroy_texture(src_rt_srgb);
        drop(presenter);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    }

    #[test]
    fn failed_present_and_failed_eviction_recover_without_wedge_or_slot_collision() {
        let host = StubSwapchainHost::new(true);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");

        // Fill all MAX_CACHED_SRC_VIEWS slots with distinct textures.
        let mut sources = Vec::new();
        for _ in 0..(MAX_CACHED_SRC_VIEWS + 2) {
            sources.push(make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true));
        }
        for &src in &sources[..MAX_CACHED_SRC_VIEWS] {
            presenter
                .present_texture(
                    src,
                    1920,
                    1080,
                    Format::R8G8B8A8Unorm,
                    ResourceState::Common,
                )
                .expect("fill cache slot");
        }

        // Inject a failed create_texture_view during eviction; cache must stay intact with unique slots.
        host.fail_next_view_create.store(true, Ordering::Release);
        let err = presenter.present_texture(
            sources[MAX_CACHED_SRC_VIEWS],
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        );
        assert!(err.is_err());

        // Subsequent eviction + insert must succeed with all heap_slot values strictly unique.
        presenter
            .present_texture(
                sources[MAX_CACHED_SRC_VIEWS],
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("eviction retry succeeds");
        presenter
            .present_texture(
                sources[MAX_CACHED_SRC_VIEWS + 1],
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("second eviction succeeds");
        {
            let inner = presenter.inner.lock().unwrap_or_else(|p| p.into_inner());
            let blit = inner.blit.as_ref().expect("blit initialized");
            assert_eq!(blit.src_views.len(), MAX_CACHED_SRC_VIEWS);
            let mut slots: Vec<u32> = blit.src_views.iter().map(|e| e.heap_slot).collect();
            slots.sort_unstable();
            slots.dedup();
            assert_eq!(slots.len(), MAX_CACHED_SRC_VIEWS);
        }

        // Inject a failed host.present leaving the image acquired; next call must resize & recover.
        let resizes_before = host.resize_calls.load(Ordering::Acquire);
        host.next_present_error.store(true, Ordering::Release);
        let err = presenter.present_texture(
            sources[0],
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        );
        assert!(err.is_err());
        let res = presenter
            .present_texture(
                sources[0],
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("recover after failed present");
        assert!(!res.out_of_date);
        assert!(host.resize_calls.load(Ordering::Acquire) > resizes_before);

        for src in sources {
            host.destroy_texture(src);
        }
        drop(presenter);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    }

    #[test]
    fn blit_spirv_modules_pass_spirv_val_when_available() {
        let vs = blit_vertex_spirv();
        let fs = blit_fragment_spirv();
        assert_eq!(vs[0], SPIRV_MAGIC);
        assert_eq!(fs[0], SPIRV_MAGIC);
        assert_eq!(vs[1], SPIRV_VERSION_1_6);
        assert_eq!(fs[1], SPIRV_VERSION_1_6);

        let Ok(check) = Command::new("spirv-val").arg("--version").output() else {
            return;
        };
        if !check.status.success() {
            return;
        }

        let dir =
            std::env::temp_dir().join(format!("nyxia_native_present_spv_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        for (name, words) in [("blit.vert.spv", &vs), ("blit.frag.spv", &fs)] {
            let path = dir.join(name);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).expect("write spv");
            let out = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3"])
                .arg(&path)
                .output()
                .expect("run spirv-val");
            let _ = std::fs::remove_file(&path);
            assert!(
                out.status.success(),
                "{name} failed spirv-val:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn presenter_cmd_ring_is_retirement_gated_with_overflow_fallback() {
        let manual = StubSwapchainHost::new(true);
        *manual.manual_fences.lock().unwrap() = Some(HashMap::new());
        let host: Arc<dyn HostGpu> = Arc::clone(&manual) as Arc<dyn HostGpu>;
        let mut ring = PresenterCmdRing::new(&host).expect("create 3-slot presenter ring");
        assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 3);
        assert_eq!(manual.live_fences.load(Ordering::Acquire), 3);

        // Acquire and submit all 3 ring slots without completing their fences.
        let mut submitted_cmds = Vec::new();
        let mut submitted_fences = Vec::new();
        for i in 0..3 {
            let slot = ring.acquire(&host).expect("acquire ring slot");
            assert!(matches!(slot, AcquiredCmdSlot::Ring { index, .. } if index == i));
            submitted_cmds.push(slot.cmd_list());
            submitted_fences.push((slot.fence(), slot.signal_value()));
            ring.commit(slot);
        }

        // 4th acquire while all 3 fences are incomplete falls back to a fresh overflow slot.
        let overflow = ring.acquire(&host).expect("acquire overflow slot");
        assert!(matches!(overflow, AcquiredCmdSlot::Overflow { .. }));
        assert!(!submitted_cmds.contains(&overflow.cmd_list()));
        let ov_fence = (overflow.fence(), overflow.signal_value());
        ring.commit(overflow);
        assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 4);
        assert_eq!(ring.overflow.len(), 1);

        // Retiring slot 1 + overflow reuses slot 1 and reaps the overflow slot.
        {
            let mut mf = manual.manual_fences.lock().unwrap();
            let map = mf.as_mut().unwrap();
            map.insert(submitted_fences[1].0, submitted_fences[1].1);
            map.insert(ov_fence.0, ov_fence.1);
        }
        let reused = ring.acquire(&host).expect("reuse retired ring slot");
        assert!(matches!(reused, AcquiredCmdSlot::Ring { index: 1, .. }));
        assert_eq!(reused.cmd_list(), submitted_cmds[1]);
        assert_eq!(ring.overflow.len(), 0);
        assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 3);
        ring.commit(reused);

        ring.destroy_all(&host);
        assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 0);
        assert_eq!(manual.live_fences.load(Ordering::Acquire), 0);
    }

    #[test]
    fn timestamp_delta_to_ms_handles_normal_and_edge_cases() {
        // 1 GHz clock: 1_500_000 ticks = 1.5 ms.
        let ms = timestamp_delta_to_ms(1_000, 1_501_000, 1_000_000_000).unwrap();
        assert!((ms - 1.5).abs() < 1e-6);

        // Sub-millisecond delta at 1 GHz: 250_000 ticks = 0.25 ms.
        let ms = timestamp_delta_to_ms(0, 250_000, 1_000_000_000).unwrap();
        assert!((ms - 0.25).abs() < 1e-6);

        // 25 MHz GPU clock: 250_000 ticks = 10.0 ms.
        let ms = timestamp_delta_to_ms(500_000, 750_000, 25_000_000).unwrap();
        assert!((ms - 10.0).abs() < 1e-5);

        // Zero delta (instantaneous / coarse clock): valid 0.0 ms.
        assert_eq!(timestamp_delta_to_ms(42, 42, 1_000_000_000), Some(0.0));

        // Zero frequency -> None.
        assert_eq!(timestamp_delta_to_ms(100, 200, 0), None);

        // Reversed / wrapped ticks (t_end < t_start) -> None.
        assert_eq!(timestamp_delta_to_ms(200, 100, 1_000_000_000), None);
        assert_eq!(
            timestamp_delta_to_ms(u64::MAX - 10, 50, 1_000_000_000),
            None
        );

        // Large non-wrapped delta stays finite.
        let huge = timestamp_delta_to_ms(0, u64::MAX, 1_000_000_000).unwrap();
        assert!(huge.is_finite() && huge > 0.0);
    }

    #[test]
    fn timestamps_disabled_or_zero_frequency_makes_zero_query_calls() {
        for (ts_flag, freq) in [(false, 0), (false, 1_000_000_000), (true, 0)] {
            let host = StubSwapchainHost::with_timestamps(true, ts_flag, freq);
            let presenter = NativeSwapchainPresenter::new(
                host.clone(),
                SurfaceTarget::win32(0x1000, 0x2000),
                1280,
                720,
                PresentMode::Fifo,
            )
            .expect("create presenter");

            assert_eq!(presenter.last_gpu_frame_ms(), None);
            assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);

            // Direct copy path.
            let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
            presenter
                .present_texture(
                    src_copy,
                    1280,
                    720,
                    Format::B8G8R8A8Unorm,
                    ResourceState::Common,
                )
                .expect("direct copy present");

            // Fullscreen blit path.
            let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
            presenter
                .present_texture(
                    src_blit,
                    1920,
                    1080,
                    Format::R8G8B8A8Unorm,
                    ResourceState::Common,
                )
                .expect("blit present");

            assert_eq!(presenter.last_gpu_frame_ms(), None);
            assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
            assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);

            host.destroy_texture(src_copy);
            host.destroy_texture(src_blit);
            drop(presenter);
            assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
            assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn timestamp_allocation_failure_degrades_cleanly_without_leaks() {
        // 1) Query heap creation fails -> zero errors, zero buffer allocations, None.
        let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
        host.fail_create_query_heap.store(true, Ordering::Release);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("presenter degrades cleanly on query heap failure");
        assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
        let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("present succeeds");
        assert_eq!(presenter.last_gpu_frame_ms(), None);
        assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 0);
        host.destroy_texture(src);
        drop(presenter);

        // 2) Readback buffer creation fails -> query heap is destroyed immediately, None.
        let host2 = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
        host2.fail_create_buffer.store(true, Ordering::Release);
        let presenter2 = NativeSwapchainPresenter::new(
            host2.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("presenter degrades cleanly on readback buffer failure");
        assert_eq!(host2.create_query_heap_calls.load(Ordering::Acquire), 1);
        assert_eq!(host2.live_query_heaps.load(Ordering::Acquire), 0);
        assert_eq!(host2.live_buffers.load(Ordering::Acquire), 0);
        assert_eq!(presenter2.last_gpu_frame_ms(), None);
        drop(presenter2);
    }

    #[test]
    fn timestamps_enabled_records_both_paths_and_harvests_asynchronously_without_waits() {
        let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
        *host.manual_fences.lock().unwrap() = Some(HashMap::new());
        {
            let mut st = host.state.lock().unwrap();
            // Frame 0 (slot 0, direct copy): 2.5 ms.
            st.pending_timestamp_pairs
                .push_back((10_000_000, 12_500_000));
            // Frame 1 (slot 1, blit): reversed/wrapped -> must be ignored without corrupting sample.
            st.pending_timestamp_pairs.push_back((50_000, 10_000));
            // Frame 2 (slot 2, direct copy): 4.25 ms.
            st.pending_timestamp_pairs
                .push_back((20_000_000, 24_250_000));
        }

        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Mailbox,
        )
        .expect("create presenter with timestamps");
        assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 1);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 1);
        assert_eq!(presenter.last_gpu_frame_ms(), None);

        let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
        let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);

        // Frame 0 (slot 0, direct copy fast path): fence NOT signaled -> no map, still None.
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 0 direct copy");
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
        assert_eq!(presenter.last_gpu_frame_ms(), None);

        // Frame 1 (slot 1, fullscreen textured blit path): slot 0 still in flight -> no map yet.
        presenter
            .present_texture(
                src_blit,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 1 blit");
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 4);
        assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(presenter.last_gpu_frame_ms(), None);

        // Verify exact recorded query sequence and slot offsets for slots 0 & 1.
        {
            let st = host.state.lock().unwrap();
            assert_eq!(st.recorded_query_ops.len(), 8);
            match (
                st.recorded_query_ops[0],
                st.recorded_query_ops[1],
                st.recorded_query_ops[2],
                st.recorded_query_ops[3],
            ) {
                (
                    RecordedQueryOp::Reset {
                        heap: h0,
                        first: 0,
                        count: 2,
                    },
                    RecordedQueryOp::WriteTimestamp { heap: h1, index: 0 },
                    RecordedQueryOp::WriteTimestamp { heap: h2, index: 1 },
                    RecordedQueryOp::Resolve {
                        heap: h3,
                        first: 0,
                        count: 2,
                        destination: addr0,
                    },
                ) => {
                    assert_eq!(h0, h1);
                    assert_eq!(h0, h2);
                    assert_eq!(h0, h3);
                    assert_eq!(addr0 % 8, 0);
                    match (
                        st.recorded_query_ops[4],
                        st.recorded_query_ops[5],
                        st.recorded_query_ops[6],
                        st.recorded_query_ops[7],
                    ) {
                        (
                            RecordedQueryOp::Reset {
                                first: 2, count: 2, ..
                            },
                            RecordedQueryOp::WriteTimestamp { index: 2, .. },
                            RecordedQueryOp::WriteTimestamp { index: 3, .. },
                            RecordedQueryOp::Resolve {
                                first: 2,
                                count: 2,
                                destination: addr1,
                                ..
                            },
                        ) => {
                            assert_eq!(addr1, addr0 + 16);
                        }
                        other => panic!("unexpected slot 1 query ops: {other:?}"),
                    }
                }
                other => panic!("unexpected slot 0 query ops: {other:?}"),
            }
        }

        // Complete frame 0's fence (slot 0), leaving slot 1 in flight.
        let sig0 = host.state.lock().unwrap().submitted_signals[0];
        host.manual_fences
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .insert(sig0.0, sig0.1);

        // Frame 2 (slot 2): harvests retired slot 0 -> 2.5 ms, with zero synchronous waits.
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 2 direct copy");
        assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
        let ms = presenter.last_gpu_frame_ms().expect("slot 0 harvested");
        assert!((ms - 2.5).abs() < 1e-5, "expected 2.5 ms, got {ms}");

        // Frame 3 (overflow): re-submit slot 0 first so all 3 ring slots are in flight, then present
        // a 4th frame which must take overflow with zero query calls.
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 3 reuses slot 0");
        let resets_before_overflow = host.reset_queries_calls.load(Ordering::Acquire);
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 4 uses overflow slot");
        assert_eq!(
            host.reset_queries_calls.load(Ordering::Acquire),
            resets_before_overflow,
            "overflow slot must not emit timestamp queries"
        );

        // Complete slot 1 (which wrote reversed ticks) and slot 2 (4.25 ms):
        // harvesting oldest-to-newest ignores slot 1's invalid delta and publishes slot 2's 4.25 ms.
        let (sig1, sig2) = {
            let st = host.state.lock().unwrap();
            (st.submitted_signals[1], st.submitted_signals[2])
        };
        {
            let mut mf = host.manual_fences.lock().unwrap();
            let map = mf.as_mut().unwrap();
            map.insert(sig1.0, sig1.1);
        }
        presenter
            .present_texture(
                src_blit,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 5 harvests invalid slot 1");
        let preserved = presenter
            .last_gpu_frame_ms()
            .expect("invalid reversed delta must preserve prior valid sample");
        assert!(
            (preserved - 2.5).abs() < 1e-5,
            "expected preserved 2.5 ms, got {preserved}"
        );

        {
            let mut mf = host.manual_fences.lock().unwrap();
            let map = mf.as_mut().unwrap();
            map.insert(sig2.0, sig2.1);
        }
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 6 harvests slot 2");
        let updated = presenter.last_gpu_frame_ms().expect("slot 2 harvested");
        assert!(
            (updated - 4.25).abs() < 1e-5,
            "expected 4.25 ms, got {updated}"
        );
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

        host.destroy_texture(src_copy);
        host.destroy_texture(src_blit);
        drop(presenter);

        // Zero leaked host handles after Drop.
        assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
        assert_eq!(host.live_cmd_lists.load(Ordering::Acquire), 0);
        assert_eq!(host.live_fences.load(Ordering::Acquire), 0);
        assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
    }

    fn make_overlay_layer(
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        rgba: [u8; 4],
        generation: u64,
    ) -> NativeOverlayLayer {
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            pixels.extend_from_slice(&rgba);
        }
        NativeOverlayLayer {
            x,
            y,
            width,
            height,
            rgba8: Arc::from(pixels),
            generation,
        }
    }

    #[test]
    fn overlay_uploads_only_on_generation_change_and_direct_copy_uses_load_pass() {
        let host = StubSwapchainHost::new(true);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");
        assert!(presenter.overlay_compositor_ready());
        assert_eq!(
            host.recorded_blend_states.lock().unwrap().as_slice(),
            &[BlendState::alpha()]
        );

        let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);

        // Frame 0: no overlays -> pure direct-copy fast path (zero render pass, zero uploads).
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 0 no overlays");
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
        assert!(host.recorded_render_pass_loads.lock().unwrap().is_empty());

        // Frame 1: set 2 overlay layers (HUD + pill) -> uploads both, direct-copy transitions
        // CopyDest -> RenderTarget -> LoadOp::Load -> Present with 2 draws.
        host.recorded_barriers.lock().unwrap().clear();
        host.recorded_render_pass_loads.lock().unwrap().clear();
        host.recorded_viewports.lock().unwrap().clear();
        host.recorded_scissors.lock().unwrap().clear();

        let hud = make_overlay_layer(12, 12, 160, 40, [16, 185, 129, 200], 1);
        let pill = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 208], 10);
        presenter.set_overlay_layers(vec![hud.clone(), pill.clone()]);

        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 1 direct copy + 2 overlays");
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            host.recorded_render_pass_loads.lock().unwrap().as_slice(),
            &[LoadOp::Load]
        );
        {
            let barriers = host.recorded_barriers.lock().unwrap();
            assert!(
                barriers
                    .iter()
                    .any(|&(_, b, a)| b == ResourceState::CopyDest
                        && a == ResourceState::RenderTarget),
                "direct copy with overlays must transition swapchain CopyDest -> RenderTarget"
            );
            assert!(
                barriers
                    .iter()
                    .any(|&(_, b, a)| b == ResourceState::RenderTarget
                        && a == ResourceState::Present),
                "direct copy with overlays must transition swapchain RenderTarget -> Present"
            );
        }
        {
            let scissors = host.recorded_scissors.lock().unwrap();
            assert_eq!(
                scissors.as_slice(),
                &[
                    ScissorRect {
                        x: 12,
                        y: 12,
                        width: 160,
                        height: 40
                    },
                    ScissorRect {
                        x: 16,
                        y: 640,
                        width: 240,
                        height: 64
                    },
                ]
            );
        }

        // Frame 2: unchanged generations -> ZERO new map/copy_buffer_to_texture, still draws both.
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 2 unchanged generations");
        assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 2);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 4);

        // Frame 3: bump only slot 1's generation -> only 1 buffer-to-texture upload.
        let pill_gen11 = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 150], 11);
        presenter.set_overlay_layers(vec![hud.clone(), pill_gen11]);
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 3 single dirty layer");
        assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 3);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 6);

        // Frame 4: blit path (mismatched size) with 1 overlay -> draws guest + overlay in same Clear pass.
        host.recorded_render_pass_loads.lock().unwrap().clear();
        presenter.set_overlay_layers(vec![hud]);
        let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
        presenter
            .present_texture(
                src_blit,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 4 blit + overlay");
        // Slot 0 generation stayed 1 -> zero new uploads; 1 guest draw + 1 overlay draw = +2 draws.
        assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 3);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 8);
        assert_eq!(
            host.recorded_render_pass_loads.lock().unwrap().as_slice(),
            &[LoadOp::Clear]
        );

        // Frame 5: clear overlays -> direct copy returns to zero-renderpass fast path.
        host.recorded_render_pass_loads.lock().unwrap().clear();
        presenter.set_overlay_layers(Vec::new());
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("frame 5 overlays cleared");
        assert!(host.recorded_render_pass_loads.lock().unwrap().is_empty());
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 8);

        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
        host.destroy_texture(src_copy);
        host.destroy_texture(src_blit);
        drop(presenter);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
        assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
        assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
        assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
    }

    #[test]
    fn overlay_texture_growth_retires_via_fence_without_wait_idle_and_cleans_up_on_drop() {
        let host = StubSwapchainHost::new(true);
        *host.manual_fences.lock().unwrap() = Some(HashMap::new());
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");
        let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);

        // Frame 0: small HUD (160x40), fence kept unretired.
        presenter.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            160,
            40,
            [255, 255, 255, 220],
            1,
        )]);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("frame 0 small hud");
        let tex_after_small = host.live_textures.load(Ordering::Acquire);

        // Frame 1: grow HUD to Developer tier (360x320) while Frame 0 is still in flight ->
        // retires old texture without calling wait_idle()!
        presenter.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            360,
            320,
            [255, 255, 255, 220],
            2,
        )]);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("frame 1 grown hud");
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
        assert_eq!(
            host.live_textures.load(Ordering::Acquire),
            tex_after_small + 1,
            "old overlay texture must remain live while frame 0 fence is in flight"
        );

        // Frame 2: shrink back to Minimal (160x40) -> grow-only reuses 360x320 texture, zero new tex!
        presenter.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            160,
            40,
            [255, 255, 255, 220],
            3,
        )]);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("frame 2 shrunk hud reuses grow-only texture");
        assert_eq!(
            host.live_textures.load(Ordering::Acquire),
            tex_after_small + 1
        );

        // Complete frame 0's fence -> next present reaps retired old overlay texture with zero wait_idle.
        let sig0 = host.state.lock().unwrap().submitted_signals[0];
        host.manual_fences
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .insert(sig0.0, sig0.1);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("frame 3 reaps retired overlay texture");
        assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.live_textures.load(Ordering::Acquire), tex_after_small);

        host.destroy_texture(src);
        drop(presenter);
        assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host.live_views.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
        assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
        assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
        assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
    }

    #[test]
    fn overlay_fails_closed_on_pipeline_or_upload_error_without_failing_present() {
        // 1) Pipeline creation failure at presenter init -> presenter succeeds, ready == false,
        //    present succeeds cleanly with zero overlay draws and zero leaks.
        let host = StubSwapchainHost::new(true);
        host.fail_create_graphics_pipeline
            .store(true, Ordering::Release);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("presenter succeeds even when overlay pipeline fails");
        assert!(!presenter.overlay_compositor_ready());
        assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
        assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
        assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);

        let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
        presenter.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            120,
            32,
            [255, 0, 0, 255],
            1,
        )]);
        presenter
            .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
            .expect("guest present succeeds with overlay skipped");
        assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
        host.destroy_texture(src);
        drop(presenter);

        // 2) Upload buffer creation failure -> clears overlay_compositor_ready, skips overlay,
        //    guest present still succeeds.
        let host2 = StubSwapchainHost::new(true);
        let presenter2 = NativeSwapchainPresenter::new(
            host2.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter2");
        assert!(presenter2.overlay_compositor_ready());
        host2.fail_create_buffer.store(true, Ordering::Release);
        let src2 = make_src_tex(&host2, 1280, 720, Format::B8G8R8A8Unorm, true);
        presenter2.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            120,
            32,
            [255, 0, 0, 255],
            1,
        )]);
        presenter2
            .present_texture(
                src2,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("guest present succeeds despite overlay buffer allocation error");
        assert!(!presenter2.overlay_compositor_ready());
        assert_eq!(host2.copy_texture_calls.load(Ordering::Acquire), 1);
        assert_eq!(host2.draw_calls.load(Ordering::Acquire), 0);
        host2.destroy_texture(src2);
        drop(presenter2);
        assert_eq!(host2.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host2.live_views.load(Ordering::Acquire), 0);
        assert_eq!(host2.live_buffers.load(Ordering::Acquire), 0);

        // 3) copy_buffer_to_texture recording error -> resets cmd list, clears ready flag, retries
        //    guest direct copy cleanly without failing present_texture.
        let host3 = StubSwapchainHost::new(true);
        let presenter3 = NativeSwapchainPresenter::new(
            host3.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter3");
        assert!(presenter3.overlay_compositor_ready());
        host3
            .fail_copy_buffer_to_texture
            .store(true, Ordering::Release);
        let src3 = make_src_tex(&host3, 1280, 720, Format::B8G8R8A8Unorm, true);
        presenter3.set_overlay_layers(vec![make_overlay_layer(
            12,
            12,
            120,
            32,
            [0, 255, 0, 255],
            1,
        )]);
        presenter3
            .present_texture(
                src3,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("guest present retries cleanly without overlays on copy error");
        assert!(!presenter3.overlay_compositor_ready());
        assert_eq!(host3.draw_calls.load(Ordering::Acquire), 0);
        host3.destroy_texture(src3);
        drop(presenter3);
        assert_eq!(host3.live_textures.load(Ordering::Acquire), 0);
        assert_eq!(host3.live_views.load(Ordering::Acquire), 0);
        assert_eq!(host3.live_buffers.load(Ordering::Acquire), 0);
    }

    #[test]
    fn vk_overlay_compositor_blends_straight_alpha_with_zero_validation_errors() {
        use gantry_host::context::{Context, validation_errors};
        use gantry_host::vkhost::VkHost;

        let Ok(ctx) = Context::new(true, None, None) else {
            return;
        };
        let Ok(vk_host) = VkHost::new(ctx) else {
            return;
        };
        let host: Arc<dyn HostGpu> = Arc::new(vk_host);
        let val_before = validation_errors();

        let dst_w = 64u32;
        let dst_h = 64u32;
        let mut overlay = OverlayCompositorState::try_new(&host, Format::B8G8R8A8Unorm)
            .expect("create live Vulkan overlay compositor");

        // Destination BGRA8 target cleared to opaque blue (B=200, G=100, R=40, A=255).
        let dst_tex = host
            .create_texture(
                &TextureDesc::texture_2d(
                    dst_w,
                    dst_h,
                    Format::B8G8R8A8Unorm,
                    TextureUsage {
                        render_target: true,
                        copy_source: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Undefined),
            )
            .expect("create dst tex");
        let dst_view = host
            .create_texture_view(&TextureViewDesc::level_zero(dst_tex, Format::B8G8R8A8Unorm))
            .expect("create dst view");

        // Grow-only RGBA8 overlay texture (32x32) with a 16x16 active subrect uploaded at (0,0).
        let ov_tex = host
            .create_texture(
                &TextureDesc::texture_2d(
                    32,
                    32,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        sampled: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Undefined),
            )
            .expect("create ov tex");
        let ov_view = host
            .create_texture_view(&TextureViewDesc::level_zero(ov_tex, Format::R8G8B8A8Unorm))
            .expect("create ov view");
        let heap_slot = overlay.alloc_srv_slot(&host).expect("alloc srv slot");
        host.write_descriptors(overlay.srv_heap, heap_slot, &[Descriptor::Texture(ov_view)])
            .expect("write ov srv");
        host.descriptors_written(DescriptorRange {
            heap: overlay.srv_heap,
            first: heap_slot,
            count: 1,
        });

        // Straight-alpha RGBA8 overlay: R=240, G=20, B=0, A=128 (~50% red).
        let layer_w = 16u32;
        let layer_h = 16u32;
        let layer_bytes = (layer_w * layer_h * 4) as u64;
        let upload_buf = host
            .create_buffer(
                &BufferDesc::new(
                    layer_bytes,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create upload buf");
        {
            let mut pixels = Vec::with_capacity(layer_bytes as usize);
            for _ in 0..(layer_w * layer_h) {
                pixels.extend_from_slice(&[240, 20, 0, 128]);
            }
            let mut mapped = host
                .map_buffer(upload_buf, 0, layer_bytes)
                .expect("map upload");
            mapped.write(0, &pixels).expect("write upload");
            host.unmap_buffer(mapped);
        }

        let rb_bytes = (dst_w * dst_h * 4) as u64;
        let rb_buf = host
            .create_buffer(
                &BufferDesc::new(
                    rb_bytes,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Readback),
            )
            .expect("create readback buf");

        let cmd = host
            .create_command_list(CommandListKind::Graphics)
            .expect("create cmd");
        let fence = host.create_fence(0).expect("create fence");
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let (vp, sc) = compute_overlay_draw_rects(8, 8, layer_w, layer_h, 32, 32, dst_w, dst_h)
            .expect("overlay rects");

        host.begin_command_list(cmd).expect("begin");
        host.barriers(
            cmd,
            &[
                Barrier::texture(
                    dst_tex,
                    whole,
                    ResourceState::Undefined,
                    ResourceState::RenderTarget,
                ),
                Barrier::texture(
                    ov_tex,
                    whole,
                    ResourceState::Undefined,
                    ResourceState::CopyDest,
                ),
            ],
        )
        .expect("pre barriers");
        host.copy_buffer_to_texture(
            cmd,
            &BufferTextureCopy {
                buffer: upload_buf,
                buffer_offset: 0,
                row_pitch: layer_w * 4,
                slice_pitch: layer_w * layer_h * 4,
                texture: TextureSubresource::whole(ov_tex, TextureAspect::Color),
                extent: Extent3::texture_2d(layer_w, layer_h),
            },
        )
        .expect("upload ov");
        host.barriers(
            cmd,
            &[Barrier::texture(
                ov_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            )],
        )
        .expect("ov shader barrier");

        // Pass 1: clear dst to opaque (R=40/255, G=100/255, B=200/255, A=1).
        let clear_colors = [ColorAttachment::clear(
            dst_view,
            [40.0 / 255.0, 100.0 / 255.0, 200.0 / 255.0, 1.0],
        )];
        host.begin_render_pass(
            cmd,
            &RenderPassDesc {
                colors: &clear_colors,
                depth: None,
                area: None,
            },
        )
        .expect("begin clear");
        host.end_render_pass(cmd).expect("end clear");

        // Pass 2: LoadOp::Load + straight-alpha overlay draw at (8..24, 8..24).
        let load_colors = [ColorAttachment::load(dst_view)];
        host.begin_render_pass(
            cmd,
            &RenderPassDesc {
                colors: &load_colors,
                depth: None,
                area: None,
            },
        )
        .expect("begin overlay load pass");
        host.bind_graphics_pipeline(cmd, overlay.pipeline)
            .expect("bind ov");
        let srv_ranges = [DescriptorRange {
            heap: overlay.srv_heap,
            first: heap_slot,
            count: 1,
        }];
        host.set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))
            .expect("set ov table");
        host.set_viewports(cmd, &[vp]).expect("set vp");
        host.set_scissors(cmd, &[sc]).expect("set sc");
        host.draw(cmd, DrawArgs::new(3)).expect("draw ov");
        host.end_render_pass(cmd).expect("end ov pass");

        host.barriers(
            cmd,
            &[Barrier::texture(
                dst_tex,
                whole,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            )],
        )
        .expect("to copy src");
        host.copy_texture_to_buffer(
            cmd,
            &BufferTextureCopy {
                buffer: rb_buf,
                buffer_offset: 0,
                row_pitch: dst_w * 4,
                slice_pitch: dst_w * dst_h * 4,
                texture: TextureSubresource::whole(dst_tex, TextureAspect::Color),
                extent: Extent3::texture_2d(dst_w, dst_h),
            },
        )
        .expect("readback copy");
        host.end_command_list(cmd).expect("end");
        host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, 1))
            .expect("submit");
        host.wait_fence(fence, 1, Some(5_000_000_000))
            .expect("wait fence");

        let mut out = vec![0u8; rb_bytes as usize];
        {
            let mut mapped = host.map_buffer(rb_buf, 0, rb_bytes).expect("map rb");
            mapped.read(0, &mut out).expect("read rb");
            host.unmap_buffer(mapped);
        }

        // BGRA8 pixel outside overlay (2, 2): untouched clear color [B=200, G=100, R=40].
        let off_idx = ((2 * dst_w + 2) * 4) as usize;
        assert!((out[off_idx] as i32 - 200).abs() <= 1);
        assert!((out[off_idx + 1] as i32 - 100).abs() <= 1);
        assert!((out[off_idx + 2] as i32 - 40).abs() <= 1);

        // BGRA8 pixel inside overlay (12, 12): straight-alpha blend with a = 128/255:
        // R ≈ 240*(128/255) + 40*(127/255) ≈ 140
        // G ≈  20*(128/255) + 100*(127/255) ≈ 60
        // B ≈   0*(128/255) + 200*(127/255) ≈ 100
        let in_idx = ((12 * dst_w + 12) * 4) as usize;
        assert!(
            (out[in_idx] as i32 - 100).abs() <= 2,
            "blended B expected ~100, got {}",
            out[in_idx]
        );
        assert!(
            (out[in_idx + 1] as i32 - 60).abs() <= 2,
            "blended G expected ~60, got {}",
            out[in_idx + 1]
        );
        assert!(
            (out[in_idx + 2] as i32 - 140).abs() <= 2,
            "blended R expected ~140, got {}",
            out[in_idx + 2]
        );

        let _ = host.wait_idle();
        host.destroy_fence(fence);
        host.destroy_command_list(cmd);
        host.destroy_buffer(rb_buf);
        host.destroy_buffer(upload_buf);
        host.destroy_texture_view(ov_view);
        host.destroy_texture(ov_tex);
        host.destroy_texture_view(dst_view);
        host.destroy_texture(dst_tex);
        overlay.destroy(&host);

        assert_eq!(
            validation_errors(),
            val_before,
            "live Vulkan overlay compositor produced validation errors"
        );
    }
}
