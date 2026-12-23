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

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DescriptorTable, DrawArgs, LoadOp, RenderPassDesc,
    ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureSubresource, Viewport,
};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    CullMode, DepthState, FillMode, FrontFace, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage, StaticSampler, TableRange,
};
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect, TextureDesc, TextureUsage,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{
    PresentMode, PresentResult, SurfaceTarget, SwapchainDesc, SwapchainInfo,
};
use gantry_host_api::{
    CommandListId, DescriptorHeapId, FenceId, GpuError, GpuResult, GraphicsPipelineId, HostGpu,
    RootSignatureId, SwapchainId, TextureId, TextureViewId,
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

    fn destroy_all(&mut self, host: &Arc<dyn HostGpu>) {
        for s in self.overflow.drain(..) {
            s.destroy(host);
        }
        for s in self.slots.drain(..) {
            s.destroy(host);
        }
    }
}

struct PresenterInner {
    swapchain: SwapchainId,
    info: SwapchainInfo,
    last_nonzero_extent: (u32, u32),
    cmd_ring: PresenterCmdRing,
    swapchain_views: Vec<(TextureId, TextureViewId)>,
    blit: Option<BlitPipelineState>,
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
    resize_pending: AtomicBool,
    pending_extent: AtomicU64,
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

        Ok(Self {
            host,
            inner: Mutex::new(PresenterInner {
                swapchain,
                info,
                last_nonzero_extent: (info.width.max(width), info.height.max(height)),
                cmd_ring,
                swapchain_views: Vec::new(),
                blit: None,
                needs_resize: false,
            }),
            resize_pending: AtomicBool::new(false),
            pending_extent: AtomicU64::new(0),
        })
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

        let acquired_slot = match inner.cmd_ring.acquire(&self.host) {
            Ok(slot) => slot,
            Err(err) => {
                inner.needs_resize = true;
                return Err(err);
            }
        };
        let cmd_list = acquired_slot.cmd_list();
        let fence = acquired_slot.fence();
        let signal_value = acquired_slot.signal_value();

        let record_result = if use_direct_copy {
            self.record_and_submit_direct_copy(
                cmd_list,
                fence,
                signal_value,
                src_tex,
                src_w,
                src_h,
                src_state,
                acquired.texture,
            )
        } else {
            self.record_and_submit_blit(
                &mut inner,
                cmd_list,
                fence,
                signal_value,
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
            )
        };

        if let Err(err) = record_result {
            inner.cmd_ring.abort(&self.host, acquired_slot);
            inner.needs_resize = true;
            return Err(err);
        }
        inner.cmd_ring.commit(acquired_slot);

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

    fn resize_locked(&self, inner: &mut PresenterInner, width: u32, height: u32) -> GpuResult<()> {
        let _ = self.host.wait_idle();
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

    #[allow(clippy::too_many_arguments)]
    fn record_and_submit_direct_copy(
        &self,
        cmd: CommandListId,
        fence: FenceId,
        signal_value: u64,
        src_tex: TextureId,
        width: u32,
        height: u32,
        src_state: ResourceState,
        dst_tex: TextureId,
    ) -> GpuResult<()> {
        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let mut pre = Vec::with_capacity(2);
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

        let restore_state = if src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            src_state
        };
        let mut post = Vec::with_capacity(2);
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

        let copy = TextureCopy {
            src: TextureSubresource::whole(src_tex, TextureAspect::Color),
            dst: TextureSubresource::whole(dst_tex, TextureAspect::Color),
            extent: gantry_host_api::command::Extent3::texture_2d(width, height),
        };

        self.host.begin_command_list(cmd)?;
        self.host.barriers(cmd, &pre)?;
        self.host.copy_texture(cmd, &copy)?;
        self.host.barriers(cmd, &post)?;
        self.host.end_command_list(cmd)?;
        self.host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence, signal_value))?;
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
    fn record_and_submit_blit(
        &self,
        inner: &mut PresenterInner,
        cmd: CommandListId,
        fence: FenceId,
        signal_value: u64,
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
    ) -> GpuResult<()> {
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

        let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        let restore_src = if src_state == ResourceState::Undefined {
            ResourceState::Common
        } else {
            src_state
        };

        self.host.begin_command_list(cmd)?;

        if let Some((st_tex, st_state)) = staging_info {
            let mut pre = Vec::with_capacity(3);
            if src_state != ResourceState::CopySource {
                pre.push(Barrier::texture(
                    src_tex,
                    whole,
                    src_state,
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
                dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            self.host.barriers(cmd, &pre)?;

            let copy = TextureCopy {
                src: TextureSubresource::whole(src_tex, TextureAspect::Color),
                dst: TextureSubresource::whole(st_tex, TextureAspect::Color),
                extent: gantry_host_api::command::Extent3::texture_2d(src_w, src_h),
            };
            self.host.copy_texture(cmd, &copy)?;

            let mut mid = Vec::with_capacity(2);
            mid.push(Barrier::texture(
                st_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ));
            if src_state != ResourceState::CopySource {
                mid.push(Barrier::texture(
                    src_tex,
                    whole,
                    ResourceState::CopySource,
                    restore_src,
                ));
            }
            self.host.barriers(cmd, &mid)?;
        } else {
            let mut pre = Vec::with_capacity(2);
            if src_state != ResourceState::ShaderResource {
                pre.push(Barrier::texture(
                    src_tex,
                    whole,
                    src_state,
                    ResourceState::ShaderResource,
                ));
            }
            pre.push(Barrier::texture(
                dst_tex,
                whole,
                ResourceState::Present,
                ResourceState::RenderTarget,
            ));
            self.host.barriers(cmd, &pre)?;
        }

        let colors = [ColorAttachment {
            view: dst_view,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear: BLACK_CLEAR,
        }];
        let pass = RenderPassDesc {
            colors: &colors,
            depth: None,
            area: None,
        };
        self.host.begin_render_pass(cmd, &pass)?;
        self.host.bind_graphics_pipeline(cmd, pipeline)?;
        let srv_ranges = [DescriptorRange {
            heap: srv_heap,
            first: srv_slot,
            count: 1,
        }];
        self.host
            .set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))?;
        self.host.set_viewports(cmd, &[viewport])?;
        self.host.set_scissors(cmd, &[scissor])?;
        self.host.draw(cmd, DrawArgs::new(3))?;
        self.host.end_render_pass(cmd)?;

        let mut post = Vec::with_capacity(2);
        if staging_info.is_none() && src_state != ResourceState::ShaderResource {
            post.push(Barrier::texture(
                src_tex,
                whole,
                ResourceState::ShaderResource,
                restore_src,
            ));
        }
        post.push(Barrier::texture(
            dst_tex,
            whole,
            ResourceState::RenderTarget,
            ResourceState::Present,
        ));
        self.host.barriers(cmd, &post)?;
        self.host.end_command_list(cmd)?;
        self.host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence, signal_value))?;

        if let Some(ref mut blit) = inner.blit {
            if let Some(ref mut st) = blit.staging {
                st.state = ResourceState::ShaderResource;
            }
        }
        Ok(())
    }
}

impl Drop for NativeSwapchainPresenter {
    fn drop(&mut self) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let _ = self.host.wait_idle();
        self.clear_swapchain_views(&mut inner);
        if let Some(blit) = inner.blit.take() {
            blit.destroy(&self.host);
        }
        inner.cmd_ring.destroy_all(&self.host);
        self.host.destroy_swapchain(inner.swapchain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::process::Command;
    use std::sync::atomic::AtomicU32;

    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::swapchain::AcquiredImage;
    use gantry_host_api::{BufferId, ComputePipelineId, FenceId, QueryHeapId, TilePoolId};

    /// Test stub wrapping [`MockHost`] with a working single-plane swapchain and call counters.
    struct StubSwapchainHost {
        mock: MockHost,
        features: Features,
        state: Mutex<StubState>,
        map_calls: AtomicU32,
        wait_fence_calls: AtomicU32,
        wait_idle_calls: AtomicU32,
        copy_texture_calls: AtomicU32,
        draw_calls: AtomicU32,
        acquire_calls: AtomicU32,
        present_calls: AtomicU32,
        resize_calls: AtomicU32,
        destroy_swapchain_calls: AtomicU32,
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
        reject_srgb_reinterpret_view: AtomicBool,
        created_view_formats: Mutex<Vec<Format>>,
        created_texture_formats: Mutex<Vec<Format>>,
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
    }

    impl StubSwapchainHost {
        fn new(single_plane_swapchain: bool) -> Arc<Self> {
            let mut features = Features::default();
            features.single_plane_swapchain = single_plane_swapchain;
            Arc::new(Self {
                mock: MockHost::new(),
                features,
                state: Mutex::new(StubState {
                    next_sc_idx: 1,
                    swapchains: HashMap::new(),
                    max_images: 4,
                }),
                map_calls: AtomicU32::new(0),
                wait_fence_calls: AtomicU32::new(0),
                wait_idle_calls: AtomicU32::new(0),
                copy_texture_calls: AtomicU32::new(0),
                draw_calls: AtomicU32::new(0),
                acquire_calls: AtomicU32::new(0),
                present_calls: AtomicU32::new(0),
                resize_calls: AtomicU32::new(0),
                destroy_swapchain_calls: AtomicU32::new(0),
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
                reject_srgb_reinterpret_view: AtomicBool::new(false),
                created_view_formats: Mutex::new(Vec::new()),
                created_texture_formats: Mutex::new(Vec::new()),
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
            self.mock.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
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
            let id = self.mock.create_graphics_pipeline(desc)?;
            self.live_pipelines.fetch_add(1, Ordering::AcqRel);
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
            self.mock.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.mock.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.mock.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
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
            self.mock.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.mock.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.mock.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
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
            self.mock.submit(desc)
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
            self.mock.create_query_heap(desc)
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
}
