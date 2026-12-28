use std::sync::Arc;

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, DescriptorHeapDesc, DescriptorKind, Filter, SamplerDesc,
};
use gantry_host_api::pipeline::{
    CullMode, DepthState, FillMode, FrontFace, GraphicsPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
    ShaderStage, StaticSampler, TableRange,
};
use gantry_host_api::resource::{Format, ResourceState};
use gantry_host_api::{
    DescriptorHeapId, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId, TextureId,
    TextureViewId,
};

use super::{MAX_CACHED_SRC_VIEWS, NativeSwapchainPresenter, PresenterInner};

// SPIR-V 1.6 encoding constants (public Khronos SPIR-V specification).
pub(super) const SPIRV_MAGIC: u32 = 0x0723_0203;
pub(super) const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
pub(super) const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
pub(super) const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
pub(super) const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
pub(super) const OP_TYPE_STRUCT: u32 = 30;
pub(super) const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
pub(super) const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
pub(super) const OP_DECORATE: u32 = 71;
pub(super) const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_SAMPLED_IMAGE: u32 = 86;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_BITCAST: u32 = 124;
const OP_F_ADD: u32 = 129;
const OP_F_SUB: u32 = 131;
const OP_F_MUL: u32 = 133;
const OP_F_DIV: u32 = 136;
const OP_SELECT: u32 = 169;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const GLSL_POW: u32 = 26;
const GLSL_FMAX: u32 = 40;

const CAP_SHADER: u32 = 1;
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;

pub(super) const EXEC_MODEL_VERTEX: u32 = 0;
pub(super) const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
pub(super) const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

pub(super) const DEC_BLOCK: u32 = 2;
const DEC_BUILT_IN: u32 = 11;
const DEC_LOCATION: u32 = 30;
pub(super) const DEC_BINDING: u32 = 33;
pub(super) const DEC_DESCRIPTOR_SET: u32 = 34;
pub(super) const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const IMAGE_OPERAND_LOD: u32 = 2;
const MEMORY_ACCESS_ALIGNED: u32 = 2;

const DIM_2D: u32 = 1;
const IMAGE_FORMAT_UNKNOWN: u32 = 0;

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

/// Build the clean-room SPIR-V 1.6 indexed-mesh overlay vertex shader (`main`).
///
/// Consumes 20-byte vertices (`location 0`: `vec2 pos`, `location 1`: `vec2 uv`, `location 2`:
/// `vec4 color` unpacked from `Unorm8x4`) and transforms logical UI points into Vulkan NDC
/// (`(-1, -1)` top-left to `(+1, +1)` bottom-right) using the push-constant root block:
/// `{ vec2 screen_scale @ 0, uvec2 flags_pad @ 8, uvec2 srv_table_addr @ 16, uvec2 sampler_table_addr @ 24 }`.
#[must_use]
pub(crate) fn overlay_mesh_vertex_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    let glsl_ext = b.alloc();
    b.emit_string("GLSL.std.450", vec![glsl_ext], OP_EXT_INST_IMPORT, &[]);
    b.emit(
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
    );

    let main_fn = b.alloc();
    let pos_in = b.alloc();
    let uv_in = b.alloc();
    let color_in = b.alloc();
    let pos_out = b.alloc();
    let uv_out = b.alloc();
    let color_out = b.alloc();
    let root_var = b.alloc();
    let root_struct = b.alloc();

    b.emit_string(
        "main",
        vec![EXEC_MODEL_VERTEX, main_fn],
        OP_ENTRY_POINT,
        &[
            pos_in, uv_in, color_in, pos_out, uv_out, color_out, root_var,
        ],
    );

    b.emit(OP_DECORATE, &[pos_in, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[uv_in, DEC_LOCATION, 1]);
    b.emit(OP_DECORATE, &[color_in, DEC_LOCATION, 2]);
    b.emit(OP_DECORATE, &[pos_out, DEC_BUILT_IN, BUILTIN_POSITION]);
    b.emit(OP_DECORATE, &[uv_out, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[color_out, DEC_LOCATION, 1]);
    b.emit(OP_DECORATE, &[root_struct, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 0, DEC_OFFSET, 0]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 1, DEC_OFFSET, 8]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 2, DEC_OFFSET, 16]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 3, DEC_OFFSET, 24]);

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
    b.emit(
        OP_TYPE_STRUCT,
        &[root_struct, vec2_ty, uvec2_ty, uvec2_ty, uvec2_ty],
    );

    let ptr_in_vec2 = b.alloc();
    let ptr_in_vec4 = b.alloc();
    let ptr_out_vec2 = b.alloc();
    let ptr_out_vec4 = b.alloc();
    let ptr_pc_root = b.alloc();
    let ptr_pc_vec2 = b.alloc();
    b.emit(OP_TYPE_POINTER, &[ptr_in_vec2, SC_INPUT, vec2_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_vec4, SC_INPUT, vec4_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_out_vec2, SC_OUTPUT, vec2_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_out_vec4, SC_OUTPUT, vec4_ty]);
    b.emit(
        OP_TYPE_POINTER,
        &[ptr_pc_root, SC_PUSH_CONSTANT, root_struct],
    );
    b.emit(OP_TYPE_POINTER, &[ptr_pc_vec2, SC_PUSH_CONSTANT, vec2_ty]);

    let c_u32_0 = b.alloc();
    let c_f32_0 = b.alloc();
    let c_f32_1 = b.alloc();
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_1, 1.0f32.to_bits()]);

    b.emit(OP_VARIABLE, &[ptr_in_vec2, pos_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_vec2, uv_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_vec4, color_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec4, pos_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec2, uv_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_out_vec4, color_out, SC_OUTPUT]);
    b.emit(OP_VARIABLE, &[ptr_pc_root, root_var, SC_PUSH_CONSTANT]);

    b.emit(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    let entry_lbl = b.alloc();
    b.emit(OP_LABEL, &[entry_lbl]);

    let pos = b.alloc();
    let uv = b.alloc();
    let color = b.alloc();
    let scale_ptr = b.alloc();
    let scale = b.alloc();
    let pos_x = b.alloc();
    let pos_y = b.alloc();
    let scale_x = b.alloc();
    let scale_y = b.alloc();
    let scaled_x = b.alloc();
    let scaled_y = b.alloc();
    let ndc_x = b.alloc();
    let ndc_y = b.alloc();
    let out_pos = b.alloc();

    b.emit(OP_LOAD, &[vec2_ty, pos, pos_in]);
    b.emit(OP_LOAD, &[vec2_ty, uv, uv_in]);
    b.emit(OP_LOAD, &[vec4_ty, color, color_in]);
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_vec2, scale_ptr, root_var, c_u32_0],
    );
    b.emit(OP_LOAD, &[vec2_ty, scale, scale_ptr]);
    b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, pos_x, pos, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, pos_y, pos, 1]);
    b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, scale_x, scale, 0]);
    b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, scale_y, scale, 1]);
    b.emit(OP_F_MUL, &[f32_ty, scaled_x, pos_x, scale_x]);
    b.emit(OP_F_MUL, &[f32_ty, scaled_y, pos_y, scale_y]);
    b.emit(OP_F_SUB, &[f32_ty, ndc_x, scaled_x, c_f32_1]);
    b.emit(OP_F_SUB, &[f32_ty, ndc_y, scaled_y, c_f32_1]);
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[vec4_ty, out_pos, ndc_x, ndc_y, c_f32_0, c_f32_1],
    );
    b.emit(OP_STORE, &[pos_out, out_pos]);
    b.emit(OP_STORE, &[uv_out, uv]);
    b.emit(OP_STORE, &[color_out, color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);

    b.finish()
}

/// Build the clean-room SPIR-V 1.6 indexed-mesh overlay fragment shader (`main`).
///
/// Matches Gantry's `VkHost` descriptor ABI for `[RootParameter::Constants(4), RootParameter::Table(SRV 1)]`
/// plus one static `Linear` sampler:
/// - Push constant block `{ vec2 screen_scale @ 0, uvec2 flags_pad @ 8, uvec2 srv_table_addr @ 16, uvec2 sampler_table_addr @ 24 }`.
/// - Multiplies interpolated premultiplied sRGBA vertex color by the sampled atlas texel (`Lod 0.0`).
/// - When `flags & 1 != 0` (sRGB render target), converts RGB channels from sRGB to linear via
///   branchless IEC 61966-2-1 prior to hardware blending and sRGB encode.
#[must_use]
pub(crate) fn overlay_mesh_fragment_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    b.emit(OP_CAPABILITY, &[CAP_SHADER]);
    b.emit(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    b.emit(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
    let glsl_ext = b.alloc();
    b.emit_string("GLSL.std.450", vec![glsl_ext], OP_EXT_INST_IMPORT, &[]);
    b.emit(
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
    );

    let main_fn = b.alloc();
    let uv_in = b.alloc();
    let color_in = b.alloc();
    let color_out = b.alloc();
    let root_var = b.alloc();
    let images_var = b.alloc();
    let samplers_var = b.alloc();
    let root_struct = b.alloc();

    b.emit_string(
        "main",
        vec![EXEC_MODEL_FRAGMENT, main_fn],
        OP_ENTRY_POINT,
        &[
            uv_in,
            color_in,
            color_out,
            root_var,
            images_var,
            samplers_var,
        ],
    );
    b.emit(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT]);

    b.emit(OP_DECORATE, &[uv_in, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[color_in, DEC_LOCATION, 1]);
    b.emit(OP_DECORATE, &[color_out, DEC_LOCATION, 0]);
    b.emit(OP_DECORATE, &[images_var, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[images_var, DEC_BINDING, 0]);
    b.emit(OP_DECORATE, &[samplers_var, DEC_DESCRIPTOR_SET, 0]);
    b.emit(OP_DECORATE, &[samplers_var, DEC_BINDING, 1]);
    b.emit(OP_DECORATE, &[root_struct, DEC_BLOCK]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 0, DEC_OFFSET, 0]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 1, DEC_OFFSET, 8]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 2, DEC_OFFSET, 16]);
    b.emit(OP_MEMBER_DECORATE, &[root_struct, 3, DEC_OFFSET, 24]);

    let void_ty = b.alloc();
    let fn_ty = b.alloc();
    let bool_ty = b.alloc();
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
    b.emit(OP_TYPE_BOOL, &[bool_ty]);
    b.emit(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.emit(OP_TYPE_FLOAT, &[f32_ty, 32]);
    b.emit(OP_TYPE_VECTOR, &[vec2_ty, f32_ty, 2]);
    b.emit(OP_TYPE_VECTOR, &[vec4_ty, f32_ty, 4]);
    b.emit(OP_TYPE_VECTOR, &[uvec2_ty, u32_ty, 2]);
    b.emit(
        OP_TYPE_STRUCT,
        &[root_struct, vec2_ty, uvec2_ty, uvec2_ty, uvec2_ty],
    );
    b.emit(
        OP_TYPE_IMAGE,
        &[img_ty, f32_ty, DIM_2D, 0, 0, 0, 1, IMAGE_FORMAT_UNKNOWN],
    );
    b.emit(OP_TYPE_SAMPLER, &[samp_ty]);
    b.emit(OP_TYPE_SAMPLED_IMAGE, &[sampled_img_ty, img_ty]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[img_arr_ty, img_ty]);
    b.emit(OP_TYPE_RUNTIME_ARRAY, &[samp_arr_ty, samp_ty]);

    let ptr_in_vec2 = b.alloc();
    let ptr_in_vec4 = b.alloc();
    let ptr_out_vec4 = b.alloc();
    let ptr_pc_root = b.alloc();
    let ptr_pc_uvec2 = b.alloc();
    let ptr_psb_u32 = b.alloc();
    let ptr_uc_img_arr = b.alloc();
    let ptr_uc_img = b.alloc();
    let ptr_uc_samp_arr = b.alloc();
    let ptr_uc_samp = b.alloc();

    b.emit(OP_TYPE_POINTER, &[ptr_in_vec2, SC_INPUT, vec2_ty]);
    b.emit(OP_TYPE_POINTER, &[ptr_in_vec4, SC_INPUT, vec4_ty]);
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

    let c_u32_0 = b.alloc();
    let c_u32_1 = b.alloc();
    let c_u32_2 = b.alloc();
    let c_u32_3 = b.alloc();
    let c_f32_0 = b.alloc();
    let c_srgb_thresh = b.alloc();
    let c_srgb_div_low = b.alloc();
    let c_srgb_add = b.alloc();
    let c_srgb_div_hi = b.alloc();
    let c_srgb_exp = b.alloc();
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_2, 2]);
    b.emit(OP_CONSTANT, &[u32_ty, c_u32_3, 3]);
    b.emit(OP_CONSTANT, &[f32_ty, c_f32_0, 0.0f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_srgb_thresh, 0.04045f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_srgb_div_low, 12.92f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_srgb_add, 0.055f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_srgb_div_hi, 1.055f32.to_bits()]);
    b.emit(OP_CONSTANT, &[f32_ty, c_srgb_exp, 2.4f32.to_bits()]);

    b.emit(OP_VARIABLE, &[ptr_in_vec2, uv_in, SC_INPUT]);
    b.emit(OP_VARIABLE, &[ptr_in_vec4, color_in, SC_INPUT]);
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

    b.emit(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    let entry_lbl = b.alloc();
    b.emit(OP_LABEL, &[entry_lbl]);

    let uv = b.alloc();
    let vcol = b.alloc();
    let flags_ptr = b.alloc();
    let flags_vec = b.alloc();
    let flags_u32 = b.alloc();
    let srgb_bit = b.alloc();
    let is_srgb = b.alloc();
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
    let texel = b.alloc();
    let prod = b.alloc();

    b.emit(OP_LOAD, &[vec2_ty, uv, uv_in]);
    b.emit(OP_LOAD, &[vec4_ty, vcol, color_in]);

    // flags = root.flags_pad.x & 1 != 0
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_uvec2, flags_ptr, root_var, c_u32_1],
    );
    b.emit(OP_LOAD, &[uvec2_ty, flags_vec, flags_ptr]);
    b.emit(OP_COMPOSITE_EXTRACT, &[u32_ty, flags_u32, flags_vec, 0]);
    b.emit(OP_BITWISE_AND, &[u32_ty, srgb_bit, flags_u32, c_u32_1]);
    b.emit(OP_I_NOT_EQUAL, &[bool_ty, is_srgb, srgb_bit, c_u32_0]);

    // srv_table_addr @ member 2 (offset 16), sampler_table_addr @ member 3 (offset 24)
    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_uvec2, t_addr_ptr, root_var, c_u32_2],
    );
    b.emit(OP_LOAD, &[uvec2_ty, t_addr, t_addr_ptr]);
    b.emit(OP_BITCAST, &[ptr_psb_u32, t_psb_ptr, t_addr]);
    b.emit(
        OP_LOAD,
        &[u32_ty, img_slot, t_psb_ptr, MEMORY_ACCESS_ALIGNED, 4],
    );

    b.emit(
        OP_ACCESS_CHAIN,
        &[ptr_pc_uvec2, s_addr_ptr, root_var, c_u32_3],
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
        &[vec4_ty, texel, sampled, uv, IMAGE_OPERAND_LOD, c_f32_0],
    );
    b.emit(OP_F_MUL, &[vec4_ty, prod, vcol, texel]);

    // Branchless optional IEC 61966-2-1 sRGB -> linear on RGB channels when `is_srgb` is set.
    let mut final_channels = [0u32; 4];
    for ch in 0..3u32 {
        let c = b.alloc();
        let c_clamped = b.alloc();
        let low = b.alloc();
        let added = b.alloc();
        let base = b.alloc();
        let high = b.alloc();
        let is_low = b.alloc();
        let lin = b.alloc();
        let selected = b.alloc();
        b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, c, prod, ch]);
        b.emit(
            OP_EXT_INST,
            &[f32_ty, c_clamped, glsl_ext, GLSL_FMAX, c, c_f32_0],
        );
        b.emit(OP_F_DIV, &[f32_ty, low, c_clamped, c_srgb_div_low]);
        b.emit(OP_F_ADD, &[f32_ty, added, c_clamped, c_srgb_add]);
        b.emit(OP_F_DIV, &[f32_ty, base, added, c_srgb_div_hi]);
        b.emit(
            OP_EXT_INST,
            &[f32_ty, high, glsl_ext, GLSL_POW, base, c_srgb_exp],
        );
        b.emit(
            OP_F_ORD_LESS_THAN_EQUAL,
            &[bool_ty, is_low, c_clamped, c_srgb_thresh],
        );
        b.emit(OP_SELECT, &[f32_ty, lin, is_low, low, high]);
        b.emit(OP_SELECT, &[f32_ty, selected, is_srgb, lin, c]);
        final_channels[ch as usize] = selected;
    }
    let alpha = b.alloc();
    b.emit(OP_COMPOSITE_EXTRACT, &[f32_ty, alpha, prod, 3]);
    final_channels[3] = alpha;

    let final_color = b.alloc();
    b.emit(
        OP_COMPOSITE_CONSTRUCT,
        &[
            vec4_ty,
            final_color,
            final_channels[0],
            final_channels[1],
            final_channels[2],
            final_channels[3],
        ],
    );
    b.emit(OP_STORE, &[color_out, final_color]);
    b.emit(OP_RETURN, &[]);
    b.emit(OP_FUNCTION_END, &[]);

    b.finish()
}

/// Cached SRV view mapped to a fixed slot inside the presenter's shader-visible SRV heap.
pub(super) struct CachedSrcView {
    pub(super) texture: TextureId,
    pub(super) format: Format,
    pub(super) view: TextureViewId,
    pub(super) heap_slot: u32,
}

/// Single reusable GPU-local sampled staging texture used only when a guest backbuffer lacks
/// `TextureUsage::sampled` and cannot use the 1:1 `copy_texture` fast path.
pub(super) struct StagingBlitTexture {
    pub(super) texture: TextureId,
    pub(super) view: TextureViewId,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: Format,
    pub(super) heap_slot: u32,
    pub(super) state: ResourceState,
}

/// Lazily initialized GPU-resident blit pipeline state.
pub(super) struct BlitPipelineState {
    root_sig: RootSignatureId,
    pub(super) pipeline: GraphicsPipelineId,
    pipeline_format: Format,
    pub(super) srv_heap: DescriptorHeapId,
    /// Slot indices `0..MAX_CACHED_SRC_VIEWS` hold guest source views; slot `MAX_CACHED_SRC_VIEWS`
    /// is reserved for the optional non-sampled staging blit texture.
    pub(super) next_evict_slot: usize,
    pub(super) src_views: Vec<CachedSrcView>,
    pub(super) staging: Option<StagingBlitTexture>,
}

impl BlitPipelineState {
    pub(super) fn destroy(self, host: &Arc<dyn HostGpu>) {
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

impl NativeSwapchainPresenter {
    pub(super) fn ensure_blit_pipeline(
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
}
