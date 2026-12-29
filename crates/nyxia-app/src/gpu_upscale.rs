//! Nyxia's own clean-room Vulkan 1.3 SPIR-V 1.6 GPU compute filters for
//! temporal upscaling, Lanczos-2 + RCAS sharpening (`fsr4-fg`), and `t = 0.5`
//! midpoint synthesis + 3-band split-screen compositing.
//!
//! Exercised by `nyxia-bench.szvd` (not wired to live title sessions and not
//! dispatching AMD FidelityFX SDK shader binaries). All passes execute 100% on
//! the GPU via Gantry `HostGpu` (`VkHost`) using `PhysicalStorageBuffer64`
//! push-constant root descriptors, avoiding CPU readback of depth/motion-vector
//! buffers and scalar CPU pixel loops.

use std::sync::Arc;

use anyhow::Result;
use gantry_host_api::HostGpu;
use gantry_host_api::command::{Barrier, DispatchArgs, RootConstants, RootDescriptor};
use gantry_host_api::handle::{BufferId, CommandListId, ComputePipelineId, RootSignatureId};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

use crate::upscale::Fsr4Tier;

// SPIR-V 1.6 constants
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_6: u32 = 0x0001_0600;

const CAP_SHADER: u32 = 1;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const ADDR_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEM_GLSL450: u32 = 1;
const EXEC_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

const MEM_ALIGNED: u32 = 0x2;

const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_F_DIV: u16 = 136;
const OP_I_ADD_CARRY: u16 = 149;
const OP_LOGICAL_AND: u16 = 167;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// GLSL.std.450 opcodes
const GLSL_ROUND: u32 = 1;
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_SIN: u32 = 13;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SCLAMP: u32 = 45;

/// Compact clean-room SPIR-V 1.6 compute module builder.
struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    ext_imports: Vec<u32>,
    mem_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    body: Vec<u32>,

    glsl_std: u32,
    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_v2u32: u32,
    ty_v3u32: u32,
    ty_v4u32: u32,
    ty_v2f32: u32,
    ty_v4f32: u32,
    ty_carry: u32,

    ptr_psb_u32: u32,
    ptr_psb_v2f32: u32,
    ptr_psb_v4f32: u32,

    ptr_pc_u32: u32,
    ptr_pc_v4u32: u32,
    pc_var: u32,
    gid_var: u32,

    c_false: u32,
    c_true: u32,
    c_u0: u32,
    c_u1: u32,
    c_u8: u32,
    c_u16: u32,
    c_u24: u32,
    c_u255: u32,
    c_i0: u32,
    c_i1: u32,
    c_f0: u32,
    c_f0_5: u32,
    c_f1: u32,
    c_f255: u32,
    c_inv255: u32,
}

impl SpvBuilder {
    fn emit(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
        let wc = (1 + operands.len()) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(operands);
    }

    fn emit_str(buf: &mut Vec<u32>, op: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
        let bytes = s.as_bytes();
        let str_words = (bytes.len() + 1).div_ceil(4);
        let wc = (1 + prefix.len() + str_words + suffix.len()) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(prefix);
        for w_idx in 0..str_words {
            let mut word = 0u32;
            for b in 0..4 {
                let idx = w_idx * 4 + b;
                if idx < bytes.len() {
                    word |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            buf.push(word);
        }
        buf.extend_from_slice(suffix);
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn new(pc_u32_count: u32, pc_v4_count: u32) -> Self {
        let mut b = Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            mem_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            body: Vec::new(),
            glsl_std: 0,
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_i32: 0,
            ty_f32: 0,
            ty_v2u32: 0,
            ty_v3u32: 0,
            ty_v4u32: 0,
            ty_v2f32: 0,
            ty_v4f32: 0,
            ty_carry: 0,
            ptr_psb_u32: 0,
            ptr_psb_v2f32: 0,
            ptr_psb_v4f32: 0,
            ptr_pc_u32: 0,
            ptr_pc_v4u32: 0,
            pc_var: 0,
            gid_var: 0,
            c_false: 0,
            c_true: 0,
            c_u0: 0,
            c_u1: 0,
            c_u8: 0,
            c_u16: 0,
            c_u24: 0,
            c_u255: 0,
            c_i0: 0,
            c_i1: 0,
            c_f0: 0,
            c_f0_5: 0,
            c_f1: 0,
            c_f255: 0,
            c_inv255: 0,
        };

        Self::emit(&mut b.caps, OP_CAPABILITY, &[CAP_SHADER]);
        Self::emit(
            &mut b.caps,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );
        Self::emit_str(
            &mut b.exts,
            OP_EXTENSION,
            &[],
            "SPV_KHR_physical_storage_buffer",
            &[],
        );

        b.glsl_std = b.alloc();
        Self::emit_str(
            &mut b.ext_imports,
            OP_EXT_INST_IMPORT,
            &[b.glsl_std],
            "GLSL.std.450",
            &[],
        );

        Self::emit(
            &mut b.mem_model,
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_GLSL450],
        );

        // Basic types
        b.ty_void = b.alloc();
        b.ty_bool = b.alloc();
        b.ty_u32 = b.alloc();
        b.ty_i32 = b.alloc();
        b.ty_f32 = b.alloc();
        b.ty_v2u32 = b.alloc();
        b.ty_v3u32 = b.alloc();
        b.ty_v4u32 = b.alloc();
        b.ty_v2f32 = b.alloc();
        b.ty_v4f32 = b.alloc();
        b.ty_carry = b.alloc();

        Self::emit(&mut b.types_consts, OP_TYPE_VOID, &[b.ty_void]);
        Self::emit(&mut b.types_consts, OP_TYPE_BOOL, &[b.ty_bool]);
        Self::emit(&mut b.types_consts, OP_TYPE_INT, &[b.ty_u32, 32, 0]);
        Self::emit(&mut b.types_consts, OP_TYPE_INT, &[b.ty_i32, 32, 1]);
        Self::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[b.ty_f32, 32]);
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_VECTOR,
            &[b.ty_v2u32, b.ty_u32, 2],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_VECTOR,
            &[b.ty_v3u32, b.ty_u32, 3],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_VECTOR,
            &[b.ty_v4u32, b.ty_u32, 4],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_VECTOR,
            &[b.ty_v2f32, b.ty_f32, 2],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_VECTOR,
            &[b.ty_v4f32, b.ty_f32, 4],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_STRUCT,
            &[b.ty_carry, b.ty_u32, b.ty_u32],
        );

        // PhysicalStorageBuffer pointers
        b.ptr_psb_u32 = b.alloc();
        b.ptr_psb_v2f32 = b.alloc();
        b.ptr_psb_v4f32 = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[b.ptr_psb_u32, SC_PHYSICAL_STORAGE_BUFFER, b.ty_u32],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[b.ptr_psb_v2f32, SC_PHYSICAL_STORAGE_BUFFER, b.ty_v2f32],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[b.ptr_psb_v4f32, SC_PHYSICAL_STORAGE_BUFFER, b.ty_v4f32],
        );

        // Common constants
        b.c_false = b.alloc();
        b.c_true = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_CONSTANT_FALSE,
            &[b.ty_bool, b.c_false],
        );
        Self::emit(
            &mut b.types_consts,
            OP_CONSTANT_TRUE,
            &[b.ty_bool, b.c_true],
        );

        b.c_u0 = b.const_u32(0);
        b.c_u1 = b.const_u32(1);
        b.c_u8 = b.const_u32(8);
        b.c_u16 = b.const_u32(16);
        b.c_u24 = b.const_u32(24);
        b.c_u255 = b.const_u32(255);
        b.c_i0 = b.const_i32(0);
        b.c_i1 = b.const_i32(1);
        b.c_f0 = b.const_f32(0.0);
        b.c_f0_5 = b.const_f32(0.5);
        b.c_f1 = b.const_f32(1.0);
        b.c_f255 = b.const_f32(255.0);
        b.c_inv255 = b.const_f32(1.0 / 255.0);

        // PushConstant RootBlock struct
        let ty_pc_struct = b.alloc();
        let mut struct_ops = vec![ty_pc_struct];
        let mut offset = 0u32;
        let mut member_idx = 0u32;
        for _ in 0..pc_u32_count {
            struct_ops.push(b.ty_u32);
            Self::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[ty_pc_struct, member_idx, DEC_OFFSET, offset],
            );
            offset += 4;
            member_idx += 1;
        }
        offset = offset.next_multiple_of(16);
        for _ in 0..pc_v4_count {
            struct_ops.push(b.ty_v4u32);
            Self::emit(
                &mut b.decorations,
                OP_MEMBER_DECORATE,
                &[ty_pc_struct, member_idx, DEC_OFFSET, offset],
            );
            offset += 16;
            member_idx += 1;
        }
        Self::emit(&mut b.types_consts, OP_TYPE_STRUCT, &struct_ops);
        Self::emit(&mut b.decorations, OP_DECORATE, &[ty_pc_struct, DEC_BLOCK]);

        let ptr_pc_struct = b.alloc();
        b.ptr_pc_u32 = b.alloc();
        b.ptr_pc_v4u32 = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[b.ptr_pc_u32, SC_PUSH_CONSTANT, b.ty_u32],
        );
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[b.ptr_pc_v4u32, SC_PUSH_CONSTANT, b.ty_v4u32],
        );
        b.pc_var = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_pc_struct, b.pc_var, SC_PUSH_CONSTANT],
        );

        // GlobalInvocationId input
        let ptr_in_v3u32 = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[ptr_in_v3u32, SC_INPUT, b.ty_v3u32],
        );
        b.gid_var = b.alloc();
        Self::emit(
            &mut b.types_consts,
            OP_VARIABLE,
            &[ptr_in_v3u32, b.gid_var, SC_INPUT],
        );
        Self::emit(
            &mut b.decorations,
            OP_DECORATE,
            &[b.gid_var, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
        );

        // Entry point & function header
        let ty_fn = b.alloc();
        Self::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[ty_fn, b.ty_void]);
        let fn_main = b.alloc();
        Self::emit_str(
            &mut b.entry_points,
            OP_ENTRY_POINT,
            &[EXEC_GL_COMPUTE, fn_main],
            "main",
            &[b.gid_var, b.pc_var],
        );
        Self::emit(
            &mut b.exec_modes,
            OP_EXECUTION_MODE,
            &[fn_main, EXEC_MODE_LOCAL_SIZE, 8, 8, 1],
        );

        Self::emit(&mut b.body, OP_FUNCTION, &[b.ty_void, fn_main, 0, ty_fn]);
        let entry_lbl = b.alloc();
        Self::emit(&mut b.body, OP_LABEL, &[entry_lbl]);

        b
    }

    fn finish(mut self) -> Vec<u32> {
        Self::emit(&mut self.body, OP_RETURN, &[]);
        Self::emit(&mut self.body, OP_FUNCTION_END, &[]);

        let mut words = Vec::with_capacity(512);
        words.push(SPV_MAGIC);
        words.push(SPV_VERSION_1_6);
        words.push(0); // generator
        words.push(self.next_id);
        words.push(0); // schema
        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.exts);
        words.extend_from_slice(&self.ext_imports);
        words.extend_from_slice(&self.mem_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.body);
        words
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let id = self.alloc();
        Self::emit(&mut self.types_consts, OP_CONSTANT, &[self.ty_u32, id, v]);
        id
    }

    fn const_i32(&mut self, v: i32) -> u32 {
        let id = self.alloc();
        Self::emit(
            &mut self.types_consts,
            OP_CONSTANT,
            &[self.ty_i32, id, v as u32],
        );
        id
    }

    fn const_f32(&mut self, v: f32) -> u32 {
        let id = self.alloc();
        Self::emit(
            &mut self.types_consts,
            OP_CONSTANT,
            &[self.ty_f32, id, v.to_bits()],
        );
        id
    }

    fn load_pc_u32(&mut self, idx: u32) -> u32 {
        let c_idx = self.const_u32(idx);
        let ptr = self.alloc();
        Self::emit(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_u32, ptr, self.pc_var, c_idx],
        );
        let val = self.alloc();
        Self::emit(&mut self.body, OP_LOAD, &[self.ty_u32, val, ptr]);
        val
    }

    fn load_pc_f32(&mut self, idx: u32) -> u32 {
        let u = self.load_pc_u32(idx);
        self.bitcast(self.ty_f32, u)
    }

    fn load_pc_addr(&mut self, member_idx: u32) -> u32 {
        let c_idx = self.const_u32(member_idx);
        let ptr = self.alloc();
        Self::emit(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[self.ptr_pc_v4u32, ptr, self.pc_var, c_idx],
        );
        let v4 = self.alloc();
        Self::emit(&mut self.body, OP_LOAD, &[self.ty_v4u32, v4, ptr]);
        let v2 = self.alloc();
        Self::emit(
            &mut self.body,
            OP_VECTOR_SHUFFLE,
            &[self.ty_v2u32, v2, v4, v4, 0, 1],
        );
        v2
    }

    fn global_id_xy(&mut self) -> (u32, u32) {
        let gid = self.alloc();
        Self::emit(&mut self.body, OP_LOAD, &[self.ty_v3u32, gid, self.gid_var]);
        let x = self.extract(self.ty_u32, gid, 0);
        let y = self.extract(self.ty_u32, gid, 1);
        (x, y)
    }

    fn binop(&mut self, op: u16, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, op, &[ty, r, a, b]);
        r
    }

    fn extract(&mut self, ty: u32, v: u32, idx: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty, r, v, idx]);
        r
    }

    fn bitcast(&mut self, ty: u32, v: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_BITCAST, &[ty, r, v]);
        r
    }

    fn glsl1(&mut self, op: u32, ty: u32, a: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_EXT_INST, &[ty, r, self.glsl_std, op, a]);
        r
    }

    fn glsl2(&mut self, op: u32, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.alloc();
        Self::emit(
            &mut self.body,
            OP_EXT_INST,
            &[ty, r, self.glsl_std, op, a, b],
        );
        r
    }

    fn glsl3(&mut self, op: u32, ty: u32, a: u32, b: u32, c: u32) -> u32 {
        let r = self.alloc();
        Self::emit(
            &mut self.body,
            OP_EXT_INST,
            &[ty, r, self.glsl_std, op, a, b, c],
        );
        r
    }

    fn select(&mut self, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_SELECT, &[ty, r, cond, t, f]);
        r
    }

    fn u_to_f(&mut self, v: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_CONVERT_U_TO_F, &[self.ty_f32, r, v]);
        r
    }

    fn s_to_f(&mut self, v: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_CONVERT_S_TO_F, &[self.ty_f32, r, v]);
        r
    }

    fn f_to_s(&mut self, v: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_CONVERT_F_TO_S, &[self.ty_i32, r, v]);
        r
    }

    fn f_to_u(&mut self, v: u32) -> u32 {
        let r = self.alloc();
        Self::emit(&mut self.body, OP_CONVERT_F_TO_U, &[self.ty_u32, r, v]);
        r
    }

    fn psb_ptr(&mut self, ptr_ty: u32, base_v2: u32, byte_off: u32) -> u32 {
        let lo = self.extract(self.ty_u32, base_v2, 0);
        let hi = self.extract(self.ty_u32, base_v2, 1);
        let carry_s = self.binop(OP_I_ADD_CARRY, self.ty_carry, lo, byte_off);
        let new_lo = self.extract(self.ty_u32, carry_s, 0);
        let c_bit = self.extract(self.ty_u32, carry_s, 1);
        let new_hi = self.binop(OP_I_ADD, self.ty_u32, hi, c_bit);
        let addr = self.alloc();
        Self::emit(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v2u32, addr, new_lo, new_hi],
        );
        self.bitcast(ptr_ty, addr)
    }

    fn load_psb_u32(&mut self, base_v2: u32, elem_idx: u32) -> u32 {
        let c4 = self.const_u32(4);
        let off = self.binop(OP_I_MUL, self.ty_u32, elem_idx, c4);
        let ptr = self.psb_ptr(self.ptr_psb_u32, base_v2, off);
        let val = self.alloc();
        Self::emit(
            &mut self.body,
            OP_LOAD,
            &[self.ty_u32, val, ptr, MEM_ALIGNED, 4],
        );
        val
    }

    fn store_psb_u32(&mut self, base_v2: u32, elem_idx: u32, val: u32) {
        let c4 = self.const_u32(4);
        let off = self.binop(OP_I_MUL, self.ty_u32, elem_idx, c4);
        let ptr = self.psb_ptr(self.ptr_psb_u32, base_v2, off);
        Self::emit(&mut self.body, OP_STORE, &[ptr, val, MEM_ALIGNED, 4]);
    }

    fn load_psb_v2f32(&mut self, base_v2: u32, elem_idx: u32) -> (u32, u32) {
        let c8 = self.const_u32(8);
        let off = self.binop(OP_I_MUL, self.ty_u32, elem_idx, c8);
        let ptr = self.psb_ptr(self.ptr_psb_v2f32, base_v2, off);
        let val = self.alloc();
        Self::emit(
            &mut self.body,
            OP_LOAD,
            &[self.ty_v2f32, val, ptr, MEM_ALIGNED, 8],
        );
        let x = self.extract(self.ty_f32, val, 0);
        let y = self.extract(self.ty_f32, val, 1);
        (x, y)
    }

    fn load_psb_v4f32(&mut self, base_v2: u32, elem_idx: u32) -> [u32; 4] {
        let c16 = self.const_u32(16);
        let off = self.binop(OP_I_MUL, self.ty_u32, elem_idx, c16);
        let ptr = self.psb_ptr(self.ptr_psb_v4f32, base_v2, off);
        let val = self.alloc();
        Self::emit(
            &mut self.body,
            OP_LOAD,
            &[self.ty_v4f32, val, ptr, MEM_ALIGNED, 16],
        );
        [
            self.extract(self.ty_f32, val, 0),
            self.extract(self.ty_f32, val, 1),
            self.extract(self.ty_f32, val, 2),
            self.extract(self.ty_f32, val, 3),
        ]
    }

    fn store_psb_v4f32(&mut self, base_v2: u32, elem_idx: u32, rgba: [u32; 4]) {
        let c16 = self.const_u32(16);
        let off = self.binop(OP_I_MUL, self.ty_u32, elem_idx, c16);
        let ptr = self.psb_ptr(self.ptr_psb_v4f32, base_v2, off);
        let v4 = self.alloc();
        Self::emit(
            &mut self.body,
            OP_COMPOSITE_CONSTRUCT,
            &[self.ty_v4f32, v4, rgba[0], rgba[1], rgba[2], rgba[3]],
        );
        Self::emit(&mut self.body, OP_STORE, &[ptr, v4, MEM_ALIGNED, 16]);
    }

    fn unpack_rgba8(&mut self, packed: u32) -> [u32; 4] {
        let r_u = self.binop(OP_BITWISE_AND, self.ty_u32, packed, self.c_u255);
        let g_s = self.binop(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, packed, self.c_u8);
        let g_u = self.binop(OP_BITWISE_AND, self.ty_u32, g_s, self.c_u255);
        let b_s = self.binop(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, packed, self.c_u16);
        let b_u = self.binop(OP_BITWISE_AND, self.ty_u32, b_s, self.c_u255);
        let a_s = self.binop(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, packed, self.c_u24);
        let a_u = self.binop(OP_BITWISE_AND, self.ty_u32, a_s, self.c_u255);
        let r_f = self.u_to_f(r_u);
        let g_f = self.u_to_f(g_u);
        let b_f = self.u_to_f(b_u);
        let a_f = self.u_to_f(a_u);
        [
            self.binop(OP_F_MUL, self.ty_f32, r_f, self.c_inv255),
            self.binop(OP_F_MUL, self.ty_f32, g_f, self.c_inv255),
            self.binop(OP_F_MUL, self.ty_f32, b_f, self.c_inv255),
            self.binop(OP_F_MUL, self.ty_f32, a_f, self.c_inv255),
        ]
    }

    fn pack_rgba8(&mut self, rgba: [u32; 4]) -> u32 {
        let mut ch_u = [0u32; 4];
        for i in 0..4 {
            let scaled = self.binop(OP_F_MUL, self.ty_f32, rgba[i], self.c_f255);
            let plus = self.binop(OP_F_ADD, self.ty_f32, scaled, self.c_f0_5);
            let fl = self.glsl1(GLSL_FLOOR, self.ty_f32, plus);
            let clamped = self.glsl3(GLSL_FCLAMP, self.ty_f32, fl, self.c_f0, self.c_f255);
            ch_u[i] = self.f_to_u(clamped);
        }
        let g_sh = self.binop(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, ch_u[1], self.c_u8);
        let b_sh = self.binop(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, ch_u[2], self.c_u16);
        let a_sh = self.binop(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, ch_u[3], self.c_u24);
        let rg = self.binop(OP_BITWISE_OR, self.ty_u32, ch_u[0], g_sh);
        let rgb = self.binop(OP_BITWISE_OR, self.ty_u32, rg, b_sh);
        self.binop(OP_BITWISE_OR, self.ty_u32, rgb, a_sh)
    }

    fn load_rgba8_u32(&mut self, addr: u32, w_u: u32, x_u: u32, y_u: u32) -> [u32; 4] {
        let row = self.binop(OP_I_MUL, self.ty_u32, y_u, w_u);
        let idx = self.binop(OP_I_ADD, self.ty_u32, row, x_u);
        let packed = self.load_psb_u32(addr, idx);
        self.unpack_rgba8(packed)
    }

    fn clamp_i32_to_u32(&mut self, v_i: u32, max_i: u32) -> u32 {
        let c = self.glsl3(GLSL_SCLAMP, self.ty_i32, v_i, self.c_i0, max_i);
        self.bitcast(self.ty_u32, c)
    }

    fn sample_rgba8_bilinear(
        &mut self,
        addr: u32,
        w_u: u32,
        _h_u: u32,
        w_max_i: u32,
        h_max_i: u32,
        x: u32,
        y: u32,
    ) -> [u32; 4] {
        let fx = self.glsl1(GLSL_FLOOR, self.ty_f32, x);
        let fy = self.glsl1(GLSL_FLOOR, self.ty_f32, y);
        let x0_i = self.f_to_s(fx);
        let y0_i = self.f_to_s(fy);
        let x0_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, x0_i, self.c_i0, w_max_i);
        let y0_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, y0_i, self.c_i0, h_max_i);
        let x1_i = self.binop(OP_I_ADD, self.ty_i32, x0_c, self.c_i1);
        let y1_i = self.binop(OP_I_ADD, self.ty_i32, y0_c, self.c_i1);
        let x1_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, x1_i, self.c_i0, w_max_i);
        let y1_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, y1_i, self.c_i0, h_max_i);

        let x0 = self.bitcast(self.ty_u32, x0_c);
        let y0 = self.bitcast(self.ty_u32, y0_c);
        let x1 = self.bitcast(self.ty_u32, x1_c);
        let y1 = self.bitcast(self.ty_u32, y1_c);

        let dx = self.binop(OP_F_SUB, self.ty_f32, x, fx);
        let dy = self.binop(OP_F_SUB, self.ty_f32, y, fy);
        let wx = self.glsl3(GLSL_FCLAMP, self.ty_f32, dx, self.c_f0, self.c_f1);
        let wy = self.glsl3(GLSL_FCLAMP, self.ty_f32, dy, self.c_f0, self.c_f1);

        let p00 = self.load_rgba8_u32(addr, w_u, x0, y0);
        let p10 = self.load_rgba8_u32(addr, w_u, x1, y0);
        let p01 = self.load_rgba8_u32(addr, w_u, x0, y1);
        let p11 = self.load_rgba8_u32(addr, w_u, x1, y1);

        let mut out = [0u32; 4];
        for i in 0..4 {
            let d_top = self.binop(OP_F_SUB, self.ty_f32, p10[i], p00[i]);
            let top_off = self.binop(OP_F_MUL, self.ty_f32, d_top, wx);
            let top = self.binop(OP_F_ADD, self.ty_f32, p00[i], top_off);

            let d_bot = self.binop(OP_F_SUB, self.ty_f32, p11[i], p01[i]);
            let bot_off = self.binop(OP_F_MUL, self.ty_f32, d_bot, wx);
            let bot = self.binop(OP_F_ADD, self.ty_f32, p01[i], bot_off);

            let d_y = self.binop(OP_F_SUB, self.ty_f32, bot, top);
            let y_off = self.binop(OP_F_MUL, self.ty_f32, d_y, wy);
            out[i] = self.binop(OP_F_ADD, self.ty_f32, top, y_off);
        }
        out
    }

    fn sample_v4f32_bilinear(
        &mut self,
        addr: u32,
        w_u: u32,
        w_max_i: u32,
        h_max_i: u32,
        x: u32,
        y: u32,
    ) -> [u32; 4] {
        let fx = self.glsl1(GLSL_FLOOR, self.ty_f32, x);
        let fy = self.glsl1(GLSL_FLOOR, self.ty_f32, y);
        let x0_i = self.f_to_s(fx);
        let y0_i = self.f_to_s(fy);
        let x0_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, x0_i, self.c_i0, w_max_i);
        let y0_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, y0_i, self.c_i0, h_max_i);
        let x1_i = self.binop(OP_I_ADD, self.ty_i32, x0_c, self.c_i1);
        let y1_i = self.binop(OP_I_ADD, self.ty_i32, y0_c, self.c_i1);
        let x1_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, x1_i, self.c_i0, w_max_i);
        let y1_c = self.glsl3(GLSL_SCLAMP, self.ty_i32, y1_i, self.c_i0, h_max_i);

        let x0 = self.bitcast(self.ty_u32, x0_c);
        let y0 = self.bitcast(self.ty_u32, y0_c);
        let x1 = self.bitcast(self.ty_u32, x1_c);
        let y1 = self.bitcast(self.ty_u32, y1_c);

        let dx = self.binop(OP_F_SUB, self.ty_f32, x, fx);
        let dy = self.binop(OP_F_SUB, self.ty_f32, y, fy);
        let wx = self.glsl3(GLSL_FCLAMP, self.ty_f32, dx, self.c_f0, self.c_f1);
        let wy = self.glsl3(GLSL_FCLAMP, self.ty_f32, dy, self.c_f0, self.c_f1);

        let y0w = self.binop(OP_I_MUL, self.ty_u32, y0, w_u);
        let y1w = self.binop(OP_I_MUL, self.ty_u32, y1, w_u);
        let idx00 = self.binop(OP_I_ADD, self.ty_u32, y0w, x0);
        let idx10 = self.binop(OP_I_ADD, self.ty_u32, y0w, x1);
        let idx01 = self.binop(OP_I_ADD, self.ty_u32, y1w, x0);
        let idx11 = self.binop(OP_I_ADD, self.ty_u32, y1w, x1);

        let p00 = self.load_psb_v4f32(addr, idx00);
        let p10 = self.load_psb_v4f32(addr, idx10);
        let p01 = self.load_psb_v4f32(addr, idx01);
        let p11 = self.load_psb_v4f32(addr, idx11);

        let mut out = [0u32; 4];
        for i in 0..4 {
            let d_top = self.binop(OP_F_SUB, self.ty_f32, p10[i], p00[i]);
            let top_off = self.binop(OP_F_MUL, self.ty_f32, d_top, wx);
            let top = self.binop(OP_F_ADD, self.ty_f32, p00[i], top_off);

            let d_bot = self.binop(OP_F_SUB, self.ty_f32, p11[i], p01[i]);
            let bot_off = self.binop(OP_F_MUL, self.ty_f32, d_bot, wx);
            let bot = self.binop(OP_F_ADD, self.ty_f32, p01[i], bot_off);

            let d_y = self.binop(OP_F_SUB, self.ty_f32, bot, top);
            let y_off = self.binop(OP_F_MUL, self.ty_f32, d_y, wy);
            out[i] = self.binop(OP_F_ADD, self.ty_f32, top, y_off);
        }
        out
    }

    fn lanczos2_weight(&mut self, x: u32) -> u32 {
        let c_eps = self.const_f32(1e-5);
        let c_f2 = self.const_f32(2.0);
        let c_pi = self.const_f32(std::f32::consts::PI);

        let ax = self.glsl1(GLSL_FABS, self.ty_f32, x);
        let is_zero = self.binop(OP_F_ORD_LESS_THAN, self.ty_bool, ax, c_eps);
        let is_out = self.binop(OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, ax, c_f2);

        // Compute (sin(pi*ax)/(pi*ax)) * (sin(0.5*pi*ax)/(0.5*pi*ax)) safely
        let ax_safe = self.glsl2(GLSL_FMAX, self.ty_f32, ax, c_eps);
        let pi_x = self.binop(OP_F_MUL, self.ty_f32, c_pi, ax_safe);
        let half_pi_x = self.binop(OP_F_MUL, self.ty_f32, self.c_f0_5, pi_x);
        let sin_a = self.glsl1(GLSL_SIN, self.ty_f32, pi_x);
        let sin_b = self.glsl1(GLSL_SIN, self.ty_f32, half_pi_x);
        let sinc_a = self.binop(OP_F_DIV, self.ty_f32, sin_a, pi_x);
        let sinc_b = self.binop(OP_F_DIV, self.ty_f32, sin_b, half_pi_x);
        let w = self.binop(OP_F_MUL, self.ty_f32, sinc_a, sinc_b);

        let w_non_out = self.select(self.ty_f32, is_out, self.c_f0, w);
        self.select(self.ty_f32, is_zero, self.c_f1, w_non_out)
    }

    fn sample_rgba8_lanczos2(
        &mut self,
        addr: u32,
        w_u: u32,
        w_max_i: u32,
        h_max_i: u32,
        x: u32,
        y: u32,
    ) -> [u32; 4] {
        let fx = self.glsl1(GLSL_FLOOR, self.ty_f32, x);
        let fy = self.glsl1(GLSL_FLOOR, self.ty_f32, y);
        let ix = self.f_to_s(fx);
        let iy = self.f_to_s(fy);

        let mut acc = [self.c_f0; 4];
        let mut w_sum = self.c_f0;

        for oy in -1i32..=2 {
            let c_oy = self.const_i32(oy);
            let iy_oy = self.binop(OP_I_ADD, self.ty_i32, iy, c_oy);
            let sy = self.clamp_i32_to_u32(iy_oy, h_max_i);
            let iy_oy_f = self.s_to_f(iy_oy);
            let dy_f = self.binop(OP_F_SUB, self.ty_f32, y, iy_oy_f);
            let wy = self.lanczos2_weight(dy_f);

            for ox in -1i32..=2 {
                let c_ox = self.const_i32(ox);
                let ix_ox = self.binop(OP_I_ADD, self.ty_i32, ix, c_ox);
                let sx = self.clamp_i32_to_u32(ix_ox, w_max_i);
                let ix_ox_f = self.s_to_f(ix_ox);
                let dx_f = self.binop(OP_F_SUB, self.ty_f32, x, ix_ox_f);
                let wx = self.lanczos2_weight(dx_f);
                let wxy = self.binop(OP_F_MUL, self.ty_f32, wy, wx);

                let p = self.load_rgba8_u32(addr, w_u, sx, sy);
                for ch in 0..4 {
                    let prod = self.binop(OP_F_MUL, self.ty_f32, p[ch], wxy);
                    acc[ch] = self.binop(OP_F_ADD, self.ty_f32, acc[ch], prod);
                }
                w_sum = self.binop(OP_F_ADD, self.ty_f32, w_sum, wxy);
            }
        }

        let c_eps = self.const_f32(1e-6);
        let abs_ws = self.glsl1(GLSL_FABS, self.ty_f32, w_sum);
        let valid_ws = self.binop(OP_F_ORD_GREATER_THAN, self.ty_bool, abs_ws, c_eps);
        let safe_ws = self.select(self.ty_f32, valid_ws, w_sum, self.c_f1);

        let mut out = [0u32; 4];
        for ch in 0..4 {
            let norm = self.binop(OP_F_DIV, self.ty_f32, acc[ch], safe_ws);
            let clamped = self.glsl3(GLSL_FCLAMP, self.ty_f32, norm, self.c_f0, self.c_f1);
            out[ch] = self.select(self.ty_f32, valid_ws, clamped, acc[ch]);
        }
        out
    }

    fn emit_bounds_guard(&mut self, x: u32, y: u32, w: u32, h: u32) {
        let in_x = self.binop(OP_U_LESS_THAN, self.ty_bool, x, w);
        let in_y = self.binop(OP_U_LESS_THAN, self.ty_bool, y, h);
        let in_bounds = self.binop(OP_LOGICAL_AND, self.ty_bool, in_x, in_y);
        let lbl_body = self.alloc();
        let lbl_ret = self.alloc();
        Self::emit(&mut self.body, OP_SELECTION_MERGE, &[lbl_ret, 0]);
        Self::emit(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[in_bounds, lbl_body, lbl_ret],
        );
        Self::emit(&mut self.body, OP_LABEL, &[lbl_ret]);
        Self::emit(&mut self.body, OP_RETURN, &[]);
        Self::emit(&mut self.body, OP_LABEL, &[lbl_body]);
    }
}

/// Build the SPIR-V 1.6 compute shader for **Pass 1 (`temporal_accum`)**.
///
/// Push constants:
/// - `c0..c7`: `[rw, rh, dw, dh, jitter_x_bits, jitter_y_bits, flags, quant_steps_bits]`
///   - `flags`: bit 0 = `has_valid_history`, bit 1 = `use_lanczos2`, bit 2 = `use_quantize`
/// - `s0` (member 8): `color_uav` (`u32[]` RGBA8 packed)
/// - `s1` (member 9): `mv_uav` (`vec2<f32>[]` RG32F)
/// - `s2` (member 10): `history_prev` (`vec4<f32>[]` RGBA32F)
/// - `u0` (member 11): `history_curr` (`vec4<f32>[]` RGBA32F)
pub fn build_temporal_accum_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new(8, 4);
    let rw = b.load_pc_u32(0);
    let rh = b.load_pc_u32(1);
    let dw = b.load_pc_u32(2);
    let dh = b.load_pc_u32(3);
    let jx = b.load_pc_f32(4);
    let jy = b.load_pc_f32(5);
    let flags = b.load_pc_u32(6);
    let quant_steps = b.load_pc_f32(7);

    let color_addr = b.load_pc_addr(8);
    let mv_addr = b.load_pc_addr(9);
    let hist_prev_addr = b.load_pc_addr(10);
    let hist_curr_addr = b.load_pc_addr(11);

    let (dx, dy) = b.global_id_xy();
    b.emit_bounds_guard(dx, dy, dw, dh);

    let rw_f = b.u_to_f(rw);
    let rh_f = b.u_to_f(rh);
    let dw_f = b.u_to_f(dw);
    let dh_f = b.u_to_f(dh);

    let rw_m1_u = b.binop(OP_I_SUB, b.ty_u32, rw, b.c_u1);
    let rh_m1_u = b.binop(OP_I_SUB, b.ty_u32, rh, b.c_u1);
    let dw_m1_u = b.binop(OP_I_SUB, b.ty_u32, dw, b.c_u1);
    let dh_m1_u = b.binop(OP_I_SUB, b.ty_u32, dh, b.c_u1);
    let rw_max_i = b.bitcast(b.ty_i32, rw_m1_u);
    let rh_max_i = b.bitcast(b.ty_i32, rh_m1_u);
    let dw_max_i = b.bitcast(b.ty_i32, dw_m1_u);
    let dh_max_i = b.bitcast(b.ty_i32, dh_m1_u);

    let scale_x = b.binop(OP_F_DIV, b.ty_f32, rw_f, dw_f);
    let scale_y = b.binop(OP_F_DIV, b.ty_f32, rh_f, dh_f);
    let inv_scale_x = b.binop(OP_F_DIV, b.ty_f32, dw_f, rw_f);
    let inv_scale_y = b.binop(OP_F_DIV, b.ty_f32, dh_f, rh_f);

    let dx_f = b.u_to_f(dx);
    let dy_f = b.u_to_f(dy);
    let dx_p = b.binop(OP_F_ADD, b.ty_f32, dx_f, b.c_f0_5);
    let dx_s = b.binop(OP_F_MUL, b.ty_f32, dx_p, scale_x);
    let rx_base = b.binop(OP_F_SUB, b.ty_f32, dx_s, b.c_f0_5);
    let rx = b.binop(OP_F_SUB, b.ty_f32, rx_base, jx);
    let dy_p = b.binop(OP_F_ADD, b.ty_f32, dy_f, b.c_f0_5);
    let dy_s = b.binop(OP_F_MUL, b.ty_f32, dy_p, scale_y);
    let ry_base = b.binop(OP_F_SUB, b.ty_f32, dy_s, b.c_f0_5);
    let ry = b.binop(OP_F_SUB, b.ty_f32, ry_base, jy);

    // Flag decoding
    let c_u2 = b.const_u32(2);
    let c_u4 = b.const_u32(4);
    let f_and_1 = b.binop(OP_BITWISE_AND, b.ty_u32, flags, b.c_u1);
    let f_and_2 = b.binop(OP_BITWISE_AND, b.ty_u32, flags, c_u2);
    let f_and_4 = b.binop(OP_BITWISE_AND, b.ty_u32, flags, c_u4);
    let has_hist = b.binop(OP_I_NOT_EQUAL, b.ty_bool, f_and_1, b.c_u0);
    let use_lanczos = b.binop(OP_I_NOT_EQUAL, b.ty_bool, f_and_2, b.c_u0);
    let use_quantize = b.binop(OP_I_NOT_EQUAL, b.ty_bool, f_and_4, b.c_u0);

    // Sample current color (Lanczos-2 if use_lanczos else bilinear)
    let lbl_lanczos = b.alloc();
    let lbl_bilin = b.alloc();
    let lbl_curr_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_curr_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[use_lanczos, lbl_lanczos, lbl_bilin],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_lanczos]);
    let curr_l = b.sample_rgba8_lanczos2(color_addr, rw, rw_max_i, rh_max_i, rx, ry);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_curr_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_bilin]);
    let curr_b = b.sample_rgba8_bilinear(color_addr, rw, rh, rw_max_i, rh_max_i, rx, ry);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_curr_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_curr_merge]);
    let mut curr = [0u32; 4];
    for ch in 0..4 {
        let phi = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_PHI,
            &[
                b.ty_f32,
                phi,
                curr_l[ch],
                lbl_lanczos,
                curr_b[ch],
                lbl_bilin,
            ],
        );
        curr[ch] = phi;
    }

    // Nearest render texel for MV & 3x3 neighborhood clamp
    let rx_r = b.glsl1(GLSL_ROUND, b.ty_f32, rx);
    let ry_r = b.glsl1(GLSL_ROUND, b.ty_f32, ry);
    let rx_round = b.f_to_s(rx_r);
    let ry_round = b.f_to_s(ry_r);
    let nx_i = b.glsl3(GLSL_SCLAMP, b.ty_i32, rx_round, b.c_i0, rw_max_i);
    let ny_i = b.glsl3(GLSL_SCLAMP, b.ty_i32, ry_round, b.c_i0, rh_max_i);
    let nx_u = b.bitcast(b.ty_u32, nx_i);
    let ny_u = b.bitcast(b.ty_u32, ny_i);
    let mv_row = b.binop(OP_I_MUL, b.ty_u32, ny_u, rw);
    let mv_idx = b.binop(OP_I_ADD, b.ty_u32, mv_row, nx_u);
    let (mvx, mvy) = b.load_psb_v2f32(mv_addr, mv_idx);

    let mvx_scaled = b.binop(OP_F_MUL, b.ty_f32, mvx, inv_scale_x);
    let mvy_scaled = b.binop(OP_F_MUL, b.ty_f32, mvy, inv_scale_y);
    let prev_dx = b.binop(OP_F_SUB, b.ty_f32, dx_f, mvx_scaled);
    let prev_dy = b.binop(OP_F_SUB, b.ty_f32, dy_f, mvy_scaled);

    let dw_m1_f = b.binop(OP_F_SUB, b.ty_f32, dw_f, b.c_f1);
    let dh_m1_f = b.binop(OP_F_SUB, b.ty_f32, dh_f, b.c_f1);
    let in_x0 = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, prev_dx, b.c_f0);
    let in_y0 = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, prev_dy, b.c_f0);
    let in_x1 = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, prev_dx, dw_m1_f);
    let in_y1 = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, prev_dy, dh_m1_f);
    let in_0 = b.binop(OP_LOGICAL_AND, b.ty_bool, in_x0, in_y0);
    let in_1 = b.binop(OP_LOGICAL_AND, b.ty_bool, in_x1, in_y1);
    let in_xy = b.binop(OP_LOGICAL_AND, b.ty_bool, in_0, in_1);
    let do_hist = b.binop(OP_LOGICAL_AND, b.ty_bool, has_hist, in_xy);

    let lbl_hist = b.alloc();
    let lbl_no_hist = b.alloc();
    let lbl_hist_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_hist_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[do_hist, lbl_hist, lbl_no_hist],
    );

    // Temporal history reprojection + 3x3 neighborhood clamp
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_hist]);
    let hist = b.sample_v4f32_bilinear(hist_prev_addr, dw, dw_max_i, dh_max_i, prev_dx, prev_dy);

    let mut nmin = [b.const_f32(1.0); 3];
    let mut nmax = [b.const_f32(0.0); 3];
    for oy in -1i32..=1 {
        let c_oy = b.const_i32(oy);
        let ny_oy = b.binop(OP_I_ADD, b.ty_i32, ny_i, c_oy);
        let sy = b.clamp_i32_to_u32(ny_oy, rh_max_i);
        for ox in -1i32..=1 {
            let c_ox = b.const_i32(ox);
            let nx_ox = b.binop(OP_I_ADD, b.ty_i32, nx_i, c_ox);
            let sx = b.clamp_i32_to_u32(nx_ox, rw_max_i);
            let p = b.load_rgba8_u32(color_addr, rw, sx, sy);
            for ch in 0..3 {
                nmin[ch] = b.glsl2(GLSL_FMIN, b.ty_f32, nmin[ch], p[ch]);
                nmax[ch] = b.glsl2(GLSL_FMAX, b.ty_f32, nmax[ch], p[ch]);
            }
        }
    }

    let c_200 = b.const_f32(200.0);
    let c_020 = b.const_f32(0.20);
    let c_024 = b.const_f32(0.24);
    let c_025 = b.const_f32(0.25);
    let is_fp8 = b.binop(OP_F_ORD_GREATER_THAN, b.ty_bool, quant_steps, c_200);
    let fsr4_alpha = b.select(b.ty_f32, is_fp8, c_020, c_024);
    let base_alpha = b.select(b.ty_f32, use_quantize, fsr4_alpha, c_025);
    let q_alpha = quantize_if_enabled(&mut b, base_alpha, quant_steps, use_quantize);

    let mut blended_h = [b.c_f1; 4];
    for ch in 0..3 {
        let clamped = b.glsl3(GLSL_FCLAMP, b.ty_f32, hist[ch], nmin[ch], nmax[ch]);
        let diff = b.binop(OP_F_SUB, b.ty_f32, curr[ch], clamped);
        let step = b.binop(OP_F_MUL, b.ty_f32, diff, q_alpha);
        let raw = b.binop(OP_F_ADD, b.ty_f32, clamped, step);
        blended_h[ch] = quantize_if_enabled(&mut b, raw, quant_steps, use_quantize);
    }
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_hist_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_no_hist]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_hist_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_hist_merge]);
    let mut final_accum = [0u32; 4];
    for ch in 0..4 {
        let phi = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_PHI,
            &[
                b.ty_f32,
                phi,
                blended_h[ch],
                lbl_hist,
                curr[ch],
                lbl_no_hist,
            ],
        );
        final_accum[ch] = phi;
    }

    let out_row = b.binop(OP_I_MUL, b.ty_u32, dy, dw);
    let out_idx = b.binop(OP_I_ADD, b.ty_u32, out_row, dx);
    b.store_psb_v4f32(hist_curr_addr, out_idx, final_accum);

    b.finish()
}

fn quantize_if_enabled(b: &mut SpvBuilder, val: u32, steps: u32, enabled: u32) -> u32 {
    let clamped = b.glsl3(GLSL_FCLAMP, b.ty_f32, val, b.c_f0, b.c_f1);
    let scaled = b.binop(OP_F_MUL, b.ty_f32, clamped, steps);
    let rounded = b.glsl1(GLSL_ROUND, b.ty_f32, scaled);
    let q = b.binop(OP_F_DIV, b.ty_f32, rounded, steps);
    let q_clamped = b.glsl3(GLSL_FCLAMP, b.ty_f32, q, b.c_f0, b.c_f1);
    b.select(b.ty_f32, enabled, q_clamped, val)
}

/// Build the SPIR-V 1.6 compute shader for **Pass 2 (`rcas_sharpen`)**.
///
/// Push constants:
/// - `c0..c3`: `[dw, dh, sharpness_bits, use_rcas_flag]`
/// - `s0` (member 4): `history_curr` (`vec4<f32>[]` RGBA32F)
/// - `u0` (member 5): `out_display_uav` (`u32[]` RGBA8 packed)
pub fn build_rcas_sharpen_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new(4, 2);
    let dw = b.load_pc_u32(0);
    let dh = b.load_pc_u32(1);
    let sharp_in = b.load_pc_f32(2);
    let pc3 = b.load_pc_u32(3);
    let use_rcas = b.binop(OP_I_NOT_EQUAL, b.ty_bool, pc3, b.c_u0);

    let accum_addr = b.load_pc_addr(4);
    let out_addr = b.load_pc_addr(5);

    let (dx, dy) = b.global_id_xy();
    b.emit_bounds_guard(dx, dy, dw, dh);

    let sharp = b.glsl3(GLSL_FCLAMP, b.ty_f32, sharp_in, b.c_f0, b.c_f1);
    let c_001 = b.const_f32(0.001);
    let do_sharpen = b.binop(OP_F_ORD_GREATER_THAN, b.ty_bool, sharp, c_001);

    let dw_m1 = b.binop(OP_I_SUB, b.ty_u32, dw, b.c_u1);
    let dh_m1 = b.binop(OP_I_SUB, b.ty_u32, dh, b.c_u1);

    let is_x0 = b.binop(OP_I_EQUAL, b.ty_bool, dx, b.c_u0);
    let is_y0 = b.binop(OP_I_EQUAL, b.ty_bool, dy, b.c_u0);
    let is_xmax = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, dx, dw_m1);
    let is_ymax = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, dy, dh_m1);

    let dx_m1 = b.binop(OP_I_SUB, b.ty_u32, dx, b.c_u1);
    let dx_p1 = b.binop(OP_I_ADD, b.ty_u32, dx, b.c_u1);
    let dy_m1 = b.binop(OP_I_SUB, b.ty_u32, dy, b.c_u1);
    let dy_p1 = b.binop(OP_I_ADD, b.ty_u32, dy, b.c_u1);
    let xm1 = b.select(b.ty_u32, is_x0, b.c_u0, dx_m1);
    let xp1 = b.select(b.ty_u32, is_xmax, dw_m1, dx_p1);
    let ym1 = b.select(b.ty_u32, is_y0, b.c_u0, dy_m1);
    let yp1 = b.select(b.ty_u32, is_ymax, dh_m1, dy_p1);

    let row_y = b.binop(OP_I_MUL, b.ty_u32, dy, dw);
    let row_ym1 = b.binop(OP_I_MUL, b.ty_u32, ym1, dw);
    let row_yp1 = b.binop(OP_I_MUL, b.ty_u32, yp1, dw);

    let idx_c = b.binop(OP_I_ADD, b.ty_u32, row_y, dx);
    let c = b.load_psb_v4f32(accum_addr, idx_c);

    let lbl_sharp = b.alloc();
    let lbl_no_sharp = b.alloc();
    let lbl_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[do_sharpen, lbl_sharp, lbl_no_sharp],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_sharp]);
    let idx_l = b.binop(OP_I_ADD, b.ty_u32, row_y, xm1);
    let idx_r = b.binop(OP_I_ADD, b.ty_u32, row_y, xp1);
    let idx_u = b.binop(OP_I_ADD, b.ty_u32, row_ym1, dx);
    let idx_d = b.binop(OP_I_ADD, b.ty_u32, row_yp1, dx);
    let l = b.load_psb_v4f32(accum_addr, idx_l);
    let r = b.load_psb_v4f32(accum_addr, idx_r);
    let u = b.load_psb_v4f32(accum_addr, idx_u);
    let d = b.load_psb_v4f32(accum_addr, idx_d);

    let c_025 = b.const_f32(0.25);
    let c_015 = b.const_f32(0.15);
    let c_035 = b.const_f32(0.35);
    let c_065 = b.const_f32(0.65);

    let mut sharp_rgb = [0u32; 3];
    for ch in 0..3 {
        let sum_lr = b.binop(OP_F_ADD, b.ty_f32, l[ch], r[ch]);
        let sum_ud = b.binop(OP_F_ADD, b.ty_f32, u[ch], d[ch]);
        let sum4 = b.binop(OP_F_ADD, b.ty_f32, sum_lr, sum_ud);
        let avg = b.binop(OP_F_MUL, b.ty_f32, sum4, c_025);

        // BuiltInTemporal CAS path
        let detail_cas = b.binop(OP_F_SUB, b.ty_f32, c[ch], avg);
        let sharp_cas = b.binop(OP_F_MUL, b.ty_f32, sharp, c_035);
        let cas_delta = b.binop(OP_F_MUL, b.ty_f32, detail_cas, sharp_cas);
        let out_cas_raw = b.binop(OP_F_ADD, b.ty_f32, c[ch], cas_delta);
        let out_cas = b.glsl3(GLSL_FCLAMP, b.ty_f32, out_cas_raw, b.c_f0, b.c_f1);

        // FSR 4 RCAS path
        let mut nmin = b.glsl2(GLSL_FMIN, b.ty_f32, l[ch], r[ch]);
        nmin = b.glsl2(GLSL_FMIN, b.ty_f32, nmin, u[ch]);
        nmin = b.glsl2(GLSL_FMIN, b.ty_f32, nmin, d[ch]);
        nmin = b.glsl2(GLSL_FMIN, b.ty_f32, nmin, c[ch]);

        let mut nmax = b.glsl2(GLSL_FMAX, b.ty_f32, l[ch], r[ch]);
        nmax = b.glsl2(GLSL_FMAX, b.ty_f32, nmax, u[ch]);
        nmax = b.glsl2(GLSL_FMAX, b.ty_f32, nmax, d[ch]);
        nmax = b.glsl2(GLSL_FMAX, b.ty_f32, nmax, c[ch]);

        let avg_minus_c = b.binop(OP_F_SUB, b.ty_f32, avg, c[ch]);
        let lobe = b.glsl1(GLSL_FABS, b.ty_f32, avg_minus_c);
        let span = b.binop(OP_F_SUB, b.ty_f32, nmax, nmin);
        let one_minus_span = b.binop(OP_F_SUB, b.ty_f32, b.c_f1, span);
        let clamped_oms = b.glsl3(GLSL_FCLAMP, b.ty_f32, one_minus_span, c_015, b.c_f1);
        let oms_sharp = b.binop(OP_F_MUL, b.ty_f32, clamped_oms, sharp);
        let adaptive = b.binop(OP_F_MUL, b.ty_f32, oms_sharp, c_065);
        let half_lobe = b.binop(OP_F_MUL, b.ty_f32, lobe, b.c_f0_5);
        let lobe_scale = b.binop(OP_F_ADD, b.ty_f32, b.c_f1, half_lobe);
        let detail_rcas = b.binop(OP_F_MUL, b.ty_f32, detail_cas, lobe_scale);
        let rcas_delta = b.binop(OP_F_MUL, b.ty_f32, detail_rcas, adaptive);
        let out_rcas_raw = b.binop(OP_F_ADD, b.ty_f32, c[ch], rcas_delta);
        let out_rcas = b.glsl3(GLSL_FCLAMP, b.ty_f32, out_rcas_raw, b.c_f0, b.c_f1);

        sharp_rgb[ch] = b.select(b.ty_f32, use_rcas, out_rcas, out_cas);
    }
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_no_sharp]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_merge]);
    let mut final_rgb = [0u32; 3];
    for ch in 0..3 {
        let phi = b.alloc();
        SpvBuilder::emit(
            &mut b.body,
            OP_PHI,
            &[b.ty_f32, phi, sharp_rgb[ch], lbl_sharp, c[ch], lbl_no_sharp],
        );
        final_rgb[ch] = phi;
    }

    let packed = b.pack_rgba8([final_rgb[0], final_rgb[1], final_rgb[2], b.c_f1]);
    b.store_psb_u32(out_addr, idx_c, packed);

    b.finish()
}

/// Build the SPIR-V 1.6 compute shader for **Pass 3 (`fsr4_fg_split`)**.
///
/// Computes motion-compensated `t = 0.5` midpoint Frame Generation and writes
/// the 3-band split-screen (Left: native nearest | Middle: FSR 4 + RCAS |
/// Right: Frame Gen `t = 0.5`) with crisp 2 px divider bars directly to
/// `final_display_uav`.
///
/// Push constants:
/// - `c0..c7`: `[rw, rh, dw, dh, has_prev_flag, 0, 0, 0]`
/// - `s0` (member 8): `prev_display_uav` (`u32[]` RGBA8 packed)
/// - `s1` (member 9): `curr_display_uav` (`u32[]` RGBA8 packed)
/// - `s2` (member 10): `mv_uav` (`vec2<f32>[]` RG32F)
/// - `s3` (member 11): `color_uav` (`u32[]` RGBA8 packed, native `rw x rh`)
/// - `u0` (member 12): `final_display_uav` (`u32[]` RGBA8 packed)
pub fn build_fsr4_fg_split_spirv() -> Vec<u32> {
    let mut b = SpvBuilder::new(8, 5);
    let rw = b.load_pc_u32(0);
    let rh = b.load_pc_u32(1);
    let dw = b.load_pc_u32(2);
    let dh = b.load_pc_u32(3);
    let pc4 = b.load_pc_u32(4);
    let has_prev = b.binop(OP_I_NOT_EQUAL, b.ty_bool, pc4, b.c_u0);

    let prev_addr = b.load_pc_addr(8);
    let curr_addr = b.load_pc_addr(9);
    let mv_addr = b.load_pc_addr(10);
    let color_addr = b.load_pc_addr(11);
    let final_addr = b.load_pc_addr(12);

    let (x, y) = b.global_id_xy();
    b.emit_bounds_guard(x, y, dw, dh);

    let row_d = b.binop(OP_I_MUL, b.ty_u32, y, dw);
    let idx_d = b.binop(OP_I_ADD, b.ty_u32, row_d, x);

    // Nearest render-res coords for left band and MV lookup
    let x_rw = b.binop(OP_I_MUL, b.ty_u32, x, rw);
    let y_rh = b.binop(OP_I_MUL, b.ty_u32, y, rh);
    let sx_raw = b.binop(OP_U_DIV, b.ty_u32, x_rw, dw);
    let sy_raw = b.binop(OP_U_DIV, b.ty_u32, y_rh, dh);
    let rw_m1 = b.binop(OP_I_SUB, b.ty_u32, rw, b.c_u1);
    let rh_m1 = b.binop(OP_I_SUB, b.ty_u32, rh, b.c_u1);
    let sx_over = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, sx_raw, rw_m1);
    let sy_over = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, sy_raw, rh_m1);
    let sx = b.select(b.ty_u32, sx_over, rw_m1, sx_raw);
    let sy = b.select(b.ty_u32, sy_over, rh_m1, sy_raw);
    let row_r = b.binop(OP_I_MUL, b.ty_u32, sy, rw);
    let idx_r = b.binop(OP_I_ADD, b.ty_u32, row_r, sx);

    // Band boundaries: 2px dividers at ~1/3 and ~2/3 of display width
    // (for dw=256: [84, 86) and [170, 172)).
    let c_u2 = b.const_u32(2);
    let c_u3 = b.const_u32(3);
    let dw_div3 = b.binop(OP_U_DIV, b.ty_u32, dw, c_u3);
    let c_84 = b.binop(OP_I_SUB, b.ty_u32, dw_div3, b.c_u1);
    let c_86 = b.binop(OP_I_ADD, b.ty_u32, c_84, c_u2);
    let dw_mul2 = b.binop(OP_I_MUL, b.ty_u32, dw, c_u2);
    let c_170 = b.binop(OP_U_DIV, b.ty_u32, dw_mul2, c_u3);
    let c_172 = b.binop(OP_I_ADD, b.ty_u32, c_170, c_u2);
    let c_div_rgba = b.const_u32(0xFFFF_F2DC); // (220, 242, 255, 255)

    let lt_84 = b.binop(OP_U_LESS_THAN, b.ty_bool, x, c_84);
    let lt_86 = b.binop(OP_U_LESS_THAN, b.ty_bool, x, c_86);
    let lt_170 = b.binop(OP_U_LESS_THAN, b.ty_bool, x, c_170);
    let lt_172 = b.binop(OP_U_LESS_THAN, b.ty_bool, x, c_172);

    let ge_84 = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, x, c_84);
    let ge_170 = b.binop(OP_U_GREATER_THAN_EQUAL, b.ty_bool, x, c_170);
    let is_div1 = b.binop(OP_LOGICAL_AND, b.ty_bool, ge_84, lt_86);
    let is_div2 = b.binop(OP_LOGICAL_AND, b.ty_bool, ge_170, lt_172);
    let is_divider = b.select(b.ty_bool, is_div1, b.c_true, is_div2);

    let lbl_div = b.alloc();
    let lbl_not_div = b.alloc();
    let lbl_left = b.alloc();
    let lbl_mid_or_right = b.alloc();
    let lbl_mid = b.alloc();
    let lbl_right = b.alloc();
    let lbl_fg_compute = b.alloc();
    let lbl_fg_copy = b.alloc();
    let lbl_merge = b.alloc();

    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[is_divider, lbl_div, lbl_not_div],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_div]);
    b.store_psb_u32(final_addr, idx_d, c_div_rgba);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_not_div]);
    let lbl_left_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_left_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[lt_84, lbl_left, lbl_mid_or_right],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_left]);
    let native_px = b.load_psb_u32(color_addr, idx_r);
    b.store_psb_u32(final_addr, idx_d, native_px);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_left_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_mid_or_right]);
    let lbl_mid_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_mid_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[lt_170, lbl_mid, lbl_right],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_mid]);
    let mid_px = b.load_psb_u32(curr_addr, idx_d);
    b.store_psb_u32(final_addr, idx_d, mid_px);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_mid_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_right]);
    let lbl_fg_merge = b.alloc();
    SpvBuilder::emit(&mut b.body, OP_SELECTION_MERGE, &[lbl_fg_merge, 0]);
    SpvBuilder::emit(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[has_prev, lbl_fg_compute, lbl_fg_copy],
    );

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_fg_copy]);
    let copy_px = b.load_psb_u32(curr_addr, idx_d);
    b.store_psb_u32(final_addr, idx_d, copy_px);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_fg_merge]);

    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_fg_compute]);
    let (mvx_r, mvy_r) = b.load_psb_v2f32(mv_addr, idx_r);
    let dw_f = b.u_to_f(dw);
    let dh_f = b.u_to_f(dh);
    let rw_f = b.u_to_f(rw);
    let rh_f = b.u_to_f(rh);
    let sx_scale = b.binop(OP_F_DIV, b.ty_f32, dw_f, rw_f);
    let sy_scale = b.binop(OP_F_DIV, b.ty_f32, dh_f, rh_f);
    let mvx = b.binop(OP_F_MUL, b.ty_f32, mvx_r, sx_scale);
    let mvy = b.binop(OP_F_MUL, b.ty_f32, mvy_r, sy_scale);
    let half_mvx = b.binop(OP_F_MUL, b.ty_f32, mvx, b.c_f0_5);
    let half_mvy = b.binop(OP_F_MUL, b.ty_f32, mvy, b.c_f0_5);

    let fx = b.u_to_f(x);
    let fy = b.u_to_f(y);
    let px_prev = b.binop(OP_F_SUB, b.ty_f32, fx, half_mvx);
    let py_prev = b.binop(OP_F_SUB, b.ty_f32, fy, half_mvy);
    let px_curr = b.binop(OP_F_ADD, b.ty_f32, fx, half_mvx);
    let py_curr = b.binop(OP_F_ADD, b.ty_f32, fy, half_mvy);

    let max_x = b.binop(OP_F_SUB, b.ty_f32, dw_f, b.c_f1);
    let max_y = b.binop(OP_F_SUB, b.ty_f32, dh_f, b.c_f1);
    let prev_in = {
        let a = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, px_prev, b.c_f0);
        let c = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, py_prev, b.c_f0);
        let d = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, px_prev, max_x);
        let e = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, py_prev, max_y);
        let ac = b.binop(OP_LOGICAL_AND, b.ty_bool, a, c);
        let de = b.binop(OP_LOGICAL_AND, b.ty_bool, d, e);
        b.binop(OP_LOGICAL_AND, b.ty_bool, ac, de)
    };
    let curr_in = {
        let a = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, px_curr, b.c_f0);
        let c = b.binop(OP_F_ORD_GREATER_THAN_EQUAL, b.ty_bool, py_curr, b.c_f0);
        let d = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, px_curr, max_x);
        let e = b.binop(OP_F_ORD_LESS_THAN_EQUAL, b.ty_bool, py_curr, max_y);
        let ac = b.binop(OP_LOGICAL_AND, b.ty_bool, a, c);
        let de = b.binop(OP_LOGICAL_AND, b.ty_bool, d, e);
        b.binop(OP_LOGICAL_AND, b.ty_bool, ac, de)
    };

    let dw_m1_fg = b.binop(OP_I_SUB, b.ty_u32, dw, b.c_u1);
    let dh_m1_fg = b.binop(OP_I_SUB, b.ty_u32, dh, b.c_u1);
    let dw_max_i = b.bitcast(b.ty_i32, dw_m1_fg);
    let dh_max_i = b.bitcast(b.ty_i32, dh_m1_fg);
    let samp_prev =
        b.sample_rgba8_bilinear(prev_addr, dw, dh, dw_max_i, dh_max_i, px_prev, py_prev);
    let samp_curr =
        b.sample_rgba8_bilinear(curr_addr, dw, dh, dw_max_i, dh_max_i, px_curr, py_curr);
    let fallback_curr = b.load_rgba8_u32(curr_addr, dw, x, y);

    let both_in = b.binop(OP_LOGICAL_AND, b.ty_bool, prev_in, curr_in);
    let mut fg_rgba = [0u32; 4];
    for ch in 0..4 {
        let sum_pc = b.binop(OP_F_ADD, b.ty_f32, samp_prev[ch], samp_curr[ch]);
        let avg = b.binop(OP_F_MUL, b.ty_f32, sum_pc, b.c_f0_5);
        let only_curr = b.select(b.ty_f32, curr_in, samp_curr[ch], fallback_curr[ch]);
        let one_in = b.select(b.ty_f32, prev_in, samp_prev[ch], only_curr);
        fg_rgba[ch] = b.select(b.ty_f32, both_in, avg, one_in);
    }
    let fg_packed = b.pack_rgba8(fg_rgba);
    b.store_psb_u32(final_addr, idx_d, fg_packed);

    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_fg_merge]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_fg_merge]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_mid_merge]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_mid_merge]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_left_merge]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_left_merge]);
    SpvBuilder::emit(&mut b.body, OP_BRANCH, &[lbl_merge]);
    SpvBuilder::emit(&mut b.body, OP_LABEL, &[lbl_merge]);

    b.finish()
}

/// Parameters for a single GPU temporal upscaling (+ optional Frame Gen) pass.
#[derive(Debug, Clone, Copy)]
pub struct GpuUpscaleParams {
    pub render_size: [u32; 2],
    pub display_size: [u32; 2],
    pub jitter_px: [f32; 2],
    pub sharpness: f32,
    pub reset: bool,
    pub use_fsr4: bool,
    pub fsr4_tier: Fsr4Tier,
}

/// Reusable GPU compute pipelines and ping-pong buffers for temporal upscaling
/// and Frame Generation on `HostGpu`.
pub struct GpuUpscalePipelines {
    _accum_rs: RootSignatureId,
    accum_pso: ComputePipelineId,
    _rcas_rs: RootSignatureId,
    rcas_pso: ComputePipelineId,
    _fg_rs: RootSignatureId,
    fg_pso: ComputePipelineId,

    history_a: BufferId,
    history_b: BufferId,
    history_flip: bool,

    upscaled_a: BufferId,
    upscaled_b: BufferId,
    upscaled_flip: bool,

    pub final_display_uav: BufferId,
    pub final_display_state: ResourceState,
    upscaled_a_state: ResourceState,
    upscaled_b_state: ResourceState,
    history_a_state: ResourceState,
    history_b_state: ResourceState,

    has_valid_history: bool,
    has_prev_display: bool,
    display_pixels: u64,
}

impl GpuUpscalePipelines {
    /// Allocate GPU compute pipelines and ping-pong buffers for `width x height`.
    pub fn new(host: &Arc<dyn HostGpu>, width: u32, height: u32) -> Result<Self> {
        let display_pixels = u64::from(width) * u64::from(height);
        let accum_spirv = build_temporal_accum_spirv();
        let rcas_spirv = build_rcas_sharpen_spirv();
        let fg_spirv = build_fsr4_fg_split_spirv();

        let accum_rs = host.create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 2,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))?;
        let accum_pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
            accum_rs,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&accum_spirv),
                "main",
            ),
        ))?;

        let rcas_rs = host.create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))?;
        let rcas_pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
            rcas_rs,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&rcas_spirv), "main"),
        ))?;

        let fg_rs = host.create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 2,
                register_space: 0,
            },
            RootParameter::Srv {
                shader_register: 3,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ]))?;
        let fg_pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
            fg_rs,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&fg_spirv), "main"),
        ))?;

        let rw_srv_uav = BufferUsage {
            copy_source: true,
            shader_read: true,
            unordered_access: true,
            ..BufferUsage::NONE
        };

        let history_a = host.create_buffer(
            &BufferDesc::new(display_pixels * 16, rw_srv_uav).in_memory(MemoryClass::Device),
        )?;
        let history_b = host.create_buffer(
            &BufferDesc::new(display_pixels * 16, rw_srv_uav).in_memory(MemoryClass::Device),
        )?;
        let upscaled_a = host.create_buffer(
            &BufferDesc::new(display_pixels * 4, rw_srv_uav).in_memory(MemoryClass::Device),
        )?;
        let upscaled_b = host.create_buffer(
            &BufferDesc::new(display_pixels * 4, rw_srv_uav).in_memory(MemoryClass::Device),
        )?;
        let final_display_uav = host.create_buffer(
            &BufferDesc::new(display_pixels * 4, rw_srv_uav).in_memory(MemoryClass::Device),
        )?;

        Ok(Self {
            _accum_rs: accum_rs,
            accum_pso,
            _rcas_rs: rcas_rs,
            rcas_pso,
            _fg_rs: fg_rs,
            fg_pso,
            history_a,
            history_b,
            history_flip: false,
            upscaled_a,
            upscaled_b,
            upscaled_flip: false,
            final_display_uav,
            final_display_state: ResourceState::Common,
            upscaled_a_state: ResourceState::Common,
            upscaled_b_state: ResourceState::Common,
            history_a_state: ResourceState::Common,
            history_b_state: ResourceState::Common,
            has_valid_history: false,
            has_prev_display: false,
            display_pixels,
        })
    }

    /// Reset temporal history and Frame-Gen previous frame state.
    pub fn reset(&mut self) {
        self.has_valid_history = false;
        self.has_prev_display = false;
    }

    fn record_upscale_into(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
        color_uav: BufferId,
        mv_uav: BufferId,
        out_uav: BufferId,
        out_state: &mut ResourceState,
        params: &GpuUpscaleParams,
    ) -> Result<()> {
        let [rw, rh] = params.render_size;
        let [dw, dh] = params.display_size;
        let r_pixels = u64::from(rw) * u64::from(rh);
        let d_pixels = self.display_pixels;

        let (hist_prev, hist_prev_state, hist_curr, hist_curr_state) = if self.history_flip {
            (
                self.history_b,
                &mut self.history_b_state,
                self.history_a,
                &mut self.history_a_state,
            )
        } else {
            (
                self.history_a,
                &mut self.history_a_state,
                self.history_b,
                &mut self.history_b_state,
            )
        };

        let mut barriers = Vec::with_capacity(3);
        if *hist_prev_state != ResourceState::ShaderResource {
            barriers.push(Barrier::buffer(
                hist_prev,
                *hist_prev_state,
                ResourceState::ShaderResource,
            ));
            *hist_prev_state = ResourceState::ShaderResource;
        }
        if *hist_curr_state != ResourceState::UnorderedAccess {
            barriers.push(Barrier::buffer(
                hist_curr,
                *hist_curr_state,
                ResourceState::UnorderedAccess,
            ));
            *hist_curr_state = ResourceState::UnorderedAccess;
        }
        if !barriers.is_empty() {
            host.barriers(cmd, &barriers)?;
        }

        let use_hist = !params.reset && self.has_valid_history;
        let flags = u32::from(use_hist)
            | (u32::from(params.use_fsr4) << 1)
            | (u32::from(params.use_fsr4) << 2);
        let quant_steps = match params.fsr4_tier {
            Fsr4Tier::Fp8Rdna4 => 240.0f32,
            Fsr4Tier::Int8Compute => 127.0f32,
        };

        host.bind_compute_pipeline(cmd, self.accum_pso)?;
        host.set_root_constants(
            cmd,
            RootConstants::new(
                0,
                &[
                    rw,
                    rh,
                    dw,
                    dh,
                    params.jitter_px[0].to_bits(),
                    params.jitter_px[1].to_bits(),
                    flags,
                    quant_steps.to_bits(),
                ],
            ),
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 1,
                address: host.buffer_address(color_uav)?,
                size: r_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 2,
                address: host.buffer_address(mv_uav)?,
                size: r_pixels * 8,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 3,
                address: host.buffer_address(hist_prev)?,
                size: d_pixels * 16,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 4,
                address: host.buffer_address(hist_curr)?,
                size: d_pixels * 16,
            },
        )?;
        let gx = dw.div_ceil(8);
        let gy = dh.div_ceil(8);
        host.dispatch(cmd, DispatchArgs::new(gx, gy, 1))?;

        // Pass 2: RCAS / CAS sharpen
        let mut rcas_barriers = vec![Barrier::buffer(
            hist_curr,
            ResourceState::UnorderedAccess,
            ResourceState::ShaderResource,
        )];
        *hist_curr_state = ResourceState::ShaderResource;
        if *out_state != ResourceState::UnorderedAccess {
            rcas_barriers.push(Barrier::buffer(
                out_uav,
                *out_state,
                ResourceState::UnorderedAccess,
            ));
            *out_state = ResourceState::UnorderedAccess;
        }
        host.barriers(cmd, &rcas_barriers)?;

        host.bind_compute_pipeline(cmd, self.rcas_pso)?;
        host.set_root_constants(
            cmd,
            RootConstants::new(
                0,
                &[
                    dw,
                    dh,
                    params.sharpness.to_bits(),
                    u32::from(params.use_fsr4),
                ],
            ),
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 1,
                address: host.buffer_address(hist_curr)?,
                size: d_pixels * 16,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 2,
                address: host.buffer_address(out_uav)?,
                size: d_pixels * 4,
            },
        )?;
        host.dispatch(cmd, DispatchArgs::new(gx, gy, 1))?;

        self.history_flip = !self.history_flip;
        self.has_valid_history = true;
        Ok(())
    }

    /// Record GPU temporal upscaling (+ CAS/RCAS) into `self.final_display_uav`
    /// and leave `self.final_display_uav` in `ResourceState::CopySource`.
    pub fn record_temporal_upscale(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
        color_uav: BufferId,
        mv_uav: BufferId,
        params: &GpuUpscaleParams,
    ) -> Result<()> {
        let out_uav = self.final_display_uav;
        let mut out_state = self.final_display_state;
        self.record_upscale_into(
            host,
            cmd,
            color_uav,
            mv_uav,
            out_uav,
            &mut out_state,
            params,
        )?;
        host.barriers(
            cmd,
            &[Barrier::buffer(
                out_uav,
                out_state,
                ResourceState::CopySource,
            )],
        )?;
        self.final_display_state = ResourceState::CopySource;
        Ok(())
    }

    /// Record GPU FSR 4 temporal upscaling + `t = 0.5` Frame Generation +
    /// 3-band split-screen compositing into `self.final_display_uav`, leaving
    /// `self.final_display_uav` in `ResourceState::CopySource`.
    pub fn record_fsr4_fg_split(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
        color_uav: BufferId,
        mv_uav: BufferId,
        params: &GpuUpscaleParams,
    ) -> Result<()> {
        let [rw, rh] = params.render_size;
        let [dw, dh] = params.display_size;
        let r_pixels = u64::from(rw) * u64::from(rh);
        let d_pixels = self.display_pixels;

        let (prev_uav, mut prev_state, curr_uav, mut curr_state) = if self.upscaled_flip {
            (
                self.upscaled_b,
                self.upscaled_b_state,
                self.upscaled_a,
                self.upscaled_a_state,
            )
        } else {
            (
                self.upscaled_a,
                self.upscaled_a_state,
                self.upscaled_b,
                self.upscaled_b_state,
            )
        };

        self.record_upscale_into(
            host,
            cmd,
            color_uav,
            mv_uav,
            curr_uav,
            &mut curr_state,
            params,
        )?;

        let mut fg_barriers = Vec::with_capacity(3);
        if prev_state != ResourceState::ShaderResource {
            fg_barriers.push(Barrier::buffer(
                prev_uav,
                prev_state,
                ResourceState::ShaderResource,
            ));
            prev_state = ResourceState::ShaderResource;
        }
        if curr_state != ResourceState::ShaderResource {
            fg_barriers.push(Barrier::buffer(
                curr_uav,
                curr_state,
                ResourceState::ShaderResource,
            ));
            curr_state = ResourceState::ShaderResource;
        }
        if self.final_display_state != ResourceState::UnorderedAccess {
            fg_barriers.push(Barrier::buffer(
                self.final_display_uav,
                self.final_display_state,
                ResourceState::UnorderedAccess,
            ));
            self.final_display_state = ResourceState::UnorderedAccess;
        }
        if !fg_barriers.is_empty() {
            host.barriers(cmd, &fg_barriers)?;
        }

        let has_prev_flag = u32::from(!params.reset && self.has_prev_display);
        host.bind_compute_pipeline(cmd, self.fg_pso)?;
        host.set_root_constants(
            cmd,
            RootConstants::new(0, &[rw, rh, dw, dh, has_prev_flag, 0, 0, 0]),
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 1,
                address: host.buffer_address(prev_uav)?,
                size: d_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 2,
                address: host.buffer_address(curr_uav)?,
                size: d_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 3,
                address: host.buffer_address(mv_uav)?,
                size: r_pixels * 8,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 4,
                address: host.buffer_address(color_uav)?,
                size: r_pixels * 4,
            },
        )?;
        host.set_root_descriptor(
            cmd,
            RootDescriptor {
                parameter: 5,
                address: host.buffer_address(self.final_display_uav)?,
                size: d_pixels * 4,
            },
        )?;
        host.dispatch(cmd, DispatchArgs::new(dw.div_ceil(8), dh.div_ceil(8), 1))?;

        host.barriers(
            cmd,
            &[Barrier::buffer(
                self.final_display_uav,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )],
        )?;
        self.final_display_state = ResourceState::CopySource;

        if self.upscaled_flip {
            self.upscaled_b_state = prev_state;
            self.upscaled_a_state = curr_state;
        } else {
            self.upscaled_a_state = prev_state;
            self.upscaled_b_state = curr_state;
        }
        self.upscaled_flip = !self.upscaled_flip;
        self.has_prev_display = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_spirv_val() -> Option<std::path::PathBuf> {
        if let Ok(path) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path) {
                let candidate = dir.join(if cfg!(windows) {
                    "spirv-val.exe"
                } else {
                    "spirv-val"
                });
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        if let Ok(sdk_dir) = std::env::var("VULKAN_SDK") {
            let sdk_candidate = std::path::Path::new(&sdk_dir)
                .join(if cfg!(windows) { "Bin" } else { "bin" })
                .join(if cfg!(windows) {
                    "spirv-val.exe"
                } else {
                    "spirv-val"
                });
            if sdk_candidate.is_file() {
                return Some(sdk_candidate);
            }
        }
        None
    }

    #[test]
    fn all_three_gpu_upscale_spirv_modules_are_valid() {
        let modules = [
            ("temporal_accum", build_temporal_accum_spirv()),
            ("rcas_sharpen", build_rcas_sharpen_spirv()),
            ("fsr4_fg_split", build_fsr4_fg_split_spirv()),
        ];

        let spirv_val = find_spirv_val();
        for (name, words) in modules {
            assert_eq!(words[0], SPV_MAGIC, "{name}: bad SPIR-V magic");
            assert_eq!(words[1], SPV_VERSION_1_6, "{name}: expected SPIR-V 1.6");
            assert!(words.len() > 32, "{name}: unexpectedly small SPIR-V");

            if let Some(ref val) = spirv_val {
                let tmp = std::env::temp_dir().join(format!("nyxia_{name}.spv"));
                let mut bytes = Vec::with_capacity(words.len() * 4);
                for w in &words {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                std::fs::write(&tmp, &bytes).expect("write temp spirv");
                let out = std::process::Command::new(val)
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&tmp)
                    .output()
                    .expect("run spirv-val");
                let _ = std::fs::remove_file(&tmp);
                assert!(
                    out.status.success(),
                    "spirv-val failed for {name}:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}
