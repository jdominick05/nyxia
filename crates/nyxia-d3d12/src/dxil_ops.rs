//! Clean-room lowering for standard SM 6.0+ `dx.op.*` intrinsics (Batch 1) and
//! LLVM intrinsics (`llvm.copysign.f32`) in the DXIL -> SPIR-V 1.6 translator.
//!
//! Kept separate from `dxil.rs` so future intrinsic batches can follow the same
//! sibling-module layout without growing `dxil.rs`.

use std::collections::{HashMap, HashSet};

use gantry_host_api::pipeline::ShaderStage;

use crate::dxbc::SpvBuilder;
use crate::dxil::{
    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC,
    CAP_GROUP_NON_UNIFORM_BALLOT, DEC_BUILTIN, DxilModule, DxilVal, LlvmConst, LlvmFunction,
    LlvmType, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_DECORATE, OP_EXT_INST, OP_GROUP_NON_UNIFORM_F_ADD,
    OP_GROUP_NON_UNIFORM_F_MUL, OP_GROUP_NON_UNIFORM_I_ADD, OP_GROUP_NON_UNIFORM_I_MUL, OP_I_EQUAL,
    OP_I_SUB, OP_LOAD, OP_SELECT, OP_VARIABLE, SC_INPUT, SpirvScalarTy, llvm_function_type,
    reject_u64_dxop, resolve_dxil_val, types_compatible,
};
use crate::shader::ShaderBridgeError;

// Batch 1 standard DXIL opcodes.
pub(crate) const DXOP_COUNTBITS: u32 = 31;
pub(crate) const DXOP_FIRSTBIT_LO: u32 = 32;
pub(crate) const DXOP_FIRSTBIT_HI: u32 = 33;
pub(crate) const DXOP_IBFE: u32 = 51;
pub(crate) const DXOP_UBFE: u32 = 52;
pub(crate) const DXOP_FLATTENED_THREAD_ID_IN_GROUP: u32 = 96;
pub(crate) const DXOP_WAVE_IS_FIRST_LANE: u32 = 110;
pub(crate) const DXOP_WAVE_ACTIVE_BALLOT: u32 = 116;
pub(crate) const DXOP_WAVE_PREFIX_OP: u32 = 121;
pub(crate) const DXOP_LEGACY_F32_TO_F16: u32 = 130;
pub(crate) const DXOP_LEGACY_F16_TO_F32: u32 = 131;
pub(crate) const DXOP_WAVE_ALL_BIT_COUNT: u32 = 135;
pub(crate) const DXOP_WAVE_PREFIX_BIT_COUNT: u32 = 136;

// SPIR-V opcodes local to this batch.
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
// OpBitCount is 205 (207 is OpDPdx).
const OP_BIT_COUNT: u16 = 205;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;

// GLSL.std.450 extended instruction numbers local to this batch.
const GLSL_UMIN: u32 = 38;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_U_MSB: u32 = 75;

// SPIR-V built-in, scope, and group-operation constants.
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;

/// Returns `true` if `opcode` belongs to standard `dx.op.*` lowering Batch 1.
pub(crate) const fn is_std_op_batch1(opcode: u32) -> bool {
    matches!(
        opcode,
        DXOP_COUNTBITS
            | DXOP_FIRSTBIT_LO
            | DXOP_FIRSTBIT_HI
            | DXOP_IBFE
            | DXOP_UBFE
            | DXOP_FLATTENED_THREAD_ID_IN_GROUP
            | DXOP_WAVE_IS_FIRST_LANE
            | DXOP_WAVE_ACTIVE_BALLOT
            | DXOP_WAVE_PREFIX_OP
            | DXOP_LEGACY_F32_TO_F16
            | DXOP_LEGACY_F16_TO_F32
            | DXOP_WAVE_ALL_BIT_COUNT
            | DXOP_WAVE_PREFIX_BIT_COUNT
    )
}

/// Supported bodyless LLVM intrinsics lowered directly to SPIR-V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LlvmIntrinsicKind {
    CopysignF32,
}

/// Classifies a function symbol name if it is a supported LLVM intrinsic.
pub(crate) fn llvm_intrinsic_kind(name: &str) -> Option<LlvmIntrinsicKind> {
    match name {
        "llvm.copysign.f32" => Some(LlvmIntrinsicKind::CopysignF32),
        _ => None,
    }
}

/// Validates a call to a classified LLVM intrinsic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_llvm_intrinsic_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: LlvmIntrinsicKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    if !callee_fn.is_proto || !callee_fn.blocks.is_empty() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "defined LLVM intrinsic in DXIL",
        ));
    }
    let (ret, params, vararg) = llvm_function_type(module, callee_fn.ty_id)?;
    if vararg {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "varargs function call in DXIL",
        ));
    }
    if let Some(fid) = fnty {
        let (fret, fparams, fvararg) = llvm_function_type(module, fid)?;
        if module.types.get(fret).is_none()
            || fparams.iter().any(|&p| module.types.get(p).is_none())
        {
            return Err(ShaderBridgeError::Malformed(
                "missing DXIL type in callable signature",
            ));
        }
        if fvararg {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "varargs function call in DXIL",
            ));
        }
        if !types_compatible(module, fret, ret)
            || fparams.len() != params.len()
            || fparams
                .iter()
                .zip(params.iter())
                .any(|(&a, &b)| !types_compatible(module, a, b))
        {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported LLVM intrinsic signature in DXIL",
            ));
        }
    }
    match kind {
        LlvmIntrinsicKind::CopysignF32 => {
            if res_id == usize::MAX {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported LLVM intrinsic signature in DXIL",
                ));
            }
            let is_f32 = |tid: usize| matches!(module.types.get(tid), Some(LlvmType::Float));
            if !is_f32(ret) || !is_f32(call_ty) || params.len() != 2 || args.len() != 2 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported LLVM intrinsic signature in DXIL",
                ));
            }
            if !params.iter().all(|&p| is_f32(p)) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported LLVM intrinsic signature in DXIL",
                ));
            }
            for &arg in args {
                let arg_ty = caller
                    .val_types
                    .get(arg)
                    .copied()
                    .ok_or(ShaderBridgeError::Malformed("DXIL unresolved argument"))?;
                if !is_f32(arg_ty) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported LLVM intrinsic signature in DXIL",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Checks Batch-1 `dx.op.*` constant-operand variants for the offline IR audit.
pub(crate) fn audit_std_dxop_variant(
    dxop: u32,
    args: &[usize],
    get_const_u32: impl Fn(usize) -> Option<u32>,
) -> Option<&'static str> {
    match dxop {
        DXOP_WAVE_PREFIX_OP => {
            if let Some(op_kind) = args.get(2).and_then(|&a| get_const_u32(a))
                && op_kind > 1
            {
                return Some("op_kind_gt_1");
            }
            if let Some(sop_kind) = args.get(3).and_then(|&a| get_const_u32(a))
                && sop_kind > 1
            {
                return Some("sop_kind_gt_1");
            }
            None
        }
        _ => None,
    }
}

/// Pre-emitted SPIR-V type and constant IDs shared with intrinsic lowering helpers.
#[derive(Clone, Copy)]
pub(crate) struct DxilOpTypes {
    pub(crate) ty_void: u32,
    pub(crate) ty_bool: u32,
    pub(crate) ty_u32: u32,
    pub(crate) ty_i32: u32,
    pub(crate) ty_f32: u32,
    pub(crate) ty_v2u32: u32,
    pub(crate) ty_v2f32: u32,
    pub(crate) ty_v4u32: u32,
    pub(crate) ptr_in_u32: u32,
    pub(crate) glsl_ext: u32,
    pub(crate) c_u32_0: u32,
    pub(crate) c_f32_0: u32,
    pub(crate) c_bool_false: u32,
    pub(crate) c_v2u32_0: u32,
}

/// Borrowed lowering state passed into `dxil_ops` helpers.
pub(crate) struct DxilOpCtx<'a> {
    pub(crate) b: &'a mut SpvBuilder,
    pub(crate) emitted_caps: &'a mut HashSet<u32>,
    pub(crate) vals: &'a mut HashMap<usize, DxilVal>,
    pub(crate) u32_consts: &'a mut HashMap<u32, u32>,
    pub(crate) i32_consts: &'a mut HashMap<i32, u32>,
    pub(crate) f32_consts: &'a mut HashMap<u32, u32>,
    pub(crate) u64_consts: &'a mut HashMap<u64, u32>,
    pub(crate) iface_vars: &'a mut Vec<u32>,
    pub(crate) local_invocation_index_var: &'a mut Option<u32>,
    pub(crate) subgroup_lane_var: &'a mut Option<u32>,
    pub(crate) module: &'a DxilModule,
    pub(crate) func: &'a LlvmFunction,
    pub(crate) stage: ShaderStage,
    pub(crate) types: DxilOpTypes,
}

impl DxilOpCtx<'_> {
    pub(crate) fn ensure_cap(&mut self, cap: u32) {
        if self.emitted_caps.insert(cap) {
            SpvBuilder::emit(&mut self.b.caps, OP_CAPABILITY, &[cap]);
        }
    }

    pub(crate) fn u32_const(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            id
        } else {
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT,
                &[self.types.ty_u32, id, val],
            );
            self.u32_consts.insert(val, id);
            id
        }
    }

    pub(crate) fn i32_const(&mut self, val: i32) -> u32 {
        if let Some(&id) = self.i32_consts.get(&val) {
            id
        } else {
            let id = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_CONSTANT,
                &[self.types.ty_i32, id, val as u32],
            );
            self.i32_consts.insert(val, id);
            id
        }
    }

    pub(crate) fn get_const_u32(&self, vid: usize) -> Option<u32> {
        self.func
            .consts
            .get(&vid)
            .or_else(|| self.module.global_consts.get(&vid))
            .and_then(|c| match c {
                LlvmConst::Int(_, v) => Some(*v as u32),
                LlvmConst::Null(_) => Some(0),
                _ => None,
            })
    }

    pub(crate) fn llvm_ty_to_scalar(&self, ty_id: usize) -> SpirvScalarTy {
        match self.module.types.get(ty_id) {
            Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => SpirvScalarTy::F32,
            Some(LlvmType::Integer(1)) => SpirvScalarTy::Bool,
            Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
            Some(LlvmType::Integer(_)) => SpirvScalarTy::I32,
            _ => SpirvScalarTy::Void,
        }
    }

    pub(crate) fn spv_ty_for_scalar(&self, s: SpirvScalarTy) -> u32 {
        match s {
            SpirvScalarTy::Void => self.types.ty_void,
            SpirvScalarTy::Bool => self.types.ty_bool,
            SpirvScalarTy::I32 => self.types.ty_i32,
            SpirvScalarTy::U32 => self.types.ty_u32,
            SpirvScalarTy::F32 => self.types.ty_f32,
            SpirvScalarTy::U64 => self.types.ty_v2u32,
        }
    }

    pub(crate) fn resolve_val(&mut self, vid: usize) -> Result<DxilVal, ShaderBridgeError> {
        resolve_dxil_val(
            self.module,
            self.func,
            vid,
            self.vals,
            self.b,
            &self.types,
            self.u32_consts,
            self.i32_consts,
            self.f32_consts,
            self.u64_consts,
        )
    }

    pub(crate) fn resolve_scalar(
        &mut self,
        vid: usize,
        err: &'static str,
    ) -> Result<(u32, SpirvScalarTy), ShaderBridgeError> {
        let dv = self.resolve_val(vid)?;
        match dv {
            DxilVal::Scalar(id, s) => Ok((id, s)),
            _ => Err(ShaderBridgeError::Malformed(err)),
        }
    }

    pub(crate) fn coerce_scalar(
        &mut self,
        val: u32,
        from: SpirvScalarTy,
        to: SpirvScalarTy,
    ) -> Result<u32, ShaderBridgeError> {
        if from == to {
            return Ok(val);
        }
        let target_ty = self.spv_ty_for_scalar(to);
        match (from, to) {
            (SpirvScalarTy::I32, SpirvScalarTy::U32)
            | (SpirvScalarTy::U32, SpirvScalarTy::I32)
            | (SpirvScalarTy::F32, SpirvScalarTy::U32)
            | (SpirvScalarTy::F32, SpirvScalarTy::I32)
            | (SpirvScalarTy::U32, SpirvScalarTy::F32)
            | (SpirvScalarTy::I32, SpirvScalarTy::F32) => {
                let out = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[target_ty, out, val]);
                Ok(out)
            }
            _ => Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported scalar bitcast in DXIL",
            )),
        }
    }

    fn ensure_local_invocation_index(&mut self) -> u32 {
        if let Some(v) = *self.local_invocation_index_var {
            v
        } else {
            let v = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_VARIABLE,
                &[self.types.ptr_in_u32, v, SC_INPUT],
            );
            SpvBuilder::emit(
                &mut self.b.decorations,
                OP_DECORATE,
                &[v, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX],
            );
            self.iface_vars.push(v);
            *self.local_invocation_index_var = Some(v);
            v
        }
    }

    pub(crate) fn ensure_subgroup_lane_id(&mut self) -> u32 {
        self.ensure_cap(CAP_GROUP_NON_UNIFORM);
        if let Some(v) = *self.subgroup_lane_var {
            v
        } else {
            let v = self.b.alloc();
            SpvBuilder::emit(
                &mut self.b.types_consts,
                OP_VARIABLE,
                &[self.types.ptr_in_u32, v, SC_INPUT],
            );
            SpvBuilder::emit(
                &mut self.b.decorations,
                OP_DECORATE,
                &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
            );
            self.iface_vars.push(v);
            *self.subgroup_lane_var = Some(v);
            v
        }
    }
}

pub(crate) fn require_int_ret(
    s: SpirvScalarTy,
    err: &'static str,
) -> Result<(), ShaderBridgeError> {
    reject_u64_dxop(s)?;
    if matches!(s, SpirvScalarTy::I32 | SpirvScalarTy::U32) {
        Ok(())
    } else {
        Err(ShaderBridgeError::UnsupportedDxil(err))
    }
}

pub(crate) fn require_res_id(res_id: usize, err: &'static str) -> Result<(), ShaderBridgeError> {
    if res_id == usize::MAX {
        Err(ShaderBridgeError::Malformed(err))
    } else {
        Ok(())
    }
}

/// Dispatches Batch-1 standard `dx.op.*` intrinsics. Returns `Ok(true)` if handled.
pub(crate) fn emit_std_dxop(
    ctx: &mut DxilOpCtx<'_>,
    dxop: u32,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<bool, ShaderBridgeError> {
    match dxop {
        DXOP_FLATTENED_THREAD_ID_IN_GROUP => emit_flattened_tid(ctx, res_id, ret_ty)?,
        DXOP_COUNTBITS => emit_countbits(ctx, res_id, ret_ty, args)?,
        DXOP_FIRSTBIT_LO => emit_firstbit_lo(ctx, res_id, ret_ty, args)?,
        DXOP_FIRSTBIT_HI => emit_firstbit_hi(ctx, res_id, ret_ty, args)?,
        DXOP_IBFE => emit_bfe(ctx, res_id, ret_ty, args, true)?,
        DXOP_UBFE => emit_bfe(ctx, res_id, ret_ty, args, false)?,
        DXOP_LEGACY_F32_TO_F16 => emit_legacy_f32_to_f16(ctx, res_id, ret_ty, args)?,
        DXOP_LEGACY_F16_TO_F32 => emit_legacy_f16_to_f32(ctx, res_id, ret_ty, args)?,
        DXOP_WAVE_IS_FIRST_LANE => emit_wave_is_first_lane(ctx, res_id, ret_ty)?,
        DXOP_WAVE_ACTIVE_BALLOT => emit_wave_active_ballot(ctx, res_id, ret_ty, args)?,
        DXOP_WAVE_PREFIX_OP => emit_wave_prefix_op(ctx, res_id, ret_ty, args)?,
        DXOP_WAVE_ALL_BIT_COUNT => {
            emit_wave_ballot_bit_count(ctx, res_id, ret_ty, args, GROUP_OP_REDUCE)?;
        }
        DXOP_WAVE_PREFIX_BIT_COUNT => {
            emit_wave_ballot_bit_count(ctx, res_id, ret_ty, args, GROUP_OP_EXCLUSIVE_SCAN)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Dispatches supported bodyless LLVM intrinsics.
pub(crate) fn emit_llvm_intrinsic(
    ctx: &mut DxilOpCtx<'_>,
    kind: LlvmIntrinsicKind,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    match kind {
        LlvmIntrinsicKind::CopysignF32 => emit_copysign_f32(ctx, res_id, ret_ty, args),
    }
}

fn emit_flattened_tid(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
) -> Result<(), ShaderBridgeError> {
    if ctx.stage != ShaderStage::Compute {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "dx.op.flattenedThreadIdInGroup is only supported in compute shaders",
        ));
    }
    require_res_id(res_id, "flattenedThreadIdInGroup missing result")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported flattenedThreadIdInGroup return type")?;
    let var = ctx.ensure_local_invocation_index();
    let loaded = ctx.b.alloc();
    SpvBuilder::emit(&mut ctx.b.body, OP_LOAD, &[ctx.types.ty_u32, loaded, var]);
    let out = ctx.coerce_scalar(loaded, SpirvScalarTy::U32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_countbits(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "countbits missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("countbits missing value"))?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "countbits non-scalar value")?;
    require_int_ret(v_s, "unsupported countbits operand type")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported countbits return type")?;
    let v_u32 = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BIT_COUNT,
        &[ctx.types.ty_u32, res, v_u32],
    );
    let out = ctx.coerce_scalar(res, SpirvScalarTy::U32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_firstbit_lo(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "firstbitLo missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("firstbitLo missing value"))?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "firstbitLo non-scalar value")?;
    require_int_ret(v_s, "unsupported firstbitLo operand type")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported firstbitLo return type")?;
    let v_i32 = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::I32)?;
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[
            ctx.types.ty_i32,
            res,
            ctx.types.glsl_ext,
            GLSL_FIND_I_LSB,
            v_i32,
        ],
    );
    let out = ctx.coerce_scalar(res, SpirvScalarTy::I32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_firstbit_hi(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "firstbitHi missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("firstbitHi missing value"))?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "firstbitHi non-scalar value")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported firstbitHi return type")?;
    let res = if v_s == SpirvScalarTy::U64 {
        let c_0 = ctx.u32_const(0);
        let c_31 = ctx.u32_const(31);
        let c_63 = ctx.u32_const(63);
        let c_neg1 = ctx.u32_const(u32::MAX);
        crate::dxil_i64::emit_firstbit_hi_u64(
            ctx.b,
            ctx.types.ty_bool,
            ctx.types.ty_u32,
            ctx.types.glsl_ext,
            v_id,
            c_0,
            c_31,
            c_63,
            c_neg1,
        )
    } else {
        require_int_ret(v_s, "unsupported firstbitHi operand type")?;
        let v_u32 = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
        // GLSL FindUMsb is LSB-relative (0 -> -1, 1 -> 0, 0x8000_0000 -> 31),
        // whereas DXIL firstbitHi is MSB-relative (0 -> -1, 1 -> 31, 0x8000_0000 -> 0).
        let msb = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[
                ctx.types.ty_u32,
                msb,
                ctx.types.glsl_ext,
                GLSL_FIND_U_MSB,
                v_u32,
            ],
        );
        let c_31 = ctx.u32_const(31);
        let inv = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_I_SUB,
            &[ctx.types.ty_u32, inv, c_31, msb],
        );
        let c_0 = ctx.u32_const(0);
        let is_zero = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_I_EQUAL,
            &[ctx.types.ty_bool, is_zero, v_u32, c_0],
        );
        let c_neg1 = ctx.u32_const(u32::MAX);
        let sel = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_SELECT,
            &[ctx.types.ty_u32, sel, is_zero, c_neg1, inv],
        );
        sel
    };
    let out = ctx.coerce_scalar(res, SpirvScalarTy::U32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_bfe(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
    is_signed: bool,
) -> Result<(), ShaderBridgeError> {
    let op_name = if is_signed { "ibfe" } else { "ubfe" };
    require_res_id(res_id, "bfe missing result")?;
    // DXIL operand order: (opcode, width, offset, value).
    let width_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("bfe missing width"))?;
    let offset_vid = *args
        .get(2)
        .ok_or(ShaderBridgeError::Malformed("bfe missing offset"))?;
    let val_vid = *args
        .get(3)
        .ok_or(ShaderBridgeError::Malformed("bfe missing value"))?;
    let (w_id, w_s) = ctx.resolve_scalar(width_vid, "bfe non-scalar width")?;
    let (o_id, o_s) = ctx.resolve_scalar(offset_vid, "bfe non-scalar offset")?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "bfe non-scalar value")?;
    let op_err = if is_signed {
        "unsupported ibfe operand type"
    } else {
        "unsupported ubfe operand type"
    };
    require_int_ret(w_s, op_err)?;
    require_int_ret(o_s, op_err)?;
    require_int_ret(v_s, op_err)?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(
        ret_s,
        if is_signed {
            "unsupported ibfe return type"
        } else {
            "unsupported ubfe return type"
        },
    )?;

    let w_u32 = ctx.coerce_scalar(w_id, w_s, SpirvScalarTy::U32)?;
    let o_u32 = ctx.coerce_scalar(o_id, o_s, SpirvScalarTy::U32)?;
    let c_31 = ctx.u32_const(31);
    let c_32 = ctx.u32_const(32);
    let c_0 = ctx.u32_const(0);

    // DXIL masks width and offset to low 5 bits; clamp count to (32 - offset_m)
    // so offset_m + count <= 32 unconditionally (avoids SPIR-V UB while matching
    // DXIL's shift-to-MSB behavior for offset + width >= 32).
    let width_m = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, width_m, w_u32, c_31],
    );
    let offset_m = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, offset_m, o_u32, c_31],
    );
    let rem = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_SUB,
        &[ctx.types.ty_u32, rem, c_32, offset_m],
    );
    let count = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[
            ctx.types.ty_u32,
            count,
            ctx.types.glsl_ext,
            GLSL_UMIN,
            width_m,
            rem,
        ],
    );
    let is_zero = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_EQUAL,
        &[ctx.types.ty_bool, is_zero, width_m, c_0],
    );

    let _ = op_name;
    let res_s = if is_signed {
        let base = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::I32)?;
        let ext = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BIT_FIELD_S_EXTRACT,
            &[ctx.types.ty_i32, ext, base, offset_m, count],
        );
        let c_i0 = ctx.i32_const(0);
        let sel = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_SELECT,
            &[ctx.types.ty_i32, sel, is_zero, c_i0, ext],
        );
        (sel, SpirvScalarTy::I32)
    } else {
        let base = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
        let ext = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BIT_FIELD_U_EXTRACT,
            &[ctx.types.ty_u32, ext, base, offset_m, count],
        );
        let sel = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_SELECT,
            &[ctx.types.ty_u32, sel, is_zero, c_0, ext],
        );
        (sel, SpirvScalarTy::U32)
    };
    let out = ctx.coerce_scalar(res_s.0, res_s.1, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_legacy_f32_to_f16(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "legacyF32ToF16 missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("legacyF32ToF16 missing value"))?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "legacyF32ToF16 non-scalar value")?;
    reject_u64_dxop(v_s)?;
    if v_s != SpirvScalarTy::F32 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported legacyF32ToF16 operand type",
        ));
    }
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported legacyF32ToF16 return type")?;
    let vec = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ctx.types.ty_v2f32, vec, v_id, ctx.types.c_f32_0],
    );
    let packed = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[
            ctx.types.ty_u32,
            packed,
            ctx.types.glsl_ext,
            GLSL_PACK_HALF_2X16,
            vec,
        ],
    );
    let mask = ctx.u32_const(0xFFFF);
    let masked = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, masked, packed, mask],
    );
    let out = ctx.coerce_scalar(masked, SpirvScalarTy::U32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_legacy_f16_to_f32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "legacyF16ToF32 missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("legacyF16ToF32 missing value"))?;
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "legacyF16ToF32 non-scalar value")?;
    require_int_ret(v_s, "unsupported legacyF16ToF32 operand type")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    reject_u64_dxop(ret_s)?;
    if ret_s != SpirvScalarTy::F32 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported legacyF16ToF32 return type",
        ));
    }
    let v_u32 = ctx.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
    let unpacked = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[
            ctx.types.ty_v2f32,
            unpacked,
            ctx.types.glsl_ext,
            GLSL_UNPACK_HALF_2X16,
            v_u32,
        ],
    );
    let out = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_EXTRACT,
        &[ctx.types.ty_f32, out, unpacked, 0],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
    Ok(())
}

fn emit_wave_is_first_lane(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "waveIsFirstLane missing result")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    reject_u64_dxop(ret_s)?;
    if ret_s != SpirvScalarTy::Bool {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported waveIsFirstLane return type",
        ));
    }
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_ELECT,
        &[ctx.types.ty_bool, res, sg_scope],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::Bool));
    Ok(())
}

fn emit_wave_active_ballot(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "waveActiveBallot missing result")?;
    let cond_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
        "waveActiveBallot missing cond",
    ))?;
    let (c_id, c_s) = ctx.resolve_scalar(cond_vid, "waveActiveBallot non-scalar cond")?;
    reject_u64_dxop(c_s)?;
    if c_s != SpirvScalarTy::Bool {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "waveActiveBallot condition must be i1",
        ));
    }
    let valid_ret = matches!(
        ctx.module.types.get(ret_ty),
        Some(LlvmType::Struct(fields))
            if fields.len() == 4
                && fields
                    .iter()
                    .all(|&ft| matches!(ctx.module.types.get(ft), Some(LlvmType::Integer(32))))
    );
    if !valid_ret {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported waveActiveBallot return type",
        ));
    }
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let ballot = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[ctx.types.ty_v4u32, ballot, sg_scope, c_id],
    );
    let mut fields = Vec::with_capacity(4);
    for lane in 0..4u32 {
        let w_u32 = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_COMPOSITE_EXTRACT,
            &[ctx.types.ty_u32, w_u32, ballot, lane],
        );
        let w_i32 = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BITCAST,
            &[ctx.types.ty_i32, w_i32, w_u32],
        );
        fields.push((w_i32, SpirvScalarTy::I32));
    }
    ctx.vals.insert(res_id, DxilVal::scalar_aggregate(fields));
    Ok(())
}

fn emit_wave_prefix_op(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "wavePrefixOp missing result")?;
    let val_vid = *args
        .get(1)
        .ok_or(ShaderBridgeError::Malformed("wavePrefixOp missing value"))?;
    let op_kind = args.get(2).and_then(|&a| ctx.get_const_u32(a)).ok_or(
        ShaderBridgeError::UnsupportedDxil("unsupported dx.op.wavePrefixOp kind"),
    )?;
    if op_kind > 1 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.wavePrefixOp kind",
        ));
    }
    if let Some(sop_kind) = args.get(3).and_then(|&a| ctx.get_const_u32(a))
        && sop_kind > 1
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.wavePrefixOp sop_kind",
        ));
    }
    let (v_id, v_s) = ctx.resolve_scalar(val_vid, "wavePrefixOp non-scalar value")?;
    reject_u64_dxop(v_s)?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    reject_u64_dxop(ret_s)?;
    if !matches!(
        v_s,
        SpirvScalarTy::F32 | SpirvScalarTy::I32 | SpirvScalarTy::U32
    ) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.wavePrefixOp operand type",
        ));
    }
    let (spv_op, target_s, spv_ty) = match (op_kind, ret_s) {
        (0, SpirvScalarTy::F32) => (
            OP_GROUP_NON_UNIFORM_F_ADD,
            SpirvScalarTy::F32,
            ctx.types.ty_f32,
        ),
        (0, SpirvScalarTy::I32 | SpirvScalarTy::U32) => (
            OP_GROUP_NON_UNIFORM_I_ADD,
            SpirvScalarTy::U32,
            ctx.types.ty_u32,
        ),
        (1, SpirvScalarTy::F32) => (
            OP_GROUP_NON_UNIFORM_F_MUL,
            SpirvScalarTy::F32,
            ctx.types.ty_f32,
        ),
        (1, SpirvScalarTy::I32 | SpirvScalarTy::U32) => (
            OP_GROUP_NON_UNIFORM_I_MUL,
            SpirvScalarTy::U32,
            ctx.types.ty_u32,
        ),
        _ => {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported dx.op.wavePrefixOp return type",
            ));
        }
    };
    if (v_s == SpirvScalarTy::F32) != (ret_s == SpirvScalarTy::F32) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported dx.op.wavePrefixOp operand/return type mismatch",
        ));
    }
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
    let v_coerced = ctx.coerce_scalar(v_id, v_s, target_s)?;
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        spv_op,
        &[spv_ty, res, sg_scope, GROUP_OP_EXCLUSIVE_SCAN, v_coerced],
    );
    let out = ctx.coerce_scalar(res, target_s, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_wave_ballot_bit_count(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
    group_op: u32,
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "waveBallotBitCount missing result")?;
    let cond_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
        "waveBallotBitCount missing cond",
    ))?;
    let (c_id, c_s) = ctx.resolve_scalar(cond_vid, "waveBallotBitCount non-scalar cond")?;
    reject_u64_dxop(c_s)?;
    if c_s != SpirvScalarTy::Bool {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "waveBallotBitCount condition must be i1",
        ));
    }
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    require_int_ret(ret_s, "unsupported waveBallotBitCount return type")?;
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let ballot = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[ctx.types.ty_v4u32, ballot, sg_scope, c_id],
    );
    let count = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
        &[ctx.types.ty_u32, count, sg_scope, group_op, ballot],
    );
    let out = ctx.coerce_scalar(count, SpirvScalarTy::U32, ret_s)?;
    ctx.vals.insert(res_id, DxilVal::Scalar(out, ret_s));
    Ok(())
}

fn emit_copysign_f32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "llvm.copysign.f32 missing result")?;
    let mag_vid = *args.first().ok_or(ShaderBridgeError::Malformed(
        "llvm.copysign.f32 missing mag",
    ))?;
    let sgn_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
        "llvm.copysign.f32 missing sign",
    ))?;
    let (mag_id, mag_s) = ctx.resolve_scalar(mag_vid, "llvm.copysign.f32 non-scalar mag")?;
    let (sgn_id, sgn_s) = ctx.resolve_scalar(sgn_vid, "llvm.copysign.f32 non-scalar sign")?;
    let ret_s = ctx.llvm_ty_to_scalar(ret_ty);
    if mag_s != SpirvScalarTy::F32 || sgn_s != SpirvScalarTy::F32 || ret_s != SpirvScalarTy::F32 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported llvm.copysign.f32 operand type",
        ));
    }
    let mag_u = ctx.coerce_scalar(mag_id, SpirvScalarTy::F32, SpirvScalarTy::U32)?;
    let sgn_u = ctx.coerce_scalar(sgn_id, SpirvScalarTy::F32, SpirvScalarTy::U32)?;
    let mag_mask = ctx.u32_const(0x7FFF_FFFF);
    let sgn_mask = ctx.u32_const(0x8000_0000);
    let mag_bits = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, mag_bits, mag_u, mag_mask],
    );
    let sgn_bits = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, sgn_bits, sgn_u, sgn_mask],
    );
    let combined = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_OR,
        &[ctx.types.ty_u32, combined, mag_bits, sgn_bits],
    );
    let out = ctx.coerce_scalar(combined, SpirvScalarTy::U32, SpirvScalarTy::F32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
    Ok(())
}
