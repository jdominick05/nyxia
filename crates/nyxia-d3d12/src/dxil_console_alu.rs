//! Clean-room lowering for console ALU, bit, packed-f16, wave, and lane
//! (`xbox.*`) DXIL intrinsics in the DXIL -> SPIR-V 1.6 translator.
//!
//! All 20 intrinsics lower strictly to Vulkan 1.3 core SPIR-V 1.6 without
//! `Int64`, `Int16`, `Float16`, or `GroupNonUniformQuad` capabilities. Every
//! `xbox.*` intrinsic carries a leading `i32` intrinsic opcode tag (`args[0]`).

use crate::dxbc::SpvBuilder;
use crate::dxil::{
    CAP_GROUP_NON_UNIFORM_ARITHMETIC, CAP_GROUP_NON_UNIFORM_BALLOT, CAP_GROUP_NON_UNIFORM_SHUFFLE,
    DxilAggElem, DxilModule, DxilVal, GLSL_FMAX, GLSL_FMIN, GLSL_UMAX, GLSL_UMIN, LlvmFunction,
    LlvmType, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
    OP_GROUP_NON_UNIFORM_SHUFFLE, OP_GROUP_NON_UNIFORM_U_MIN, OP_I_ADD, OP_I_EQUAL, OP_I_SUB,
    OP_LOAD, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_U_GREATER_THAN_EQUAL,
    SpirvScalarTy, llvm_function_type, types_compatible,
};
use crate::dxil_ops::{DxilOpCtx, require_res_id};
use crate::shader::ShaderBridgeError;

// SPIR-V opcodes local to this module.
const OP_I_NOT_EQUAL: u16 = 171;
const OP_NOT: u16 = 200;
const OP_BIT_COUNT: u16 = 205;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;

// Subgroup scope and reduction group operation constants.
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;

/// Supported bodyless console ALU, bit, packed-f16, wave, and lane intrinsics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConsoleAluKind {
    VCndmaskB32,
    Bfi,
    Min3F32,
    Max3F32,
    Med3F32,
    Min3U32,
    Max3U32,
    Med3U32,
    VAlignbyteB32,
    VPkMaxF16,
    VPkMinF16,
    SBcnt1U64,
    GetLaneId,
    LaneSwizzleI32,
    ReadLaneI32,
    MakeUniformI32,
    MakeUniformI64,
    Ballot64,
    Mbcnt64,
    WaveMinU32,
}

/// Classifies a function symbol name if it is a supported console ALU/wave intrinsic.
pub(crate) fn console_alu_kind(name: &str) -> Option<ConsoleAluKind> {
    match name {
        "xbox.V_CNDMASK_B32" => Some(ConsoleAluKind::VCndmaskB32),
        "xbox.BFI" => Some(ConsoleAluKind::Bfi),
        "xbox.Min3_F32" => Some(ConsoleAluKind::Min3F32),
        "xbox.Max3_F32" => Some(ConsoleAluKind::Max3F32),
        "xbox.Med3_F32" => Some(ConsoleAluKind::Med3F32),
        "xbox.Min3_U32" => Some(ConsoleAluKind::Min3U32),
        "xbox.Max3_U32" => Some(ConsoleAluKind::Max3U32),
        "xbox.Med3_U32" => Some(ConsoleAluKind::Med3U32),
        "xbox.V_ALIGNBYTE_B32" => Some(ConsoleAluKind::VAlignbyteB32),
        "xbox.V_PK_MAX_F16" => Some(ConsoleAluKind::VPkMaxF16),
        "xbox.V_PK_MIN_F16" => Some(ConsoleAluKind::VPkMinF16),
        "xbox.S_BCNT1_U64" => Some(ConsoleAluKind::SBcnt1U64),
        "xbox.GetLaneID" => Some(ConsoleAluKind::GetLaneId),
        "xbox.LaneSwizzle.i32" => Some(ConsoleAluKind::LaneSwizzleI32),
        "xbox.ReadLane.i32" => Some(ConsoleAluKind::ReadLaneI32),
        "xbox.MakeUniform.i32" => Some(ConsoleAluKind::MakeUniformI32),
        "xbox.MakeUniform.i64" => Some(ConsoleAluKind::MakeUniformI64),
        "xbox.Ballot64" => Some(ConsoleAluKind::Ballot64),
        "xbox.MBCNT64" => Some(ConsoleAluKind::Mbcnt64),
        "xbox.WaveMin_U32" => Some(ConsoleAluKind::WaveMinU32),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SigTy {
    I32,
    I64,
    F32,
    I32Pair,
    HalfPair,
}

fn sig_ty_matches(module: &DxilModule, tid: usize, expected: SigTy) -> bool {
    match expected {
        SigTy::I32 => matches!(module.types.get(tid), Some(LlvmType::Integer(32))),
        SigTy::I64 => matches!(module.types.get(tid), Some(LlvmType::Integer(64))),
        SigTy::F32 => matches!(module.types.get(tid), Some(LlvmType::Float)),
        SigTy::I32Pair => matches!(
            module.types.get(tid),
            Some(LlvmType::Struct(fields))
                if fields.len() == 2
                    && fields
                        .iter()
                        .all(|&ft| matches!(module.types.get(ft), Some(LlvmType::Integer(32))))
        ),
        SigTy::HalfPair => matches!(
            module.types.get(tid),
            Some(LlvmType::Struct(fields))
                if fields.len() == 2
                    && fields
                        .iter()
                        .all(|&ft| matches!(module.types.get(ft), Some(LlvmType::Half)))
        ),
    }
}

/// Returns `(return_ty, param_tys)` where `param_tys[0]` is always the leading `i32` opcode tag.
const fn expected_signature(kind: ConsoleAluKind) -> (SigTy, &'static [SigTy]) {
    match kind {
        ConsoleAluKind::VCndmaskB32 => (SigTy::I32, &[SigTy::I32, SigTy::I32Pair, SigTy::I32Pair]),
        ConsoleAluKind::Bfi | ConsoleAluKind::VAlignbyteB32 => (
            SigTy::I32,
            &[SigTy::I32, SigTy::I32, SigTy::I32, SigTy::I32],
        ),
        ConsoleAluKind::Min3F32 | ConsoleAluKind::Max3F32 | ConsoleAluKind::Med3F32 => (
            SigTy::F32,
            &[SigTy::I32, SigTy::F32, SigTy::F32, SigTy::F32],
        ),
        ConsoleAluKind::Min3U32 | ConsoleAluKind::Max3U32 | ConsoleAluKind::Med3U32 => (
            SigTy::I32,
            &[SigTy::I32, SigTy::I32, SigTy::I32, SigTy::I32],
        ),
        ConsoleAluKind::VPkMaxF16 | ConsoleAluKind::VPkMinF16 => (
            SigTy::HalfPair,
            &[SigTy::I32, SigTy::HalfPair, SigTy::HalfPair],
        ),
        ConsoleAluKind::SBcnt1U64 | ConsoleAluKind::Mbcnt64 => {
            (SigTy::I32, &[SigTy::I32, SigTy::I32Pair])
        }
        ConsoleAluKind::GetLaneId => (SigTy::I32, &[SigTy::I32]),
        ConsoleAluKind::LaneSwizzleI32 | ConsoleAluKind::ReadLaneI32 => {
            (SigTy::I32, &[SigTy::I32, SigTy::I32, SigTy::I32])
        }
        ConsoleAluKind::MakeUniformI32 | ConsoleAluKind::WaveMinU32 => {
            (SigTy::I32, &[SigTy::I32, SigTy::I32])
        }
        ConsoleAluKind::MakeUniformI64 => (SigTy::I64, &[SigTy::I32, SigTy::I64]),
        ConsoleAluKind::Ballot64 => (SigTy::I32Pair, &[SigTy::I32, SigTy::I32]),
    }
}

/// Validates a call to a classified console ALU/wave intrinsic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_console_alu_call(
    module: &DxilModule,
    caller: &LlvmFunction,
    res_id: usize,
    call_ty: usize,
    fnty: Option<usize>,
    args: &[usize],
    callee_idx: usize,
    kind: ConsoleAluKind,
) -> Result<(), ShaderBridgeError> {
    let callee_fn = module
        .functions
        .get(callee_idx)
        .ok_or(ShaderBridgeError::Malformed("DXIL unresolved callee"))?;
    if !callee_fn.is_proto || !callee_fn.blocks.is_empty() {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "defined console intrinsic in DXIL",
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
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    if res_id == usize::MAX {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    let (exp_ret, exp_params) = expected_signature(kind);
    if !sig_ty_matches(module, ret, exp_ret)
        || !sig_ty_matches(module, call_ty, exp_ret)
        || params.len() != exp_params.len()
        || args.len() != exp_params.len()
    {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported console intrinsic signature in DXIL",
        ));
    }
    for (&param_ty, &exp_ty) in params.iter().zip(exp_params.iter()) {
        if !sig_ty_matches(module, param_ty, exp_ty) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    for (&arg, &exp_ty) in args.iter().zip(exp_params.iter()) {
        let arg_ty = caller
            .val_types
            .get(arg)
            .copied()
            .ok_or(ShaderBridgeError::Malformed("DXIL unresolved argument"))?;
        if !sig_ty_matches(module, arg_ty, exp_ty) {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported console intrinsic signature in DXIL",
            ));
        }
    }
    Ok(())
}

/// Checks constant-operand variants for the offline IR audit.
pub(crate) fn audit_console_alu_variant(
    kind: ConsoleAluKind,
    args: &[usize],
    get_const_u32: impl Fn(usize) -> Option<u32>,
) -> Option<&'static str> {
    match kind {
        ConsoleAluKind::LaneSwizzleI32 => {
            let Some(pattern) = args.get(2).and_then(|&a| get_const_u32(a)) else {
                return Some("dynamic_pattern");
            };
            if pattern > 0xFFFF || (pattern & 0x8000) != 0 {
                return Some("unsupported_swizzle_mode");
            }
            None
        }
        _ => None,
    }
}

/// Dispatches lowering for a classified console ALU/wave intrinsic.
pub(crate) fn emit_console_alu(
    ctx: &mut DxilOpCtx<'_>,
    kind: ConsoleAluKind,
    res_id: usize,
    _ret_ty: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    require_res_id(res_id, "console ALU intrinsic missing result")?;
    match kind {
        ConsoleAluKind::VCndmaskB32 => emit_cndmask_b32(ctx, res_id, args),
        ConsoleAluKind::Bfi => emit_bfi(ctx, res_id, args),
        ConsoleAluKind::Min3F32 => emit_f32_ternop(ctx, res_id, args, GLSL_FMIN, false),
        ConsoleAluKind::Max3F32 => emit_f32_ternop(ctx, res_id, args, GLSL_FMAX, false),
        ConsoleAluKind::Med3F32 => emit_f32_ternop(ctx, res_id, args, GLSL_FMIN, true),
        ConsoleAluKind::Min3U32 => emit_u32_ternop(ctx, res_id, args, GLSL_UMIN, false),
        ConsoleAluKind::Max3U32 => emit_u32_ternop(ctx, res_id, args, GLSL_UMAX, false),
        ConsoleAluKind::Med3U32 => emit_u32_ternop(ctx, res_id, args, GLSL_UMIN, true),
        ConsoleAluKind::VAlignbyteB32 => emit_alignbyte_b32(ctx, res_id, args),
        ConsoleAluKind::VPkMaxF16 => emit_pk_minmax_f16(ctx, res_id, args, GLSL_FMAX),
        ConsoleAluKind::VPkMinF16 => emit_pk_minmax_f16(ctx, res_id, args, GLSL_FMIN),
        ConsoleAluKind::SBcnt1U64 => emit_bcnt1_u64(ctx, res_id, args),
        ConsoleAluKind::GetLaneId => emit_get_lane_id(ctx, res_id),
        ConsoleAluKind::LaneSwizzleI32 => emit_lane_swizzle_i32(ctx, res_id, args),
        ConsoleAluKind::ReadLaneI32 => emit_read_lane_i32(ctx, res_id, args),
        ConsoleAluKind::MakeUniformI32 => emit_make_uniform_i32(ctx, res_id, args),
        ConsoleAluKind::MakeUniformI64 => emit_make_uniform_i64(ctx, res_id, args),
        ConsoleAluKind::Ballot64 => emit_ballot64(ctx, res_id, args),
        ConsoleAluKind::Mbcnt64 => emit_mbcnt64(ctx, res_id, args),
        ConsoleAluKind::WaveMinU32 => emit_wave_min_u32(ctx, res_id, args),
    }
}

fn resolve_int_as(
    ctx: &mut DxilOpCtx<'_>,
    vid: usize,
    target: SpirvScalarTy,
    err: &'static str,
) -> Result<u32, ShaderBridgeError> {
    let (id, s) = ctx.resolve_scalar(vid, err)?;
    ctx.coerce_scalar(id, s, target)
}

fn resolve_pair(
    ctx: &mut DxilOpCtx<'_>,
    vid: usize,
    target: SpirvScalarTy,
    err: &'static str,
) -> Result<(u32, u32), ShaderBridgeError> {
    let dv = ctx.resolve_val(vid)?;
    let DxilVal::Aggregate(fields) = dv else {
        return Err(ShaderBridgeError::Malformed(err));
    };
    if fields.len() != 2 {
        return Err(ShaderBridgeError::Malformed(err));
    }
    let (a_id, a_s) = match fields[0] {
        DxilAggElem::Scalar(id, s) => (id, s),
        _ => return Err(ShaderBridgeError::Malformed(err)),
    };
    let (b_id, b_s) = match fields[1] {
        DxilAggElem::Scalar(id, s) => (id, s),
        _ => return Err(ShaderBridgeError::Malformed(err)),
    };
    let a = ctx.coerce_scalar(a_id, a_s, target)?;
    let b = ctx.coerce_scalar(b_id, b_s, target)?;
    Ok((a, b))
}

fn load_subgroup_lane(ctx: &mut DxilOpCtx<'_>) -> u32 {
    let var = ctx.ensure_subgroup_lane_id();
    let lane = ctx.b.alloc();
    SpvBuilder::emit(&mut ctx.b.body, OP_LOAD, &[ctx.types.ty_u32, lane, var]);
    lane
}

fn emit_cndmask_b32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, { mask_lo, mask_hi }, { src0_false, src1_true }) -> i32.
    let (mask_lo, mask_hi) = resolve_pair(
        ctx,
        args[1],
        SpirvScalarTy::U32,
        "V_CNDMASK_B32 mask must be { i32, i32 }",
    )?;
    let (src0_false, src1_true) = resolve_pair(
        ctx,
        args[2],
        SpirvScalarTy::I32,
        "V_CNDMASK_B32 sources must be { i32, i32 }",
    )?;
    let lane = load_subgroup_lane(ctx);
    let c_32 = ctx.u32_const(32);
    let c_31 = ctx.u32_const(31);
    let c_1 = ctx.u32_const(1);
    let is_hi = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_U_GREATER_THAN_EQUAL,
        &[ctx.types.ty_bool, is_hi, lane, c_32],
    );
    let word = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_u32, word, is_hi, mask_hi, mask_lo],
    );
    let lane_mod = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, lane_mod, lane, c_31],
    );
    let shifted = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ctx.types.ty_u32, shifted, word, lane_mod],
    );
    let bit = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, bit, shifted, c_1],
    );
    let cond = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_NOT_EQUAL,
        &[ctx.types.ty_bool, cond, bit, ctx.types.c_u32_0],
    );
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_i32, res, cond, src1_true, src0_false],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_bfi(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, mask, src1, src2) -> (mask & src1) | (~mask & src2).
    let mask = resolve_int_as(ctx, args[1], SpirvScalarTy::U32, "BFI non-scalar mask")?;
    let src1 = resolve_int_as(ctx, args[2], SpirvScalarTy::U32, "BFI non-scalar src1")?;
    let src2 = resolve_int_as(ctx, args[3], SpirvScalarTy::U32, "BFI non-scalar src2")?;
    let a = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, a, mask, src1],
    );
    let not_mask = ctx.b.alloc();
    SpvBuilder::emit(&mut ctx.b.body, OP_NOT, &[ctx.types.ty_u32, not_mask, mask]);
    let b = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, b, not_mask, src2],
    );
    let combined = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_OR,
        &[ctx.types.ty_u32, combined, a, b],
    );
    let res = ctx.coerce_scalar(combined, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_f32_ternop(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
    glsl_op: u32,
    is_med: bool,
) -> Result<(), ShaderBridgeError> {
    let (a, a_s) = ctx.resolve_scalar(args[1], "Min/Max/Med3_F32 non-scalar arg")?;
    let (b, b_s) = ctx.resolve_scalar(args[2], "Min/Max/Med3_F32 non-scalar arg")?;
    let (c, c_s) = ctx.resolve_scalar(args[3], "Min/Max/Med3_F32 non-scalar arg")?;
    let a = ctx.coerce_scalar(a, a_s, SpirvScalarTy::F32)?;
    let b = ctx.coerce_scalar(b, b_s, SpirvScalarTy::F32)?;
    let c = ctx.coerce_scalar(c, c_s, SpirvScalarTy::F32)?;
    let res = if is_med {
        let lo = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, lo, ctx.types.glsl_ext, GLSL_FMIN, a, b],
        );
        let hi = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, hi, ctx.types.glsl_ext, GLSL_FMAX, a, b],
        );
        let t = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, t, ctx.types.glsl_ext, GLSL_FMIN, hi, c],
        );
        let r = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, r, ctx.types.glsl_ext, GLSL_FMAX, lo, t],
        );
        r
    } else {
        let ab = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, ab, ctx.types.glsl_ext, glsl_op, a, b],
        );
        let r = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_f32, r, ctx.types.glsl_ext, glsl_op, ab, c],
        );
        r
    };
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::F32));
    Ok(())
}

fn emit_u32_ternop(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
    glsl_op: u32,
    is_med: bool,
) -> Result<(), ShaderBridgeError> {
    let a = resolve_int_as(ctx, args[1], SpirvScalarTy::U32, "U32 ternop non-scalar a")?;
    let b = resolve_int_as(ctx, args[2], SpirvScalarTy::U32, "U32 ternop non-scalar b")?;
    let c = resolve_int_as(ctx, args[3], SpirvScalarTy::U32, "U32 ternop non-scalar c")?;
    let res_u = if is_med {
        let lo = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, lo, ctx.types.glsl_ext, GLSL_UMIN, a, b],
        );
        let hi = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, hi, ctx.types.glsl_ext, GLSL_UMAX, a, b],
        );
        let t = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, t, ctx.types.glsl_ext, GLSL_UMIN, hi, c],
        );
        let r = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, r, ctx.types.glsl_ext, GLSL_UMAX, lo, t],
        );
        r
    } else {
        let ab = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, ab, ctx.types.glsl_ext, glsl_op, a, b],
        );
        let r = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_EXT_INST,
            &[ctx.types.ty_u32, r, ctx.types.glsl_ext, glsl_op, ab, c],
        );
        r
    };
    let res = ctx.coerce_scalar(res_u, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_alignbyte_b32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, hi, lo, byte_sel) -> ((hi << 32 | lo) >> ((byte_sel & 3) * 8)) as u32.
    let hi = resolve_int_as(ctx, args[1], SpirvScalarTy::U32, "V_ALIGNBYTE_B32 hi")?;
    let lo = resolve_int_as(ctx, args[2], SpirvScalarTy::U32, "V_ALIGNBYTE_B32 lo")?;
    let byte_sel = resolve_int_as(ctx, args[3], SpirvScalarTy::U32, "V_ALIGNBYTE_B32 sel")?;

    let c_0 = ctx.types.c_u32_0;
    let c_3 = ctx.u32_const(3);
    let c_32 = ctx.u32_const(32);

    let sel = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, sel, byte_sel, c_3],
    );
    let shift = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ctx.types.ty_u32, shift, sel, c_3],
    );
    let is_zero = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_EQUAL,
        &[ctx.types.ty_bool, is_zero, sel, c_0],
    );
    let lo_part = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[ctx.types.ty_u32, lo_part, lo, shift],
    );
    let inv_shift = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_SUB,
        &[ctx.types.ty_u32, inv_shift, c_32, shift],
    );
    // Guard sel == 0 so shift counts stay strictly in {0, 8, 16, 24} (no shift-by-32 UB).
    let safe_inv = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_u32, safe_inv, is_zero, c_0, inv_shift],
    );
    let hi_shifted = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ctx.types.ty_u32, hi_shifted, hi, safe_inv],
    );
    let hi_part = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_u32, hi_part, is_zero, c_0, hi_shifted],
    );
    let combined = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_OR,
        &[ctx.types.ty_u32, combined, lo_part, hi_part],
    );
    let res = ctx.coerce_scalar(combined, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_pk_minmax_f16(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
    glsl_op: u32,
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, { half, half }, { half, half }) -> { half, half }.
    // Half values are represented as exact f32 scalars (zero Float16 capability).
    let (a0, a1) = resolve_pair(
        ctx,
        args[1],
        SpirvScalarTy::F32,
        "V_PK_MIN/MAX_F16 lhs must be { half, half }",
    )?;
    let (b0, b1) = resolve_pair(
        ctx,
        args[2],
        SpirvScalarTy::F32,
        "V_PK_MIN/MAX_F16 rhs must be { half, half }",
    )?;
    let r0 = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[ctx.types.ty_f32, r0, ctx.types.glsl_ext, glsl_op, a0, b0],
    );
    let r1 = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_EXT_INST,
        &[ctx.types.ty_f32, r1, ctx.types.glsl_ext, glsl_op, a1, b1],
    );
    ctx.vals.insert(
        res_id,
        DxilVal::scalar_aggregate(vec![(r0, SpirvScalarTy::F32), (r1, SpirvScalarTy::F32)]),
    );
    Ok(())
}

fn emit_bcnt1_u64(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, { lo, hi }) -> i32.
    let (lo, hi) = resolve_pair(
        ctx,
        args[1],
        SpirvScalarTy::U32,
        "S_BCNT1_U64 mask must be { i32, i32 }",
    )?;
    let c_lo = ctx.b.alloc();
    SpvBuilder::emit(&mut ctx.b.body, OP_BIT_COUNT, &[ctx.types.ty_u32, c_lo, lo]);
    let c_hi = ctx.b.alloc();
    SpvBuilder::emit(&mut ctx.b.body, OP_BIT_COUNT, &[ctx.types.ty_u32, c_hi, hi]);
    let sum = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_ADD,
        &[ctx.types.ty_u32, sum, c_lo, c_hi],
    );
    let res = ctx.coerce_scalar(sum, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_get_lane_id(ctx: &mut DxilOpCtx<'_>, res_id: usize) -> Result<(), ShaderBridgeError> {
    let lane = load_subgroup_lane(ctx);
    let res = ctx.coerce_scalar(lane, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_lane_swizzle_i32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, value, pattern) -> i32.
    let Some(pattern) = ctx.get_const_u32(args[2]) else {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "dynamic xbox.LaneSwizzle.i32 pattern",
        ));
    };
    if pattern > 0xFFFF || (pattern & 0x8000) != 0 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported xbox.LaneSwizzle.i32 mode",
        ));
    }
    let val = resolve_int_as(ctx, args[1], SpirvScalarTy::I32, "LaneSwizzle.i32 value")?;
    let and_mask = pattern & 0x1F;
    let or_mask = (pattern >> 5) & 0x1F;
    let xor_mask = (pattern >> 10) & 0x1F;

    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let res = ctx.b.alloc();
    if and_mask == 0x1F && or_mask == 0 {
        // Pure XOR butterfly fast path; xor_mask <= 0x1F preserves Wave64 bit 5.
        let xor_c = ctx.u32_const(xor_mask);
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
            &[ctx.types.ty_i32, res, sg_scope, val, xor_c],
        );
    } else {
        // General BitMode path preserving Wave64 half-wavefront bit (lane & 0x20).
        let lane = load_subgroup_lane(ctx);
        let c_hi_mask = ctx.u32_const(0x20);
        let hi_bit = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BITWISE_AND,
            &[ctx.types.ty_u32, hi_bit, lane, c_hi_mask],
        );
        let c_and = ctx.u32_const(and_mask);
        let t0 = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BITWISE_AND,
            &[ctx.types.ty_u32, t0, lane, c_and],
        );
        let t1 = if or_mask == 0 {
            t0
        } else {
            let c_or = ctx.u32_const(or_mask);
            let out = ctx.b.alloc();
            SpvBuilder::emit(
                &mut ctx.b.body,
                OP_BITWISE_OR,
                &[ctx.types.ty_u32, out, t0, c_or],
            );
            out
        };
        let t2 = if xor_mask == 0 {
            t1
        } else {
            let c_xor = ctx.u32_const(xor_mask);
            let out = ctx.b.alloc();
            SpvBuilder::emit(
                &mut ctx.b.body,
                OP_BITWISE_XOR,
                &[ctx.types.ty_u32, out, t1, c_xor],
            );
            out
        };
        let src_lane = ctx.b.alloc();
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_BITWISE_OR,
            &[ctx.types.ty_u32, src_lane, t2, hi_bit],
        );
        SpvBuilder::emit(
            &mut ctx.b.body,
            OP_GROUP_NON_UNIFORM_SHUFFLE,
            &[ctx.types.ty_i32, res, sg_scope, val, src_lane],
        );
    }
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_read_lane_i32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, value, lane_idx) -> i32. lane_idx may be dynamic.
    let val = resolve_int_as(ctx, args[1], SpirvScalarTy::I32, "ReadLane.i32 value")?;
    let lane_idx = resolve_int_as(ctx, args[2], SpirvScalarTy::U32, "ReadLane.i32 lane_idx")?;
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_SHUFFLE,
        &[ctx.types.ty_i32, res, sg_scope, val, lane_idx],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_make_uniform_i32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, value) -> i32.
    let val = resolve_int_as(ctx, args[1], SpirvScalarTy::I32, "MakeUniform.i32 value")?;
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        &[ctx.types.ty_i32, res, sg_scope, val],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_make_uniform_i64(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, value: i64) -> i64 (uvec2, zero Int64 capability).
    let (val, val_s) = ctx.resolve_scalar(args[1], "MakeUniform.i64 non-scalar value")?;
    if val_s != SpirvScalarTy::U64 {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "unsupported MakeUniform.i64 operand type",
        ));
    }
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    // Broadcast each 32-bit lane separately for uniform ICD compatibility.
    let lo = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_EXTRACT,
        &[ctx.types.ty_u32, lo, val, 0],
    );
    let hi = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_EXTRACT,
        &[ctx.types.ty_u32, hi, val, 1],
    );
    let lo_b = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        &[ctx.types.ty_u32, lo_b, sg_scope, lo],
    );
    let hi_b = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
        &[ctx.types.ty_u32, hi_b, sg_scope, hi],
    );
    let res = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ctx.types.ty_v2u32, res, lo_b, hi_b],
    );
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::U64));
    Ok(())
}

fn emit_ballot64(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, cond_i32) -> { i32, i32 }.
    let cond_u = resolve_int_as(ctx, args[1], SpirvScalarTy::U32, "Ballot64 cond")?;
    let cond_bool = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_NOT_EQUAL,
        &[ctx.types.ty_bool, cond_bool, cond_u, ctx.types.c_u32_0],
    );
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let ballot = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[ctx.types.ty_v4u32, ballot, sg_scope, cond_bool],
    );
    let lo_u = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_EXTRACT,
        &[ctx.types.ty_u32, lo_u, ballot, 0],
    );
    let hi_u = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_COMPOSITE_EXTRACT,
        &[ctx.types.ty_u32, hi_u, ballot, 1],
    );
    let lo_i = ctx.coerce_scalar(lo_u, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    let hi_i = ctx.coerce_scalar(hi_u, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals.insert(
        res_id,
        DxilVal::scalar_aggregate(vec![(lo_i, SpirvScalarTy::I32), (hi_i, SpirvScalarTy::I32)]),
    );
    Ok(())
}

fn emit_mbcnt64(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, { lo, hi }) -> i32 exclusive prefix popcount below lane.
    let (lo, hi) = resolve_pair(
        ctx,
        args[1],
        SpirvScalarTy::U32,
        "MBCNT64 mask must be { i32, i32 }",
    )?;
    let lane = load_subgroup_lane(ctx);
    let c_0 = ctx.types.c_u32_0;
    let c_1 = ctx.u32_const(1);
    let c_31 = ctx.u32_const(31);
    let c_32 = ctx.u32_const(32);

    let is_hi = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_U_GREATER_THAN_EQUAL,
        &[ctx.types.ty_bool, is_hi, lane, c_32],
    );
    let lane_mod = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, lane_mod, lane, c_31],
    );
    let bit_lt = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[ctx.types.ty_u32, bit_lt, c_1, lane_mod],
    );
    let lt_mask = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_SUB,
        &[ctx.types.ty_u32, lt_mask, bit_lt, c_1],
    );
    let lo_cut = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, lo_cut, lo, lt_mask],
    );
    let lo_masked = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_u32, lo_masked, is_hi, lo, lo_cut],
    );
    let hi_cut = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BITWISE_AND,
        &[ctx.types.ty_u32, hi_cut, hi, lt_mask],
    );
    let hi_masked = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_SELECT,
        &[ctx.types.ty_u32, hi_masked, is_hi, hi_cut, c_0],
    );
    let c_lo = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BIT_COUNT,
        &[ctx.types.ty_u32, c_lo, lo_masked],
    );
    let c_hi = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_BIT_COUNT,
        &[ctx.types.ty_u32, c_hi, hi_masked],
    );
    let sum = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_I_ADD,
        &[ctx.types.ty_u32, sum, c_lo, c_hi],
    );
    let res = ctx.coerce_scalar(sum, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}

fn emit_wave_min_u32(
    ctx: &mut DxilOpCtx<'_>,
    res_id: usize,
    args: &[usize],
) -> Result<(), ShaderBridgeError> {
    // Signature: (opcode, val) -> i32.
    let val_u = resolve_int_as(ctx, args[1], SpirvScalarTy::U32, "WaveMin_U32 value")?;
    ctx.ensure_cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
    let sg_scope = ctx.u32_const(SCOPE_SUBGROUP);
    let min_u = ctx.b.alloc();
    SpvBuilder::emit(
        &mut ctx.b.body,
        OP_GROUP_NON_UNIFORM_U_MIN,
        &[ctx.types.ty_u32, min_u, sg_scope, GROUP_OP_REDUCE, val_u],
    );
    let res = ctx.coerce_scalar(min_u, SpirvScalarTy::U32, SpirvScalarTy::I32)?;
    ctx.vals
        .insert(res_id, DxilVal::Scalar(res, SpirvScalarTy::I32));
    Ok(())
}
