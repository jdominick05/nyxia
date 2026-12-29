use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_dxop_wave_and_math(
        &mut self,
        dxop: u32,
        res_id: usize,
        ty: usize,
        args: &[usize],
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty) = (&res_id, &ty);
        match dxop {
            DXOP_THREAD_ID | DXOP_GROUP_ID | DXOP_THREAD_ID_IN_GROUP => {
                let comp = args
                    .get(1)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let var = match dxop {
                    DXOP_THREAD_ID => self.tid_var,
                    DXOP_GROUP_ID => self.gid_var,
                    _ => self.gtid_var,
                }
                .ok_or(ShaderBridgeError::Malformed("missing compute builtin var"))?;
                let v3 = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_v3u32, v3, var]);
                let c = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_COMPOSITE_EXTRACT,
                    &[self.ty_u32, c, v3, comp.min(2)],
                );
                self.vals
                    .insert(*res_id, DxilVal::Scalar(c, SpirvScalarTy::U32));
            }
            // `BarrierMode` bits: 1 synchronizes the thread group, 2 fences UAV memory for the
            // device, 4 fences it for the thread group, 8 fences groupshared memory.
            DXOP_BARRIER => {
                let mode = args
                    .get(1)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(9);
                let exec_scope = self.get_u32_const(2); // Scope::Workgroup
                let mem_scope = if (mode & 0x2) != 0 {
                    self.get_u32_const(1) // Scope::Device
                } else {
                    self.get_u32_const(2) // Scope::Workgroup
                };
                let mut sem = 0x8u32; // AcquireRelease
                if (mode & 0x8) != 0 {
                    sem |= 0x100; // WorkgroupMemory
                }
                if (mode & 0x6) != 0 {
                    // UAV memory is PhysicalStorageBuffer (UniformMemory) or storage images.
                    sem |= 0x40 | 0x800; // UniformMemory | ImageMemory
                }
                if sem == 0x8 {
                    sem |= 0x100;
                }
                let sem_id = self.get_u32_const(sem);
                if (mode & 0x1) != 0 {
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_CONTROL_BARRIER,
                        &[exec_scope, mem_scope, sem_id],
                    );
                } else {
                    // A memory fence only: invocations may reach it in divergent control flow,
                    // where a control barrier is undefined.
                    SpvBuilder::emit(&mut self.b.body, OP_MEMORY_BARRIER, &[mem_scope, sem_id]);
                }
            }
            DXOP_WAVE_GET_LANE_INDEX => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM);
                let var = if let Some(v) = self.subgroup_lane_var {
                    v
                } else {
                    let v = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.types_consts,
                        OP_VARIABLE,
                        &[self.ptr_in_u32, v, SC_INPUT],
                    );
                    SpvBuilder::emit(
                        &mut self.b.decorations,
                        OP_DECORATE,
                        &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
                    );
                    self.iface_vars.push(v);
                    self.subgroup_lane_var = Some(v);
                    v
                };
                let res = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_u32, res, var]);
                self.vals
                    .insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U32));
            }
            DXOP_WAVE_GET_LANE_COUNT => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM);
                let var = if let Some(v) = self.subgroup_size_var {
                    v
                } else {
                    let v = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.types_consts,
                        OP_VARIABLE,
                        &[self.ptr_in_u32, v, SC_INPUT],
                    );
                    SpvBuilder::emit(
                        &mut self.b.decorations,
                        OP_DECORATE,
                        &[v, DEC_BUILTIN, BUILTIN_SUBGROUP_SIZE],
                    );
                    self.iface_vars.push(v);
                    self.subgroup_size_var = Some(v);
                    v
                };
                let res = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_LOAD, &[self.ty_u32, res, var]);
                self.vals
                    .insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U32));
            }
            DXOP_WAVE_ACTIVE_ANY_TRUE | DXOP_WAVE_ACTIVE_ALL_TRUE => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM_VOTE);
                let cond_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("waveActiveVote missing cond"))?;
                let DxilVal::Scalar(c_id, c_s) = self.resolve_val(cond_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveActiveVote non-scalar cond",
                    ));
                };
                reject_u64_dxop(c_s)?;
                let c_bool = self.coerce_scalar(c_id, c_s, SpirvScalarTy::Bool)?;
                let sg_scope = self.get_u32_const(3);
                let spv_op = if dxop == DXOP_WAVE_ACTIVE_ANY_TRUE {
                    OP_GROUP_NON_UNIFORM_ANY
                } else {
                    OP_GROUP_NON_UNIFORM_ALL
                };
                let res = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    spv_op,
                    &[self.ty_bool, res, sg_scope, c_bool],
                );
                self.vals
                    .insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::Bool));
            }
            DXOP_WAVE_READ_LANE_AT => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let val_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("waveReadLaneAt missing value"))?;
                let lane_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("waveReadLaneAt missing lane"))?;
                let DxilVal::Scalar(v_id, v_s) = self.resolve_val(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveReadLaneAt non-scalar value",
                    ));
                };
                let DxilVal::Scalar(l_id, l_s) = self.resolve_val(lane_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveReadLaneAt non-scalar lane",
                    ));
                };
                reject_u64_dxop(v_s)?;
                reject_u64_dxop(l_s)?;
                let l_u32 = self.coerce_scalar(l_id, l_s, SpirvScalarTy::U32)?;
                let dst_s = self.llvm_ty_to_scalar(*ty);
                reject_u64_dxop(dst_s)?;
                let v_coerced = self.coerce_scalar(v_id, v_s, dst_s)?;
                let spv_ty = match dst_s {
                    SpirvScalarTy::F32 => self.ty_f32,
                    SpirvScalarTy::I32 => self.ty_i32,
                    SpirvScalarTy::U32 => self.ty_u32,
                    SpirvScalarTy::Bool => self.ty_bool,
                    SpirvScalarTy::Void => self.ty_u32,
                    SpirvScalarTy::U64 => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported 64-bit integer dx.op operand in DXIL",
                        ));
                    }
                };
                let sg_scope = self.get_u32_const(3);
                let res = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_GROUP_NON_UNIFORM_SHUFFLE,
                    &[spv_ty, res, sg_scope, v_coerced, l_u32],
                );
                self.vals.insert(*res_id, DxilVal::Scalar(res, dst_s));
            }
            DXOP_WAVE_READ_LANE_FIRST => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                let val_vid = *args.get(1).ok_or(ShaderBridgeError::Malformed(
                    "waveReadLaneFirst missing value",
                ))?;
                let DxilVal::Scalar(v_id, v_s) = self.resolve_val(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveReadLaneFirst non-scalar value",
                    ));
                };
                reject_u64_dxop(v_s)?;
                let dst_s = self.llvm_ty_to_scalar(*ty);
                reject_u64_dxop(dst_s)?;
                let v_coerced = self.coerce_scalar(v_id, v_s, dst_s)?;
                let spv_ty = match dst_s {
                    SpirvScalarTy::F32 => self.ty_f32,
                    SpirvScalarTy::I32 => self.ty_i32,
                    SpirvScalarTy::U32 => self.ty_u32,
                    SpirvScalarTy::Bool => self.ty_bool,
                    SpirvScalarTy::Void => self.ty_u32,
                    SpirvScalarTy::U64 => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported 64-bit integer dx.op operand in DXIL",
                        ));
                    }
                };
                let sg_scope = self.get_u32_const(3);
                let res = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    &[spv_ty, res, sg_scope, v_coerced],
                );
                self.vals.insert(*res_id, DxilVal::Scalar(res, dst_s));
            }
            DXOP_WAVE_ACTIVE_OP => {
                let val_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("waveActiveOp missing value"))?;
                let DxilVal::Scalar(v_id, v_s) = self.resolve_val(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveActiveOp non-scalar value",
                    ));
                };
                let ret_s = self.llvm_ty_to_scalar(*ty);
                if v_s == SpirvScalarTy::U64 || ret_s == SpirvScalarTy::U64 {
                    if v_s != SpirvScalarTy::U64 || ret_s != SpirvScalarTy::U64 {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported 64-bit integer dx.op operand in DXIL",
                        ));
                    }
                    let op_kind = args.get(2).and_then(|&a| self.get_const_u32(a)).ok_or(
                        ShaderBridgeError::UnsupportedDxil("unsupported dx.op.waveActiveOp kind"),
                    )?;
                    let sop_kind = args
                        .get(3)
                        .and_then(|&a| self.get_const_u32(a))
                        .unwrap_or(0);
                    self.ensure_cap(CAP_GROUP_NON_UNIFORM);
                    self.ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
                    self.ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                    let carry_ty = self.ensure_carry_struct();
                    let sg_scope = self.get_u32_const(3);
                    let c_1 = self.get_u32_const(1);
                    let c_32 = self.get_u32_const(32);
                    let c_64 = self.get_u32_const(64);
                    let c_96 = self.get_u32_const(96);
                    let res = crate::dxil_i64::emit_wave_active_op_u64(
                        &mut self.b,
                        self.ty_bool,
                        self.ty_u32,
                        self.ty_i32,
                        self.ty_v2u32,
                        self.ty_v4u32,
                        self.glsl_ext,
                        carry_ty,
                        sg_scope,
                        v_id,
                        op_kind,
                        sop_kind,
                        self.c_u32_0,
                        c_1,
                        c_32,
                        c_64,
                        c_96,
                        &mut self.cur_block_lbl,
                    )?;
                    self.vals
                        .insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U64));
                    return Ok(());
                }
                self.ensure_cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let op_kind = args
                    .get(2)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let sop_kind = args
                    .get(3)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let is_float = ret_s == SpirvScalarTy::F32;
                let is_unsigned = !is_float && sop_kind == 1;
                let (spv_op, target_s, spv_ty) = match (op_kind, is_float, is_unsigned) {
                    (0, true, _) => (OP_GROUP_NON_UNIFORM_F_ADD, SpirvScalarTy::F32, self.ty_f32),
                    (0, false, _) => (OP_GROUP_NON_UNIFORM_I_ADD, SpirvScalarTy::U32, self.ty_u32),
                    (1, true, _) => (OP_GROUP_NON_UNIFORM_F_MUL, SpirvScalarTy::F32, self.ty_f32),
                    (1, false, _) => (OP_GROUP_NON_UNIFORM_I_MUL, SpirvScalarTy::U32, self.ty_u32),
                    (2, true, _) => (OP_GROUP_NON_UNIFORM_F_MIN, SpirvScalarTy::F32, self.ty_f32),
                    (2, false, true) => {
                        (OP_GROUP_NON_UNIFORM_U_MIN, SpirvScalarTy::U32, self.ty_u32)
                    }
                    (2, false, false) => {
                        (OP_GROUP_NON_UNIFORM_S_MIN, SpirvScalarTy::I32, self.ty_i32)
                    }
                    (3, true, _) => (OP_GROUP_NON_UNIFORM_F_MAX, SpirvScalarTy::F32, self.ty_f32),
                    (3, false, true) => {
                        (OP_GROUP_NON_UNIFORM_U_MAX, SpirvScalarTy::U32, self.ty_u32)
                    }
                    (3, false, false) => {
                        (OP_GROUP_NON_UNIFORM_S_MAX, SpirvScalarTy::I32, self.ty_i32)
                    }
                    _ => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported dx.op.waveActiveOp kind",
                        ));
                    }
                };
                let v_coerced = self.coerce_scalar(v_id, v_s, target_s)?;
                let sg_scope = self.get_u32_const(3);
                let res = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    spv_op,
                    &[spv_ty, res, sg_scope, 0, v_coerced],
                );
                let final_id = self.coerce_scalar(res, target_s, ret_s)?;
                self.vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
            }
            DXOP_WAVE_ACTIVE_BIT => {
                self.ensure_cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let val_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("waveActiveBit missing value"))?;
                let DxilVal::Scalar(v_id, v_s) = self.resolve_val(val_vid)? else {
                    return Err(ShaderBridgeError::Malformed(
                        "waveActiveBit non-scalar value",
                    ));
                };
                let ret_s = self.llvm_ty_to_scalar(*ty);
                if v_s == SpirvScalarTy::U64 || ret_s == SpirvScalarTy::U64 {
                    if v_s != SpirvScalarTy::U64 || ret_s != SpirvScalarTy::U64 {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported 64-bit integer dx.op operand in DXIL",
                        ));
                    }
                    let op_kind = args.get(2).and_then(|&a| self.get_const_u32(a)).ok_or(
                        ShaderBridgeError::UnsupportedDxil("unsupported dx.op.waveActiveBit kind"),
                    )?;
                    let sg_scope = self.get_u32_const(3);
                    let res = crate::dxil_i64::emit_wave_active_bit_u64(
                        &mut self.b,
                        self.ty_u32,
                        self.ty_v2u32,
                        sg_scope,
                        v_id,
                        op_kind,
                    )?;
                    self.vals
                        .insert(*res_id, DxilVal::Scalar(res, SpirvScalarTy::U64));
                    return Ok(());
                }
                let op_kind = args
                    .get(2)
                    .and_then(|&a| self.get_const_u32(a))
                    .unwrap_or(0);
                let spv_op = match op_kind {
                    0 => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                    1 => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                    2 => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                    _ => {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported dx.op.waveActiveBit kind",
                        ));
                    }
                };
                let v_u32 = self.coerce_scalar(v_id, v_s, SpirvScalarTy::U32)?;
                let sg_scope = self.get_u32_const(3);
                let res = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    spv_op,
                    &[self.ty_u32, res, sg_scope, 0, v_u32],
                );
                let final_id = self.coerce_scalar(res, SpirvScalarTy::U32, ret_s)?;
                self.vals.insert(*res_id, DxilVal::Scalar(final_id, ret_s));
            }
            DXOP_FABS | DXOP_SATURATE | DXOP_COS | DXOP_SIN | DXOP_EXP | DXOP_FRC | DXOP_LOG
            | DXOP_SQRT | DXOP_RSQRT | DXOP_FLOOR | DXOP_CEIL => {
                let v_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("unary dx.op missing arg"))?;
                let DxilVal::Scalar(v_id, v_s) = self.resolve_val(v_vid)? else {
                    return Err(ShaderBridgeError::Malformed("unary dx.op non-scalar"));
                };
                reject_u64_dxop(v_s)?;
                let f_id = self.coerce_scalar(v_id, v_s, SpirvScalarTy::F32)?;
                let out = self.b.alloc();
                match dxop {
                    DXOP_FABS => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_FABS, f_id],
                    ),
                    DXOP_COS => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_COS, f_id],
                    ),
                    DXOP_SIN => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_SIN, f_id],
                    ),
                    DXOP_EXP => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_EXP2, f_id],
                    ),
                    DXOP_FRC => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_FRACT, f_id],
                    ),
                    DXOP_LOG => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_LOG2, f_id],
                    ),
                    DXOP_SQRT => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_SQRT, f_id],
                    ),
                    DXOP_RSQRT => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_INVERSE_SQRT, f_id],
                    ),
                    DXOP_FLOOR => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_FLOOR, f_id],
                    ),
                    DXOP_CEIL => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[self.ty_f32, out, self.glsl_ext, GLSL_CEIL, f_id],
                    ),
                    _ => SpvBuilder::emit(
                        &mut self.b.body,
                        OP_EXT_INST,
                        &[
                            self.ty_f32,
                            out,
                            self.glsl_ext,
                            GLSL_FCLAMP,
                            f_id,
                            self.c_f32_0,
                            self.c_f32_1,
                        ],
                    ),
                }
                self.vals
                    .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
            }
            DXOP_FMAX | DXOP_FMIN | DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN => {
                let a_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("binary dx.op missing arg0"))?;
                let b_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("binary dx.op missing arg1"))?;
                let (DxilVal::Scalar(a_id, a_s), DxilVal::Scalar(b_id, b_s)) =
                    (self.resolve_val(a_vid)?, self.resolve_val(b_vid)?)
                else {
                    return Err(ShaderBridgeError::Malformed("binary dx.op non-scalar"));
                };
                let ret_s = self.llvm_ty_to_scalar(*ty);
                if matches!(dxop, DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN)
                    && (a_s == SpirvScalarTy::U64
                        || b_s == SpirvScalarTy::U64
                        || ret_s == SpirvScalarTy::U64)
                {
                    if a_s != SpirvScalarTy::U64
                        || b_s != SpirvScalarTy::U64
                        || ret_s != SpirvScalarTy::U64
                    {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported 64-bit integer dx.op operand in DXIL",
                        ));
                    }
                    let (is_signed, is_max) = match dxop {
                        DXOP_IMAX => (true, true),
                        DXOP_IMIN => (true, false),
                        DXOP_UMAX => (false, true),
                        _ => (false, false),
                    };
                    let out = crate::dxil_i64::emit_minmax_u64(
                        &mut self.b,
                        self.ty_bool,
                        self.ty_u32,
                        self.ty_i32,
                        self.ty_v2u32,
                        a_id,
                        b_id,
                        is_signed,
                        is_max,
                    );
                    self.vals
                        .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::U64));
                    return Ok(());
                }
                reject_u64_dxop(a_s)?;
                reject_u64_dxop(b_s)?;
                reject_u64_dxop(ret_s)?;
                let (target_s, ext_op) = match dxop {
                    DXOP_FMAX => (SpirvScalarTy::F32, GLSL_FMAX),
                    DXOP_FMIN => (SpirvScalarTy::F32, GLSL_FMIN),
                    DXOP_IMAX => (SpirvScalarTy::I32, GLSL_SMAX),
                    DXOP_IMIN => (SpirvScalarTy::I32, GLSL_SMIN),
                    DXOP_UMAX => (SpirvScalarTy::U32, GLSL_UMAX),
                    _ => (SpirvScalarTy::U32, GLSL_UMIN),
                };
                let ac = self.coerce_scalar(a_id, a_s, target_s)?;
                let bc = self.coerce_scalar(b_id, b_s, target_s)?;
                let spv_ty = self.spv_ty_for_scalar(target_s);
                let out = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_EXT_INST,
                    &[spv_ty, out, self.glsl_ext, ext_op, ac, bc],
                );
                self.vals.insert(*res_id, DxilVal::Scalar(out, target_s));
            }
            DXOP_FMAD => {
                let a_vid = *args
                    .get(1)
                    .ok_or(ShaderBridgeError::Malformed("fmad missing a"))?;
                let b_vid = *args
                    .get(2)
                    .ok_or(ShaderBridgeError::Malformed("fmad missing b"))?;
                let c_vid = *args
                    .get(3)
                    .ok_or(ShaderBridgeError::Malformed("fmad missing c"))?;
                let (
                    DxilVal::Scalar(a_id, a_s),
                    DxilVal::Scalar(b_id, b_s),
                    DxilVal::Scalar(c_id, c_s),
                ) = (
                    self.resolve_val(a_vid)?,
                    self.resolve_val(b_vid)?,
                    self.resolve_val(c_vid)?,
                )
                else {
                    return Err(ShaderBridgeError::Malformed("fmad non-scalar"));
                };
                reject_u64_dxop(a_s)?;
                reject_u64_dxop(b_s)?;
                reject_u64_dxop(c_s)?;
                let af = self.coerce_scalar(a_id, a_s, SpirvScalarTy::F32)?;
                let bf = self.coerce_scalar(b_id, b_s, SpirvScalarTy::F32)?;
                let cf = self.coerce_scalar(c_id, c_s, SpirvScalarTy::F32)?;
                let fma = self.b.alloc();
                SpvBuilder::emit(
                    &mut self.b.body,
                    OP_EXT_INST,
                    &[self.ty_f32, fma, self.glsl_ext, GLSL_FMA, af, bf, cf],
                );
                self.vals
                    .insert(*res_id, DxilVal::Scalar(fma, SpirvScalarTy::F32));
            }
            DXOP_DOT2 | DXOP_DOT3 | DXOP_DOT4 => {
                let n = match dxop {
                    DXOP_DOT2 => 2usize,
                    DXOP_DOT3 => 3usize,
                    _ => 4usize,
                };
                let mut va = Vec::with_capacity(n);
                let mut vb = Vec::with_capacity(n);
                for i in 0..n {
                    let av = *args
                        .get(1 + i)
                        .ok_or(ShaderBridgeError::Malformed("dot missing arg"))?;
                    let bv = *args
                        .get(1 + n + i)
                        .ok_or(ShaderBridgeError::Malformed("dot missing arg"))?;
                    let (DxilVal::Scalar(ai, as_), DxilVal::Scalar(bi, bs)) =
                        (self.resolve_val(av)?, self.resolve_val(bv)?)
                    else {
                        return Err(ShaderBridgeError::Malformed("dot non-scalar"));
                    };
                    reject_u64_dxop(as_)?;
                    reject_u64_dxop(bs)?;
                    va.push(self.coerce_scalar(ai, as_, SpirvScalarTy::F32)?);
                    vb.push(self.coerce_scalar(bi, bs, SpirvScalarTy::F32)?);
                }
                let vec_ty = match n {
                    2 => self.ty_v2f32,
                    3 => self.ty_v3f32,
                    _ => self.ty_v4f32,
                };
                let vec_a = self.b.alloc();
                let mut ops_a = vec![vec_ty, vec_a];
                ops_a.extend_from_slice(&va);
                SpvBuilder::emit(&mut self.b.body, OP_COMPOSITE_CONSTRUCT, &ops_a);
                let vec_b = self.b.alloc();
                let mut ops_b = vec![vec_ty, vec_b];
                ops_b.extend_from_slice(&vb);
                SpvBuilder::emit(&mut self.b.body, OP_COMPOSITE_CONSTRUCT, &ops_b);
                let out = self.b.alloc();
                SpvBuilder::emit(&mut self.b.body, OP_DOT, &[self.ty_f32, out, vec_a, vec_b]);
                self.vals
                    .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::F32));
            }
            op if crate::dxil_ops::is_std_op_batch1(op) => {
                let mut ctx = crate::dxil_ops::DxilOpCtx {
                    b: &mut self.b,
                    emitted_caps: &mut self.emitted_caps,
                    vals: &mut self.vals,
                    u32_consts: &mut self.u32_consts,
                    i32_consts: &mut self.i32_consts,
                    f32_consts: &mut self.f32_consts,
                    u64_consts: &mut self.u64_consts,
                    iface_vars: &mut self.iface_vars,
                    local_invocation_index_var: &mut self.local_invocation_index_var,
                    subgroup_lane_var: &mut self.subgroup_lane_var,
                    module: self.module,
                    func: self.func,
                    stage: self.module.header.stage,
                    types: self.dxil_op_types,
                };
                crate::dxil_ops::emit_std_dxop(&mut ctx, op, *res_id, *ty, args)?;
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported dx.op intrinsic in DXIL",
                ));
            }
        }
        Ok(())
    }
}
