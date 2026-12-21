use crate::dxbc::SpvBuilder;
use crate::shader::ShaderBridgeError;

use super::super::consts::*;
use super::super::values::*;
use super::DxilEmitter;

impl<'a, 'b> DxilEmitter<'a, 'b> {
    pub(super) fn emit_binop(
        &mut self,
        res_id: usize,
        ty: usize,
        lhs: usize,
        rhs: usize,
        opcode: u64,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, lhs, rhs, opcode) = (&res_id, &ty, &lhs, &rhs, &opcode);
        let lv = self.resolve_val(*lhs)?;
        let rv = self.resolve_val(*rhs)?;
        let (DxilVal::Scalar(l_id, l_ty), DxilVal::Scalar(r_id, r_ty)) = (lv, rv) else {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "non-scalar BINOP in DXIL",
            ));
        };
        if l_ty == SpirvScalarTy::U64
            || r_ty == SpirvScalarTy::U64
            || self.llvm_ty_to_scalar(*ty) == SpirvScalarTy::U64
        {
            if l_ty != SpirvScalarTy::U64
                || r_ty != SpirvScalarTy::U64
                || self.llvm_ty_to_scalar(*ty) != SpirvScalarTy::U64
            {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported 64-bit integer operation in DXIL",
                ));
            }
            let out = match *opcode {
                0 => {
                    let carry_ty = self.ensure_carry_struct();
                    let (lo_a, hi_a) = self.split_u64(l_id);
                    let (lo_b, hi_b) = self.split_u64(r_id);
                    let sum = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_ADD_CARRY,
                        &[carry_ty, sum, lo_a, lo_b],
                    );
                    let lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, lo, sum, 0],
                    );
                    let carry = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, carry, sum, 1],
                    );
                    let hi_ab = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_ADD,
                        &[self.ty_u32, hi_ab, hi_a, hi_b],
                    );
                    let hi = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_I_ADD, &[self.ty_u32, hi, hi_ab, carry]);
                    self.pack_u64(lo, hi)
                }
                1 => {
                    let carry_ty = self.ensure_carry_struct();
                    let (lo_a, hi_a) = self.split_u64(l_id);
                    let (lo_b, hi_b) = self.split_u64(r_id);
                    let diff = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_SUB_BORROW,
                        &[carry_ty, diff, lo_a, lo_b],
                    );
                    let lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, lo, diff, 0],
                    );
                    let borrow = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, borrow, diff, 1],
                    );
                    let hi_ab = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_SUB,
                        &[self.ty_u32, hi_ab, hi_a, hi_b],
                    );
                    let hi = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_SUB,
                        &[self.ty_u32, hi, hi_ab, borrow],
                    );
                    self.pack_u64(lo, hi)
                }
                2 => {
                    let carry_ty = self.ensure_carry_struct();
                    crate::dxil_i64::emit_mul_u64(
                        &mut self.b,
                        self.ty_u32,
                        self.ty_v2u32,
                        carry_ty,
                        l_id,
                        r_id,
                    )
                }
                7 | 8 | 9 => {
                    let (lo_a, hi_a) = self.split_u64(l_id);
                    let rhs_lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_COMPOSITE_EXTRACT,
                        &[self.ty_u32, rhs_lo, r_id, 0],
                    );
                    let c0 = self.c_u32_0;
                    let c31 = self.get_u32_const(31);
                    let c32 = self.get_u32_const(32);
                    let c63 = self.get_u32_const(63);

                    // Every shift operand is strictly in [0, 31] (no eager-arm OpSelect UB).
                    let s = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, s, rhs_lo, c63],
                    );
                    let s_lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, s_lo, s, c31],
                    );
                    let neg_s = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, OP_I_SUB, &[self.ty_u32, neg_s, c32, s_lo]);
                    let inv = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_BITWISE_AND,
                        &[self.ty_u32, inv, neg_s, c31],
                    );
                    let is_zero_lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_EQUAL,
                        &[self.ty_bool, is_zero_lo, s_lo, c0],
                    );
                    let ge32 = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_U_GREATER_THAN_EQUAL,
                        &[self.ty_bool, ge32, s, c32],
                    );

                    match *opcode {
                        7 => {
                            let lo_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.ty_u32, lo_small, lo_a, s_lo],
                            );
                            let hi_shift = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.ty_u32, hi_shift, hi_a, s_lo],
                            );
                            let carry_raw = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, carry_raw, lo_a, inv],
                            );
                            let carry = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, carry, is_zero_lo, c0, carry_raw],
                            );
                            let hi_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITWISE_OR,
                                &[self.ty_u32, hi_small, hi_shift, carry],
                            );
                            let out_lo = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_lo, ge32, c0, lo_small],
                            );
                            let out_hi = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_hi, ge32, lo_small, hi_small],
                            );
                            self.pack_u64(out_lo, out_hi)
                        }
                        8 => {
                            let hi_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, hi_small, hi_a, s_lo],
                            );
                            let lo_shift = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, lo_shift, lo_a, s_lo],
                            );
                            let borrow_raw = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.ty_u32, borrow_raw, hi_a, inv],
                            );
                            let borrow = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, borrow, is_zero_lo, c0, borrow_raw],
                            );
                            let lo_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITWISE_OR,
                                &[self.ty_u32, lo_small, lo_shift, borrow],
                            );
                            let out_lo = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_lo, ge32, hi_small, lo_small],
                            );
                            let out_hi = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_hi, ge32, c0, hi_small],
                            );
                            self.pack_u64(out_lo, out_hi)
                        }
                        _ => {
                            let hi_i = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITCAST,
                                &[self.ty_i32, hi_i, hi_a],
                            );
                            let hi_small_i = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_ARITHMETIC,
                                &[self.ty_i32, hi_small_i, hi_i, s_lo],
                            );
                            let hi_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITCAST,
                                &[self.ty_u32, hi_small, hi_small_i],
                            );
                            let sign_fill_i = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_ARITHMETIC,
                                &[self.ty_i32, sign_fill_i, hi_i, c31],
                            );
                            let sign_fill = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITCAST,
                                &[self.ty_u32, sign_fill, sign_fill_i],
                            );
                            let lo_shift = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_RIGHT_LOGICAL,
                                &[self.ty_u32, lo_shift, lo_a, s_lo],
                            );
                            let borrow_raw = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SHIFT_LEFT_LOGICAL,
                                &[self.ty_u32, borrow_raw, hi_a, inv],
                            );
                            let borrow = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, borrow, is_zero_lo, c0, borrow_raw],
                            );
                            let lo_small = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_BITWISE_OR,
                                &[self.ty_u32, lo_small, lo_shift, borrow],
                            );
                            let out_lo = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_lo, ge32, hi_small, lo_small],
                            );
                            let out_hi = self.b.alloc();
                            SpvBuilder::emit(
                                &mut self.b.body,
                                OP_SELECT,
                                &[self.ty_u32, out_hi, ge32, sign_fill, hi_small],
                            );
                            self.pack_u64(out_lo, out_hi)
                        }
                    }
                }
                10 | 11 | 12 => {
                    let spv_op = match *opcode {
                        10 => OP_BITWISE_AND,
                        11 => OP_BITWISE_OR,
                        _ => OP_BITWISE_XOR,
                    };
                    let o = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, spv_op, &[self.ty_v2u32, o, l_id, r_id]);
                    o
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported 64-bit integer operation in DXIL",
                    ));
                }
            };
            self.vals
                .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::U64));
            return Ok(());
        }
        let is_float =
            self.llvm_ty_to_scalar(*ty) == SpirvScalarTy::F32 || l_ty == SpirvScalarTy::F32;
        let target_s = if is_float {
            SpirvScalarTy::F32
        } else if matches!(*opcode, 3 | 5) {
            SpirvScalarTy::U32
        } else if matches!(*opcode, 4 | 6) {
            SpirvScalarTy::I32
        } else {
            l_ty
        };
        let l_c = self.coerce_scalar(l_id, l_ty, target_s)?;
        let r_c = self.coerce_scalar(r_id, r_ty, target_s)?;
        let spv_ty = self.spv_ty_for_scalar(target_s);
        let spv_op = match (*opcode, is_float) {
            (0, true) => OP_F_ADD,
            (1, true) => OP_F_SUB,
            (2, true) => OP_F_MUL,
            (4, true) => OP_F_DIV,
            (6, true) => OP_F_REM,
            (0, false) => OP_I_ADD,
            (1, false) => OP_I_SUB,
            (2, false) => OP_I_MUL,
            (3, false) => OP_U_DIV,
            (4, false) => OP_S_DIV,
            (5, false) => OP_U_MOD,
            (6, false) => OP_S_REM,
            (7, false) => OP_SHIFT_LEFT_LOGICAL,
            (8, false) => OP_SHIFT_RIGHT_LOGICAL,
            (9, false) => OP_SHIFT_RIGHT_ARITHMETIC,
            (10, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_AND,
            (11, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_OR,
            (12, false) if target_s == SpirvScalarTy::Bool => OP_LOGICAL_NOT_EQUAL,
            (10, false) => OP_BITWISE_AND,
            (11, false) => OP_BITWISE_OR,
            (12, false) => OP_BITWISE_XOR,
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported LLVM BINOP opcode in DXIL",
                ));
            }
        };
        let out = self.b.alloc();
        SpvBuilder::emit(&mut self.b.body, spv_op, &[spv_ty, out, l_c, r_c]);
        self.vals.insert(*res_id, DxilVal::Scalar(out, target_s));
        Ok(())
    }

    pub(super) fn emit_cmp(
        &mut self,
        res_id: usize,
        lhs: usize,
        rhs: usize,
        pred: u64,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, lhs, rhs, pred) = (&res_id, &lhs, &rhs, &pred);
        let lv = self.resolve_val(*lhs)?;
        let rv = self.resolve_val(*rhs)?;
        let (DxilVal::Scalar(l_id, l_ty), DxilVal::Scalar(r_id, r_ty)) = (lv, rv) else {
            return Err(ShaderBridgeError::UnsupportedDxil("non-scalar CMP in DXIL"));
        };
        if l_ty == SpirvScalarTy::U64 || r_ty == SpirvScalarTy::U64 {
            if l_ty != SpirvScalarTy::U64 || r_ty != SpirvScalarTy::U64 {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported 64-bit integer comparison in DXIL",
                ));
            }
            let (lo_a, hi_a) = self.split_u64(l_id);
            let (lo_b, hi_b) = self.split_u64(r_id);
            let out = match *pred {
                32 => {
                    let hi_eq = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_EQUAL,
                        &[self.ty_bool, hi_eq, hi_a, hi_b],
                    );
                    let lo_eq = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_EQUAL,
                        &[self.ty_bool, lo_eq, lo_a, lo_b],
                    );
                    let res = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_LOGICAL_AND,
                        &[self.ty_bool, res, hi_eq, lo_eq],
                    );
                    res
                }
                33 => {
                    let hi_ne = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_NOT_EQUAL,
                        &[self.ty_bool, hi_ne, hi_a, hi_b],
                    );
                    let lo_ne = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_NOT_EQUAL,
                        &[self.ty_bool, lo_ne, lo_a, lo_b],
                    );
                    let res = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_LOGICAL_OR,
                        &[self.ty_bool, res, hi_ne, lo_ne],
                    );
                    res
                }
                34..=41 => {
                    let (is_signed, hi_op, lo_op) = match *pred {
                        34 => (false, OP_U_GREATER_THAN, OP_U_GREATER_THAN),
                        35 => (false, OP_U_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                        36 => (false, OP_U_LESS_THAN, OP_U_LESS_THAN),
                        37 => (false, OP_U_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                        38 => (true, OP_S_GREATER_THAN, OP_U_GREATER_THAN),
                        39 => (true, OP_S_GREATER_THAN, OP_U_GREATER_THAN_EQUAL),
                        40 => (true, OP_S_LESS_THAN, OP_U_LESS_THAN),
                        _ => (true, OP_S_LESS_THAN, OP_U_LESS_THAN_EQUAL),
                    };
                    let (cmp_hi_a, cmp_hi_b) = if is_signed {
                        let a = self.b.alloc();
                        SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_i32, a, hi_a]);
                        let c = self.b.alloc();
                        SpvBuilder::emit(&mut self.b.body, OP_BITCAST, &[self.ty_i32, c, hi_b]);
                        (a, c)
                    } else {
                        (hi_a, hi_b)
                    };
                    let hi_cmp = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        hi_op,
                        &[self.ty_bool, hi_cmp, cmp_hi_a, cmp_hi_b],
                    );
                    let hi_eq = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_I_EQUAL,
                        &[self.ty_bool, hi_eq, hi_a, hi_b],
                    );
                    // Low-word ordering is always unsigned, even for signed 64-bit predicates.
                    let lo_cmp = self.b.alloc();
                    SpvBuilder::emit(&mut self.b.body, lo_op, &[self.ty_bool, lo_cmp, lo_a, lo_b]);
                    let eq_and_lo = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_LOGICAL_AND,
                        &[self.ty_bool, eq_and_lo, hi_eq, lo_cmp],
                    );
                    let res = self.b.alloc();
                    SpvBuilder::emit(
                        &mut self.b.body,
                        OP_LOGICAL_OR,
                        &[self.ty_bool, res, hi_cmp, eq_and_lo],
                    );
                    res
                }
                _ => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported 64-bit integer comparison in DXIL",
                    ));
                }
            };
            self.vals
                .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::Bool));
            return Ok(());
        }
        let (op, target_s) = match *pred {
            1 => (OP_F_ORD_EQUAL, SpirvScalarTy::F32),
            2 => (OP_F_ORD_GREATER_THAN, SpirvScalarTy::F32),
            3 => (OP_F_ORD_GREATER_THAN_EQUAL, SpirvScalarTy::F32),
            4 => (OP_F_ORD_LESS_THAN, SpirvScalarTy::F32),
            5 => (OP_F_ORD_LESS_THAN_EQUAL, SpirvScalarTy::F32),
            6 => (OP_F_ORD_NOT_EQUAL, SpirvScalarTy::F32),
            9 => (OP_F_UNORD_EQUAL, SpirvScalarTy::F32),
            10 => (OP_F_UNORD_GREATER_THAN, SpirvScalarTy::F32),
            11 => (OP_F_UNORD_GREATER_THAN_EQUAL, SpirvScalarTy::F32),
            12 => (OP_F_UNORD_LESS_THAN, SpirvScalarTy::F32),
            13 => (OP_F_UNORD_LESS_THAN_EQUAL, SpirvScalarTy::F32),
            14 => (OP_F_UNORD_NOT_EQUAL, SpirvScalarTy::F32),
            32 => (OP_I_EQUAL, SpirvScalarTy::U32),
            33 => (OP_I_NOT_EQUAL, SpirvScalarTy::U32),
            34 => (OP_U_GREATER_THAN, SpirvScalarTy::U32),
            35 => (OP_U_GREATER_THAN_EQUAL, SpirvScalarTy::U32),
            36 => (OP_U_LESS_THAN, SpirvScalarTy::U32),
            37 => (OP_U_LESS_THAN_EQUAL, SpirvScalarTy::U32),
            38 => (OP_S_GREATER_THAN, SpirvScalarTy::I32),
            39 => (OP_S_GREATER_THAN_EQUAL, SpirvScalarTy::I32),
            40 => (OP_S_LESS_THAN, SpirvScalarTy::I32),
            41 => (OP_S_LESS_THAN_EQUAL, SpirvScalarTy::I32),
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported CMP predicate in DXIL",
                ));
            }
        };
        let l_c = self.coerce_scalar(l_id, l_ty, target_s)?;
        let r_c = self.coerce_scalar(r_id, r_ty, target_s)?;
        let out = self.b.alloc();
        SpvBuilder::emit(&mut self.b.body, op, &[self.ty_bool, out, l_c, r_c]);
        self.vals
            .insert(*res_id, DxilVal::Scalar(out, SpirvScalarTy::Bool));
        Ok(())
    }

    pub(super) fn emit_select(
        &mut self,
        res_id: usize,
        ty: usize,
        cond: usize,
        t_val: usize,
        f_val: usize,
    ) -> Result<(), ShaderBridgeError> {
        let (res_id, ty, cond, t_val, f_val) = (&res_id, &ty, &cond, &t_val, &f_val);
        let cv = self.resolve_val(*cond)?;
        let tv = self.resolve_val(*t_val)?;
        let fv = self.resolve_val(*f_val)?;
        let (
            DxilVal::Scalar(c_id, SpirvScalarTy::Bool),
            DxilVal::Scalar(t_id, t_s),
            DxilVal::Scalar(f_id, f_s),
        ) = (cv, tv, fv)
        else {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "non-scalar SELECT in DXIL",
            ));
        };
        let dst_s = self.llvm_ty_to_scalar(*ty);
        let t_c = self.coerce_scalar(t_id, t_s, dst_s)?;
        let f_c = self.coerce_scalar(f_id, f_s, dst_s)?;
        let out = if dst_s == SpirvScalarTy::U64 {
            crate::dxil_i64::emit_select_u64(
                &mut self.b,
                self.ty_u32,
                self.ty_v2u32,
                c_id,
                t_c,
                f_c,
            )
        } else {
            let spv_ty = self.spv_ty_for_scalar(dst_s);
            let sel = self.b.alloc();
            SpvBuilder::emit(&mut self.b.body, OP_SELECT, &[spv_ty, sel, c_id, t_c, f_c]);
            sel
        };
        self.vals.insert(*res_id, DxilVal::Scalar(out, dst_s));
        Ok(())
    }
}
