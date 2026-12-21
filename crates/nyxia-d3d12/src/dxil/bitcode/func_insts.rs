use crate::dxil::consts::*;
use crate::dxil::inline::*;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::parser::BitcodeParser;
use super::reader::decode_sign_rotated;

pub(super) fn decode_rel(enc: u64, next_id: usize) -> Result<usize, ShaderBridgeError> {
    let enc_u32 = u32::try_from(enc)
        .map_err(|_| ShaderBridgeError::Malformed("DXIL relative value ID exceeds u32 range"))?;
    let next_u32 = u32::try_from(next_id)
        .map_err(|_| ShaderBridgeError::Malformed("DXIL value table index exceeds u32 range"))?;
    Ok(next_u32.wrapping_sub(enc_u32) as usize)
}

pub(super) fn require_func(active: &Option<LlvmFunction>) -> Result<(), ShaderBridgeError> {
    if active.is_none() {
        return Err(ShaderBridgeError::Malformed(
            "DXIL instruction outside function block",
        ));
    }
    Ok(())
}

impl BitcodeParser<'_> {
    pub(super) fn parse_function_record(
        &mut self,
        code: u64,
        ops: Vec<u64>,
    ) -> Result<(), ShaderBridgeError> {
        match code {
            FUNC_CODE_DECLAREBLOCKS => {
                require_func(&self.active_func)?;
                if ops.is_empty() {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated DECLAREBLOCKS record",
                    ));
                }
                let n = (ops[0] as usize).min(65536);
                if let Some(f) = self.active_func.as_mut()
                    && f.blocks.len() < n
                {
                    f.blocks.resize_with(n, Vec::new);
                }
            }
            FUNC_CODE_INST_BINOP => {
                require_func(&self.active_func)?;
                let mut slot = 0usize;
                let (lhs, ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL BINOP record",
                        "invalid DXIL BINOP forward type",
                        "invalid DXIL BINOP operand",
                    )?
                };
                if ops.len() < slot + 2 {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL BINOP record"));
                }
                let rhs = decode_rel(ops[slot], self.func_next_val)?;
                let opcode = ops[slot + 1];
                if lhs >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((lhs, "DXIL BINOP operand value out of bounds"));
                }
                if rhs >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((rhs, "DXIL BINOP operand value out of bounds"));
                }
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                let res_id = self.func_next_val;
                self.func_next_val += 1;
                f.val_types.push(ty);
                f.push_inst(
                    LlvmInst::BinOp {
                        res_id,
                        ty,
                        lhs,
                        rhs,
                        opcode,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_CAST => {
                require_func(&self.active_func)?;
                let mut slot = 0usize;
                let (val, _src_ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL CAST record",
                        "invalid DXIL CAST forward type",
                        "invalid DXIL CAST operand",
                    )?
                };
                if ops.len() < slot + 2 {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL CAST record"));
                }
                let ty = usize::try_from(ops[slot]).map_err(|_| {
                    ShaderBridgeError::Malformed("invalid DXIL CAST destination type")
                })?;
                let opcode = ops[slot + 1];
                if val >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((val, "DXIL CAST operand value out of bounds"));
                }
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                let res_id = self.func_next_val;
                self.func_next_val += 1;
                f.val_types.push(ty);
                f.push_inst(
                    LlvmInst::Cast {
                        res_id,
                        ty,
                        val,
                        opcode,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_CMP2 => {
                require_func(&self.active_func)?;
                let mut slot = 0usize;
                let (lhs, _lhs_ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL CMP record",
                        "invalid DXIL CMP forward type",
                        "invalid DXIL CMP operand",
                    )?
                };
                if ops.len() < slot + 2 {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL CMP record"));
                }
                let rhs = decode_rel(ops[slot], self.func_next_val)?;
                let pred = ops[slot + 1];
                if lhs >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((lhs, "DXIL CMP operand value out of bounds"));
                }
                if rhs >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((rhs, "DXIL CMP operand value out of bounds"));
                }
                let ty_i1 = self
                    .types
                    .iter()
                    .position(|t| matches!(t, LlvmType::Integer(1)))
                    .unwrap_or(0);
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                let res_id = self.func_next_val;
                self.func_next_val += 1;
                f.val_types.push(ty_i1);
                f.push_inst(
                    LlvmInst::Cmp {
                        res_id,
                        lhs,
                        rhs,
                        pred,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_VSELECT => {
                require_func(&self.active_func)?;
                let mut slot = 0usize;
                let (t_val, ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL SELECT record",
                        "invalid DXIL SELECT forward type",
                        "invalid DXIL SELECT operand",
                    )?
                };
                let f_val_enc = *ops
                    .get(slot)
                    .ok_or(ShaderBridgeError::Malformed("truncated DXIL SELECT record"))?;
                slot += 1;
                let f_val = decode_rel(f_val_enc, self.func_next_val)?;
                let (cond, _cond_ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL SELECT record",
                        "invalid DXIL SELECT condition forward type",
                        "invalid DXIL SELECT condition operand",
                    )?
                };
                if t_val >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((t_val, "DXIL SELECT operand value out of bounds"));
                }
                if f_val >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((f_val, "DXIL SELECT operand value out of bounds"));
                }
                if cond >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((cond, "DXIL SELECT condition value out of bounds"));
                }
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                let res_id = self.func_next_val;
                self.func_next_val += 1;
                f.val_types.push(ty);
                f.push_inst(
                    LlvmInst::Select {
                        res_id,
                        ty,
                        cond,
                        t_val,
                        f_val,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_EXTRACTVAL => self.parse_inst_extractval(code, &ops)?,
            FUNC_CODE_INST_INSERTVAL => self.parse_inst_insertval(code, &ops)?,
            FUNC_CODE_INST_GEP => self.parse_inst_gep(&ops)?,
            FUNC_CODE_INST_LOAD => self.parse_inst_load(&ops)?,
            FUNC_CODE_INST_STORE | FUNC_CODE_INST_STORE_OLD => self.parse_inst_store(code, &ops)?,
            FUNC_CODE_INST_CALL => {
                require_func(&self.active_func)?;
                if ops.len() < 2 {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL call record"));
                }
                let ccinfo = ops[1];
                let has_fnty = ((ccinfo >> 15) & 1) != 0;
                let mut slot = if has_fnty { 3 } else { 2 };
                if ops.len() <= slot {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL call record"));
                }
                let fnty = if has_fnty {
                    let id = ops[2] as usize;
                    match self.types.get(id) {
                        Some(LlvmType::Function { .. }) => Some(id),
                        _ => {
                            return Err(ShaderBridgeError::Malformed(
                                "invalid call function type in DXIL",
                            ));
                        }
                    }
                } else {
                    None
                };
                let (callee, callee_ptr_ty) = {
                    let f = self
                        .active_func
                        .as_ref()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    parse_value_type_pair(
                        &ops,
                        &mut slot,
                        self.func_next_val,
                        &f.val_types,
                        &self.types,
                        "truncated DXIL call record",
                        "invalid DXIL call callee forward type",
                        "invalid DXIL call callee operand",
                    )?
                };
                let fn_ty_id = if let Some(id) = fnty {
                    id
                } else {
                    match self.types.get(callee_ptr_ty) {
                        Some(LlvmType::Pointer(inner)) => *inner,
                        _ => callee_ptr_ty,
                    }
                };
                let ret_ty = match self.types.get(fn_ty_id) {
                    Some(LlvmType::Function { ret, .. }) => *ret,
                    _ => 0,
                };
                let mut args = Vec::with_capacity(ops.len() - slot);
                for &a in &ops[slot..] {
                    args.push(decode_rel(a, self.func_next_val)?);
                }
                if callee >= self.func_next_val {
                    self.pending_fwd_vals
                        .push((callee, "DXIL call callee value out of bounds"));
                }
                for &arg in &args {
                    if arg >= self.func_next_val {
                        self.pending_fwd_vals
                            .push((arg, "DXIL call argument value out of bounds"));
                    }
                }
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                let is_void = matches!(self.types.get(ret_ty), Some(LlvmType::Void));
                let res_id = if is_void {
                    usize::MAX
                } else {
                    let id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(ret_ty);
                    id
                };
                f.push_inst(
                    LlvmInst::Call {
                        res_id,
                        ty: ret_ty,
                        callee,
                        args,
                        fnty,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_PHI => {
                require_func(&self.active_func)?;
                if ops.is_empty() {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL PHI record"));
                }
                let ty = ops[0] as usize;
                let res_id = self.func_next_val;
                let mut incoming = Vec::new();
                let mut i = 1;
                while i + 1 < ops.len() {
                    let rel = decode_sign_rotated(ops[i]);
                    let val_signed = (self.func_next_val as i128) - (rel as i128);
                    if val_signed < 0 || val_signed > usize::MAX as i128 {
                        return Err(ShaderBridgeError::Malformed("invalid DXIL PHI value"));
                    }
                    let val_id = val_signed as usize;
                    let pred_bb = ops[i + 1] as usize;
                    incoming.push((val_id, pred_bb));
                    i += 2;
                }
                let f = self
                    .active_func
                    .as_mut()
                    .ok_or(ShaderBridgeError::Malformed(
                        "DXIL instruction outside function block",
                    ))?;
                self.func_next_val += 1;
                f.val_types.push(ty);
                f.push_inst(
                    LlvmInst::Phi {
                        res_id,
                        ty,
                        incoming,
                    },
                    false,
                );
            }
            FUNC_CODE_INST_BR => {
                require_func(&self.active_func)?;
                if ops.is_empty() {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL branch record"));
                }
                if ops.len() == 1 {
                    let dest = ops[0] as usize;
                    if let Some(f) = self.active_func.as_mut() {
                        f.push_inst(LlvmInst::Br { dest }, true);
                    }
                } else if ops.len() >= 3 {
                    let true_bb = ops[0] as usize;
                    let false_bb = ops[1] as usize;
                    let cond = decode_rel(ops[2], self.func_next_val)?;
                    if cond >= self.func_next_val {
                        self.pending_fwd_vals
                            .push((cond, "DXIL branch condition value out of bounds"));
                    }
                    if let Some(f) = self.active_func.as_mut() {
                        f.push_inst(
                            LlvmInst::BrCond {
                                cond,
                                true_bb,
                                false_bb,
                            },
                            true,
                        );
                    }
                } else {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated DXIL conditional branch record",
                    ));
                }
            }
            FUNC_CODE_INST_RET => {
                require_func(&self.active_func)?;
                if ops.len() == 1 {
                    return Err(ShaderBridgeError::Malformed("truncated DXIL return record"));
                }
                let ret_val = if ops.is_empty() {
                    None
                } else {
                    let v = decode_rel(ops[1], self.func_next_val)?;
                    if v >= self.func_next_val {
                        self.pending_fwd_vals
                            .push((v, "DXIL return value out of bounds"));
                    }
                    Some(v)
                };
                if let Some(f) = self.active_func.as_mut() {
                    f.push_inst(LlvmInst::Ret(ret_val), true);
                }
            }
            FUNC_CODE_INST_UNREACHABLE => {
                require_func(&self.active_func)?;
                if let Some(f) = self.active_func.as_mut() {
                    f.push_inst(LlvmInst::Unreachable, true);
                }
            }
            FUNC_CODE_INST_SWITCH => {
                require_func(&self.active_func)?;
                let decode_res: Result<(LlvmInst, Option<(usize, u32)>), ShaderBridgeError> =
                    (|| {
                        // Historical SWITCH_INST_MAGIC case-range header (0x4B5 in bits 16..31).
                        if !ops.is_empty() && (ops[0] >> 16) == 0x4B5 {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "switch case-range format is not supported in DXIL",
                            ));
                        }
                        if ops.len() < 3 || (ops.len() - 3) % 2 != 0 {
                            return Err(ShaderBridgeError::Malformed(
                                "truncated DXIL switch record",
                            ));
                        }
                        let cond_ty = ops[0] as usize;
                        let width = match self.types.get(cond_ty) {
                            Some(LlvmType::Integer(w)) if (1..=64).contains(w) => *w,
                            Some(_) => {
                                return Err(ShaderBridgeError::UnsupportedDxil(
                                    "non-integer switch condition type in DXIL",
                                ));
                            }
                            None => {
                                return Err(ShaderBridgeError::Malformed(
                                    "DXIL switch condition type out of bounds",
                                ));
                            }
                        };
                        let f_ref =
                            self.active_func
                                .as_ref()
                                .ok_or(ShaderBridgeError::Malformed(
                                    "DXIL instruction outside function block",
                                ))?;
                        let rel_cond = ops[1];
                        let cond = decode_rel(rel_cond, self.func_next_val)?;
                        let pending_cond = if cond < f_ref.val_types.len() {
                            match f_ref.val_types.get(cond).and_then(|&t| self.types.get(t)) {
                                Some(LlvmType::Integer(cw)) if *cw == width => None,
                                Some(_) => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL switch condition type mismatch",
                                    ));
                                }
                                None => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL switch condition value out of bounds",
                                    ));
                                }
                            }
                        } else {
                            Some((cond, width))
                        };
                        let default_bb = ops[2] as usize;
                        let num_cases = (ops.len() - 3) / 2;
                        if num_cases > crate::dxil_cfg::MAX_SWITCH_CASES {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "switch case count exceeds limit in DXIL",
                            ));
                        }
                        let mask = if width == 64 {
                            u64::MAX
                        } else {
                            (1u64 << width) - 1
                        };
                        let mut cases = Vec::with_capacity(num_cases);
                        let mut seen_lits = std::collections::HashSet::with_capacity(num_cases);
                        for k in 0..num_cases {
                            // ops[3 + 2*k] is an ABSOLUTE value ID (not relative).
                            let case_val_abs_id = ops[3 + 2 * k] as usize;
                            let case_bb = ops[3 + 2 * k + 1] as usize;
                            let c = f_ref
                                .consts
                                .get(&case_val_abs_id)
                                .or_else(|| self.global_consts.get(&case_val_abs_id))
                                .ok_or(ShaderBridgeError::Malformed(
                                    "non-constant DXIL switch case value",
                                ))?;
                            let (c_ty, raw_bits) = match c {
                                LlvmConst::Int(ty, v) => (*ty, *v as u64),
                                LlvmConst::Null(ty) => (*ty, 0u64),
                                _ => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "invalid DXIL switch case constant",
                                    ));
                                }
                            };
                            match self.types.get(c_ty) {
                                Some(LlvmType::Integer(cw)) if *cw == width => {}
                                _ => {
                                    return Err(ShaderBridgeError::Malformed(
                                        "DXIL switch case type mismatch",
                                    ));
                                }
                            }
                            let lit = raw_bits & mask;
                            if !seen_lits.insert(lit) {
                                return Err(ShaderBridgeError::Malformed(
                                    "duplicate DXIL switch case literal",
                                ));
                            }
                            cases.push((lit, case_bb));
                        }
                        Ok((
                            LlvmInst::Switch {
                                cond,
                                cond_ty,
                                default_bb,
                                cases,
                            },
                            pending_cond,
                        ))
                    })();
                match decode_res {
                    Ok((inst, pending_cond)) => {
                        if let Some(pc) = pending_cond {
                            self.pending_switch_conds.push(pc);
                        }
                        if let Some(f) = self.active_func.as_mut() {
                            f.push_inst(inst, true);
                        }
                    }
                    Err(e) => {
                        if self.audit.is_some() {
                            if let Some(f) = self.active_func.as_mut() {
                                f.push_inst(
                                    LlvmInst::UnsupportedTerminator(AuditTermKind::Switch),
                                    true,
                                );
                            }
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            FUNC_CODE_DEBUG_LOC | FUNC_CODE_DEBUG_LOC_AGAIN => {}
            FUNC_CODE_INST_ALLOCA => self.parse_inst_alloca(&ops)?,
            FUNC_CODE_INST_ATOMICRMW => self.parse_inst_atomicrmw(&ops)?,
            _ => self.parse_inst_unsupported(code, &ops)?,
        }
        Ok(())
    }
}
