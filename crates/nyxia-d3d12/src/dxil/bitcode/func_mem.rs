use crate::dxil::audit::DxilAuditIssue;
use crate::dxil::consts::*;
use crate::dxil::inline::*;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::func_insts::{decode_rel, require_func};
use super::parser::BitcodeParser;

impl BitcodeParser<'_> {
    pub(super) fn parse_inst_gep(&mut self, ops: &[u64]) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        if ops.len() < 4 {
            return Err(ShaderBridgeError::Malformed("truncated DXIL GEP record"));
        }
        let pointee_ty = usize::try_from(ops[1])
            .map_err(|_| ShaderBridgeError::Malformed("invalid DXIL GEP pointee type"))?;
        let mut slot = 2usize;
        let (ptr, indices) = {
            let f = self
                .active_func
                .as_ref()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            let (ptr, _ptr_ty) = parse_value_type_pair(
                &ops,
                &mut slot,
                self.func_next_val,
                &f.val_types,
                &self.types,
                "truncated DXIL GEP record",
                "invalid DXIL GEP pointer forward type",
                "invalid DXIL GEP pointer operand",
            )?;
            let mut indices = Vec::new();
            while slot < ops.len() {
                let (idx, _idx_ty) = parse_value_type_pair(
                    &ops,
                    &mut slot,
                    self.func_next_val,
                    &f.val_types,
                    &self.types,
                    "truncated DXIL GEP record",
                    "invalid DXIL GEP index forward type",
                    "invalid DXIL GEP index operand",
                )?;
                indices.push(idx);
            }
            if indices.is_empty() {
                return Err(ShaderBridgeError::Malformed("truncated DXIL GEP record"));
            }
            (ptr, indices)
        };
        if ptr >= self.func_next_val {
            self.pending_fwd_vals
                .push((ptr, "DXIL GEP pointer value out of bounds"));
        }
        for &idx in &indices {
            if idx >= self.func_next_val {
                self.pending_fwd_vals
                    .push((idx, "DXIL GEP index value out of bounds"));
            }
        }
        let elem_ty = match self.types.get(pointee_ty) {
            Some(LlvmType::Array(et, _)) | Some(LlvmType::Vector(et)) => *et,
            _ => pointee_ty,
        };
        let ptr_ty = ensure_ptr_type(&mut self.types, elem_ty);
        let f = self
            .active_func
            .as_mut()
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL instruction outside function block",
            ))?;
        let res_id = self.func_next_val;
        self.func_next_val += 1;
        f.val_types.push(ptr_ty);
        f.push_inst(
            LlvmInst::Gep {
                res_id,
                ptr,
                indices,
            },
            false,
        );

        Ok(())
    }

    pub(super) fn parse_inst_load(&mut self, ops: &[u64]) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        let mut slot = 0usize;
        let (ptr, ptr_ty) = {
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
                "truncated DXIL LOAD record",
                "invalid DXIL LOAD forward type",
                "invalid DXIL LOAD operand",
            )?
        };
        let remaining = ops.len() - slot;
        if remaining < 2 {
            return Err(ShaderBridgeError::Malformed("truncated DXIL LOAD record"));
        }
        let ty = if remaining >= 3 {
            usize::try_from(ops[slot])
                .map_err(|_| ShaderBridgeError::Malformed("invalid DXIL LOAD type"))?
        } else {
            match self.types.get(ptr_ty) {
                Some(LlvmType::Pointer(inner)) => *inner,
                _ => 0,
            }
        };
        if ptr >= self.func_next_val {
            self.pending_fwd_vals
                .push((ptr, "DXIL LOAD pointer value out of bounds"));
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
        f.push_inst(LlvmInst::Load { res_id, ty, ptr }, false);

        Ok(())
    }

    pub(super) fn parse_inst_store(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        let mut slot = 0usize;
        let (ptr, val) = {
            let f = self
                .active_func
                .as_ref()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            let (ptr, _ptr_ty) = parse_value_type_pair(
                &ops,
                &mut slot,
                self.func_next_val,
                &f.val_types,
                &self.types,
                "truncated DXIL STORE record",
                "invalid DXIL STORE pointer forward type",
                "invalid DXIL STORE pointer operand",
            )?;
            let val = if code == FUNC_CODE_INST_STORE {
                let (v, _val_ty) = parse_value_type_pair(
                    &ops,
                    &mut slot,
                    self.func_next_val,
                    &f.val_types,
                    &self.types,
                    "truncated DXIL STORE record",
                    "invalid DXIL STORE value forward type",
                    "invalid DXIL STORE value operand",
                )?;
                v
            } else {
                let enc = *ops
                    .get(slot)
                    .ok_or(ShaderBridgeError::Malformed("truncated DXIL STORE record"))?;
                decode_rel(enc, self.func_next_val)?
            };
            (ptr, val)
        };
        if ptr >= self.func_next_val {
            self.pending_fwd_vals
                .push((ptr, "DXIL STORE pointer value out of bounds"));
        }
        if val >= self.func_next_val {
            self.pending_fwd_vals
                .push((val, "DXIL STORE value out of bounds"));
        }
        let f = self
            .active_func
            .as_mut()
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL instruction outside function block",
            ))?;
        f.push_inst(LlvmInst::Store { ptr, val }, false);

        Ok(())
    }

    pub(super) fn parse_inst_alloca(&mut self, ops: &[u64]) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        if ops.len() < 4 {
            return Err(ShaderBridgeError::Malformed("truncated DXIL ALLOCA record"));
        }
        if ops.len() > 4 {
            return Err(ShaderBridgeError::Malformed("invalid DXIL ALLOCA record"));
        }
        let inst_ty_id = usize::try_from(ops[0])
            .map_err(|_| ShaderBridgeError::Malformed("invalid DXIL ALLOCA type"))?;
        let size_ty_id = usize::try_from(ops[1])
            .map_err(|_| ShaderBridgeError::Malformed("invalid DXIL ALLOCA size type"))?;
        // LLVM 3.7 ALLOCA encodes Record[2] as an absolute value ID, not relative.
        let size_val_id = match usize::try_from(ops[2]) {
            Ok(v) => v,
            Err(_) if self.audit.is_some() => {
                let function_index = self.active_func_idx.unwrap_or(0);
                let (function_name, block_index) = {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    let name = f
                        .name
                        .clone()
                        .or_else(|| self.value_names.get(&f.val_id).cloned());
                    let bb = f.cur_bb;
                    let res_id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(0);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    (name, bb)
                };
                if let Some(issues) = self.audit.as_deref_mut() {
                    issues.push(DxilAuditIssue::UnsupportedAlloca {
                        reason: "dynamic or non-unit ALLOCA count in DXIL",
                        function_index,
                        function_name,
                        block_index,
                    });
                }
                return Ok(());
            }
            Err(_) => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "dynamic or non-unit ALLOCA count in DXIL",
                ));
            }
        };
        let align_field = ops[3];
        if self.types.get(inst_ty_id).is_none() {
            return Err(ShaderBridgeError::Malformed("invalid DXIL ALLOCA type"));
        }
        if !matches!(self.types.get(size_ty_id), Some(LlvmType::Integer(_))) {
            return Err(ShaderBridgeError::Malformed(
                "invalid DXIL ALLOCA size type",
            ));
        }
        let bad_flags = (align_field & (ALLOCA_INALLOCA_BIT | ALLOCA_RESERVED_BIT7)) != 0
            || (align_field & !0xFF) != 0;
        if bad_flags {
            if let Some(issues) = self.audit.as_deref_mut() {
                let function_index = self.active_func_idx.unwrap_or(0);
                let explicit_type = (align_field & ALLOCA_EXPLICIT_TY_BIT) != 0;
                let ptr_ty = if explicit_type {
                    ensure_ptr_type(&mut self.types, inst_ty_id)
                } else {
                    inst_ty_id
                };
                let (function_name, block_index) = {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    let name = f
                        .name
                        .clone()
                        .or_else(|| self.value_names.get(&f.val_id).cloned());
                    let bb = f.cur_bb;
                    let res_id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(ptr_ty);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    (name, bb)
                };
                issues.push(DxilAuditIssue::UnsupportedAlloca {
                    reason: "unsupported ALLOCA flags in DXIL",
                    function_index,
                    function_name,
                    block_index,
                });
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported ALLOCA flags in DXIL",
            ));
        }
        let _align_enc = align_field & ALLOCA_ALIGN_MASK;
        let explicit_type = (align_field & ALLOCA_EXPLICIT_TY_BIT) != 0;
        let is_unit_count = {
            let f = self
                .active_func
                .as_ref()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            matches!(
                f.consts
                    .get(&size_val_id)
                    .or_else(|| self.global_consts.get(&size_val_id)),
                Some(LlvmConst::Int(cty, 1))
                    if matches!(self.types.get(*cty), Some(LlvmType::Integer(_)))
            )
        };
        if !is_unit_count {
            if let Some(issues) = self.audit.as_deref_mut() {
                let function_index = self.active_func_idx.unwrap_or(0);
                let ptr_ty = if explicit_type {
                    ensure_ptr_type(&mut self.types, inst_ty_id)
                } else {
                    inst_ty_id
                };
                let (function_name, block_index) = {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    let name = f
                        .name
                        .clone()
                        .or_else(|| self.value_names.get(&f.val_id).cloned());
                    let bb = f.cur_bb;
                    let res_id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(ptr_ty);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    (name, bb)
                };
                issues.push(DxilAuditIssue::UnsupportedAlloca {
                    reason: "dynamic or non-unit ALLOCA count in DXIL",
                    function_index,
                    function_name,
                    block_index,
                });
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "dynamic or non-unit ALLOCA count in DXIL",
            ));
        }
        let (elem_ty, ptr_ty) = if explicit_type {
            let pt = ensure_ptr_type(&mut self.types, inst_ty_id);
            (inst_ty_id, pt)
        } else {
            let Some(LlvmType::Pointer(inner)) = self.types.get(inst_ty_id) else {
                return Err(ShaderBridgeError::Malformed(
                    "invalid DXIL ALLOCA pointer type",
                ));
            };
            (*inner, inst_ty_id)
        };
        let elem_ok = match self.types.get(elem_ty) {
            Some(LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64)) => true,
            Some(LlvmType::Array(inner_ty, count)) => {
                1 <= *count
                    && *count <= MAX_ALLOCA_ELEMS
                    && matches!(
                        self.types.get(*inner_ty),
                        Some(LlvmType::Float | LlvmType::Integer(32) | LlvmType::Integer(64))
                    )
            }
            _ => false,
        };
        if !elem_ok {
            if let Some(issues) = self.audit.as_deref_mut() {
                let function_index = self.active_func_idx.unwrap_or(0);
                let (function_name, block_index) = {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    let name = f
                        .name
                        .clone()
                        .or_else(|| self.value_names.get(&f.val_id).cloned());
                    let bb = f.cur_bb;
                    let res_id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(ptr_ty);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    (name, bb)
                };
                issues.push(DxilAuditIssue::UnsupportedAlloca {
                    reason: "unsupported ALLOCA type in DXIL",
                    function_index,
                    function_name,
                    block_index,
                });
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "unsupported ALLOCA type in DXIL",
            ));
        }
        let f = self
            .active_func
            .as_mut()
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL instruction outside function block",
            ))?;
        let res_id = self.func_next_val;
        self.func_next_val += 1;
        f.val_types.push(ptr_ty);
        f.push_inst(LlvmInst::Alloca { res_id, elem_ty }, false);

        Ok(())
    }

    pub(super) fn parse_inst_atomicrmw(&mut self, ops: &[u64]) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        let mut slot = 0usize;
        let (ptr, ptr_ty) = {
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
                "truncated DXIL ATOMICRMW record",
                "DXIL ATOMICRMW pointer type is invalid",
                "DXIL ATOMICRMW pointer value is invalid",
            )?
        };
        if ops.len() < slot + 5 {
            return Err(ShaderBridgeError::Malformed(
                "truncated DXIL ATOMICRMW record",
            ));
        }
        let val = decode_rel(ops[slot], self.func_next_val)?;
        if ptr >= self.func_next_val {
            self.pending_fwd_vals
                .push((ptr, "DXIL ATOMICRMW pointer value out of bounds"));
        }
        if val >= self.func_next_val {
            self.pending_fwd_vals
                .push((val, "DXIL ATOMICRMW value out of bounds"));
        }
        let op_code = ops[slot + 1];
        let volatile = ops[slot + 2] != 0;
        let ordering = ops[slot + 3];
        let synch_scope = ops[slot + 4];
        let ty = match self.types.get(ptr_ty) {
            Some(LlvmType::Pointer(inner)) => *inner,
            _ => {
                return Err(ShaderBridgeError::Malformed(
                    "DXIL ATOMICRMW pointer type is invalid",
                ));
            }
        };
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
            LlvmInst::AtomicRmw {
                res_id,
                ty,
                ptr,
                val,
                op_code,
                volatile,
                ordering,
                synch_scope,
            },
            false,
        );

        Ok(())
    }
}
