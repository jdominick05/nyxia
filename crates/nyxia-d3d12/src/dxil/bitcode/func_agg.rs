use crate::dxil::audit::DxilAuditIssue;
use crate::dxil::inline::*;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::func_insts::{decode_rel, require_func};
use super::parser::BitcodeParser;

impl BitcodeParser<'_> {
    pub(super) fn parse_inst_extractval(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        let mut slot = 0usize;
        let (agg, agg_ty) = {
            let f = self
                .active_func
                .as_ref()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            let res = parse_value_type_pair(
                &ops,
                &mut slot,
                self.func_next_val,
                &f.val_types,
                &self.types,
                "truncated DXIL EXTRACTVAL record",
                "invalid DXIL EXTRACTVAL forward type",
                "invalid DXIL EXTRACTVAL operand",
            );
            match res {
                Ok(pair) => pair,
                Err(e)
                    if self.audit.is_some()
                        && ops.first().is_some_and(|&raw| {
                            decode_rel(raw, self.func_next_val)
                                .is_ok_and(|vid| self.audit_tainted_vals.contains(&vid))
                        }) =>
                {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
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
                    let _ = e;
                    return Ok(());
                }
                Err(e) => return Err(e),
            }
        };
        let raw_indices = &ops[slot..];
        if raw_indices.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "truncated DXIL EXTRACTVAL record",
            ));
        }
        if self.audit.is_some() && self.audit_tainted_vals.contains(&agg) {
            let f = self
                .active_func
                .as_mut()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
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
            return Ok(());
        }
        if raw_indices.len() > MAX_AGGREGATE_DEPTH {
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
                issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                    code,
                    reason: "aggregate nesting depth exceeded in DXIL",
                    function_index,
                    function_name,
                    block_index,
                });
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "aggregate nesting depth exceeded in DXIL",
            ));
        }
        let mut indices = Vec::with_capacity(raw_indices.len());
        for &raw in raw_indices {
            indices
                .push(usize::try_from(raw).map_err(|_| {
                    ShaderBridgeError::Malformed("invalid DXIL EXTRACTVAL operand")
                })?);
        }
        let elem_ty = match resolve_aggregate_index_path(&self.types, agg_ty, &indices, false) {
            Ok(t) => t,
            Err(ShaderBridgeError::UnsupportedDxil(reason)) if self.audit.is_some() => {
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
                    issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                        code,
                        reason,
                        function_index,
                        function_name,
                        block_index,
                    });
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let f = self
            .active_func
            .as_mut()
            .ok_or(ShaderBridgeError::Malformed(
                "DXIL instruction outside function block",
            ))?;
        let res_id = self.func_next_val;
        self.func_next_val += 1;
        f.val_types.push(elem_ty);
        f.push_inst(
            LlvmInst::ExtractVal {
                res_id,
                agg,
                indices,
            },
            false,
        );

        Ok(())
    }

    pub(super) fn parse_inst_insertval(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        require_func(&self.active_func)?;
        let mut slot = 0usize;
        let (agg, agg_ty, val, val_ty) = {
            let f = self
                .active_func
                .as_ref()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            let agg_pair = parse_value_type_pair(
                &ops,
                &mut slot,
                self.func_next_val,
                &f.val_types,
                &self.types,
                "truncated DXIL INSERTVAL record",
                "invalid DXIL INSERTVAL forward type",
                "invalid DXIL INSERTVAL operand",
            );
            let agg_val = ops
                .first()
                .and_then(|&r| decode_rel(r, self.func_next_val).ok());
            let (agg, agg_ty) = match agg_pair {
                Ok(pair) => pair,
                Err(_)
                    if self.audit.is_some()
                        && agg_val.is_some_and(|v| self.audit_tainted_vals.contains(&v)) =>
                {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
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
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            let val_slot_start = slot;
            let val_pair = parse_value_type_pair(
                &ops,
                &mut slot,
                self.func_next_val,
                &f.val_types,
                &self.types,
                "truncated DXIL INSERTVAL record",
                "invalid DXIL INSERTVAL forward type",
                "invalid DXIL INSERTVAL operand",
            );
            let (val, val_ty) = match val_pair {
                Ok(pair) => pair,
                Err(_)
                    if self.audit.is_some()
                        && ops.get(val_slot_start).is_some_and(|&r| {
                            decode_rel(r, self.func_next_val)
                                .is_ok_and(|v| self.audit_tainted_vals.contains(&v))
                        }) =>
                {
                    let f = self
                        .active_func
                        .as_mut()
                        .ok_or(ShaderBridgeError::Malformed(
                            "DXIL instruction outside function block",
                        ))?;
                    let res_id = self.func_next_val;
                    self.func_next_val += 1;
                    f.val_types.push(agg_ty);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            (agg, agg_ty, val, val_ty)
        };
        let raw_indices = &ops[slot..];
        if raw_indices.is_empty() {
            return Err(ShaderBridgeError::Malformed(
                "truncated DXIL INSERTVAL record",
            ));
        }
        if self.audit.is_some()
            && (self.audit_tainted_vals.contains(&agg) || self.audit_tainted_vals.contains(&val))
        {
            let f = self
                .active_func
                .as_mut()
                .ok_or(ShaderBridgeError::Malformed(
                    "DXIL instruction outside function block",
                ))?;
            let res_id = self.func_next_val;
            self.func_next_val += 1;
            f.val_types.push(agg_ty);
            self.audit_tainted_vals.insert(res_id);
            f.push_inst(
                LlvmInst::AuditPlaceholder {
                    res_id: Some(res_id),
                },
                false,
            );
            return Ok(());
        }
        if raw_indices.len() > MAX_AGGREGATE_DEPTH {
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
                    f.val_types.push(agg_ty);
                    self.audit_tainted_vals.insert(res_id);
                    f.push_inst(
                        LlvmInst::AuditPlaceholder {
                            res_id: Some(res_id),
                        },
                        false,
                    );
                    (name, bb)
                };
                issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                    code,
                    reason: "aggregate nesting depth exceeded in DXIL",
                    function_index,
                    function_name,
                    block_index,
                });
                return Ok(());
            }
            return Err(ShaderBridgeError::UnsupportedDxil(
                "aggregate nesting depth exceeded in DXIL",
            ));
        }
        let mut indices = Vec::with_capacity(raw_indices.len());
        for &raw in raw_indices {
            indices.push(
                usize::try_from(raw)
                    .map_err(|_| ShaderBridgeError::Malformed("invalid DXIL INSERTVAL operand"))?,
            );
        }
        let target_ty = match resolve_aggregate_index_path(&self.types, agg_ty, &indices, true) {
            Ok(t) => t,
            Err(ShaderBridgeError::UnsupportedDxil(reason)) if self.audit.is_some() => {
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
                    f.val_types.push(agg_ty);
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
                    issues.push(DxilAuditIssue::UnsupportedAggregateOp {
                        code,
                        reason,
                        function_index,
                        function_name,
                        block_index,
                    });
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let tainted = self.audit.is_some() && (agg_ty == 0 || val_ty == 0);
        if !tainted
            && (matches!(
                self.types.get(target_ty),
                Some(
                    LlvmType::Void
                        | LlvmType::Label
                        | LlvmType::Metadata
                        | LlvmType::Function { .. }
                ) | None
            ) || !types_compatible_in(&self.types, val_ty, target_ty))
        {
            return Err(ShaderBridgeError::Malformed(
                "DXIL INSERTVAL value type mismatch",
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
        f.val_types.push(agg_ty);
        f.push_inst(
            LlvmInst::InsertVal {
                res_id,
                agg_ty,
                agg,
                val,
                indices,
            },
            false,
        );

        Ok(())
    }
}
