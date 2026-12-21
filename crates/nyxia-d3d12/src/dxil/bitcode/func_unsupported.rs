use crate::dxil::audit::DxilAuditIssue;
use crate::dxil::consts::*;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::func_insts::{decode_rel, require_func};
use super::parser::BitcodeParser;

impl BitcodeParser<'_> {
    pub(super) fn parse_inst_unsupported(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        match code {
            FUNC_CODE_INST_GEP_OLD | FUNC_CODE_INST_INBOUNDS_GEP_OLD => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported GEP record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported GEP record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_SELECT => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported SELECT record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported SELECT record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_EXTRACTELT | FUNC_CODE_INST_INSERTELT => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported vector element record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported vector element record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_SHUFFLEVEC => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported vector shuffle record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported vector shuffle record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_CMP => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported CMP record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported CMP record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_INVOKE => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
                    let function_index = self.active_func_idx.unwrap_or(0);
                    let (function_name, block_index, may_desync) = {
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
                        // Best-effort decode ccinfo/fnty/callee return type.
                        let ccinfo = ops.get(1).copied().unwrap_or(0);
                        let has_fnty = ((ccinfo >> 15) & 1) != 0;
                        let callee_pos = if has_fnty { 3 } else { 2 };
                        let fn_ty_id = if has_fnty {
                            ops.get(2).copied().map(|v| v as usize)
                        } else {
                            ops.get(callee_pos).copied().and_then(|c| {
                                let callee = decode_rel(c, self.func_next_val).ok()?;
                                let ptr_ty = f.val_types.get(callee).copied().unwrap_or(0);
                                match self.types.get(ptr_ty) {
                                    Some(LlvmType::Pointer(inner)) => Some(*inner),
                                    _ => Some(ptr_ty),
                                }
                            })
                        };
                        let resolved_fn_ty = fn_ty_id.filter(|&id| {
                            matches!(self.types.get(id), Some(LlvmType::Function { .. }))
                        });
                        let may_desync = resolved_fn_ty.is_none();
                        let ret_ty = resolved_fn_ty
                            .and_then(|id| match self.types.get(id) {
                                Some(LlvmType::Function { ret, .. }) => Some(*ret),
                                _ => None,
                            })
                            .unwrap_or(0);
                        let is_void = matches!(self.types.get(ret_ty), Some(LlvmType::Void));
                        if !is_void {
                            let res_id = self.func_next_val;
                            self.func_next_val += 1;
                            f.val_types.push(ret_ty);
                            if may_desync {
                                self.audit_tainted_vals.insert(res_id);
                            }
                        }
                        f.push_inst(LlvmInst::UnsupportedTerminator(AuditTermKind::Invoke), true);
                        (name, bb, may_desync)
                    };
                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                        code,
                        reason: "unsupported INVOKE record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: may_desync,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported INVOKE record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_VAARG => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported VAARG record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported VAARG record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_INDIRECTBR => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                        f.push_inst(
                            LlvmInst::UnsupportedTerminator(AuditTermKind::IndirectBr),
                            true,
                        );
                        (name, bb)
                    };
                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                        code,
                        reason: "unsupported INDIRECTBR record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported INDIRECTBR record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_FENCE => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
                    let function_index = self.active_func_idx.unwrap_or(0);
                    let (function_name, block_index) = {
                        let f = self
                            .active_func
                            .as_ref()
                            .ok_or(ShaderBridgeError::Malformed(
                                "DXIL instruction outside function block",
                            ))?;
                        let name = f
                            .name
                            .clone()
                            .or_else(|| self.value_names.get(&f.val_id).cloned());
                        (name, f.cur_bb)
                    };
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported FENCE record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported FENCE record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_CMPXCHG_OLD
            | FUNC_CODE_INST_LOADATOMIC
            | FUNC_CODE_INST_STOREATOMIC_OLD
            | FUNC_CODE_INST_STOREATOMIC
            | FUNC_CODE_INST_CMPXCHG => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
                    let produces_val = !matches!(
                        code,
                        FUNC_CODE_INST_STOREATOMIC_OLD | FUNC_CODE_INST_STOREATOMIC
                    );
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
                        if produces_val {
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
                        }
                        (name, bb)
                    };
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported atomic record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported atomic record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_RESUME => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                        f.push_inst(LlvmInst::UnsupportedTerminator(AuditTermKind::Resume), true);
                        (name, bb)
                    };
                    issues.push(DxilAuditIssue::UnsupportedTerminator {
                        code,
                        reason: "unsupported exception record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported exception record in DXIL",
                    ));
                }
            }
            FUNC_CODE_INST_LANDINGPAD_OLD | FUNC_CODE_INST_LANDINGPAD => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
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
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported exception record in DXIL",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: false,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported exception record in DXIL",
                    ));
                }
            }
            _ => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    require_func(&self.active_func)?;
                    let function_index = self.active_func_idx.unwrap_or(0);
                    let (function_name, block_index) = {
                        let f = self
                            .active_func
                            .as_ref()
                            .ok_or(ShaderBridgeError::Malformed(
                                "DXIL instruction outside function block",
                            ))?;
                        let name = f
                            .name
                            .clone()
                            .or_else(|| self.value_names.get(&f.val_id).cloned());
                        (name, f.cur_bb)
                    };
                    issues.push(DxilAuditIssue::UnsupportedFuncRecord {
                        code,
                        reason: "unsupported DXIL function record",
                        function_index,
                        function_name,
                        block_index,
                        may_desync_values: true,
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported DXIL function record",
                    ));
                }
            }
        }
        Ok(())
    }
}
