use std::collections::HashMap;

use crate::dxil::audit::DxilAuditIssue;
use crate::dxil::consts::*;
use crate::dxil::inline::*;
use crate::dxil::ir::*;
use crate::shader::ShaderBridgeError;

use super::parser::BitcodeParser;
use super::reader::decode_sign_rotated;

impl BitcodeParser<'_> {
    pub(super) fn parse_blockinfo_record(&mut self, code: u64, ops: &[u64]) {
        if code == 1 && !ops.is_empty() {
            if let Some(top) = self.stack.last_mut() {
                top.current_setbid = ops[0] as u32;
            }
        }
    }

    pub(super) fn parse_module_record(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        match code {
            MODULE_CODE_GLOBALVAR => {
                if self.module_values_frozen {
                    return Err(ShaderBridgeError::Malformed(
                        "module-level value after function block",
                    ));
                }
                if ops.is_empty() {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated module global record",
                    ));
                }
                let raw_ty = ops[0] as usize;
                let flags = ops.get(1).copied().unwrap_or(0);
                let is_constant = (flags & 1) != 0;
                let is_explicit_ty = (flags & 2) != 0;
                let addrspace = (flags >> 2) as u32;
                let (ptr_ty, val_ty) = if is_explicit_ty {
                    let pt = ensure_ptr_type(&mut self.types, raw_ty);
                    (pt, raw_ty)
                } else {
                    let vt = match self.types.get(raw_ty) {
                        Some(LlvmType::Pointer(inner)) => *inner,
                        _ => raw_ty,
                    };
                    (raw_ty, vt)
                };
                let val_id = self.global_val_types.len();
                self.global_val_types.push(ptr_ty);
                self.global_var_metas.insert(
                    val_id,
                    GlobalVarMeta {
                        ty_id: val_ty,
                        addrspace,
                        is_constant,
                    },
                );
                if let Some(&init_enc) = ops.get(2)
                    && init_enc > 0
                {
                    self.global_vars.insert(val_id, (init_enc - 1) as usize);
                }
            }
            MODULE_CODE_FUNCTION => {
                if self.module_values_frozen {
                    return Err(ShaderBridgeError::Malformed(
                        "module-level value after function block",
                    ));
                }
                if ops.len() < 3 {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated module function record",
                    ));
                }
                let raw_ty = ops[0] as usize;
                let fn_ty = match self.types.get(raw_ty) {
                    Some(LlvmType::Pointer(inner)) => *inner,
                    _ => raw_ty,
                };
                if !matches!(self.types.get(fn_ty), Some(LlvmType::Function { .. })) {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL function type is invalid",
                    ));
                }
                let is_proto = ops[2] != 0;
                let val_id = self.global_val_types.len();
                self.global_val_types.push(raw_ty);
                self.func_bodies_parsed.push(false);
                self.functions.push(LlvmFunction {
                    name: None,
                    ty_id: fn_ty,
                    is_proto,
                    val_id,
                    blocks: Vec::new(),
                    cur_bb: 0,
                    val_types: Vec::new(),
                    consts: HashMap::new(),
                });
            }
            MODULE_CODE_ALIAS => {
                if self.module_values_frozen {
                    return Err(ShaderBridgeError::Malformed(
                        "module-level value after function block",
                    ));
                }
                if ops.len() < 2 {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated module alias record",
                    ));
                }
                let alias_ty = ops[0] as usize;
                let aliasee = ops[1] as usize;
                let val_id = self.global_val_types.len();
                self.global_val_types.push(alias_ty);
                self.aliases.insert(val_id, aliasee);
            }
            MODULE_CODE_PURGEVALS => {
                if let Some(issues) = self.audit.as_deref_mut() {
                    issues.push(DxilAuditIssue::UnsupportedModuleRecord {
                        code,
                        reason: "module value purge record is not supported in DXIL",
                    });
                } else {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "module value purge record is not supported in DXIL",
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn parse_type_record(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        match code {
            TYPE_CODE_NUMENTRY => {
                if let Some(&n) = ops.first() {
                    self.types.reserve((n as usize).min(4096));
                }
            }
            TYPE_CODE_VOID => self.types.push(LlvmType::Void),
            TYPE_CODE_FLOAT => self.types.push(LlvmType::Float),
            TYPE_CODE_DOUBLE => self.types.push(LlvmType::Double),
            TYPE_CODE_HALF => self.types.push(LlvmType::Half),
            TYPE_CODE_LABEL => self.types.push(LlvmType::Label),
            TYPE_CODE_OPAQUE => self.types.push(LlvmType::Opaque),
            TYPE_CODE_METADATA => self.types.push(LlvmType::Metadata),
            TYPE_CODE_INTEGER => {
                let bits = ops.first().copied().unwrap_or(32) as u32;
                self.types.push(LlvmType::Integer(bits));
            }
            TYPE_CODE_POINTER => {
                let pointee = ops.first().copied().unwrap_or(0) as usize;
                self.types.push(LlvmType::Pointer(pointee));
            }
            TYPE_CODE_ARRAY => {
                let count = ops.first().copied().unwrap_or(0);
                let elem = ops.get(1).copied().unwrap_or(0) as usize;
                self.types.push(LlvmType::Array(elem, count));
            }
            TYPE_CODE_VECTOR => {
                let elem = ops.get(1).copied().unwrap_or(0) as usize;
                self.types.push(LlvmType::Vector(elem));
            }
            TYPE_CODE_STRUCT_NAME => {
                self.struct_name_pending = true;
            }
            TYPE_CODE_STRUCT_ANON | TYPE_CODE_STRUCT_NAMED => {
                let _ = self.struct_name_pending;
                self.struct_name_pending = false;
                let fields: Vec<usize> = ops.iter().skip(1).map(|&v| v as usize).collect();
                self.types.push(LlvmType::Struct(fields));
            }
            TYPE_CODE_FUNCTION => {
                if ops.len() < 2 {
                    return Err(ShaderBridgeError::Malformed(
                        "truncated function type record",
                    ));
                }
                let vararg = ops[0] != 0;
                let ret = ops[1] as usize;
                let params = ops.iter().skip(2).map(|&v| v as usize).collect();
                self.types.push(LlvmType::Function {
                    ret,
                    params,
                    vararg,
                });
            }
            _ => self.types.push(LlvmType::Opaque),
        }
        Ok(())
    }

    pub(super) fn parse_constant_record(
        &mut self,
        code: u64,
        ops: Vec<u64>,
    ) -> Result<(), ShaderBridgeError> {
        if code == CST_CODE_SETTYPE {
            self.cur_const_ty = ops.first().copied().unwrap_or(0) as usize;
        } else {
            let c = match code {
                CST_CODE_NULL => LlvmConst::Null(self.cur_const_ty),
                CST_CODE_UNDEF => LlvmConst::Undef(self.cur_const_ty),
                CST_CODE_INTEGER => {
                    let v = decode_sign_rotated(ops.first().copied().unwrap_or(0));
                    LlvmConst::Int(self.cur_const_ty, v)
                }
                CST_CODE_WIDE_INTEGER => {
                    // DXC emits <= 64-bit integer constants via CST_CODE_INTEGER.
                    // Accepting 1-word <= 64-bit CST_CODE_WIDE_INTEGER here is
                    // defensive LLVM bitcode reader parity (matching LLVM's
                    // per-word decodeSignRotatedValue); wider/multi-word records
                    // stay explicitly refused.
                    if ops.is_empty() {
                        return Err(ShaderBridgeError::Malformed(
                            "truncated DXIL WIDE_INTEGER constant",
                        ));
                    } else if ops.len() == 1
                        && matches!(
                            self.types.get(self.cur_const_ty),
                            Some(LlvmType::Integer(w)) if *w <= 64
                        )
                    {
                        LlvmConst::Int(self.cur_const_ty, decode_sign_rotated(ops[0]))
                    } else if let Some(issues) = self.audit.as_deref_mut() {
                        issues.push(DxilAuditIssue::UnsupportedConstRecord {
                            code,
                            reason: "unsupported wide integer constant in DXIL",
                        });
                        LlvmConst::Undef(self.cur_const_ty)
                    } else {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "unsupported wide integer constant in DXIL",
                        ));
                    }
                }
                CST_CODE_FLOAT => {
                    let raw = ops.first().copied().unwrap_or(0);
                    let bits = if matches!(self.types.get(self.cur_const_ty), Some(LlvmType::Half))
                    {
                        f16_bits_to_f32_bits(raw as u16)
                    } else {
                        raw as u32
                    };
                    LlvmConst::Float(bits)
                }
                CST_CODE_AGGREGATE => {
                    LlvmConst::Aggregate(ops.iter().map(|&v| v as usize).collect())
                }
                CST_CODE_DATA => LlvmConst::Data(ops.clone()),
                CST_CODE_CE_GEP | CST_CODE_CE_INBOUNDS_GEP => {
                    // Format: [pointee_ty?, ptr_ty, ptr_val, idx0_ty, idx0_val, ...]
                    let pair_start = if ops.len() % 2 == 1 { 1 } else { 0 };
                    let ptr = ops.get(pair_start + 1).copied().unwrap_or(0) as usize;
                    let mut indices = Vec::new();
                    let mut k = pair_start + 2;
                    while k + 1 < ops.len() {
                        indices.push(ops[k + 1] as usize);
                        k += 2;
                    }
                    LlvmConst::CeGep { ptr, indices }
                }
                _ => LlvmConst::Undef(self.cur_const_ty),
            };
            if let Some(f) = self.active_func.as_mut() {
                let vid = self.func_next_val;
                self.func_next_val += 1;
                f.val_types.push(self.cur_const_ty);
                f.consts.insert(vid, c);
            } else {
                if self.module_values_frozen {
                    return Err(ShaderBridgeError::Malformed(
                        "module-level value after function block",
                    ));
                }
                let vid = self.global_val_types.len();
                self.global_val_types.push(self.cur_const_ty);
                self.global_consts.insert(vid, c);
            }
        }

        Ok(())
    }

    pub(super) fn parse_symtab_record(
        &mut self,
        code: u64,
        ops: &[u64],
    ) -> Result<(), ShaderBridgeError> {
        let module_scope =
            self.stack.len() >= 2 && self.stack[self.stack.len() - 2].block_id == MODULE_BLOCK_ID;
        match code {
            VST_CODE_ENTRY => {
                if ops.len() < 2 {
                    return Err(ShaderBridgeError::Malformed("truncated VALUE_SYMTAB entry"));
                }
                if module_scope {
                    let vid = ops[0] as usize;
                    let bytes: Vec<u8> = ops[1..].iter().map(|&b| b as u8).collect();
                    let name = String::from_utf8_lossy(&bytes).into_owned();
                    self.value_names.insert(vid, name);
                }
            }
            VST_CODE_BBENTRY => {}
            _ => {}
        }

        Ok(())
    }

    pub(super) fn parse_metadata_record(&mut self, code: u64, ops: &[u64]) {
        match code {
            METADATA_STRING => {
                let bytes: Vec<u8> = ops.iter().map(|&b| b as u8).collect();
                let s = String::from_utf8_lossy(&bytes).into_owned();
                self.metadata_items.push(MetadataItem::String(s));
            }
            METADATA_VALUE => {
                let val = ops.get(1).copied().unwrap_or(0) as usize;
                self.metadata_items.push(MetadataItem::Value(val));
            }
            METADATA_NODE | METADATA_DISTINCT_NODE => {
                let elems = ops
                    .iter()
                    .map(|&v| if v == 0 { None } else { Some((v - 1) as usize) })
                    .collect();
                self.metadata_items.push(MetadataItem::Node(elems));
            }
            METADATA_NAME => {
                let bytes: Vec<u8> = ops.iter().map(|&b| b as u8).collect();
                self.pending_md_name = Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            METADATA_NAMED_NODE => {
                if let Some(name) = self.pending_md_name.take() {
                    let ids = ops.iter().map(|&v| v as usize).collect();
                    self.named_metadata.insert(name, ids);
                }
            }
            _ => {}
        }
    }
}
