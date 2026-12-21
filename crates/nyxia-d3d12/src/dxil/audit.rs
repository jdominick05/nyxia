use std::collections::HashMap;

use crate::shader::ShaderBridgeError;

use super::cfg::DxilCfg;
use super::consts::*;
use super::inline::*;
use super::ir::*;

// ---------------------------------------------------------------------------
// Offline DXIL compatibility scanner audit types & collector
// ---------------------------------------------------------------------------

/// Typed diagnostic emitted during non-short-circuiting bitcode parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum DxilAuditIssue {
    UnsupportedModuleRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedConstRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedFuncRecord {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
        may_desync_values: bool,
    },
    UnsupportedAlloca {
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
    UnsupportedTerminator {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
        may_desync_values: bool,
    },
    UnsupportedAggregateOp {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
}

/// One unsupported `dx.op.*` hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilOpcodeHit {
    pub(crate) opcode: u32,
    pub(crate) dynamic_or_missing: bool,
    pub(crate) callee_name: Option<String>,
}

/// One unsupported `dx.op.*` variant/constraint hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilVariantHit {
    pub(crate) opcode: u32,
    pub(crate) detail: &'static str,
}

/// One unsupported bodyless/external/console intrinsic symbol hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilIntrinsicHit {
    pub(crate) symbol: String,
    pub(crate) kind: &'static str,
}

/// One IR-level instruction incompatibility hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilInstIssue {
    pub(crate) key: &'static str,
}

/// One call-site validation issue hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilCallIssue {
    pub(crate) symbol: String,
    pub(crate) kind: &'static str,
}

/// One control-flow incompatibility hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DxilCfgIssue {
    pub(crate) reason: &'static str,
}

/// Static audit facts collected directly from a [`DxilModule`] without
/// exposing private IR types outside `dxil.rs`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DxilIrAuditFacts {
    pub(crate) uses_resource_heap: bool,
    pub(crate) uses_sampler_heap: bool,
    pub(crate) declared_external_symbols: Vec<String>,
    pub(crate) unsupported_dxops: Vec<DxilOpcodeHit>,
    pub(crate) unsupported_dxop_variants: Vec<DxilVariantHit>,
    pub(crate) unsupported_intrinsics: Vec<DxilIntrinsicHit>,
    pub(crate) unsupported_insts: Vec<DxilInstIssue>,
    pub(crate) call_issues: Vec<DxilCallIssue>,
    pub(crate) cfg_failures: Vec<DxilCfgIssue>,
    pub(crate) module_issues: Vec<&'static str>,
    pub(crate) reachable_functions: usize,
    pub(crate) total_defined_functions: usize,
    pub(crate) desynced_functions: Vec<usize>,
}

/// Perform a non-short-circuiting static IR, call-graph, and CFG audit of `module`.
#[allow(dead_code)]
pub(crate) fn collect_dxil_ir_audit(module: &DxilModule) -> DxilIrAuditFacts {
    let empty = std::collections::HashSet::new();
    collect_dxil_ir_audit_with_desync(module, &empty)
}

/// Perform a non-short-circuiting static IR, call-graph, and CFG audit of `module`,
/// suppressing IR/CFG checks for any function indices known to have desynced value IDs.
pub(crate) fn collect_dxil_ir_audit_with_desync(
    module: &DxilModule,
    desynced_funcs: &std::collections::HashSet<usize>,
) -> DxilIrAuditFacts {
    use std::collections::HashSet;

    let mut facts = DxilIrAuditFacts::default();

    fn get_const<'a>(
        module: &'a DxilModule,
        f: &'a LlvmFunction,
        vid: usize,
    ) -> Option<&'a LlvmConst> {
        f.consts
            .get(&vid)
            .or_else(|| module.global_consts.get(&vid))
    }

    let get_const_u32 = |f: &LlvmFunction, vid: usize| -> Option<u32> {
        match get_const(module, f, vid) {
            Some(LlvmConst::Int(_, v)) => Some(*v as u32),
            Some(LlvmConst::Null(_)) => Some(0),
            _ => None,
        }
    };

    let get_const_i64 = |f: &LlvmFunction, vid: usize| -> Option<i64> {
        match get_const(module, f, vid) {
            Some(LlvmConst::Int(_, v)) => Some(*v),
            Some(LlvmConst::Null(_)) => Some(0),
            _ => None,
        }
    };

    let is_scalar_llvm_ty = |tid: usize| -> bool {
        !matches!(
            module.types.get(tid),
            Some(
                LlvmType::Vector(_)
                    | LlvmType::Array(_, _)
                    | LlvmType::Struct(_)
                    | LlvmType::Void
                    | LlvmType::Label
                    | LlvmType::Metadata
                    | LlvmType::Function { .. }
            )
        )
    };

    let is_i64_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(64))) };
    let is_i32_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(32))) };
    let is_f32_ty = |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Float)) };
    let is_i1_ty =
        |tid: usize| -> bool { matches!(module.types.get(tid), Some(LlvmType::Integer(1))) };

    let symbol_for_val = |val_id: usize| -> String {
        if let Some(name) = module.function_name(val_id) {
            return name.to_string();
        }
        if let Some(name) = module.value_names.get(&val_id) {
            return name.clone();
        }
        "<unnamed>".to_string()
    };

    // 1. Inventory all declared bodyless external symbols.
    for f in &module.functions {
        if !f.is_proto {
            facts.total_defined_functions += 1;
            continue;
        }
        if !f.blocks.is_empty() {
            continue;
        }
        let name = f.name.as_deref().unwrap_or("");
        if name.starts_with("dx.op.") {
            continue;
        }
        if console_global_store_kind(name).is_some()
            || console_global_load_kind(name).is_some()
            || crate::dxil_console_alu::console_alu_kind(name).is_some()
            || crate::dxil_console_mem::console_mem_kind(name).is_some()
            || crate::dxil_ops::llvm_intrinsic_kind(name).is_some()
        {
            continue;
        }
        let sym = if name.is_empty() {
            "<unnamed>".to_string()
        } else {
            name.to_string()
        };
        facts.declared_external_symbols.push(sym.clone());
        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
            symbol: sym,
            kind: "external_bodyless",
        });
    }

    // Check entry function signature.
    if let Some(entry_fn) = module.entry_function() {
        if let Ok((ret_ty, params, vararg)) = llvm_function_type(module, entry_fn.ty_id) {
            if vararg {
                facts.module_issues.push("entry_varargs");
            }
            if !matches!(module.types.get(ret_ty), Some(LlvmType::Void)) {
                facts.module_issues.push("non_void_entry");
            }
            if !params.is_empty() {
                facts.module_issues.push("parameterized_entry");
            }
        }
    } else {
        facts.module_issues.push("missing_entry_function");
    }

    // Build adjacency list for call-graph cycle & reachability checks.
    let n_funcs = module.functions.len();
    let mut call_edges: Vec<Vec<usize>> = vec![Vec::new(); n_funcs];

    // 2. Audit every defined function without short-circuiting.
    for (func_idx, f) in module.functions.iter().enumerate() {
        if f.is_proto {
            continue;
        }
        if desynced_funcs.contains(&func_idx) {
            facts.desynced_functions.push(func_idx);
            continue;
        }
        if let Ok((_, _, vararg)) = llvm_function_type(module, f.ty_id)
            && vararg
        {
            let sym = f.name.clone().unwrap_or_else(|| "<unnamed>".to_string());
            facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                symbol: sym.clone(),
                kind: "varargs",
            });
            facts.call_issues.push(DxilCallIssue {
                symbol: sym,
                kind: "varargs",
            });
        }

        let mut tainted_vals: HashSet<usize> = HashSet::new();
        let mut alloca_elem_tys: HashMap<usize, usize> = HashMap::new();
        let mut gep_targets: HashMap<usize, (usize, Vec<usize>)> = HashMap::new();
        for block in &f.blocks {
            for inst in block {
                match inst {
                    LlvmInst::AuditPlaceholder { res_id: Some(id) } => {
                        tainted_vals.insert(*id);
                    }
                    LlvmInst::Alloca { res_id, elem_ty } => {
                        alloca_elem_tys.insert(*res_id, *elem_ty);
                    }
                    LlvmInst::Gep {
                        res_id,
                        ptr,
                        indices,
                    } => {
                        if indices.len() >= 2 && get_const_i64(f, indices[0]) == Some(0) {
                            gep_targets.insert(*res_id, (*ptr, indices[1..].to_vec()));
                        } else if indices.len() == 1 && get_const_i64(f, indices[0]) == Some(0) {
                            gep_targets.insert(*res_id, (*ptr, Vec::new()));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate placeholder taint transitively through dependent SSA results.
        let mut taint_changed = true;
        while taint_changed {
            taint_changed = false;
            for block in &f.blocks {
                for inst in block {
                    let (res_id, is_tainted) = match inst {
                        LlvmInst::BinOp {
                            res_id, lhs, rhs, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(lhs) || tainted_vals.contains(rhs),
                        ),
                        LlvmInst::Cast { res_id, val, .. } => {
                            (Some(*res_id), tainted_vals.contains(val))
                        }
                        LlvmInst::Cmp {
                            res_id, lhs, rhs, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(lhs) || tainted_vals.contains(rhs),
                        ),
                        LlvmInst::Select {
                            res_id,
                            cond,
                            t_val,
                            f_val,
                            ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(cond)
                                || tainted_vals.contains(t_val)
                                || tainted_vals.contains(f_val),
                        ),
                        LlvmInst::ExtractVal { res_id, agg, .. } => {
                            (Some(*res_id), tainted_vals.contains(agg))
                        }
                        LlvmInst::InsertVal {
                            res_id, agg, val, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(agg) || tainted_vals.contains(val),
                        ),
                        LlvmInst::Gep {
                            res_id,
                            ptr,
                            indices,
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(ptr)
                                || indices.iter().any(|i| tainted_vals.contains(i)),
                        ),
                        LlvmInst::Load { res_id, ptr, .. } => {
                            (Some(*res_id), tainted_vals.contains(ptr))
                        }
                        LlvmInst::AtomicRmw {
                            res_id, ptr, val, ..
                        } => (
                            Some(*res_id),
                            tainted_vals.contains(ptr) || tainted_vals.contains(val),
                        ),
                        LlvmInst::Phi {
                            res_id, incoming, ..
                        } => (
                            Some(*res_id),
                            incoming.iter().any(|(v, _)| tainted_vals.contains(v)),
                        ),
                        LlvmInst::Call {
                            res_id,
                            callee,
                            args,
                            ..
                        } if *res_id != usize::MAX => (
                            Some(*res_id),
                            tainted_vals.contains(callee)
                                || args.iter().any(|a| tainted_vals.contains(a)),
                        ),
                        _ => (None, false),
                    };
                    if let Some(id) = res_id
                        && is_tainted
                        && tainted_vals.insert(id)
                    {
                        taint_changed = true;
                    }
                }
            }
        }

        let val_ty_if_clean = |vid: usize| -> Option<usize> {
            if tainted_vals.contains(&vid) {
                return None;
            }
            f.val_types.get(vid).copied()
        };

        let check_const_use = |vid: usize, facts: &mut DxilIrAuditFacts| {
            if let Some(c) = get_const(module, f, vid) {
                match c {
                    LlvmConst::Data(_) => {
                        facts.unsupported_insts.push(DxilInstIssue {
                            key: "const_data_materialization",
                        });
                    }
                    LlvmConst::CeGep { .. } => {
                        facts.unsupported_insts.push(DxilInstIssue {
                            key: "const_ce_gep_unsupported",
                        });
                    }
                    _ => {}
                }
            }
        };

        let mut has_unsupported_term_or_oob = false;

        for block in &f.blocks {
            for inst in block {
                match inst {
                    LlvmInst::AuditPlaceholder { .. } => {}
                    LlvmInst::BinOp {
                        ty,
                        lhs,
                        rhs,
                        opcode,
                        ..
                    } => {
                        if let (Some(lt), Some(rt)) = (val_ty_if_clean(*lhs), val_ty_if_clean(*rhs))
                        {
                            if !is_scalar_llvm_ty(lt)
                                || !is_scalar_llvm_ty(rt)
                                || !is_scalar_llvm_ty(*ty)
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "binop_non_scalar",
                                });
                            } else if is_i64_ty(lt) || is_i64_ty(rt) {
                                if is_i64_ty(lt) != is_i64_ty(rt) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_mixed_i64",
                                    });
                                } else if !matches!(*opcode, 0 | 1 | 2 | 7 | 8 | 9 | 10 | 11 | 12) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_unsupported_i64",
                                    });
                                }
                            } else if is_f32_ty(*ty) || is_f32_ty(lt) {
                                if !matches!(*opcode, 0 | 1 | 2 | 4 | 6) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "binop_unsupported_float",
                                    });
                                }
                            } else if *opcode > 12 {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "binop_unsupported_int",
                                });
                            }
                        }
                    }
                    LlvmInst::Cast {
                        ty, val, opcode, ..
                    } => {
                        if let Some(src_tid) = val_ty_if_clean(*val) {
                            let src_llvm = module.types.get(src_tid);
                            let dst_llvm = module.types.get(*ty);
                            let src_is_ptr = matches!(src_llvm, Some(LlvmType::Pointer(_)));
                            let dst_is_ptr = matches!(dst_llvm, Some(LlvmType::Pointer(_)));
                            let is_known_global_ptr = gep_targets.contains_key(val)
                                || module.global_var_metas.contains_key(val)
                                || module.global_vars.contains_key(val)
                                || matches!(
                                    get_const(module, f, *val),
                                    Some(LlvmConst::CeGep { .. })
                                );

                            if *opcode == 12 {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_addrspacecast",
                                });
                            } else if *opcode == 9 && (src_is_ptr || is_known_global_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_ptrtoint",
                                });
                            } else if *opcode == 10 && (src_is_ptr || dst_is_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_inttoptr",
                                });
                            } else if *opcode == 11 && (src_is_ptr || dst_is_ptr) {
                                let ok = match (src_llvm, dst_llvm) {
                                    (Some(LlvmType::Pointer(si)), Some(LlvmType::Pointer(di))) => {
                                        match (module.types.get(*si), module.types.get(*di)) {
                                            (
                                                Some(LlvmType::Float | LlvmType::Integer(32)),
                                                Some(LlvmType::Float | LlvmType::Integer(32)),
                                            ) => true,
                                            (
                                                Some(LlvmType::Array(se, sn)),
                                                Some(LlvmType::Array(de, dn)),
                                            ) => {
                                                sn == dn
                                                    && matches!(
                                                        module.types.get(*se),
                                                        Some(
                                                            LlvmType::Float | LlvmType::Integer(32)
                                                        )
                                                    )
                                                    && matches!(
                                                        module.types.get(*de),
                                                        Some(
                                                            LlvmType::Float | LlvmType::Integer(32)
                                                        )
                                                    )
                                            }
                                            _ => false,
                                        }
                                    }
                                    _ => false,
                                };
                                if !ok {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cast_unsupported_ptr_bitcast",
                                    });
                                }
                            } else if !is_scalar_llvm_ty(src_tid) || !is_scalar_llvm_ty(*ty) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_non_scalar",
                                });
                            } else if is_i64_ty(src_tid) || is_i64_ty(*ty) {
                                let ok_i64 =
                                    matches!(
                                        (*opcode, src_llvm, dst_llvm),
                                        (
                                            1,
                                            Some(LlvmType::Integer(1)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            1,
                                            Some(LlvmType::Integer(32)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            2,
                                            Some(LlvmType::Integer(1)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            2,
                                            Some(LlvmType::Integer(32)),
                                            Some(LlvmType::Integer(64))
                                        ) | (
                                            0,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(32))
                                        ) | (
                                            0,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(1))
                                        ) | (
                                            11,
                                            Some(LlvmType::Integer(64)),
                                            Some(LlvmType::Integer(64))
                                        )
                                    );
                                if !ok_i64 {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cast_unsupported_i64",
                                    });
                                }
                            } else if !matches!(*opcode, 0..=8 | 11) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cast_unsupported_opcode",
                                });
                            }
                        }
                    }
                    LlvmInst::Cmp { lhs, rhs, pred, .. } => {
                        if let (Some(lt), Some(rt)) = (val_ty_if_clean(*lhs), val_ty_if_clean(*rhs))
                        {
                            if !is_scalar_llvm_ty(lt) || !is_scalar_llvm_ty(rt) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cmp_non_scalar",
                                });
                            } else if is_i64_ty(lt) || is_i64_ty(rt) {
                                if is_i64_ty(lt) != is_i64_ty(rt) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cmp_mixed_i64",
                                    });
                                } else if !matches!(*pred, 32..=41) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "cmp_unsupported_i64_pred",
                                    });
                                }
                            } else if !matches!(*pred, 1..=6 | 9..=14 | 32..=41) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "cmp_unsupported_pred",
                                });
                            }
                        }
                    }
                    LlvmInst::Select {
                        ty,
                        cond,
                        t_val,
                        f_val,
                        ..
                    } => {
                        if let (Some(ct), Some(tt), Some(ft)) = (
                            val_ty_if_clean(*cond),
                            val_ty_if_clean(*t_val),
                            val_ty_if_clean(*f_val),
                        ) && (!is_scalar_llvm_ty(ct)
                            || !is_scalar_llvm_ty(tt)
                            || !is_scalar_llvm_ty(ft)
                            || !is_scalar_llvm_ty(*ty))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "select_non_scalar",
                            });
                        }
                    }
                    LlvmInst::Phi { ty, .. } => {
                        if !is_scalar_llvm_ty(*ty) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "phi_non_scalar",
                            });
                        }
                    }
                    LlvmInst::InsertVal { val, .. } => {
                        if let Some(vt) = val_ty_if_clean(*val)
                            && matches!(module.types.get(vt), Some(LlvmType::Pointer(_)))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "insertval_pointer_elem",
                            });
                        }
                    }
                    LlvmInst::Gep { ptr, indices, .. } => {
                        if let Some(pt) = val_ty_if_clean(*ptr) {
                            let array_depth = match module.types.get(pt) {
                                Some(LlvmType::Pointer(inner)) => {
                                    count_llvm_array_depth(&module.types, *inner)
                                }
                                _ => 0,
                            };
                            let is_array_ptr = array_depth > 0;
                            if is_array_ptr {
                                let root_ptr = resolve_gep_chain(module, f, &gep_targets, *ptr)
                                    .map(|(r, _)| r)
                                    .unwrap_or(*ptr);
                                let is_priv_root = module
                                    .global_var_metas
                                    .get(&root_ptr)
                                    .is_some_and(|m| m.addrspace == 0);
                                let max_indices = if is_priv_root { 1 + array_depth } else { 2 };
                                if indices.len() < 2 || indices.len() > max_indices {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_non_2_index_array",
                                    });
                                } else if get_const_i64(f, indices[0]).is_some_and(|v| v != 0) {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_nonzero_base_index",
                                    });
                                }
                            } else if !(indices.len() == 1
                                && get_const_i64(f, indices[0]) == Some(0))
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "gep_unsupported_scalar_ptr",
                                });
                            }
                            for &idx_vid in indices {
                                if let Some(it) = val_ty_if_clean(idx_vid)
                                    && !is_i32_ty(it)
                                    && !is_i1_ty(it)
                                    && !matches!(
                                        module.types.get(it),
                                        Some(LlvmType::Integer(w)) if *w == 32
                                    )
                                {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "gep_unsupported_index_type",
                                    });
                                }
                            }
                        }
                    }
                    LlvmInst::Load { ty, ptr, .. } => {
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        let alloca_elem_ty = alloca_elem_tys.get(&root_ptr).copied();
                        let is_alloca_ptr = alloca_elem_ty.is_some();
                        let gv_meta = module.global_var_metas.get(&root_ptr).copied();
                        let is_tgsm_ptr = gv_meta.is_some_and(|m| m.addrspace == 3);
                        let is_priv_ptr = gv_meta.is_some_and(|m| m.addrspace == 0);
                        let is_un_geped_alloca_arr = alloca_elem_ty.is_some_and(|et| {
                            matches!(module.types.get(et), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let is_un_geped_tgsm_arr = gv_meta.is_some_and(|m| {
                            m.addrspace == 3
                                && matches!(module.types.get(m.ty_id), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let priv_unwrap = gv_meta
                            .filter(|m| m.addrspace == 0)
                            .and_then(|m| unwrap_private_global_type(&module.types, m.ty_id));
                        let is_bad_priv_depth = priv_unwrap
                            .as_ref()
                            .is_some_and(|(_, _, dims)| idx_count != dims.len());
                        let is_agg_ty = matches!(
                            module.types.get(*ty),
                            Some(LlvmType::Array(_, _) | LlvmType::Struct(_) | LlvmType::Vector(_))
                        );
                        if is_i64_ty(*ty) && !tainted_vals.contains(&root_ptr) {
                            let ok_i64 = (is_alloca_ptr && !is_un_geped_alloca_arr)
                                || (is_tgsm_ptr && !is_un_geped_tgsm_arr && idx_count <= 1)
                                || (is_priv_ptr && priv_unwrap.is_some() && !is_bad_priv_depth);
                            if !ok_i64 {
                                facts
                                    .unsupported_insts
                                    .push(DxilInstIssue { key: "load_i64" });
                            }
                        }
                        if is_alloca_ptr && (is_agg_ty || is_un_geped_alloca_arr) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_aggregate_from_alloca",
                            });
                        } else if is_priv_ptr {
                            if private_global_scalar_ty(&module.types, *ty).is_none()
                                || priv_unwrap.is_none()
                                || is_bad_priv_depth
                            {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "load_unsupported_type",
                                });
                            }
                        } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_unsupported_type",
                            });
                        } else if !is_f32_ty(*ty) && !is_i32_ty(*ty) && !is_i64_ty(*ty) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "load_unsupported_type",
                            });
                        }
                        if !tainted_vals.contains(&root_ptr) && !is_alloca_ptr {
                            if let Some(meta) = gv_meta {
                                if meta.addrspace == 3 {
                                    // TGSM load handled above.
                                } else if meta.addrspace == 0 {
                                    if meta.is_constant
                                        && !module.global_vars.contains_key(&root_ptr)
                                    {
                                        facts.unsupported_insts.push(DxilInstIssue {
                                            key: "load_unsupported_addrspace",
                                        });
                                    }
                                } else {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "load_unsupported_addrspace",
                                    });
                                }
                            } else if !module.global_vars.contains_key(&root_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "load_unsupported_pointer",
                                });
                            }
                        }
                    }
                    LlvmInst::Store { ptr, val } => {
                        check_const_use(*val, &mut facts);
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        let alloca_elem_ty = alloca_elem_tys.get(&root_ptr).copied();
                        let is_alloca_ptr = alloca_elem_ty.is_some();
                        let gv_meta = module.global_var_metas.get(&root_ptr).copied();
                        let is_tgsm_ptr = gv_meta.is_some_and(|m| m.addrspace == 3);
                        let is_priv_ptr = gv_meta.is_some_and(|m| m.addrspace == 0);
                        let is_un_geped_alloca_arr = alloca_elem_ty.is_some_and(|et| {
                            matches!(module.types.get(et), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let is_un_geped_tgsm_arr = gv_meta.is_some_and(|m| {
                            m.addrspace == 3
                                && matches!(module.types.get(m.ty_id), Some(LlvmType::Array(_, _)))
                                && idx_count == 0
                        });
                        let priv_unwrap = gv_meta
                            .filter(|m| m.addrspace == 0)
                            .and_then(|m| unwrap_private_global_type(&module.types, m.ty_id));
                        let is_bad_priv_depth = priv_unwrap
                            .as_ref()
                            .is_some_and(|(_, _, dims)| idx_count != dims.len());
                        if let Some(vt) = val_ty_if_clean(*val) {
                            let is_agg_ty = matches!(
                                module.types.get(vt),
                                Some(
                                    LlvmType::Array(_, _)
                                        | LlvmType::Struct(_)
                                        | LlvmType::Vector(_)
                                )
                            );
                            if is_i64_ty(vt) && !tainted_vals.contains(&root_ptr) {
                                let ok_i64 = (is_alloca_ptr && !is_un_geped_alloca_arr)
                                    || (is_tgsm_ptr && !is_un_geped_tgsm_arr && idx_count <= 1)
                                    || (is_priv_ptr && priv_unwrap.is_some() && !is_bad_priv_depth);
                                if !ok_i64 {
                                    facts
                                        .unsupported_insts
                                        .push(DxilInstIssue { key: "store_i64" });
                                }
                            }
                            if is_alloca_ptr && (is_agg_ty || is_un_geped_alloca_arr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_aggregate_to_alloca",
                                });
                            } else if is_priv_ptr {
                                if private_global_scalar_ty(&module.types, vt).is_none()
                                    || priv_unwrap.is_none()
                                    || is_bad_priv_depth
                                {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "store_unsupported_type",
                                    });
                                }
                            } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_unsupported_type",
                                });
                            } else if !is_f32_ty(vt) && !is_i32_ty(vt) && !is_i64_ty(vt) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_unsupported_type",
                                });
                            }
                        } else if is_alloca_ptr && is_un_geped_alloca_arr {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_aggregate_to_alloca",
                            });
                        } else if is_priv_ptr && (priv_unwrap.is_none() || is_bad_priv_depth) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_unsupported_type",
                            });
                        } else if is_tgsm_ptr && (is_un_geped_tgsm_arr || idx_count > 1) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "store_unsupported_type",
                            });
                        }
                        if !tainted_vals.contains(&root_ptr) && !is_alloca_ptr {
                            if let Some(meta) = gv_meta {
                                if meta.addrspace == 3 {
                                    // TGSM store allowed.
                                } else if meta.addrspace == 0 {
                                    if meta.is_constant {
                                        facts.unsupported_insts.push(DxilInstIssue {
                                            key: "store_readonly_private_global",
                                        });
                                    }
                                } else {
                                    facts.unsupported_insts.push(DxilInstIssue {
                                        key: "store_non_tgsm_global",
                                    });
                                }
                            } else if module.global_vars.contains_key(&root_ptr) {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_readonly_private_global",
                                });
                            } else {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "store_non_tgsm_global",
                                });
                            }
                        }
                    }
                    LlvmInst::AtomicRmw {
                        ty,
                        ptr,
                        val,
                        op_code,
                        ordering,
                        ..
                    } => {
                        if *op_code > 10 {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_unsupported_op",
                            });
                        }
                        if !is_i32_ty(*ty) || val_ty_if_clean(*val).is_some_and(|vt| !is_i32_ty(vt))
                        {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_unsupported_type",
                            });
                        }
                        if !matches!(*ordering, 2..=6) {
                            facts.unsupported_insts.push(DxilInstIssue {
                                key: "atomicrmw_bad_ordering",
                            });
                        }
                        let resolved = resolve_gep_chain(module, f, &gep_targets, *ptr);
                        let root_ptr = resolved.as_ref().map_or(*ptr, |(r, _)| *r);
                        let idx_count = resolved.as_ref().map_or(0, |(_, idxs)| idxs.len());
                        if !tainted_vals.contains(&root_ptr) {
                            let is_tgsm = module
                                .global_var_metas
                                .get(&root_ptr)
                                .is_some_and(|m| m.addrspace == 3)
                                && idx_count <= 1;
                            let is_psb_ptr = val_ty_if_clean(*ptr).is_some_and(is_i64_ty);
                            if !is_tgsm && !is_psb_ptr {
                                facts.unsupported_insts.push(DxilInstIssue {
                                    key: "atomicrmw_unsupported_pointer",
                                });
                            }
                        }
                    }
                    LlvmInst::Call {
                        res_id,
                        ty,
                        callee,
                        args,
                        fnty,
                    } => {
                        for &a in args {
                            if !tainted_vals.contains(&a) {
                                check_const_use(a, &mut facts);
                            }
                        }
                        if tainted_vals.contains(callee) {
                            continue;
                        }
                        match classify_callee(module, f, *callee) {
                            Ok(CalleeClass::Intrinsic) => {
                                let cname = module.function_name(*callee).unwrap_or("");
                                let Some(dxop) = args.first().and_then(|&a| get_const_u32(f, a))
                                else {
                                    facts.unsupported_dxops.push(DxilOpcodeHit {
                                        opcode: u32::MAX,
                                        dynamic_or_missing: true,
                                        callee_name: (!cname.is_empty()).then(|| cname.to_string()),
                                    });
                                    continue;
                                };
                                if !is_supported_dxop(dxop) {
                                    facts.unsupported_dxops.push(DxilOpcodeHit {
                                        opcode: dxop,
                                        dynamic_or_missing: false,
                                        callee_name: (!cname.is_empty()).then(|| cname.to_string()),
                                    });
                                    continue;
                                }
                                // Check sub-constraints for supported DXOPs.
                                match dxop {
                                    DXOP_CREATE_HANDLE_FROM_HEAP => {
                                        let is_sampler = args
                                            .get(2)
                                            .and_then(|&a| get_const_u32(f, a))
                                            .unwrap_or(0)
                                            != 0;
                                        if is_sampler {
                                            facts.uses_sampler_heap = true;
                                        } else {
                                            facts.uses_resource_heap = true;
                                        }
                                    }
                                    DXOP_CREATE_HANDLE_FROM_BINDING => {
                                        let is_const = args
                                            .get(2)
                                            .and_then(|&a| get_const_u32(f, a))
                                            .is_some();
                                        if !is_const {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "dynamic_index",
                                            });
                                        }
                                    }
                                    DXOP_CREATE_HANDLE_FOR_LIB => {
                                        if let Some(&h_vid) = args.get(1)
                                            && (module.global_vars.contains_key(&h_vid)
                                                || module.global_var_metas.contains_key(&h_vid))
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "lib_global_handle",
                                            });
                                        }
                                    }
                                    DXOP_WAVE_ACTIVE_OP => {
                                        let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                        let val_i64 = args.get(1).is_some_and(|&a| {
                                            val_ty_if_clean(a).is_some_and(is_i64_ty)
                                        });
                                        let op_kind_opt =
                                            args.get(2).and_then(|&a| get_const_u32(f, a));
                                        if let Some(op_kind) = op_kind_opt
                                            && op_kind > 3
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "op_kind_gt_3",
                                            });
                                        } else if (ret_i64 || val_i64) && op_kind_opt.is_none() {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "non_const_op_kind",
                                            });
                                        }
                                        if (ret_i64 || val_i64)
                                            && let Some(sop_kind) =
                                                args.get(3).and_then(|&a| get_const_u32(f, a))
                                            && sop_kind > 1
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "sop_kind_gt_1",
                                            });
                                        }
                                    }
                                    DXOP_WAVE_ACTIVE_BIT => {
                                        let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                        let val_i64 = args.get(1).is_some_and(|&a| {
                                            val_ty_if_clean(a).is_some_and(is_i64_ty)
                                        });
                                        let op_kind_opt =
                                            args.get(2).and_then(|&a| get_const_u32(f, a));
                                        if let Some(op_kind) = op_kind_opt
                                            && op_kind > 2
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "op_kind_gt_2",
                                            });
                                        } else if (ret_i64 || val_i64) && op_kind_opt.is_none() {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "non_const_op_kind",
                                            });
                                        }
                                    }
                                    DXOP_ATOMIC_BIN_OP => {
                                        if let Some(bin_op) =
                                            args.get(2).and_then(|&a| get_const_u32(f, a))
                                            && bin_op > 8
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "bin_op_gt_8",
                                            });
                                        }
                                    }
                                    DXOP_RAW_BUFFER_LOAD => {
                                        let get_const_align = |a: usize| -> Option<Option<u32>> {
                                            match get_const(module, f, a) {
                                                Some(LlvmConst::Undef(_))
                                                | Some(LlvmConst::Null(_)) => Some(None),
                                                Some(LlvmConst::Int(_, v)) => {
                                                    Some(u32::try_from(*v).ok())
                                                }
                                                _ => None,
                                            }
                                        };
                                        let is_undef_or_null = |a: usize| -> bool {
                                            matches!(
                                                get_const(module, f, a),
                                                Some(LlvmConst::Undef(_))
                                                    | Some(LlvmConst::Null(_))
                                            )
                                        };
                                        if let Some(detail) =
                                            crate::dxil_console_mem::audit_raw_buffer_variant(
                                                false,
                                                cname,
                                                args,
                                                |a| get_const_u32(f, a),
                                                get_const_align,
                                                is_undef_or_null,
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                    DXOP_BUFFER_LOAD => {
                                        if cname.ends_with(".i64")
                                            || cname.ends_with(".f64")
                                            || cname.ends_with(".i16")
                                            || cname.ends_with(".f16")
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail: "unsupported_elem_type",
                                            });
                                        }
                                    }
                                    DXOP_RAW_BUFFER_STORE => {
                                        let get_const_align = |a: usize| -> Option<Option<u32>> {
                                            match get_const(module, f, a) {
                                                Some(LlvmConst::Undef(_))
                                                | Some(LlvmConst::Null(_)) => Some(None),
                                                Some(LlvmConst::Int(_, v)) => {
                                                    Some(u32::try_from(*v).ok())
                                                }
                                                _ => None,
                                            }
                                        };
                                        let is_undef_or_null = |a: usize| -> bool {
                                            matches!(
                                                get_const(module, f, a),
                                                Some(LlvmConst::Undef(_))
                                                    | Some(LlvmConst::Null(_))
                                            )
                                        };
                                        if let Some(detail) =
                                            crate::dxil_console_mem::audit_raw_buffer_variant(
                                                true,
                                                cname,
                                                args,
                                                |a| get_const_u32(f, a),
                                                get_const_align,
                                                is_undef_or_null,
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                    DXOP_CBUFFER_LOAD_LEGACY
                                        if !cname.is_empty()
                                            && !(cname.ends_with(".f32")
                                                || cname.ends_with(".i32")
                                                || cname.ends_with(".u32")
                                                || cname.ends_with(".i64")) =>
                                    {
                                        facts.unsupported_dxop_variants.push(DxilVariantHit {
                                            opcode: dxop,
                                            detail: "unsupported_elem_type",
                                        });
                                    }
                                    _ => {
                                        if let Some(detail) =
                                            crate::dxil_ops::audit_std_dxop_variant(
                                                dxop,
                                                args,
                                                |a| get_const_u32(f, a),
                                            )
                                        {
                                            facts.unsupported_dxop_variants.push(DxilVariantHit {
                                                opcode: dxop,
                                                detail,
                                            });
                                        }
                                    }
                                }
                                // Reject i64 scalar operands/results on dx.ops that do not support them.
                                let allows_i64_sig = matches!(
                                    dxop,
                                    DXOP_RAW_BUFFER_LOAD
                                        | DXOP_BUFFER_LOAD
                                        | DXOP_RAW_BUFFER_STORE
                                        | DXOP_BUFFER_STORE
                                        | DXOP_CBUFFER_LOAD_LEGACY
                                        | DXOP_CREATE_HANDLE
                                        | DXOP_CREATE_HANDLE_FROM_BINDING
                                        | DXOP_CREATE_HANDLE_FROM_HEAP
                                        | DXOP_CREATE_HANDLE_FOR_LIB
                                        | DXOP_ANNOTATE_HANDLE
                                        | DXOP_THREAD_ID
                                        | DXOP_GROUP_ID
                                        | DXOP_THREAD_ID_IN_GROUP
                                        | DXOP_WAVE_GET_LANE_INDEX
                                        | DXOP_WAVE_GET_LANE_COUNT
                                        | DXOP_BARRIER
                                );
                                if !allows_i64_sig {
                                    let ret_i64 = *res_id != usize::MAX && is_i64_ty(*ty);
                                    let arg1_i64 = args.get(1).is_some_and(|&a| {
                                        val_ty_if_clean(a).is_some_and(is_i64_ty)
                                    });
                                    let arg2_i64 = args.get(2).is_some_and(|&a| {
                                        val_ty_if_clean(a).is_some_and(is_i64_ty)
                                    });
                                    let extra_arg_i64 = |start: usize| -> bool {
                                        args.iter()
                                            .skip(start)
                                            .any(|&a| val_ty_if_clean(a).is_some_and(is_i64_ty))
                                    };
                                    let i64_sig_ok = match dxop {
                                        crate::dxil_ops::DXOP_FIRSTBIT_HI => {
                                            !ret_i64 && !extra_arg_i64(2)
                                        }
                                        DXOP_IMAX | DXOP_IMIN | DXOP_UMAX | DXOP_UMIN => {
                                            ((ret_i64 && arg1_i64 && arg2_i64)
                                                || (!ret_i64 && !arg1_i64 && !arg2_i64))
                                                && !extra_arg_i64(3)
                                        }
                                        DXOP_WAVE_ACTIVE_OP | DXOP_WAVE_ACTIVE_BIT => {
                                            (ret_i64 == arg1_i64) && !extra_arg_i64(2)
                                        }
                                        _ => !ret_i64 && !extra_arg_i64(1),
                                    };
                                    if !i64_sig_ok {
                                        facts.unsupported_dxop_variants.push(DxilVariantHit {
                                            opcode: dxop,
                                            detail: "i64_operand_or_result",
                                        });
                                    }
                                }
                            }
                            Ok(CalleeClass::LlvmIntrinsic(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = crate::dxil_ops::validate_llvm_intrinsic_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleGlobalStore(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = validate_console_global_store_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleGlobalLoad(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) = validate_console_global_load_call(
                                        module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::ConsoleAlu(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                {
                                    let sym = symbol_for_val(*callee);
                                    if let Err(e) =
                                        crate::dxil_console_alu::validate_console_alu_call(
                                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                        )
                                    {
                                        let issue_kind = match e {
                                            ShaderBridgeError::UnsupportedDxil(m)
                                                if m.contains("varargs") =>
                                            {
                                                "varargs"
                                            }
                                            _ => "bad_signature",
                                        };
                                        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                            symbol: sym.clone(),
                                            kind: issue_kind,
                                        });
                                        facts.call_issues.push(DxilCallIssue {
                                            symbol: sym,
                                            kind: issue_kind,
                                        });
                                    } else if let Some(issue_kind) =
                                        crate::dxil_console_alu::audit_console_alu_variant(
                                            kind,
                                            args,
                                            |a| get_const_u32(f, a),
                                        )
                                    {
                                        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                            symbol: sym.clone(),
                                            kind: issue_kind,
                                        });
                                        facts.call_issues.push(DxilCallIssue {
                                            symbol: sym,
                                            kind: issue_kind,
                                        });
                                    }
                                }
                            }
                            Ok(CalleeClass::ConsoleMem(kind)) => {
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Some(cidx) = module.function_index(*callee)
                                    && let Err(e) =
                                        crate::dxil_console_mem::validate_console_mem_call(
                                            module, f, *res_id, *ty, *fnty, args, cidx, kind,
                                        )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "bad_signature",
                                    };
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Ok(CalleeClass::Helper(hidx)) => {
                                call_edges[func_idx].push(hidx);
                                let has_tainted_arg = args.iter().any(|a| tainted_vals.contains(a));
                                if !has_tainted_arg
                                    && let Err(e) = validate_helper_call(
                                        module, f, *res_id, *ty, *fnty, args, hidx,
                                    )
                                {
                                    let sym = symbol_for_val(*callee);
                                    let issue_kind = match e {
                                        ShaderBridgeError::UnsupportedDxil(m)
                                            if m.contains("varargs") =>
                                        {
                                            "varargs"
                                        }
                                        _ => "helper_sig",
                                    };
                                    facts.call_issues.push(DxilCallIssue {
                                        symbol: sym.clone(),
                                        kind: issue_kind,
                                    });
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Err(ShaderBridgeError::UnsupportedDxil(msg)) => {
                                let sym = symbol_for_val(*callee);
                                let issue_kind = if msg.contains("aliased") {
                                    "aliased"
                                } else if msg.contains("indirect") {
                                    "indirect"
                                } else if msg.contains("defined dx.op")
                                    || msg.contains("defined console")
                                {
                                    "defined_intrinsic"
                                } else if msg.contains("without a body") {
                                    "external_bodyless"
                                } else {
                                    "bad_signature"
                                };
                                facts.call_issues.push(DxilCallIssue {
                                    symbol: sym.clone(),
                                    kind: issue_kind,
                                });
                                if issue_kind != "external_bodyless"
                                    || !facts.declared_external_symbols.contains(&sym)
                                {
                                    facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                                        symbol: sym,
                                        kind: issue_kind,
                                    });
                                }
                            }
                            Err(_) => {
                                let sym = symbol_for_val(*callee);
                                facts.call_issues.push(DxilCallIssue {
                                    symbol: sym,
                                    kind: "indirect",
                                });
                            }
                        }
                    }
                    LlvmInst::Switch {
                        default_bb, cases, ..
                    } => {
                        if *default_bb >= f.blocks.len()
                            || cases.iter().any(|&(_, bb)| bb >= f.blocks.len())
                        {
                            has_unsupported_term_or_oob = true;
                            facts.cfg_failures.push(DxilCfgIssue {
                                reason: "branch_target_oob",
                            });
                        }
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Switch) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "switch_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::IndirectBr) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "indirectbr_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Invoke) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "invoke_terminator",
                        });
                    }
                    LlvmInst::UnsupportedTerminator(AuditTermKind::Resume) => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "resume_terminator",
                        });
                    }
                    LlvmInst::Br { dest } => {
                        if *dest >= f.blocks.len() {
                            has_unsupported_term_or_oob = true;
                            facts.cfg_failures.push(DxilCfgIssue {
                                reason: "branch_target_oob",
                            });
                        }
                    }
                    LlvmInst::BrCond {
                        true_bb, false_bb, ..
                    } if *true_bb >= f.blocks.len() || *false_bb >= f.blocks.len() => {
                        has_unsupported_term_or_oob = true;
                        facts.cfg_failures.push(DxilCfgIssue {
                            reason: "branch_target_oob",
                        });
                    }
                    _ => {}
                }
            }
        }

        // 3. Per-function CFG normalization + CAS-aware analysis (skipped only if this function
        // had unsupported terminators or OOB branches).
        if !has_unsupported_term_or_oob && !f.blocks.is_empty() {
            let mut tmp_types = module.types.clone();
            let mut tmp_func = f.clone();
            let audit_res =
                crate::dxil_cfg::normalize_cfg(&mut tmp_types, &mut tmp_func).and_then(|meta| {
                    let block_has_cas: Vec<bool> = tmp_func
                        .blocks
                        .iter()
                        .map(|blk| {
                            crate::dxil_console_mem::block_may_emit_cas_loop(module, &tmp_func, blk)
                        })
                        .collect();
                    DxilCfg::analyze_with_meta_and_cas(&tmp_func.blocks, &meta, &block_has_cas)
                });
            if let Err(e) = audit_res {
                let reason = match e {
                    ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL") => {
                        "irreducible_cfg"
                    }
                    ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL") => {
                        "loop_without_structured_exit"
                    }
                    ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ) => "branch_without_structured_merge",
                    ShaderBridgeError::UnsupportedDxil(msg) if msg.contains("switch") => {
                        "switch_terminator"
                    }
                    ShaderBridgeError::Malformed("DXIL branch target out of bounds") => {
                        "branch_target_oob"
                    }
                    _ => "cfg_analyze_error",
                };
                facts.cfg_failures.push(DxilCfgIssue { reason });
            }
        }
    }

    // 4. Iterative DFS call-graph cycle & reachability check from entry (and catch cycles in all functions).
    if let Some(entry_val) = module.entry_val
        && let Some(entry_idx) = module.function_index(entry_val)
    {
        let mut state = vec![0u8; n_funcs];
        let mut reachable = 0usize;
        let mut saw_cycle = false;
        let mut stack: Vec<(usize, usize)> = vec![(entry_idx, 0)];
        state[entry_idx] = 1;
        reachable += 1;
        while let Some((u, next_i)) = stack.last_mut() {
            let u = *u;
            if *next_i < call_edges[u].len() {
                let v = call_edges[u][*next_i];
                *next_i += 1;
                if v >= n_funcs {
                    continue;
                }
                match state[v] {
                    0 => {
                        state[v] = 1;
                        reachable += 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        saw_cycle = true;
                    }
                    _ => {}
                }
            } else {
                state[u] = 2;
                stack.pop();
            }
        }
        facts.reachable_functions = reachable;
        if saw_cycle {
            let sym = module
                .functions
                .get(entry_idx)
                .and_then(|f| f.name.clone())
                .unwrap_or_else(|| "<entry>".to_string());
            facts.call_issues.push(DxilCallIssue {
                symbol: sym.clone(),
                kind: "recursion",
            });
            facts.unsupported_intrinsics.push(DxilIntrinsicHit {
                symbol: sym,
                kind: "recursion",
            });
        }
    }

    // Also run the strict inline_entry_calls budget check if no structural/recursive blockers already fired.
    if desynced_funcs.is_empty()
        && facts.call_issues.is_empty()
        && facts.cfg_failures.is_empty()
        && facts.module_issues.is_empty()
        && let Err(ShaderBridgeError::UnsupportedDxil(m)) = inline_entry_calls(module)
        && m.contains("inlining expansion limit")
    {
        facts.call_issues.push(DxilCallIssue {
            symbol: "<entry>".to_string(),
            kind: "inline_limit",
        });
        facts.unsupported_intrinsics.push(DxilIntrinsicHit {
            symbol: "<entry>".to_string(),
            kind: "inline_limit",
        });
    }

    facts
}
