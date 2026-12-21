//! LLVM 3.7 `switch` lowering (validation, disjoint cascade, and balanced BST dispatch).

use std::collections::{HashMap, HashSet};

use crate::dxil::{LlvmFunction, LlvmInst, LlvmType};
use crate::shader::ShaderBridgeError;

use super::graph::{DomInfo, build_succs, find_natural_loops, forward_reachable_stopping_at};
use super::ir_helpers::{
    alloc_block, alloc_int_const, alloc_val, dup_phi_pred, ensure_int_ty, replace_phi_pred,
};
use super::switch_fallthrough::emit_case_b_fallthrough;
use super::{ICMP_EQ, MAX_SWITCH_CASES};

/// Maximum number of disjoint switch targets lowered with a linear `BrCond`
/// cascade before switching to a balanced binary search tree over sorted literals.
const LINEAR_SWITCH_GROUP_LIMIT: usize = 8;

/// LLVM integer comparison predicate (`ICMP_ULT`).
const ICMP_ULT: u64 = 36;

/// LLVM binary operator opcodes (`And`, `Or`).
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;

fn int_width(types: &[LlvmType], ty: usize) -> Result<u32, ShaderBridgeError> {
    match types.get(ty) {
        Some(LlvmType::Integer(w)) if (1..=64).contains(w) => Ok(*w),
        Some(_) => Err(ShaderBridgeError::UnsupportedDxil(
            "non-integer switch condition type in DXIL",
        )),
        None => Err(ShaderBridgeError::Malformed(
            "DXIL switch condition type out of bounds",
        )),
    }
}

fn width_mask(width: u32) -> u64 {
    if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

pub(super) fn emit_masked_cond_if_needed(
    types: &[LlvmType],
    func: &mut LlvmFunction,
    bb: usize,
    cond: usize,
    cond_ty: usize,
    width: u32,
) -> usize {
    if (2..32).contains(&width) {
        let mask = width_mask(width);
        let mask_id = alloc_int_const(func, cond_ty, mask);
        let masked = alloc_val(func, cond_ty);
        func.blocks[bb].push(LlvmInst::BinOp {
            res_id: masked,
            ty: cond_ty,
            lhs: cond,
            rhs: mask_id,
            opcode: BINOP_AND,
        });
        let _ = types;
        masked
    } else {
        cond
    }
}

pub(super) fn emit_eq_any(
    func: &mut LlvmFunction,
    bb: usize,
    cmp_lhs: usize,
    cond_ty: usize,
    ty_i1: usize,
    lits: &[u64],
) -> usize {
    let mut acc: Option<usize> = None;
    for &lit in lits {
        let c_id = alloc_int_const(func, cond_ty, lit);
        let eq_id = alloc_val(func, ty_i1);
        func.blocks[bb].push(LlvmInst::Cmp {
            res_id: eq_id,
            lhs: cmp_lhs,
            rhs: c_id,
            pred: ICMP_EQ,
        });
        acc = Some(match acc {
            None => eq_id,
            Some(prev) => {
                let or_id = alloc_val(func, ty_i1);
                func.blocks[bb].push(LlvmInst::BinOp {
                    res_id: or_id,
                    ty: ty_i1,
                    lhs: prev,
                    rhs: eq_id,
                    opcode: BINOP_OR,
                });
                or_id
            }
        });
    }
    acc.expect("non-empty literal group")
}

/// Lower every `LlvmInst::Switch` in `func` to `Br` / `BrCond`.
pub(super) fn lower_switches(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
) -> Result<(), ShaderBridgeError> {
    loop {
        let switch_bb_opt = func
            .blocks
            .iter()
            .position(|b| matches!(b.last(), Some(LlvmInst::Switch { .. })));
        let Some(switch_bb) = switch_bb_opt else {
            return Ok(());
        };

        // Validate all switch terminators on the first pass (bounds, caps, duplicates).
        let succs = build_succs(&func.blocks)?;
        let dom = DomInfo::compute(&succs);

        let Some(LlvmInst::Switch {
            cond,
            cond_ty,
            default_bb,
            cases,
        }) = func.blocks[switch_bb].last().cloned()
        else {
            unreachable!();
        };

        let width = int_width(types, cond_ty)?;
        match func.val_types.get(cond).and_then(|&t| types.get(t)) {
            Some(LlvmType::Integer(cw)) if *cw == width => {}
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
        let mask = width_mask(width);
        if cases.len() > MAX_SWITCH_CASES {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "switch case count exceeds limit in DXIL",
            ));
        }
        let mut seen_lits = HashSet::with_capacity(cases.len());
        for &(lit, _) in &cases {
            if !seen_lits.insert(lit & mask) {
                return Err(ShaderBridgeError::Malformed(
                    "duplicate DXIL switch case literal",
                ));
            }
        }

        // Unreachable switches fold immediately to `Br default_bb` after validation.
        if !dom.reachable[switch_bb] {
            func.blocks[switch_bb].pop();
            func.blocks[switch_bb].push(LlvmInst::Br { dest: default_bb });
            continue;
        }

        let extra_empty = HashMap::new();
        match find_natural_loops(&succs, &dom, &extra_empty) {
            Ok(loops) => {
                let scope = loops.enclosing_loop[switch_bb].map(|h| &loops.loop_body[&h]);
                lower_single_switch(
                    types, func, switch_bb, cond, cond_ty, width, mask, default_bb, cases, &succs,
                    &dom, scope,
                )?;
            }
            Err(ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")) => {
                let groups = group_switch_cases(cases, default_bb, mask);
                lower_switch_plain_dispatch(
                    types, func, switch_bb, cond, cond_ty, width, default_bb, &groups,
                )?;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Deduplicate and group explicit switch cases by target block, masking literals
/// to `width` and dropping cases that target `default_bb`.
fn group_switch_cases(
    cases: Vec<(u64, usize)>,
    default_bb: usize,
    mask: u64,
) -> Vec<(usize, Vec<u64>)> {
    let mut group_idx: HashMap<usize, usize> = HashMap::new();
    let mut groups: Vec<(usize, Vec<u64>)> = Vec::new();
    for (raw_lit, bb) in cases {
        let lit = raw_lit & mask;
        if bb == default_bb {
            continue;
        }
        if let Some(&gi) = group_idx.get(&bb) {
            groups[gi].1.push(lit);
        } else {
            group_idx.insert(bb, groups.len());
            groups.push((bb, vec![lit]));
        }
    }
    groups
}

/// Lower a `switch` terminator directly to plain `Br` / `BrCond` dispatch
/// (all-default fold, `i1` direct branch, linear cascade, or balanced BST) with
/// exact `OpPhi` predecessor remapping and zero `find_natural_loops` or
/// acyclicity requirements.
///
/// Used when the enclosing CFG is irreducible or Case B detects cyclic
/// fallthrough so subsequent normalization passes can structure the resulting
/// plain branch CFG.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_switch_plain_dispatch(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    switch_bb: usize,
    cond: usize,
    cond_ty: usize,
    width: u32,
    default_bb: usize,
    groups: &[(usize, Vec<u64>)],
) -> Result<Vec<usize>, ShaderBridgeError> {
    if groups.is_empty() {
        func.blocks[switch_bb].pop();
        func.blocks[switch_bb].push(LlvmInst::Br { dest: default_bb });
        return Ok(Vec::new());
    }
    emit_case_a_disjoint(
        types, func, switch_bb, cond, cond_ty, width, default_bb, groups,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_single_switch(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    switch_bb: usize,
    cond: usize,
    cond_ty: usize,
    width: u32,
    mask: u64,
    default_bb: usize,
    cases: Vec<(u64, usize)>,
    succs: &[Vec<usize>],
    dom: &DomInfo,
    scope: Option<&HashSet<usize>>,
) -> Result<Vec<usize>, ShaderBridgeError> {
    // 1. Deduplicate and group cases by target block (dropping cases == default_bb).
    let groups = group_switch_cases(cases, default_bb, mask);

    // Degenerate switch: all cases target default_bb.
    if groups.is_empty() {
        return lower_switch_plain_dispatch(
            types, func, switch_bb, cond, cond_ty, width, default_bb, &groups,
        );
    }

    // 2. Detect fallthrough among non-default targets and default_bb.
    let non_default_targets: Vec<usize> = groups.iter().map(|&(bb, _)| bb).collect();
    let mut target_set: HashSet<usize> = non_default_targets.iter().copied().collect();
    target_set.insert(default_bb);

    let mut has_target_fallthrough = false;
    let mut reach_from: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &t in &target_set {
        let r = forward_reachable_stopping_at(t, switch_bb, succs, dom, &target_set, scope);
        reach_from.insert(t, r);
    }

    for &t in &non_default_targets {
        let r = &reach_from[&t];
        for &other in &non_default_targets {
            if other != t && r.contains(&other) {
                has_target_fallthrough = true;
                break;
            }
        }
        if has_target_fallthrough {
            break;
        }
    }

    // Check if `default_bb` is a fallthrough target (entered by some `T_i`, and either
    // reaches another `T_j` or some `T_j` reaches a block strictly after `default_bb`
    // without going through `default_bb`).
    let mut include_default = false;
    let any_reaches_default = non_default_targets
        .iter()
        .any(|&t| reach_from[&t].contains(&default_bb));
    if any_reaches_default {
        let def_reach_all = forward_reachable_stopping_at(
            default_bb,
            switch_bb,
            succs,
            dom,
            &HashSet::new(),
            scope,
        );
        if non_default_targets
            .iter()
            .any(|&t| def_reach_all.contains(&t))
        {
            include_default = true;
            has_target_fallthrough = true;
        } else if !def_reach_all.is_empty() {
            let mut stop_at_default = HashSet::new();
            stop_at_default.insert(default_bb);
            for &t in &non_default_targets {
                let r_no_def = forward_reachable_stopping_at(
                    t,
                    switch_bb,
                    succs,
                    dom,
                    &stop_at_default,
                    scope,
                );
                if r_no_def
                    .iter()
                    .any(|x| *x != default_bb && def_reach_all.contains(x))
                {
                    include_default = true;
                    has_target_fallthrough = true;
                    break;
                }
            }
        }
    }

    if !has_target_fallthrough {
        return emit_case_a_disjoint(
            types, func, switch_bb, cond, cond_ty, width, default_bb, &groups,
        );
    }

    emit_case_b_fallthrough(
        types,
        func,
        switch_bb,
        cond,
        cond_ty,
        width,
        default_bb,
        &groups,
        include_default,
        succs,
        dom,
        scope,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_case_a_disjoint(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    switch_bb: usize,
    cond: usize,
    cond_ty: usize,
    width: u32,
    default_bb: usize,
    groups: &[(usize, Vec<u64>)],
) -> Result<Vec<usize>, ShaderBridgeError> {
    func.blocks[switch_bb].pop();
    let cmp_lhs = emit_masked_cond_if_needed(types, func, switch_bb, cond, cond_ty, width);
    let ty_i1 = ensure_int_ty(types, 1);

    // Special-case `i1` selector: branch directly on `cond` without ICMP_EQ on Bool
    // (avoiding unsupported Bool -> U32 coercion in `emit_dxil_spirv`).
    if width == 1 {
        let mut true_dest = default_bb;
        let mut false_dest = default_bb;
        for (target, lits) in groups {
            for &lit in lits {
                if (lit & 1) != 0 {
                    true_dest = *target;
                } else {
                    false_dest = *target;
                }
            }
        }
        func.blocks[switch_bb].push(LlvmInst::BrCond {
            cond,
            true_bb: true_dest,
            false_bb: false_dest,
        });
        return Ok(Vec::new());
    }

    // For large switches with width >= 2, use a balanced BST over sorted literals (O(log N) depth).
    if groups.len() > LINEAR_SWITCH_GROUP_LIMIT && width >= 2 {
        let mut sorted: Vec<(u64, usize)> = Vec::new();
        for (target, lits) in groups {
            for &lit in lits {
                sorted.push((lit, *target));
            }
        }
        sorted.sort_by_key(|&(lit, _)| lit);
        let mut created = Vec::new();
        let mut pred_map: HashMap<usize, Vec<usize>> = HashMap::new();
        emit_bst_node(
            func,
            switch_bb,
            cmp_lhs,
            cond_ty,
            ty_i1,
            default_bb,
            &sorted,
            &mut created,
            &mut pred_map,
        );
        for (target, new_preds) in pred_map {
            dup_phi_pred(&mut func.blocks, target, switch_bb, &new_preds);
        }
        return Ok(created);
    }

    // Grouped linear BrCond cascade: one test block S_k per unique target T_k.
    let m = groups.len();
    let mut s_bbs = Vec::with_capacity(m);
    s_bbs.push(switch_bb);
    let mut created = Vec::with_capacity(m.saturating_sub(1));
    for _ in 1..m {
        let nb = alloc_block(func);
        s_bbs.push(nb);
        created.push(nb);
    }

    for k in 0..m {
        let cur_bb = s_bbs[k];
        let (target_bb, ref lits) = groups[k];
        let cond_match = emit_eq_any(func, cur_bb, cmp_lhs, cond_ty, ty_i1, lits);
        let false_bb = if k + 1 < m { s_bbs[k + 1] } else { default_bb };
        func.blocks[cur_bb].push(LlvmInst::BrCond {
            cond: cond_match,
            true_bb: target_bb,
            false_bb,
        });
        replace_phi_pred(&mut func.blocks, target_bb, switch_bb, cur_bb);
    }
    replace_phi_pred(&mut func.blocks, default_bb, switch_bb, s_bbs[m - 1]);
    Ok(created)
}

#[allow(clippy::too_many_arguments)]
fn emit_bst_node(
    func: &mut LlvmFunction,
    cur_bb: usize,
    cmp_lhs: usize,
    cond_ty: usize,
    ty_i1: usize,
    default_bb: usize,
    sorted: &[(u64, usize)],
    created: &mut Vec<usize>,
    pred_map: &mut HashMap<usize, Vec<usize>>,
) {
    if sorted.is_empty() {
        func.blocks[cur_bb].push(LlvmInst::Br { dest: default_bb });
        pred_map.entry(default_bb).or_default().push(cur_bb);
        return;
    }
    if sorted.len() == 1 {
        let (lit, target) = sorted[0];
        let c_id = alloc_int_const(func, cond_ty, lit);
        let eq_id = alloc_val(func, ty_i1);
        func.blocks[cur_bb].push(LlvmInst::Cmp {
            res_id: eq_id,
            lhs: cmp_lhs,
            rhs: c_id,
            pred: ICMP_EQ,
        });
        func.blocks[cur_bb].push(LlvmInst::BrCond {
            cond: eq_id,
            true_bb: target,
            false_bb: default_bb,
        });
        pred_map.entry(target).or_default().push(cur_bb);
        pred_map.entry(default_bb).or_default().push(cur_bb);
        return;
    }
    let mid = sorted.len() / 2;
    let pivot = sorted[mid].0;
    let left_bb = alloc_block(func);
    let right_bb = alloc_block(func);
    created.push(left_bb);
    created.push(right_bb);
    let p_id = alloc_int_const(func, cond_ty, pivot);
    let lt_id = alloc_val(func, ty_i1);
    func.blocks[cur_bb].push(LlvmInst::Cmp {
        res_id: lt_id,
        lhs: cmp_lhs,
        rhs: p_id,
        pred: ICMP_ULT,
    });
    func.blocks[cur_bb].push(LlvmInst::BrCond {
        cond: lt_id,
        true_bb: left_bb,
        false_bb: right_bb,
    });
    emit_bst_node(
        func,
        left_bb,
        cmp_lhs,
        cond_ty,
        ty_i1,
        default_bb,
        &sorted[..mid],
        created,
        pred_map,
    );
    emit_bst_node(
        func,
        right_bb,
        cmp_lhs,
        cond_ty,
        ty_i1,
        default_bb,
        &sorted[mid..],
        created,
        pred_map,
    );
}
