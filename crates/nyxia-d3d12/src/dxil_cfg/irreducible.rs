//! Irreducible multi-entry SCC normalization via iterative Tarjan decomposition.

use std::collections::{HashMap, HashSet};

use crate::dxil::{
    LlvmFunction, LlvmInst, LlvmType, instruction_result_id, substitute_value_in_inst,
};
use crate::shader::ShaderBridgeError;

use super::graph::{DomInfo, build_succs};
use super::ir_helpers::{
    alloc_block, alloc_int_const, alloc_val, alloc_zero_const, ensure_int_ty,
    is_liftable_scalar_ty, redirect_term_edge,
};
use super::{ICMP_EQ, MAX_IRRED_BLOCKS, MAX_IRRED_ENTRIES, MAX_IRRED_ITERS};

/// Iterative Tarjan SCC decomposition restricted to `nodes`, returned in
/// deterministic order by smallest block index in each SCC.
fn tarjan_sccs(nodes: &HashSet<usize>, succs: &[Vec<usize>]) -> Vec<HashSet<usize>> {
    let mut sorted_nodes: Vec<usize> = nodes.iter().copied().collect();
    sorted_nodes.sort_unstable();

    let mut index_counter: usize = 0;
    let mut index: HashMap<usize, usize> = HashMap::with_capacity(nodes.len());
    let mut lowlink: HashMap<usize, usize> = HashMap::with_capacity(nodes.len());
    let mut on_stack: HashSet<usize> = HashSet::with_capacity(nodes.len());
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(nodes.len());
    let mut sccs: Vec<HashSet<usize>> = Vec::new();

    for start in sorted_nodes {
        if index.contains_key(&start) {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        index.insert(start, index_counter);
        lowlink.insert(start, index_counter);
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);

        while let Some((v, next_i)) = call_stack.last_mut() {
            let v = *v;
            let mut descended = false;
            while *next_i < succs[v].len() {
                let w = succs[v][*next_i];
                *next_i += 1;
                if !nodes.contains(&w) {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = index.entry(w) {
                    e.insert(index_counter);
                    lowlink.insert(w, index_counter);
                    index_counter += 1;
                    tarjan_stack.push(w);
                    on_stack.insert(w);
                    call_stack.push((w, 0));
                    descended = true;
                    break;
                } else if on_stack.contains(&w) {
                    let lv = lowlink[&v];
                    let iw = index[&w];
                    if iw < lv {
                        lowlink.insert(v, iw);
                    }
                }
            }
            if !descended {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    let lp = lowlink[&parent];
                    let lv = lowlink[&v];
                    if lv < lp {
                        lowlink.insert(parent, lv);
                    }
                }
                if lowlink[&v] == index[&v] {
                    let mut scc = HashSet::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        scc.insert(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(scc);
                }
            }
        }
    }

    sccs.sort_by_key(|s| s.iter().copied().min().unwrap_or(usize::MAX));
    sccs
}

/// Iteratively locate an irreducible multi-entry SCC within `nodes` using an
/// explicit heap worklist.
///
/// For each non-trivial SCC (`|C| >= 2`), compute its entry nodes against all
/// reachable predecessors (`dom.preds`). If `|E| >= 2`, return `(C, E)`.
/// Otherwise strip the unique entry header and push `C \ {h}` onto the worklist
/// to detect nested irreducible sub-SCCs inside reducible outer loops.
fn find_irreducible_scc(
    nodes: &HashSet<usize>,
    succs: &[Vec<usize>],
    dom: &DomInfo,
) -> Option<(HashSet<usize>, Vec<usize>)> {
    let mut worklist: Vec<HashSet<usize>> = vec![nodes.clone()];
    while let Some(cur_nodes) = worklist.pop() {
        let sccs = tarjan_sccs(&cur_nodes, succs);
        let mut nested: Vec<HashSet<usize>> = Vec::new();
        for scc in sccs {
            if scc.len() < 2 {
                continue;
            }
            let mut entries: Vec<usize> = scc
                .iter()
                .copied()
                .filter(|&b| b == 0 || dom.preds[b].iter().any(|p| !scc.contains(p)))
                .collect();
            entries.sort_by_key(|&b| (dom.rpo_pos[b], b));
            if entries.len() >= 2 {
                return Some((scc, entries));
            }
            if let Some(&unique_entry) = entries.first() {
                let mut inner = scc;
                inner.remove(&unique_entry);
                if inner.len() >= 2 {
                    nested.push(inner);
                }
            }
        }
        // Push in reverse so the first nested sub-SCC is popped first.
        worklist.extend(nested.into_iter().rev());
    }
    None
}

/// Rewrite one irreducible multi-entry SCC `(scc, entries)` into a reducible
/// single-entry controlled dispatch loop headed by a synthetic block `D`.
fn rewrite_irreducible_scc(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    dom: &DomInfo,
    scc: &HashSet<usize>,
    entries: &[usize],
) -> Result<(), ShaderBridgeError> {
    let m = entries.len();
    if m > MAX_IRRED_ENTRIES {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "irreducible control flow in DXIL",
        ));
    }

    let entry_code: HashMap<usize, usize> =
        entries.iter().enumerate().map(|(i, &e)| (e, i)).collect();

    // Fail closed before mutating if any `OpPhi` in an entry block is non-scalar.
    for &e_bb in entries {
        for inst in &func.blocks[e_bb] {
            let LlvmInst::Phi { ty, .. } = inst else {
                break;
            };
            if !is_liftable_scalar_ty(types, *ty) {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "irreducible control flow in DXIL",
                ));
            }
        }
    }

    // Collect every reachable predecessor `u` branching to any entry in `entries`.
    let mut pred_targets_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for &e_bb in entries {
        for &u in &dom.preds[e_bb] {
            if !dom.reachable[u] {
                continue;
            }
            let list = pred_targets_map.entry(u).or_default();
            if !list.contains(&e_bb) {
                list.push(e_bb);
            }
        }
    }
    let mut pred_targets: Vec<(usize, Vec<usize>)> = pred_targets_map.into_iter().collect();
    pred_targets.sort_by_key(|&(u, _)| (dom.rpo_pos[u], u));
    for (_, list) in &mut pred_targets {
        list.sort_by_key(|&e| entry_code[&e]);
    }

    let new_tramp_count: usize = pred_targets
        .iter()
        .filter(|(_, list)| list.len() >= 2)
        .map(|(_, list)| list.len())
        .sum();
    let new_dispatch_count = 1 + m.saturating_sub(2);
    if func.blocks.len() + new_tramp_count + new_dispatch_count > MAX_IRRED_BLOCKS {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "irreducible control flow in DXIL",
        ));
    }

    // Allocate synthetic dispatch loop header `D`.
    let d_bb = alloc_block(func);
    let mut d_preds: Vec<usize> = Vec::with_capacity(pred_targets.len() + new_tramp_count);
    let mut d_pred_code: HashMap<usize, usize> = HashMap::new();
    let mut edge_to_d_pred: HashMap<(usize, usize), usize> = HashMap::new();
    let mut d_pred_orig_u: HashMap<usize, usize> = HashMap::new();
    let mut tramp_set: HashSet<usize> = HashSet::new();

    for (u, targets) in pred_targets {
        if targets.len() == 1 {
            let e = targets[0];
            redirect_term_edge(&mut func.blocks[u], e, d_bb);
            d_preds.push(u);
            d_pred_code.insert(u, entry_code[&e]);
            edge_to_d_pred.insert((u, e), u);
            d_pred_orig_u.insert(u, u);
        } else {
            for e in targets {
                let tramp = alloc_block(func);
                func.blocks[tramp].push(LlvmInst::Br { dest: d_bb });
                redirect_term_edge(&mut func.blocks[u], e, tramp);
                tramp_set.insert(tramp);
                d_preds.push(tramp);
                d_pred_code.insert(tramp, entry_code[&e]);
                edge_to_d_pred.insert((u, e), tramp);
                d_pred_orig_u.insert(tramp, u);
            }
        }
    }

    // Build `entry_sel` OpPhi and dispatch cascade from `D` to `entries[0..m]`.
    let mut d_phis: Vec<LlvmInst> = Vec::new();
    let mut dispatch_bbs = vec![d_bb];
    let mut dispatch_pred_for: HashMap<usize, usize> = HashMap::new();

    if m == 2 {
        let ty_i1 = ensure_int_ty(types, 1);
        let c_true = alloc_int_const(func, ty_i1, 1);
        let c_false = alloc_int_const(func, ty_i1, 0);
        let sel_phi = alloc_val(func, ty_i1);
        let incoming = d_preds
            .iter()
            .map(|&dp| {
                (
                    if d_pred_code[&dp] == 0 {
                        c_true
                    } else {
                        c_false
                    },
                    dp,
                )
            })
            .collect();
        d_phis.push(LlvmInst::Phi {
            res_id: sel_phi,
            ty: ty_i1,
            incoming,
        });
        func.blocks[d_bb].push(LlvmInst::BrCond {
            cond: sel_phi,
            true_bb: entries[0],
            false_bb: entries[1],
        });
        dispatch_pred_for.insert(entries[0], d_bb);
        dispatch_pred_for.insert(entries[1], d_bb);
    } else {
        let ty_i32 = ensure_int_ty(types, 32);
        let ty_i1 = ensure_int_ty(types, 1);
        let code_consts: Vec<usize> = (0..m)
            .map(|i| alloc_int_const(func, ty_i32, i as u64))
            .collect();
        let sel_phi = alloc_val(func, ty_i32);
        let incoming = d_preds
            .iter()
            .map(|&dp| (code_consts[d_pred_code[&dp]], dp))
            .collect();
        d_phis.push(LlvmInst::Phi {
            res_id: sel_phi,
            ty: ty_i32,
            incoming,
        });
        let mut cur_bb = d_bb;
        for i in 0..m - 1 {
            let target = entries[i];
            let false_bb = if i + 2 == m {
                entries[m - 1]
            } else {
                let nb = alloc_block(func);
                dispatch_bbs.push(nb);
                nb
            };
            let eq_id = alloc_val(func, ty_i1);
            func.blocks[cur_bb].push(LlvmInst::Cmp {
                res_id: eq_id,
                lhs: sel_phi,
                rhs: code_consts[i],
                pred: ICMP_EQ,
            });
            func.blocks[cur_bb].push(LlvmInst::BrCond {
                cond: eq_id,
                true_bb: target,
                false_bb,
            });
            dispatch_pred_for.insert(target, cur_bb);
            if i + 2 == m {
                dispatch_pred_for.insert(false_bb, cur_bb);
            }
            cur_bb = false_bb;
        }
    }

    // Lift every `OpPhi` on every entry block `E_i` into `D`.
    for &e_bb in entries {
        let d_pred_for_e = dispatch_pred_for[&e_bb];
        let phi_count = func.blocks[e_bb]
            .iter()
            .take_while(|i| matches!(i, LlvmInst::Phi { .. }))
            .count();
        for pi in 0..phi_count {
            let (ty, orig_incoming) = match &func.blocks[e_bb][pi] {
                LlvmInst::Phi { ty, incoming, .. } => (*ty, incoming.clone()),
                _ => unreachable!(),
            };
            let mut matched_by_dp: HashMap<usize, usize> = HashMap::new();
            for (val, pred) in orig_incoming {
                if let Some(&dp) = edge_to_d_pred.get(&(pred, e_bb)) {
                    matched_by_dp.insert(dp, val);
                }
            }
            let d_phi_id = alloc_val(func, ty);
            let mut zero_opt: Option<usize> = None;
            let mut d_incoming = Vec::with_capacity(d_preds.len());
            for &dp in &d_preds {
                let v = if let Some(&mv) = matched_by_dp.get(&dp) {
                    mv
                } else {
                    *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
                };
                d_incoming.push((v, dp));
            }
            d_phis.push(LlvmInst::Phi {
                res_id: d_phi_id,
                ty,
                incoming: d_incoming,
            });
            if let LlvmInst::Phi { incoming, .. } = &mut func.blocks[e_bb][pi] {
                *incoming = vec![(d_phi_id, d_pred_for_e)];
            }
        }
    }

    // Post-rewrite dominance verification: if any SSA value defined inside `scc`
    // dominated a reachable use before the rewrite and no longer dominates it
    // after, lift it through an `OpPhi` in `D` (or fail closed if non-scalar).
    let succs_after = build_succs(&func.blocks)?;
    let dom_after = DomInfo::compute(&succs_after);
    let dispatch_set: HashSet<usize> = dispatch_bbs.iter().copied().collect();

    let mut candidates: HashMap<usize, (usize, usize)> = HashMap::new();
    for &bb in scc {
        for inst in &func.blocks[bb] {
            if let Some(res_id) = instruction_result_id(inst) {
                let ty = func.val_types.get(res_id).copied().unwrap_or(0);
                candidates.insert(res_id, (bb, ty));
            }
        }
    }

    if !candidates.is_empty() {
        let mut need_lift: Vec<usize> = Vec::new();
        let mut need_set: HashSet<usize> = HashSet::new();
        let check_use = |v: usize,
                         use_bb: usize,
                         candidates: &HashMap<usize, (usize, usize)>,
                         need_set: &mut HashSet<usize>,
                         need_lift: &mut Vec<usize>| {
            if let Some(&(def_bb, _)) = candidates.get(&v)
                && dom.reachable[use_bb]
                && dom.dominates(def_bb, use_bb)
                && !dom_after.dominates(def_bb, use_bb)
                && need_set.insert(v)
            {
                need_lift.push(v);
            }
        };
        for (bb, insts) in func.blocks.iter().enumerate() {
            if dispatch_set.contains(&bb) || tramp_set.contains(&bb) {
                continue;
            }
            for inst in insts {
                match inst {
                    LlvmInst::BinOp { lhs, rhs, .. } | LlvmInst::Cmp { lhs, rhs, .. } => {
                        check_use(*lhs, bb, &candidates, &mut need_set, &mut need_lift);
                        check_use(*rhs, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    LlvmInst::Cast { val, .. }
                    | LlvmInst::ExtractVal { agg: val, .. }
                    | LlvmInst::Load { ptr: val, .. }
                    | LlvmInst::BrCond { cond: val, .. }
                    | LlvmInst::Switch { cond: val, .. } => {
                        check_use(*val, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    LlvmInst::Select {
                        cond, t_val, f_val, ..
                    } => {
                        check_use(*cond, bb, &candidates, &mut need_set, &mut need_lift);
                        check_use(*t_val, bb, &candidates, &mut need_set, &mut need_lift);
                        check_use(*f_val, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    LlvmInst::InsertVal { agg, val, .. } => {
                        check_use(*agg, bb, &candidates, &mut need_set, &mut need_lift);
                        check_use(*val, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    LlvmInst::Gep { ptr, indices, .. } => {
                        check_use(*ptr, bb, &candidates, &mut need_set, &mut need_lift);
                        for &idx in indices {
                            check_use(idx, bb, &candidates, &mut need_set, &mut need_lift);
                        }
                    }
                    LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
                        check_use(*ptr, bb, &candidates, &mut need_set, &mut need_lift);
                        check_use(*val, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    LlvmInst::Call { callee, args, .. } => {
                        check_use(*callee, bb, &candidates, &mut need_set, &mut need_lift);
                        for &a in args {
                            check_use(a, bb, &candidates, &mut need_set, &mut need_lift);
                        }
                    }
                    LlvmInst::Phi { incoming, .. } => {
                        for &(v, pred) in incoming {
                            if pred < dom.reachable.len() && !dispatch_set.contains(&pred) {
                                check_use(v, pred, &candidates, &mut need_set, &mut need_lift);
                            }
                        }
                    }
                    LlvmInst::Ret(Some(v)) => {
                        check_use(*v, bb, &candidates, &mut need_set, &mut need_lift);
                    }
                    _ => {}
                }
            }
        }

        if !need_lift.is_empty() {
            let mut remaps = Vec::with_capacity(need_lift.len());
            for vid in need_lift {
                let (def_bb, ty) = candidates[&vid];
                if !is_liftable_scalar_ty(types, ty) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "irreducible control flow in DXIL",
                    ));
                }
                let d_phi_id = alloc_val(func, ty);
                let mut zero_opt: Option<usize> = None;
                let mut incoming = Vec::with_capacity(d_preds.len());
                for &dp in &d_preds {
                    let orig_u = d_pred_orig_u[&dp];
                    let v = if dom.dominates(def_bb, orig_u) {
                        vid
                    } else {
                        *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
                    };
                    incoming.push((v, dp));
                }
                d_phis.push(LlvmInst::Phi {
                    res_id: d_phi_id,
                    ty,
                    incoming,
                });
                remaps.push((vid, def_bb, d_phi_id));
            }

            for bb in 0..func.blocks.len() {
                if dispatch_set.contains(&bb) || tramp_set.contains(&bb) {
                    continue;
                }
                for inst in &mut func.blocks[bb] {
                    if let LlvmInst::Phi { incoming, .. } = inst {
                        for (v, pred) in incoming.iter_mut() {
                            if !dispatch_set.contains(pred) {
                                for &(from, def_bb, to) in &remaps {
                                    if *v == from && !dom_after.dominates(def_bb, *pred) {
                                        *v = to;
                                    }
                                }
                            }
                        }
                    } else {
                        for &(from, def_bb, to) in &remaps {
                            if !dom_after.dominates(def_bb, bb) {
                                substitute_value_in_inst(inst, from, to);
                            }
                        }
                    }
                }
            }
        }
    }

    if !d_phis.is_empty() {
        d_phis.append(&mut func.blocks[d_bb]);
        func.blocks[d_bb] = d_phis;
    }

    Ok(())
}

/// Normalize irreducible multi-entry SCCs (including those nested inside
/// reducible outer loops) into single-entry controlled dispatch loops using
/// iterative Tarjan SCC decomposition within bounded iteration/entry/block caps.
pub(super) fn normalize_irreducible_cfgs(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
) -> Result<(), ShaderBridgeError> {
    for _ in 0..MAX_IRRED_ITERS {
        if func.blocks.len() > MAX_IRRED_BLOCKS {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "irreducible control flow in DXIL",
            ));
        }
        let succs = build_succs(&func.blocks)?;
        let dom = DomInfo::compute(&succs);
        let reachable_nodes: HashSet<usize> = dom.rpo.iter().copied().collect();
        let Some((scc, entries)) = find_irreducible_scc(&reachable_nodes, &succs, &dom) else {
            return Ok(());
        };
        rewrite_irreducible_scc(types, func, &dom, &scc, &entries)?;
    }

    // Re-check reducibility after the MAX_IRRED_ITERS-th rewrite so an
    // exactly-at-cap function succeeds instead of spuriously failing.
    if func.blocks.len() > MAX_IRRED_BLOCKS {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "irreducible control flow in DXIL",
        ));
    }
    let succs = build_succs(&func.blocks)?;
    let dom = DomInfo::compute(&succs);
    let reachable_nodes: HashSet<usize> = dom.rpo.iter().copied().collect();
    if find_irreducible_scc(&reachable_nodes, &succs, &dom).is_none() {
        return Ok(());
    }

    Err(ShaderBridgeError::UnsupportedDxil(
        "irreducible control flow in DXIL",
    ))
}
