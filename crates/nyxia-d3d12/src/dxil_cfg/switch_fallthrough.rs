//! Fallthrough `switch` lowering (Case B) via state-machine dispatch and tracked `OpPhi`s.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::dxil::{LlvmFunction, LlvmInst, LlvmType};
use crate::shader::ShaderBridgeError;

use super::ICMP_EQ;
use super::graph::{DomInfo, forward_reachable_stopping_at};
use super::ir_helpers::{
    alloc_block, alloc_int_const, alloc_val, alloc_zero_const, ensure_fn_i32_alloca, ensure_int_ty,
    redirect_term_edge, term_targets,
};
use super::switch::{emit_eq_any, emit_masked_cond_if_needed, lower_switch_plain_dispatch};

#[derive(Clone)]
struct TrackedPhi {
    dest_bb: usize,
    phi_res_id: usize,
    ty: usize,
    /// Map of original `(source_bb -> val_id)` for pairs inside `{switch_bb} ∪ regions`.
    orig_vals: HashMap<usize, usize>,
    cur_val: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_case_b_fallthrough(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    switch_bb: usize,
    cond: usize,
    cond_ty: usize,
    width: u32,
    default_bb: usize,
    groups: &[(usize, Vec<u64>)],
    include_default: bool,
    succs: &[Vec<usize>],
    dom: &DomInfo,
    scope: Option<&HashSet<usize>>,
) -> Result<Vec<usize>, ShaderBridgeError> {
    // 1. Candidate target set for topological ordering.
    // Separate backedge targets (enclosing loop headers dominating `switch_bb`) from forward
    // candidate targets so an outer-loop continue header never overlaps `order` and
    // `exit_boundaries`.
    let mut backedge_targets: Vec<usize> = Vec::new();
    let mut cand_targets: Vec<usize> = Vec::new();
    for &(bb, _) in groups {
        if dom.dominates(bb, switch_bb) {
            backedge_targets.push(bb);
        } else {
            cand_targets.push(bb);
        }
    }
    if include_default {
        if dom.dominates(default_bb, switch_bb) {
            if !backedge_targets.contains(&default_bb) {
                backedge_targets.push(default_bb);
            }
        } else {
            cand_targets.push(default_bb);
        }
    }
    let cand_set: HashSet<usize> = cand_targets.iter().copied().collect();

    // Build fallthrough DAG among candidate targets.
    let mut ft_adj: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut indeg: HashMap<usize, usize> = cand_targets.iter().map(|&t| (t, 0)).collect();
    for &t in &cand_targets {
        let reached = forward_reachable_stopping_at(t, switch_bb, succs, dom, &cand_set, scope);
        let mut outs = Vec::new();
        for &other in &cand_targets {
            if other != t && reached.contains(&other) {
                outs.push(other);
                *indeg.entry(other).or_insert(0) += 1;
            }
        }
        ft_adj.insert(t, outs);
    }

    // Kahn's topological sort (preserves deterministic candidate order).
    let mut ready: VecDeque<usize> = cand_targets
        .iter()
        .copied()
        .filter(|t| indeg[t] == 0)
        .collect();
    let mut order: Vec<usize> = Vec::with_capacity(cand_targets.len());
    while let Some(u) = ready.pop_front() {
        order.push(u);
        if let Some(outs) = ft_adj.get(&u) {
            for &v in outs {
                if let Some(d) = indeg.get_mut(&v) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push_back(v);
                    }
                }
            }
        }
    }
    if order.len() != cand_targets.len() {
        return lower_switch_plain_dispatch(
            types, func, switch_bb, cond, cond_ty, width, default_bb, groups,
        );
    }

    let r = order.len();
    let idx_of: HashMap<usize, usize> = order.iter().enumerate().map(|(i, &t)| (t, i)).collect();

    // 2. Compute dominated region `region[j]` and boundary exits for each `order[j]`.
    let mut regions: Vec<HashSet<usize>> = Vec::with_capacity(r);
    let mut exit_boundaries: Vec<usize> = Vec::new();
    let mut exit_set: HashSet<usize> = HashSet::new();
    let mut all_region_blocks: HashSet<usize> = HashSet::new();

    for (j, &t_j) in order.iter().enumerate() {
        let mut reg = HashSet::new();
        reg.insert(t_j);
        let mut stack = vec![t_j];
        while let Some(u) = stack.pop() {
            for &v in &succs[u] {
                if let Some(&k) = idx_of.get(&v)
                    && k > j
                {
                    continue;
                }
                if scope.is_some_and(|s| !s.contains(&v)) {
                    if exit_set.insert(v) {
                        exit_boundaries.push(v);
                    }
                    continue;
                }
                if dom.dominates(v, u) && dom.dominates(v, switch_bb) {
                    if exit_set.insert(v) {
                        exit_boundaries.push(v);
                    }
                    continue;
                }
                if dom.dominates(t_j, v) && v != switch_bb {
                    if reg.insert(v) {
                        stack.push(v);
                    }
                } else if exit_set.insert(v) {
                    exit_boundaries.push(v);
                }
            }
        }
        for &b in &reg {
            all_region_blocks.insert(b);
        }
        regions.push(reg);
    }

    // If a forward target in `order` also appears in `exit_boundaries` (e.g., an edge
    // leaving a later region jumping back into an earlier target), fall back to plain
    // dispatch so `normalize_irreducible_cfgs` can normalize the cycle cleanly.
    if order.iter().any(|t| exit_set.contains(t)) {
        return lower_switch_plain_dispatch(
            types, func, switch_bb, cond, cond_ty, width, default_bb, groups,
        );
    }
    for &bt in &backedge_targets {
        if exit_set.insert(bt) {
            exit_boundaries.push(bt);
        }
    }

    // Assign state codes:
    //   0..r              => target `order[j]`
    //   sentinel_default  => default_bb (when `!include_default`)
    //   exit_codes[e]     => exit boundary / backedge target `e`
    let mut next_code = r as u64;
    let sentinel_default = if !include_default {
        let c = next_code;
        next_code += 1;
        Some(c)
    } else {
        None
    };
    let mut exit_code: HashMap<usize, u64> = HashMap::new();
    for &e in &exit_boundaries {
        if !include_default && e == default_bb {
            exit_code.insert(e, sentinel_default.unwrap());
        } else {
            exit_code.insert(e, next_code);
            next_code += 1;
        }
    }
    let init_default_code = if let Some(&idx) = idx_of.get(&default_bb) {
        idx as u64
    } else if let Some(&code) = exit_code.get(&default_bb) {
        code
    } else {
        sentinel_default.unwrap()
    };

    // Helper: whether incoming edge `(pred -> dest)` is redirected into `check_j` / `after_bb`.
    // For a forward target `t_j = order[j]`, ONLY `switch_bb` and earlier regions `regions[..j]`
    // are redirected — same-region edges (e.g., loop-latch backedges inside `regions[j]`) stay
    // live and MUST remain in `t_j`'s `OpPhi`.
    let is_redirected_pred = |dest: usize, pred: usize| -> bool {
        if pred == switch_bb {
            return true;
        }
        if let Some(&dest_idx) = idx_of.get(&dest) {
            regions[..dest_idx].iter().any(|reg| reg.contains(&pred))
        } else {
            all_region_blocks.contains(&pred)
        }
    };

    // 3. Collect all OpPhis in `order` targets and `exit_boundaries` (plus `default_bb`
    //    if not already in either) that receive values from redirected predecessors.
    let mut phi_dests: Vec<usize> = order.clone();
    for &e in &exit_boundaries {
        if !phi_dests.contains(&e) {
            phi_dests.push(e);
        }
    }
    if !phi_dests.contains(&default_bb) {
        phi_dests.push(default_bb);
    }

    let mut tracked_phis: Vec<TrackedPhi> = Vec::new();
    let mut pending_init: Vec<(usize, usize, usize, HashMap<usize, usize>)> = Vec::new();
    for &dest in &phi_dests {
        for inst in &func.blocks[dest] {
            let LlvmInst::Phi {
                res_id,
                ty,
                incoming,
            } = inst
            else {
                break;
            };
            let mut orig_vals = HashMap::new();
            let mut any_rewritten = false;
            for &(v, pred) in incoming {
                if is_redirected_pred(dest, pred) {
                    orig_vals.insert(pred, v);
                    any_rewritten = true;
                }
            }
            if !any_rewritten {
                continue;
            }
            pending_init.push((dest, *res_id, *ty, orig_vals));
        }
    }
    for (dest, phi_res_id, ty, orig_vals) in pending_init {
        let init_val = if let Some(&v_sw) = orig_vals.get(&switch_bb) {
            v_sw
        } else {
            alloc_zero_const(types, func, ty)
        };
        tracked_phis.push(TrackedPhi {
            dest_bb: dest,
            phi_res_id,
            ty,
            orig_vals,
            cur_val: init_val,
        });
    }

    // 4. Allocate `state_var` alloca in entry block and compute initial state via Select chain.
    let ty_i32 = ensure_int_ty(types, 32);
    let ty_i1 = ensure_int_ty(types, 1);
    let state_var = ensure_fn_i32_alloca(types, func);

    func.blocks[switch_bb].pop();
    let cmp_lhs = emit_masked_cond_if_needed(types, func, switch_bb, cond, cond_ty, width);

    let mut cur_state = alloc_int_const(func, ty_i32, init_default_code);
    for (target_bb, lits) in groups.iter().rev() {
        let code = idx_of
            .get(target_bb)
            .map(|&i| i as u64)
            .unwrap_or_else(|| exit_code[target_bb]);
        let code_id = alloc_int_const(func, ty_i32, code);
        let m_id = emit_eq_any(func, switch_bb, cmp_lhs, cond_ty, ty_i1, lits);
        let sel_id = alloc_val(func, ty_i32);
        func.blocks[switch_bb].push(LlvmInst::Select {
            res_id: sel_id,
            ty: ty_i32,
            cond: m_id,
            t_val: code_id,
            f_val: cur_state,
        });
        cur_state = sel_id;
    }
    func.blocks[switch_bb].push(LlvmInst::Store {
        ptr: state_var,
        val: cur_state,
    });

    // 5. Emit `Check_0 -> ... -> Check_{r-1} -> After`.
    let mut created = Vec::new();
    let mut check_bbs = Vec::with_capacity(r);
    for _ in 0..r {
        let cb = alloc_block(func);
        check_bbs.push(cb);
        created.push(cb);
    }
    let after_bb = alloc_block(func);
    created.push(after_bb);

    let first_bb = check_bbs.first().copied().unwrap_or(after_bb);
    func.blocks[switch_bb].push(LlvmInst::Br { dest: first_bb });

    for j in 0..r {
        let t_j = order[j];
        let check_j = check_bbs[j];
        let next_j = if j + 1 < r {
            check_bbs[j + 1]
        } else {
            after_bb
        };

        // Before entering `t_j`, rewrite ONLY redirected incoming pairs (`switch_bb` and
        // earlier regions `regions[..j]`) to `(cur_val, check_j)`, preserving same-region
        // backedge predecessors (e.g., loop latches inside `regions[j]`).
        for tp in &tracked_phis {
            if tp.dest_bb != t_j {
                continue;
            }
            for inst in &mut func.blocks[t_j] {
                if let LlvmInst::Phi {
                    res_id, incoming, ..
                } = inst
                    && *res_id == tp.phi_res_id
                {
                    let mut new_inc: Vec<(usize, usize)> = incoming
                        .iter()
                        .copied()
                        .filter(|&(_, pred)| !is_redirected_pred(t_j, pred))
                        .collect();
                    new_inc.push((tp.cur_val, check_j));
                    *incoming = new_inc;
                    break;
                }
            }
        }

        // Check_j: br (state == j), t_j, next_j
        let loaded = alloc_val(func, ty_i32);
        func.blocks[check_j].push(LlvmInst::Load {
            res_id: loaded,
            ty: ty_i32,
            ptr: state_var,
        });
        let j_const = alloc_int_const(func, ty_i32, j as u64);
        let eq_j = alloc_val(func, ty_i1);
        func.blocks[check_j].push(LlvmInst::Cmp {
            res_id: eq_j,
            lhs: loaded,
            rhs: j_const,
            pred: ICMP_EQ,
        });
        func.blocks[check_j].push(LlvmInst::BrCond {
            cond: eq_j,
            true_bb: t_j,
            false_bb: next_j,
        });

        // Rewrite fallthrough / exit edges leaving `regions[j]` into trampolines -> `next_j`.
        // Record `(tramp_bb, orig_src, orig_dest)` so `next_j` phis preserve exact values.
        let mut tramps: Vec<(usize, usize, usize)> = Vec::new();
        let mut reg_list: Vec<usize> = regions[j].iter().copied().collect();
        reg_list.sort_unstable();
        for u in reg_list {
            let targets = term_targets(&func.blocks[u]);
            for v in targets {
                let target_code = if let Some(&k) = idx_of.get(&v)
                    && k > j
                {
                    Some(k as u64)
                } else if !regions[j].contains(&v) {
                    exit_code.get(&v).copied()
                } else {
                    None
                };
                let Some(code) = target_code else {
                    continue;
                };
                let tramp = alloc_block(func);
                created.push(tramp);
                let code_id = alloc_int_const(func, ty_i32, code);
                func.blocks[tramp].push(LlvmInst::Store {
                    ptr: state_var,
                    val: code_id,
                });
                func.blocks[tramp].push(LlvmInst::Br { dest: next_j });
                redirect_term_edge(&mut func.blocks[u], v, tramp);
                tramps.push((tramp, u, v));
            }
        }

        // Update tracked OpPhis for destinations >= `j+1` / exits by inserting a Phi at `next_j`.
        if !tramps.is_empty() {
            let mut next_phis = Vec::new();
            for tp in &mut tracked_phis {
                if let Some(&dest_idx) = idx_of.get(&tp.dest_bb)
                    && dest_idx <= j
                {
                    continue;
                }
                let has_edge = tramps
                    .iter()
                    .any(|&(_, u, v)| v == tp.dest_bb && tp.orig_vals.contains_key(&u));
                if !has_edge {
                    continue;
                }
                let new_phi_id = alloc_val(func, tp.ty);
                let mut incoming = Vec::with_capacity(1 + tramps.len());
                incoming.push((tp.cur_val, check_j));
                for &(tramp, u, v) in &tramps {
                    let val = if v == tp.dest_bb {
                        tp.orig_vals.get(&u).copied().unwrap_or(tp.cur_val)
                    } else {
                        tp.cur_val
                    };
                    incoming.push((val, tramp));
                }
                next_phis.push(LlvmInst::Phi {
                    res_id: new_phi_id,
                    ty: tp.ty,
                    incoming,
                });
                tp.cur_val = new_phi_id;
            }
            if !next_phis.is_empty() {
                next_phis.append(&mut func.blocks[next_j]);
                func.blocks[next_j] = next_phis;
            }
        }
    }

    // 6. Emit final dispatch from `after_bb` to `default_bb` (if `!include_default`) and exits.
    let mut after_targets: Vec<(u64, usize)> = Vec::new();
    let mut seen_dest: HashSet<usize> = HashSet::new();
    if let Some(sc) = sentinel_default {
        after_targets.push((sc, default_bb));
        seen_dest.insert(default_bb);
    }
    for &e in &exit_boundaries {
        if seen_dest.insert(e) {
            after_targets.push((exit_code[&e], e));
        }
    }

    let mut dispatch_pred_for: HashMap<usize, usize> = HashMap::new();
    match after_targets.len() {
        0 => {
            func.blocks[after_bb].push(LlvmInst::Unreachable);
        }
        1 => {
            let dest = after_targets[0].1;
            func.blocks[after_bb].push(LlvmInst::Br { dest });
            dispatch_pred_for.insert(dest, after_bb);
        }
        _ => {
            let loaded = alloc_val(func, ty_i32);
            func.blocks[after_bb].push(LlvmInst::Load {
                res_id: loaded,
                ty: ty_i32,
                ptr: state_var,
            });
            let mut cur_bb = after_bb;
            for i in 0..after_targets.len() - 1 {
                let (code, dest) = after_targets[i];
                let false_bb = if i + 2 == after_targets.len() {
                    after_targets[i + 1].1
                } else {
                    let nb = alloc_block(func);
                    created.push(nb);
                    nb
                };
                let c_id = alloc_int_const(func, ty_i32, code);
                let eq_id = alloc_val(func, ty_i1);
                func.blocks[cur_bb].push(LlvmInst::Cmp {
                    res_id: eq_id,
                    lhs: loaded,
                    rhs: c_id,
                    pred: ICMP_EQ,
                });
                func.blocks[cur_bb].push(LlvmInst::BrCond {
                    cond: eq_id,
                    true_bb: dest,
                    false_bb,
                });
                dispatch_pred_for.insert(dest, cur_bb);
                if i + 2 == after_targets.len() {
                    dispatch_pred_for.insert(false_bb, cur_bb);
                }
                cur_bb = false_bb;
            }
        }
    }

    // Rewrite tracked OpPhis in exit boundaries / default_bb (when `!include_default`).
    for tp in &tracked_phis {
        if idx_of.contains_key(&tp.dest_bb) {
            continue;
        }
        let Some(&pred_bb) = dispatch_pred_for.get(&tp.dest_bb) else {
            continue;
        };
        for inst in &mut func.blocks[tp.dest_bb] {
            if let LlvmInst::Phi {
                res_id, incoming, ..
            } = inst
                && *res_id == tp.phi_res_id
            {
                let mut new_inc: Vec<(usize, usize)> = incoming
                    .iter()
                    .copied()
                    .filter(|&(_, pred)| pred != switch_bb && !all_region_blocks.contains(&pred))
                    .collect();
                new_inc.push((tp.cur_val, pred_bb));
                *incoming = new_inc;
                break;
            }
        }
    }

    Ok(created)
}
