//! Multi-exit and multi-level-break natural loop normalization.

use std::collections::{HashMap, HashSet};

use crate::dxil::{
    LlvmFunction, LlvmInst, LlvmType, instruction_result_id, substitute_value_in_inst,
};
use crate::shader::ShaderBridgeError;

use super::graph::{DomInfo, build_succs, find_natural_loops, forward_reachable_stopping_at};
use super::ir_helpers::{
    alloc_block, alloc_int_const, alloc_val, alloc_zero_const, ensure_fn_i32_alloca, ensure_int_ty,
    redirect_term_edge, term_targets,
};
use super::switch::lower_single_switch;
use super::{ICMP_EQ, MAX_CLONED_EXIT_INSTS, MAX_LOOP_EXITS, NormalizedCfgMeta};

/// Clone a small loop-free terminating leaf block `exit_bb` into a private copy
/// reachable only from the loop's dispatch block, splitting its `OpPhi` entries
/// between loop-internal and external predecessors.
fn clone_terminating_leaf(
    func: &mut LlvmFunction,
    exit_bb: usize,
    loop_body: &HashSet<usize>,
) -> Result<usize, ShaderBridgeError> {
    let orig = func.blocks[exit_bb].clone();
    if orig.len() > MAX_CLONED_EXIT_INSTS {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "loop without structured exit in DXIL",
        ));
    }
    if !matches!(orig.last(), Some(LlvmInst::Ret(_) | LlvmInst::Unreachable)) {
        return Err(ShaderBridgeError::UnsupportedDxil(
            "loop without structured exit in DXIL",
        ));
    }

    let mut val_map: HashMap<usize, usize> = HashMap::new();
    let map_v = |v: usize, map: &HashMap<usize, usize>| map.get(&v).copied().unwrap_or(v);

    let mut cloned = Vec::with_capacity(orig.len());
    let mut updated_orig = Vec::with_capacity(orig.len());

    for inst in orig {
        match inst {
            LlvmInst::Phi {
                res_id,
                ty,
                incoming,
            } => {
                let mut loop_inc = Vec::new();
                let mut ext_inc = Vec::new();
                for (v, pred) in incoming {
                    if loop_body.contains(&pred) {
                        loop_inc.push((v, pred));
                    } else {
                        ext_inc.push((v, pred));
                    }
                }
                if loop_inc.is_empty() {
                    // External-only phi; keep on original only.
                    updated_orig.push(LlvmInst::Phi {
                        res_id,
                        ty,
                        incoming: ext_inc,
                    });
                } else {
                    let new_res = alloc_val(func, ty);
                    val_map.insert(res_id, new_res);
                    cloned.push(LlvmInst::Phi {
                        res_id: new_res,
                        ty,
                        incoming: loop_inc,
                    });
                    if !ext_inc.is_empty() {
                        updated_orig.push(LlvmInst::Phi {
                            res_id,
                            ty,
                            incoming: ext_inc,
                        });
                    }
                }
            }
            LlvmInst::BinOp {
                res_id,
                ty,
                lhs,
                rhs,
                opcode,
            } => {
                let new_res = alloc_val(func, ty);
                val_map.insert(res_id, new_res);
                cloned.push(LlvmInst::BinOp {
                    res_id: new_res,
                    ty,
                    lhs: map_v(lhs, &val_map),
                    rhs: map_v(rhs, &val_map),
                    opcode,
                });
                updated_orig.push(LlvmInst::BinOp {
                    res_id,
                    ty,
                    lhs,
                    rhs,
                    opcode,
                });
            }
            LlvmInst::Cast {
                res_id,
                ty,
                val,
                opcode,
            } => {
                let new_res = alloc_val(func, ty);
                val_map.insert(res_id, new_res);
                cloned.push(LlvmInst::Cast {
                    res_id: new_res,
                    ty,
                    val: map_v(val, &val_map),
                    opcode,
                });
                updated_orig.push(LlvmInst::Cast {
                    res_id,
                    ty,
                    val,
                    opcode,
                });
            }
            LlvmInst::Cmp {
                res_id,
                lhs,
                rhs,
                pred,
            } => {
                let ty = func.val_types.get(res_id).copied().unwrap_or(0);
                let new_res = alloc_val(func, ty);
                val_map.insert(res_id, new_res);
                cloned.push(LlvmInst::Cmp {
                    res_id: new_res,
                    lhs: map_v(lhs, &val_map),
                    rhs: map_v(rhs, &val_map),
                    pred,
                });
                updated_orig.push(LlvmInst::Cmp {
                    res_id,
                    lhs,
                    rhs,
                    pred,
                });
            }
            LlvmInst::Select {
                res_id,
                ty,
                cond,
                t_val,
                f_val,
            } => {
                let new_res = alloc_val(func, ty);
                val_map.insert(res_id, new_res);
                cloned.push(LlvmInst::Select {
                    res_id: new_res,
                    ty,
                    cond: map_v(cond, &val_map),
                    t_val: map_v(t_val, &val_map),
                    f_val: map_v(f_val, &val_map),
                });
                updated_orig.push(LlvmInst::Select {
                    res_id,
                    ty,
                    cond,
                    t_val,
                    f_val,
                });
            }
            LlvmInst::Load { res_id, ty, ptr } => {
                let new_res = alloc_val(func, ty);
                val_map.insert(res_id, new_res);
                cloned.push(LlvmInst::Load {
                    res_id: new_res,
                    ty,
                    ptr: map_v(ptr, &val_map),
                });
                updated_orig.push(LlvmInst::Load { res_id, ty, ptr });
            }
            LlvmInst::Store { ptr, val } => {
                cloned.push(LlvmInst::Store {
                    ptr: map_v(ptr, &val_map),
                    val: map_v(val, &val_map),
                });
                updated_orig.push(LlvmInst::Store { ptr, val });
            }
            LlvmInst::Call {
                res_id,
                ty,
                callee,
                args,
                fnty,
            } => {
                let new_res = if res_id == usize::MAX {
                    usize::MAX
                } else {
                    let r = alloc_val(func, ty);
                    val_map.insert(res_id, r);
                    r
                };
                let new_args = args.iter().map(|&a| map_v(a, &val_map)).collect();
                cloned.push(LlvmInst::Call {
                    res_id: new_res,
                    ty,
                    callee,
                    args: new_args,
                    fnty,
                });
                updated_orig.push(LlvmInst::Call {
                    res_id,
                    ty,
                    callee,
                    args,
                    fnty,
                });
            }
            LlvmInst::Ret(opt) => {
                cloned.push(LlvmInst::Ret(opt.map(|v| map_v(v, &val_map))));
                updated_orig.push(LlvmInst::Ret(opt));
            }
            LlvmInst::Unreachable => {
                cloned.push(LlvmInst::Unreachable);
                updated_orig.push(LlvmInst::Unreachable);
            }
            _ => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "loop without structured exit in DXIL",
                ));
            }
        }
    }

    let clone_bb = alloc_block(func);
    func.blocks[clone_bb] = cloned;
    func.blocks[exit_bb] = updated_orig;
    Ok(clone_bb)
}

/// Normalize multi-exit loops and nested-loop multi-level breaks innermost-to-outermost.
pub(super) fn normalize_multi_exit_loops(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
) -> Result<NormalizedCfgMeta, ShaderBridgeError> {
    let mut meta = NormalizedCfgMeta::default();

    loop {
        let succs = build_succs(&func.blocks)?;
        let dom = DomInfo::compute(&succs);
        let loops = find_natural_loops(&succs, &dom, &meta.extra_loop_body)?;
        if loops.loop_headers_rpo.is_empty() {
            return Ok(meta);
        }

        // Find the innermost loop header needing multi-exit or multi-level break routing.
        let mut target: Option<(usize, Vec<usize>, bool)> = None;
        for &h in loops.loop_headers_rpo.iter().rev() {
            let body = &loops.loop_body[&h];
            let mut exits = Vec::new();
            for &u in body {
                for &v in &succs[u] {
                    if !body.contains(&v) && !exits.contains(&v) {
                        exits.push(v);
                    }
                }
            }
            exits.sort_by_key(|&e| (dom.rpo_pos[e], e));

            let needs_multi = exits.len() > 1;
            let needs_multilevel = !exits.is_empty()
                && loops.enclosing_loop[h].is_some_and(|h_out| {
                    exits.iter().any(|&e| !loops.loop_body[&h_out].contains(&e))
                });
            if needs_multi || needs_multilevel {
                target = Some((h, exits, needs_multilevel));
                break;
            }
        }

        let Some((h, mut exits, needs_multilevel)) = target else {
            return Ok(meta);
        };

        if exits.len() > MAX_LOOP_EXITS {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "loop without structured exit in DXIL",
            ));
        }

        let body = loops.loop_body[&h].clone();
        let encl = loops.enclosing_loop[h];

        // Case 1: Single-exit nested loop jumping directly outside its enclosing loop.
        if exits.len() == 1 && needs_multilevel {
            let h_out = encl.expect("multilevel requires enclosing loop");
            let e_out = exits[0];
            let d_h = alloc_block(func);

            let mut exit_sources: Vec<usize> = body
                .iter()
                .copied()
                .filter(|&u| succs[u].contains(&e_out))
                .collect();
            exit_sources.sort_by_key(|&u| (dom.rpo_pos[u], u));

            // Lift any OpPhis on `e_out` fed by multiple exit sources into `d_h`.
            lift_exit_phis_into_dispatch(
                types,
                func,
                d_h,
                &[e_out],
                &exit_sources,
                &exit_sources
                    .iter()
                    .map(|&u| (u, e_out, u))
                    .collect::<Vec<_>>(),
            );

            for u in exit_sources {
                redirect_term_edge(&mut func.blocks[u], e_out, d_h);
            }
            func.blocks[d_h].push(LlvmInst::Br { dest: e_out });
            meta.extra_loop_body.entry(h_out).or_default().push(d_h);
            continue;
        }

        // Case 2: Multi-exit loop (`exits.len() >= 2`).
        // 2a. Clone small non-dominated terminating leaf exits (Trap 4b); fail closed otherwise.
        // Outer-loop continue targets (`dom.dominates(e, h)`) are valid enclosing headers and
        // must NOT be cloned — they become reducible backedges from `D_h` to the outer header.
        for e in &mut exits {
            if !dom.dominates(h, *e) && !dom.dominates(*e, h) {
                let orig_e = *e;
                let cloned_e = clone_terminating_leaf(func, orig_e, &body)?;
                for &u in &body {
                    if succs[u].contains(&orig_e) {
                        redirect_term_edge(&mut func.blocks[u], orig_e, cloned_e);
                    }
                }
                *e = cloned_e;
            }
        }

        // Recompute exit edges after potential leaf cloning.
        let mut exit_edges: Vec<(usize, usize)> = Vec::new();
        for &u in &body {
            let targets = term_targets(&func.blocks[u]);
            for v in targets {
                if exits.contains(&v) {
                    exit_edges.push((u, v));
                }
            }
        }
        exit_edges.sort_by_key(|&(u, v)| (dom.rpo_pos.get(u).copied().unwrap_or(usize::MAX), u, v));

        let k = exits.len();
        let exit_idx: HashMap<usize, usize> =
            exits.iter().enumerate().map(|(i, &e)| (e, i)).collect();

        // 2b. Allocate per-loop exit selector variable and unified dispatch block `D_h`.
        let ty_i32 = ensure_int_ty(types, 32);
        let ty_i1 = ensure_int_ty(types, 1);
        let exit_sel = ensure_fn_i32_alloca(types, func);
        let d_h = alloc_block(func);

        // 2c. Create one trampoline `T_{u,i}` per exiting edge `(u, E_i)`.
        // `tramp_records`: `(orig_u, orig_target, tramp_bb)`.
        let mut tramp_records: Vec<(usize, usize, usize)> = Vec::with_capacity(exit_edges.len());
        let mut all_tramps: Vec<usize> = Vec::with_capacity(exit_edges.len());
        for &(u, e) in &exit_edges {
            let idx = exit_idx[&e];
            let tramp = alloc_block(func);
            let idx_const = alloc_int_const(func, ty_i32, idx as u64);
            func.blocks[tramp].push(LlvmInst::Store {
                ptr: exit_sel,
                val: idx_const,
            });
            func.blocks[tramp].push(LlvmInst::Br { dest: d_h });
            redirect_term_edge(&mut func.blocks[u], e, tramp);
            meta.extra_loop_body.entry(h).or_default().push(tramp);
            tramp_records.push((u, e, tramp));
            all_tramps.push(tramp);
        }

        // 2d. Lift OpPhis from every `E_i` into `D_h` with exact provenance (Trap 4a).
        lift_exit_phis_into_dispatch(types, func, d_h, &exits, &all_tramps, &tramp_records);

        // 2d'. Also lift any non-Phi live-out value defined in a non-dominating block inside
        // `body` that is referenced directly in a block outside `body` (because routing through
        // `D_h` breaks the pre-normalization dominance of `def_bb` over that exit block).
        lift_live_out_values_into_dispatch(types, func, h, d_h, &body, &dom, &tramp_records);

        // 2e. Build dispatch at `D_h`.
        // Recompute reachability for `D_h` ordering of 2-exit fallthrough (`E_0 -> E_1`).
        let succs_after = build_succs(&func.blocks)?;
        let dom_after = DomInfo::compute(&succs_after);
        let exit_set: HashSet<usize> = exits.iter().copied().collect();
        let all_leave_encl = encl.is_some_and(|h_out| {
            let out_body = &loops.loop_body[&h_out];
            exits.iter().all(|e| !out_body.contains(e))
        });
        let encl_scope = if all_leave_encl {
            None
        } else {
            encl.map(|h_out| &loops.loop_body[&h_out])
        };

        let sel_val = alloc_val(func, ty_i32);
        func.blocks[d_h].push(LlvmInst::Load {
            res_id: sel_val,
            ty: ty_i32,
            ptr: exit_sel,
        });

        let mut dispatch_created: Vec<usize> = Vec::new();
        if k == 2 {
            // Check 2-exit fallthrough direction (Trap 4d): `E_0 -> E_1` must put `E_0` on
            // the `true` arm and `E_1` on the `false` arm (the selection merge block).
            let r0 = forward_reachable_stopping_at(
                exits[0],
                d_h,
                &succs_after,
                &dom_after,
                &exit_set,
                None,
            );
            let r1 = forward_reachable_stopping_at(
                exits[1],
                d_h,
                &succs_after,
                &dom_after,
                &exit_set,
                None,
            );
            let (first_idx, first_bb, second_bb) =
                if r1.contains(&exits[0]) && !r0.contains(&exits[1]) {
                    (1u64, exits[1], exits[0])
                } else if r0.contains(&exits[1]) && r1.contains(&exits[0]) {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "irreducible control flow in DXIL",
                    ));
                } else {
                    (0u64, exits[0], exits[1])
                };
            let idx_const = alloc_int_const(func, ty_i32, first_idx);
            let eq = alloc_val(func, ty_i1);
            func.blocks[d_h].push(LlvmInst::Cmp {
                res_id: eq,
                lhs: sel_val,
                rhs: idx_const,
                pred: ICMP_EQ,
            });
            func.blocks[d_h].push(LlvmInst::BrCond {
                cond: eq,
                true_bb: first_bb,
                false_bb: second_bb,
            });
        } else {
            // General k >= 3 dispatch: emit a Switch and immediately lower it through
            // `lower_single_switch` (handles disjoint cascades, BSTs, and acyclic DAGs).
            let default_bb = exits[k - 1];
            let cases: Vec<(u64, usize)> = (0..k - 1).map(|i| (i as u64, exits[i])).collect();
            func.blocks[d_h].push(LlvmInst::Switch {
                cond: sel_val,
                cond_ty: ty_i32,
                default_bb,
                cases: cases.clone(),
            });
            let succs_sw = build_succs(&func.blocks)?;
            let dom_sw = DomInfo::compute(&succs_sw);
            let created = lower_single_switch(
                types,
                func,
                d_h,
                sel_val,
                ty_i32,
                32,
                u32::MAX as u64,
                default_bb,
                cases,
                &succs_sw,
                &dom_sw,
                encl_scope,
            )?;
            dispatch_created = created;
        }

        // If `D_h` has an enclosing loop `h_out` and ALL exits leave `h_out`, record
        // `D_h` (and any newly created dispatch cascade blocks) in `extra_loop_body[h_out]`.
        if let Some(h_out) = encl {
            let out_body = &loops.loop_body[&h_out];
            if exits.iter().all(|e| !out_body.contains(e)) {
                let entry = meta.extra_loop_body.entry(h_out).or_default();
                entry.push(d_h);
                entry.extend(dispatch_created);
            }
        }
    }
}

/// Lift every `OpPhi` in `exits` whose incoming list references any predecessor
/// in `tramp_records` into `d_h`, filling non-matching incoming edges with typed zero
/// constants and replacing the original loop-internal pairs in `E_i` with `(d_phi, d_h)`.
fn lift_exit_phis_into_dispatch(
    types: &[LlvmType],
    func: &mut LlvmFunction,
    d_h: usize,
    exits: &[usize],
    all_d_preds: &[usize],
    tramp_records: &[(usize, usize, usize)], // (orig_u, orig_target, d_pred_bb)
) {
    let mut new_d_phis: Vec<LlvmInst> = Vec::new();
    let mut seen_d_preds: Vec<usize> = Vec::new();
    for &p in all_d_preds {
        if !seen_d_preds.contains(&p) {
            seen_d_preds.push(p);
        }
    }

    for &e_bb in exits {
        let mut by_orig_u: HashMap<usize, usize> = HashMap::new();
        for &(orig_u, orig_target, d_pred) in tramp_records {
            if orig_target == e_bb {
                by_orig_u.insert(orig_u, d_pred);
            }
        }
        if by_orig_u.is_empty() {
            continue;
        }
        let phi_count = func.blocks[e_bb]
            .iter()
            .take_while(|i| matches!(i, LlvmInst::Phi { .. }))
            .count();
        for pi in 0..phi_count {
            let (ty, orig_incoming) = match &func.blocks[e_bb][pi] {
                LlvmInst::Phi { ty, incoming, .. } => (*ty, incoming.clone()),
                _ => unreachable!(),
            };
            let mut matched_by_pred: HashMap<usize, usize> = HashMap::new();
            let mut ext_incoming: Vec<(usize, usize)> = Vec::new();
            for (val, pred) in orig_incoming {
                if let Some(&d_pred) = by_orig_u.get(&pred) {
                    matched_by_pred.insert(d_pred, val);
                } else {
                    ext_incoming.push((val, pred));
                }
            }
            if matched_by_pred.is_empty() {
                continue;
            }
            let d_val = if seen_d_preds.len() == 1 {
                matched_by_pred[&seen_d_preds[0]]
            } else {
                let d_phi_id = alloc_val(func, ty);
                let mut zero_opt: Option<usize> = None;
                let mut d_incoming = Vec::with_capacity(seen_d_preds.len());
                for &dp in &seen_d_preds {
                    let v = if let Some(&mv) = matched_by_pred.get(&dp) {
                        mv
                    } else {
                        *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
                    };
                    d_incoming.push((v, dp));
                }
                new_d_phis.push(LlvmInst::Phi {
                    res_id: d_phi_id,
                    ty,
                    incoming: d_incoming,
                });
                d_phi_id
            };
            ext_incoming.push((d_val, d_h));
            if let LlvmInst::Phi { incoming, .. } = &mut func.blocks[e_bb][pi] {
                *incoming = ext_incoming;
            }
        }
    }

    if !new_d_phis.is_empty() {
        new_d_phis.append(&mut func.blocks[d_h]);
        func.blocks[d_h] = new_d_phis;
    }
}

/// Lift any SSA value defined inside `def_bb ∈ body` (where `def_bb != h` and `def_bb`
/// does not dominate every exiting edge `(orig_u, _, _)`) that is used outside `body`
/// (excluding loop-exit `Phi` edges already handled by [`lift_exit_phis_into_dispatch`])
/// into an `OpPhi` in `d_h`, replacing those external uses with the `d_h` phi ID.
fn lift_live_out_values_into_dispatch(
    types: &[LlvmType],
    func: &mut LlvmFunction,
    h: usize,
    d_h: usize,
    body: &HashSet<usize>,
    dom: &DomInfo,
    tramp_records: &[(usize, usize, usize)], // (orig_u, orig_target, tramp_bb)
) {
    if tramp_records.len() <= 1 {
        return;
    }

    let mut seen_tramps = Vec::with_capacity(tramp_records.len());
    for &(_, _, t) in tramp_records {
        if !seen_tramps.contains(&t) {
            seen_tramps.push(t);
        }
    }
    let tramp_set: HashSet<usize> = seen_tramps.iter().copied().collect();

    // Map each value defined in a non-dominating block of `body` to its `(def_bb, ty)`.
    let mut candidates: HashMap<usize, (usize, usize)> = HashMap::new();
    for &bb in body {
        if bb == h {
            continue;
        }
        let dominates_all = tramp_records.iter().all(|&(u, _, _)| dom.dominates(bb, u));
        if dominates_all {
            continue;
        }
        for inst in &func.blocks[bb] {
            if let Some(res_id) = instruction_result_id(inst) {
                let ty = func.val_types.get(res_id).copied().unwrap_or(0);
                candidates.insert(res_id, (bb, ty));
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Find which candidate IDs are actually used outside `body` (and not in `d_h` / trampolines).
    let mut used_outside: Vec<usize> = Vec::new();
    let mut used_set: HashSet<usize> = HashSet::new();
    let check_use = |v: usize,
                     candidates: &HashMap<usize, (usize, usize)>,
                     used_set: &mut HashSet<usize>,
                     used_outside: &mut Vec<usize>| {
        if candidates.contains_key(&v) && used_set.insert(v) {
            used_outside.push(v);
        }
    };
    for (bb, insts) in func.blocks.iter().enumerate() {
        if bb == d_h || body.contains(&bb) || tramp_set.contains(&bb) {
            continue;
        }
        for inst in insts {
            match inst {
                LlvmInst::BinOp { lhs, rhs, .. } | LlvmInst::Cmp { lhs, rhs, .. } => {
                    check_use(*lhs, &candidates, &mut used_set, &mut used_outside);
                    check_use(*rhs, &candidates, &mut used_set, &mut used_outside);
                }
                LlvmInst::Cast { val, .. }
                | LlvmInst::ExtractVal { agg: val, .. }
                | LlvmInst::Load { ptr: val, .. }
                | LlvmInst::BrCond { cond: val, .. }
                | LlvmInst::Switch { cond: val, .. } => {
                    check_use(*val, &candidates, &mut used_set, &mut used_outside);
                }
                LlvmInst::Select {
                    cond, t_val, f_val, ..
                } => {
                    check_use(*cond, &candidates, &mut used_set, &mut used_outside);
                    check_use(*t_val, &candidates, &mut used_set, &mut used_outside);
                    check_use(*f_val, &candidates, &mut used_set, &mut used_outside);
                }
                LlvmInst::InsertVal { agg, val, .. } => {
                    check_use(*agg, &candidates, &mut used_set, &mut used_outside);
                    check_use(*val, &candidates, &mut used_set, &mut used_outside);
                }
                LlvmInst::Gep { ptr, indices, .. } => {
                    check_use(*ptr, &candidates, &mut used_set, &mut used_outside);
                    for &idx in indices {
                        check_use(idx, &candidates, &mut used_set, &mut used_outside);
                    }
                }
                LlvmInst::Store { ptr, val } | LlvmInst::AtomicRmw { ptr, val, .. } => {
                    check_use(*ptr, &candidates, &mut used_set, &mut used_outside);
                    check_use(*val, &candidates, &mut used_set, &mut used_outside);
                }
                LlvmInst::Call { callee, args, .. } => {
                    check_use(*callee, &candidates, &mut used_set, &mut used_outside);
                    for &a in args {
                        check_use(a, &candidates, &mut used_set, &mut used_outside);
                    }
                }
                LlvmInst::Phi { incoming, .. } => {
                    for &(v, pred) in incoming {
                        if !body.contains(&pred) {
                            check_use(v, &candidates, &mut used_set, &mut used_outside);
                        }
                    }
                }
                LlvmInst::Ret(Some(v)) => {
                    check_use(*v, &candidates, &mut used_set, &mut used_outside);
                }
                _ => {}
            }
        }
    }
    if used_outside.is_empty() {
        return;
    }

    let mut new_d_phis = Vec::with_capacity(used_outside.len());
    let mut remaps = Vec::with_capacity(used_outside.len());
    for vid in used_outside {
        let (def_bb, ty) = candidates[&vid];
        let d_phi_id = alloc_val(func, ty);
        let mut zero_opt: Option<usize> = None;
        let mut incoming = Vec::with_capacity(seen_tramps.len());
        for &tramp in &seen_tramps {
            let orig_u = tramp_records
                .iter()
                .find(|&&(_, _, t)| t == tramp)
                .map(|&(u, _, _)| u)
                .unwrap_or(usize::MAX);
            let v = if orig_u != usize::MAX && dom.dominates(def_bb, orig_u) {
                vid
            } else {
                *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
            };
            incoming.push((v, tramp));
        }
        new_d_phis.push(LlvmInst::Phi {
            res_id: d_phi_id,
            ty,
            incoming,
        });
        remaps.push((vid, d_phi_id));
    }

    // Rewrite uses outside `body` (skipping `d_h`, `body`, and `tramps`).
    for bb in 0..func.blocks.len() {
        if bb == d_h || body.contains(&bb) || tramp_set.contains(&bb) {
            continue;
        }
        for inst in &mut func.blocks[bb] {
            if let LlvmInst::Phi { incoming, .. } = inst {
                for (v, pred) in incoming.iter_mut() {
                    if !body.contains(pred) {
                        for &(from, to) in &remaps {
                            if *v == from {
                                *v = to;
                            }
                        }
                    }
                }
            } else {
                for &(from, to) in &remaps {
                    substitute_value_in_inst(inst, from, to);
                }
            }
        }
    }

    new_d_phis.append(&mut func.blocks[d_h]);
    func.blocks[d_h] = new_d_phis;
}
