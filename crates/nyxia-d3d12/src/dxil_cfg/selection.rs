//! Overlapping acyclic selection diamond normalization.

use std::collections::{HashMap, HashSet};

use crate::dxil::{
    LlvmFunction, LlvmInst, LlvmType, instruction_result_id, substitute_value_in_inst,
};
use crate::shader::ShaderBridgeError;

use super::graph::{
    DomInfo, LoopInfo, build_succs, compute_forward_ipdom_cfg, compute_loop_exits_cfg,
    compute_loop_ipdom_cfg, find_natural_loops,
};
use super::ir_helpers::{
    alloc_block, alloc_int_const, alloc_val, alloc_zero_const, ensure_int_ty,
    is_liftable_scalar_ty, redirect_term_edge,
};
use super::{ICMP_EQ, MAX_SEL_NORM_BLOCKS, MAX_SEL_NORM_ITERS, NormalizedCfgMeta};

struct OverlapCut {
    h: usize,
    m_h: Option<usize>,
    region: HashSet<usize>,
    exits: Vec<usize>,
    exit_edges: Vec<(usize, usize)>,
}

fn compute_after_set(
    start: usize,
    anchor_h: usize,
    m_h: Option<usize>,
    scope: Option<&HashSet<usize>>,
    succs: &[Vec<usize>],
    dom: &DomInfo,
) -> HashSet<usize> {
    let mut after = HashSet::new();
    after.insert(start);
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if scope.is_some_and(|s| !s.contains(&v)) {
                continue;
            }
            if Some(v) == m_h {
                continue;
            }
            if v == anchor_h || (dom.dominates(v, u) && dom.dominates(v, anchor_h)) {
                continue;
            }
            if after.insert(v) {
                stack.push(v);
            }
        }
    }
    after
}

fn build_overlap_cut(
    t: usize,
    dom: &DomInfo,
    succs: &[Vec<usize>],
    loops: &LoopInfo,
    loop_exit: &HashMap<usize, usize>,
    ipdom: &[usize],
    loop_ipdom_cache: &mut HashMap<usize, Vec<usize>>,
) -> Option<OverlapCut> {
    let n = succs.len();
    let h = dom.idom[t];
    if h == usize::MAX || h == t || !dom.dominates(h, t) {
        return None;
    }

    // Use `h`'s own loop body as scope if `h` is a loop header containing `t`,
    // otherwise the innermost enclosing loop of `h`.
    let scope_hdr = if loops.loop_body.get(&h).is_some_and(|b| b.contains(&t)) {
        Some(h)
    } else {
        loops.enclosing_loop[h]
    };
    let scope = scope_hdr.map(|lh| &loops.core_loop_body[&lh]);

    let m_h = match scope_hdr {
        Some(lh) => {
            let body = &loops.core_loop_body[&lh];
            let ip_h = loop_ipdom_cache
                .entry(lh)
                .or_insert_with(|| compute_loop_ipdom_cfg(n, lh, body, dom, succs, loop_exit));
            let m = ip_h[h];
            (m < n && body.contains(&m) && Some(m) != loop_exit.get(&lh).copied()).then_some(m)
        }
        None => {
            let m = ipdom[h];
            (m < n).then_some(m)
        }
    };

    let after_t = compute_after_set(t, h, m_h, scope, succs, dom);

    // Region `R` starts at `h`, stays inside `scope` and strictly dominated by `h`,
    // and never enters `after_t` or `m_h` or backedges to `h`/ancestors.
    let mut region = HashSet::new();
    region.insert(h);
    let mut stack = vec![h];
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if scope.is_some_and(|s| !s.contains(&v)) {
                continue;
            }
            if Some(v) == m_h || after_t.contains(&v) {
                continue;
            }
            if v == h || (dom.dominates(v, u) && dom.dominates(v, h)) {
                continue;
            }
            if !dom.dominates(h, v) {
                continue;
            }
            if region.insert(v) {
                stack.push(v);
            }
        }
    }

    let mut exits = Vec::new();
    let mut exit_set = HashSet::new();
    let mut exit_edges = Vec::new();
    let mut region_sorted: Vec<usize> = region.iter().copied().collect();
    region_sorted.sort_by_key(|&u| (dom.rpo_pos[u], u));
    for u in region_sorted {
        for &v in &succs[u] {
            if region.contains(&v) {
                continue;
            }
            if scope.is_some_and(|s| !s.contains(&v)) {
                continue;
            }
            if v == h || (dom.dominates(v, u) && dom.dominates(v, h)) {
                continue;
            }
            if exit_set.insert(v) {
                exits.push(v);
            }
            exit_edges.push((u, v));
        }
    }
    if exit_edges.is_empty() {
        return None;
    }

    // Place `m_h` last so the dispatch cascade merges into it cleanly.
    exits.sort_by_key(|&e| (usize::from(Some(e) == m_h), dom.rpo_pos[e], e));

    Some(OverlapCut {
        h,
        m_h,
        region,
        exits,
        exit_edges,
    })
}

#[allow(clippy::too_many_arguments)]
fn find_overlapping_selection_join(
    blocks: &[Vec<LlvmInst>],
    succs: &[Vec<usize>],
    dom: &DomInfo,
    loops: &LoopInfo,
    loop_exit: &HashMap<usize, usize>,
    ipdom: &[usize],
    loop_ipdom_cache: &mut HashMap<usize, Vec<usize>>,
) -> Option<OverlapCut> {
    let n = blocks.len();
    let is_split_hdr = |b: usize| -> bool {
        if !loops.loop_latches.contains_key(&b) {
            return false;
        }
        let m_opt = loop_exit.get(&b).copied();
        matches!(
            blocks[b].last(),
            Some(LlvmInst::BrCond {
                true_bb, false_bb, ..
            }) if true_bb != false_bb && Some(*true_bb) != m_opt && Some(*false_bb) != m_opt
        )
    };
    let arm_is_staying = |h: usize, s: usize| -> bool { loops.core_loop_body[&h].contains(&s) };
    let reaches_node = |start: usize, goal: usize| -> bool {
        let mut seen = HashSet::new();
        let mut st = vec![start];
        while let Some(u) = st.pop() {
            if !seen.insert(u) {
                continue;
            }
            if u == goal {
                return true;
            }
            for &v in &succs[u] {
                st.push(v);
            }
        }
        false
    };
    let is_direct_term = |x: usize| -> bool {
        matches!(
            blocks[x].last(),
            Some(LlvmInst::Ret(_) | LlvmInst::Unreachable)
        )
    };

    // Collect every interior join target `t` that is exited directly from some
    // selection construct headed by `s` without `s` dominating `t`.
    let mut cand_targets: Vec<usize> = Vec::new();
    let mut cand_set: HashSet<usize> = HashSet::new();

    for &s in &dom.rpo {
        let Some(LlvmInst::BrCond {
            true_bb, false_bb, ..
        }) = blocks[s].last()
        else {
            continue;
        };
        if true_bb == false_bb {
            continue;
        }
        if loops.loop_latches.contains_key(&s) && !is_split_hdr(s) {
            continue;
        }
        let t_arm = *true_bb;
        let f_arm = *false_bb;
        let encl = if is_split_hdr(s) {
            Some(s)
        } else {
            loops.enclosing_loop[s]
        };
        let lmerge_opt = encl.and_then(|lh| loop_exit.get(&lh).copied());

        let m_opt = if let Some(lh) = encl {
            let t_stay = arm_is_staying(lh, t_arm);
            let f_stay = arm_is_staying(lh, f_arm);
            if t_stay != f_stay {
                Some(if t_stay { t_arm } else { f_arm })
            } else if !t_stay && !f_stay {
                None
            } else {
                let m_g = ipdom[s];
                if m_g < n && Some(m_g) != lmerge_opt && loops.loop_body[&lh].contains(&m_g) {
                    Some(m_g)
                } else {
                    let body = &loops.core_loop_body[&lh];
                    let ip_h = loop_ipdom_cache.entry(lh).or_insert_with(|| {
                        compute_loop_ipdom_cfg(n, lh, body, dom, succs, loop_exit)
                    });
                    let m_h = ip_h[s];
                    (m_h < n && body.contains(&m_h)).then_some(m_h)
                }
            }
        } else {
            let m_g = ipdom[s];
            if m_g < n {
                Some(m_g)
            } else {
                let t_shared = is_direct_term(t_arm)
                    && dom.preds[t_arm].len() > 1
                    && reaches_node(f_arm, t_arm);
                let f_shared = is_direct_term(f_arm)
                    && dom.preds[f_arm].len() > 1
                    && reaches_node(t_arm, f_arm);
                if t_shared != f_shared {
                    Some(if t_shared { t_arm } else { f_arm })
                } else {
                    let t_priv = dom.preds[t_arm].len() == 1 && is_direct_term(t_arm);
                    let f_priv = dom.preds[f_arm].len() == 1 && is_direct_term(f_arm);
                    if t_priv != f_priv {
                        Some(if f_priv { t_arm } else { f_arm })
                    } else {
                        None
                    }
                }
            }
        };

        // Walk `s`'s selection construct and find non-structured exits.
        let mut seen = HashSet::new();
        let mut wl = vec![s];
        seen.insert(s);
        while let Some(u) = wl.pop() {
            for &v in &succs[u] {
                if Some(v) == m_opt {
                    continue;
                }
                if let Some(lh) = encl
                    && !loops.core_loop_body[&lh].contains(&v)
                {
                    continue;
                }
                if dom.dominates(v, u) && dom.dominates(v, s) {
                    continue;
                }
                if dom.dominates(s, v) {
                    if seen.insert(v) {
                        wl.push(v);
                    }
                } else if cand_set.insert(v) {
                    cand_targets.push(v);
                }
            }
        }
    }

    if cand_targets.is_empty() {
        return None;
    }

    // Prefer a sink-first candidate (one whose `after_t` contains no other candidate),
    // innermost `h = idom[t]` first, then latest `t` in RPO.
    let mut ranked: Vec<(bool, usize, usize, usize)> = Vec::with_capacity(cand_targets.len());
    for &t in &cand_targets {
        let h = dom.idom[t];
        if h == usize::MAX || h == t || !dom.dominates(h, t) {
            continue;
        }
        let scope_hdr = if loops.loop_body.get(&h).is_some_and(|b| b.contains(&t)) {
            Some(h)
        } else {
            loops.enclosing_loop[h]
        };
        let scope = scope_hdr.map(|lh| &loops.core_loop_body[&lh]);
        let m_h = match scope_hdr {
            Some(lh) => {
                let body = &loops.core_loop_body[&lh];
                let ip_h = loop_ipdom_cache
                    .entry(lh)
                    .or_insert_with(|| compute_loop_ipdom_cfg(n, lh, body, dom, succs, loop_exit));
                let m = ip_h[h];
                (m < n && body.contains(&m) && Some(m) != loop_exit.get(&lh).copied()).then_some(m)
            }
            None => {
                let m = ipdom[h];
                (m < n).then_some(m)
            }
        };
        let after_t = compute_after_set(t, h, m_h, scope, succs, dom);
        let reaches_other_cand = cand_targets
            .iter()
            .any(|&other| other != t && after_t.contains(&other));
        ranked.push((
            reaches_other_cand,
            usize::MAX - dom.rpo_pos[h],
            usize::MAX - dom.rpo_pos[t],
            t,
        ));
    }
    ranked.sort_unstable();

    let mut chosen = ranked.first().map(|&(_, _, _, t)| t)?;
    let mut peel_guard = HashSet::new();
    while peel_guard.insert(chosen) {
        let cut = build_overlap_cut(
            chosen,
            dom,
            succs,
            loops,
            loop_exit,
            ipdom,
            loop_ipdom_cache,
        )?;
        // If `exits` has >= 3 targets and some exit `e1` reaches another non-last exit `e2`,
        // peel `e2` first so the dispatch cascade stays strictly nested without creating a
        // fresh overlapping selection.
        let mut peel_next = None;
        if cut.exits.len() >= 3 {
            let scope_hdr = if loops
                .loop_body
                .get(&cut.h)
                .is_some_and(|b| b.contains(&cut.exits[0]))
            {
                Some(cut.h)
            } else {
                loops.enclosing_loop[cut.h]
            };
            let scope = scope_hdr.map(|lh| &loops.core_loop_body[&lh]);
            let non_last = &cut.exits[..cut.exits.len() - 1];
            'outer: for &e1 in &cut.exits {
                let reach = compute_after_set(e1, cut.h, cut.m_h, scope, succs, dom);
                for &e2 in non_last {
                    if e2 != e1 && Some(e2) != cut.m_h && reach.contains(&e2) {
                        let e2_h = dom.idom[e2];
                        if e2_h != usize::MAX && e2_h != e2 && dom.dominates(e2_h, e2) {
                            peel_next = Some(e2);
                            break 'outer;
                        }
                    }
                }
            }
        }
        if let Some(next_t) = peel_next {
            chosen = next_t;
        } else {
            return Some(cut);
        }
    }
    None
}

fn rewrite_overlapping_selection(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    dom: &DomInfo,
    loops: &LoopInfo,
    meta: &mut NormalizedCfgMeta,
    cut: OverlapCut,
) -> Result<(), ShaderBridgeError> {
    let k = cut.exits.len();
    let pre_merge = alloc_block(func);
    let mut dispatch_bbs = vec![pre_merge];
    let mut dispatch_pred_for: HashMap<usize, usize> = HashMap::new();

    // Create edge-splitting trampolines for every redirected edge `(orig_u -> orig_target)`.
    let mut tramp_records: Vec<(usize, usize, usize)> = Vec::with_capacity(cut.exit_edges.len());
    let mut all_tramps: Vec<usize> = Vec::with_capacity(cut.exit_edges.len());
    let mut tramp_set: HashSet<usize> = HashSet::with_capacity(cut.exit_edges.len());
    for &(u, v) in &cut.exit_edges {
        let tramp = alloc_block(func);
        func.blocks[tramp].push(LlvmInst::Br { dest: pre_merge });
        redirect_term_edge(&mut func.blocks[u], v, tramp);
        // Preserve single-exit membership for any loop whose boundary edge we just split.
        for (&lh, body) in &loops.loop_body {
            if body.contains(&u) && !body.contains(&v) {
                meta.extra_loop_body.entry(lh).or_default().push(tramp);
            }
        }
        tramp_records.push((u, v, tramp));
        all_tramps.push(tramp);
        tramp_set.insert(tramp);
    }

    // Build selector `OpPhi` and dispatch chain from `pre_merge` to `cut.exits`.
    let mut pre_merge_phis: Vec<LlvmInst> = Vec::new();
    match k {
        1 => {
            let dest = cut.exits[0];
            func.blocks[pre_merge].push(LlvmInst::Br { dest });
            dispatch_pred_for.insert(dest, pre_merge);
        }
        2 => {
            let ty_i1 = ensure_int_ty(types, 1);
            let c_true = alloc_int_const(func, ty_i1, 1);
            let c_false = alloc_int_const(func, ty_i1, 0);
            let sel_phi = alloc_val(func, ty_i1);
            let incoming = tramp_records
                .iter()
                .map(|&(_, target, tramp)| {
                    (
                        if target == cut.exits[0] {
                            c_true
                        } else {
                            c_false
                        },
                        tramp,
                    )
                })
                .collect();
            pre_merge_phis.push(LlvmInst::Phi {
                res_id: sel_phi,
                ty: ty_i1,
                incoming,
            });
            func.blocks[pre_merge].push(LlvmInst::BrCond {
                cond: sel_phi,
                true_bb: cut.exits[0],
                false_bb: cut.exits[1],
            });
            dispatch_pred_for.insert(cut.exits[0], pre_merge);
            dispatch_pred_for.insert(cut.exits[1], pre_merge);
        }
        _ => {
            let ty_i32 = ensure_int_ty(types, 32);
            let ty_i1 = ensure_int_ty(types, 1);
            let exit_code: HashMap<usize, u64> = cut
                .exits
                .iter()
                .enumerate()
                .map(|(i, &e)| (e, i as u64))
                .collect();
            let sel_phi = alloc_val(func, ty_i32);
            let incoming = tramp_records
                .iter()
                .map(|&(_, target, tramp)| {
                    (alloc_int_const(func, ty_i32, exit_code[&target]), tramp)
                })
                .collect();
            pre_merge_phis.push(LlvmInst::Phi {
                res_id: sel_phi,
                ty: ty_i32,
                incoming,
            });
            let mut cur_bb = pre_merge;
            for i in 0..k - 1 {
                let target = cut.exits[i];
                let false_bb = if i + 2 == k {
                    cut.exits[k - 1]
                } else {
                    let nb = alloc_block(func);
                    dispatch_bbs.push(nb);
                    nb
                };
                let c_id = alloc_int_const(func, ty_i32, i as u64);
                let eq_id = alloc_val(func, ty_i1);
                func.blocks[cur_bb].push(LlvmInst::Cmp {
                    res_id: eq_id,
                    lhs: sel_phi,
                    rhs: c_id,
                    pred: ICMP_EQ,
                });
                func.blocks[cur_bb].push(LlvmInst::BrCond {
                    cond: eq_id,
                    true_bb: target,
                    false_bb,
                });
                dispatch_pred_for.insert(target, cur_bb);
                if i + 2 == k {
                    dispatch_pred_for.insert(false_bb, cur_bb);
                }
                cur_bb = false_bb;
            }
        }
    }

    let dispatch_set: HashSet<usize> = dispatch_bbs.iter().copied().collect();

    // Lift exit `OpPhi`s from every target in `cut.exits` into `pre_merge`,
    // keeping non-redirected incoming predecessors (e.g. loop-latch backedges) intact.
    for &e_bb in &cut.exits {
        let mut by_orig_u: HashMap<usize, usize> = HashMap::new();
        for &(orig_u, orig_target, tramp) in &tramp_records {
            if orig_target == e_bb {
                by_orig_u.insert(orig_u, tramp);
            }
        }
        if by_orig_u.is_empty() {
            continue;
        }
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
            let mut matched_by_tramp: HashMap<usize, usize> = HashMap::new();
            let mut kept_incoming: Vec<(usize, usize)> = Vec::new();
            for (val, pred) in orig_incoming {
                if let Some(&tramp) = by_orig_u.get(&pred) {
                    matched_by_tramp.insert(tramp, val);
                } else {
                    kept_incoming.push((val, pred));
                }
            }
            if matched_by_tramp.is_empty() {
                continue;
            }
            if !is_liftable_scalar_ty(types, ty) {
                return Err(ShaderBridgeError::UnsupportedDxil("non-scalar PHI in DXIL"));
            }
            let lifted_val = if all_tramps.len() == 1 {
                matched_by_tramp[&all_tramps[0]]
            } else {
                let d_phi_id = alloc_val(func, ty);
                let mut zero_opt: Option<usize> = None;
                let mut d_incoming = Vec::with_capacity(all_tramps.len());
                for &tramp in &all_tramps {
                    let v = if let Some(&mv) = matched_by_tramp.get(&tramp) {
                        mv
                    } else {
                        *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
                    };
                    d_incoming.push((v, tramp));
                }
                pre_merge_phis.push(LlvmInst::Phi {
                    res_id: d_phi_id,
                    ty,
                    incoming: d_incoming,
                });
                d_phi_id
            };
            kept_incoming.push((lifted_val, d_pred_for_e));
            if let LlvmInst::Phi { incoming, .. } = &mut func.blocks[e_bb][pi] {
                *incoming = kept_incoming;
            }
        }
    }

    // Lift any non-Phi SSA value defined inside `R \ {H}` that is used outside
    // `R ∪ tramp_set ∪ dispatch_set` at a point it no longer dominates after the rewrite.
    if all_tramps.len() > 1 {
        let succs_after = build_succs(&func.blocks)?;
        let dom_after = DomInfo::compute(&succs_after);

        let mut candidates: HashMap<usize, (usize, usize)> = HashMap::new();
        for &bb in &cut.region {
            if bb == cut.h {
                continue;
            }
            if tramp_records.iter().all(|&(u, _, _)| dom.dominates(bb, u)) {
                continue;
            }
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
                    && !dom_after.dominates(def_bb, use_bb)
                    && need_set.insert(v)
                {
                    need_lift.push(v);
                }
            };
            for (bb, insts) in func.blocks.iter().enumerate() {
                if cut.region.contains(&bb) || tramp_set.contains(&bb) || dispatch_set.contains(&bb)
                {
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
                                if !cut.region.contains(&pred) {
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
                            "branch without structured merge block in DXIL",
                        ));
                    }
                    let d_phi_id = alloc_val(func, ty);
                    let mut zero_opt: Option<usize> = None;
                    let mut incoming = Vec::with_capacity(all_tramps.len());
                    for &(orig_u, _, tramp) in &tramp_records {
                        let v = if dom.dominates(def_bb, orig_u) {
                            vid
                        } else {
                            *zero_opt.get_or_insert_with(|| alloc_zero_const(types, func, ty))
                        };
                        incoming.push((v, tramp));
                    }
                    pre_merge_phis.push(LlvmInst::Phi {
                        res_id: d_phi_id,
                        ty,
                        incoming,
                    });
                    remaps.push((vid, def_bb, d_phi_id));
                }

                for bb in 0..func.blocks.len() {
                    if cut.region.contains(&bb)
                        || tramp_set.contains(&bb)
                        || dispatch_set.contains(&bb)
                    {
                        continue;
                    }
                    for inst in &mut func.blocks[bb] {
                        if let LlvmInst::Phi { incoming, .. } = inst {
                            for (v, pred) in incoming.iter_mut() {
                                if !cut.region.contains(pred) {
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
    }

    if !pre_merge_phis.is_empty() {
        pre_merge_phis.append(&mut func.blocks[pre_merge]);
        func.blocks[pre_merge] = pre_merge_phis;
    }

    Ok(())
}

/// Normalize overlapping acyclic selection diamonds (e.g. short-circuit `&&`/`||`
/// and shared-tail `if-else` with early-return bypass) using a bounded fixed-point loop.
pub(super) fn normalize_overlapping_selections(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
    meta: &mut NormalizedCfgMeta,
) -> Result<(), ShaderBridgeError> {
    for _ in 0..MAX_SEL_NORM_ITERS {
        if func.blocks.len() > MAX_SEL_NORM_BLOCKS {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "branch without structured merge block in DXIL",
            ));
        }
        let succs = build_succs(&func.blocks)?;
        let dom = DomInfo::compute(&succs);
        let loops = find_natural_loops(&succs, &dom, &meta.extra_loop_body)?;
        let loop_exit = compute_loop_exits_cfg(succs.len(), &loops, &succs, &dom)?;
        let ipdom = compute_forward_ipdom_cfg(succs.len(), &dom, &succs, &loop_exit);
        let mut loop_ipdom_cache = HashMap::new();

        let Some(cut) = find_overlapping_selection_join(
            &func.blocks,
            &succs,
            &dom,
            &loops,
            &loop_exit,
            &ipdom,
            &mut loop_ipdom_cache,
        ) else {
            return Ok(());
        };

        rewrite_overlapping_selection(types, func, &dom, &loops, meta, cut)?;
    }

    Err(ShaderBridgeError::UnsupportedDxil(
        "branch without structured merge block in DXIL",
    ))
}
