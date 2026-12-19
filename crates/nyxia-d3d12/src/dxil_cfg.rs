//! Clean-room DXIL structured control-flow normalization for Issue #225.
//!
//! Lowers LLVM 3.7 `switch` terminators (`LlvmInst::Switch`) and normalizes
//! multi-exit and multi-level-break natural loops into strictly `Br` / `BrCond`
//! / `Ret` / `Unreachable` CFGs suitable for [`crate::dxil::DxilCfg::analyze`].

use std::collections::{HashMap, HashSet, VecDeque};

use crate::dxil::{
    LlvmConst, LlvmFunction, LlvmInst, LlvmType, instruction_result_id, substitute_value_in_inst,
};
use crate::shader::ShaderBridgeError;

/// Maximum number of explicit `case` entries accepted in a single DXIL `switch`.
pub(crate) const MAX_SWITCH_CASES: usize = 256;

/// Maximum number of distinct exit targets accepted for a single natural loop.
pub(crate) const MAX_LOOP_EXITS: usize = 64;

/// Maximum instruction count of a non-dominated terminating exit leaf block
/// eligible for bounded cloning during multi-exit loop normalization.
pub(crate) const MAX_CLONED_EXIT_INSTS: usize = 8;

/// Maximum fixed-point iterations allowed in overlapping acyclic selection normalization.
pub(crate) const MAX_SEL_NORM_ITERS: usize = 256;

/// Maximum basic block count allowed during overlapping acyclic selection normalization.
pub(crate) const MAX_SEL_NORM_BLOCKS: usize = 4096;

/// Maximum fixed-point iterations allowed in irreducible-CFG normalization.
pub(crate) const MAX_IRRED_ITERS: usize = 32;

/// Maximum distinct entry blocks allowed in a single irreducible SCC dispatch loop.
pub(crate) const MAX_IRRED_ENTRIES: usize = 16;

/// Maximum basic block count allowed during irreducible-CFG normalization.
pub(crate) const MAX_IRRED_BLOCKS: usize = 4096;

/// Maximum number of disjoint switch targets lowered with a linear `BrCond`
/// cascade before switching to a balanced binary search tree over sorted literals.
const LINEAR_SWITCH_GROUP_LIMIT: usize = 8;

/// LLVM integer comparison predicates (`ICMP_EQ`, `ICMP_ULT`).
const ICMP_EQ: u64 = 32;
const ICMP_ULT: u64 = 36;

/// LLVM binary operator opcodes (`And`, `Or`).
const BINOP_AND: u64 = 10;
const BINOP_OR: u64 = 11;

/// Extra loop membership produced by [`normalize_cfg`] for exit trampolines
/// that do not reach their enclosing loop's latches on backwards traversal.
///
/// Key: loop header block index. Value: list of trampoline block indices that
/// belong to that loop's construct for exit/merge accounting and act as exiting
/// (non-staying) arms in `DxilCfg`.
#[derive(Clone, Debug, Default)]
pub(crate) struct NormalizedCfgMeta {
    pub(crate) extra_loop_body: HashMap<usize, Vec<usize>>,
}

/// Normalize `func` in place: lower all `LlvmInst::Switch` terminators,
/// rewrite irreducible multi-entry SCCs into controlled single-entry dispatch loops,
/// rewrite multi-exit / multi-level-break loops into single-level, single-exit
/// loops, and normalize overlapping acyclic selection diamonds into strictly
/// nested structured selections.
pub(crate) fn normalize_cfg(
    types: &mut Vec<LlvmType>,
    func: &mut LlvmFunction,
) -> Result<NormalizedCfgMeta, ShaderBridgeError> {
    if func.blocks.is_empty() {
        return Ok(NormalizedCfgMeta::default());
    }
    lower_switches(types, func)?;
    normalize_irreducible_cfgs(types, func)?;
    let mut meta = normalize_multi_exit_loops(types, func)?;
    normalize_overlapping_selections(types, func, &mut meta)?;
    Ok(meta)
}

fn ensure_int_ty(types: &mut Vec<LlvmType>, width: u32) -> usize {
    if let Some(idx) = types
        .iter()
        .position(|t| matches!(t, LlvmType::Integer(w) if *w == width))
    {
        return idx;
    }
    let idx = types.len();
    types.push(LlvmType::Integer(width));
    idx
}

fn alloc_val(func: &mut LlvmFunction, ty: usize) -> usize {
    let id = func.val_types.len();
    func.val_types.push(ty);
    id
}

fn alloc_int_const(func: &mut LlvmFunction, ty: usize, val: u64) -> usize {
    let id = alloc_val(func, ty);
    func.consts.insert(id, LlvmConst::Int(ty, val as i64));
    id
}

fn alloc_zero_const(types: &[LlvmType], func: &mut LlvmFunction, ty: usize) -> usize {
    let id = alloc_val(func, ty);
    let c = match types.get(ty) {
        Some(LlvmType::Integer(_)) => LlvmConst::Int(ty, 0),
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double) => LlvmConst::Float(0),
        _ => LlvmConst::Null(ty),
    };
    func.consts.insert(id, c);
    id
}

fn alloc_block(func: &mut LlvmFunction) -> usize {
    let idx = func.blocks.len();
    func.blocks.push(Vec::new());
    idx
}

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

/// Replace every incoming pair `(v, old_pred)` with `(v, new_pred)` in `target_bb`'s phis.
fn replace_phi_pred(
    blocks: &mut [Vec<LlvmInst>],
    target_bb: usize,
    old_pred: usize,
    new_pred: usize,
) {
    if old_pred == new_pred {
        return;
    }
    for inst in &mut blocks[target_bb] {
        if let LlvmInst::Phi { incoming, .. } = inst {
            for (_, pred) in incoming.iter_mut() {
                if *pred == old_pred {
                    *pred = new_pred;
                }
            }
        } else {
            break;
        }
    }
}

/// Replace every incoming pair `(v, old_pred)` with one `(v, p)` per `p` in `new_preds`.
fn dup_phi_pred(
    blocks: &mut [Vec<LlvmInst>],
    target_bb: usize,
    old_pred: usize,
    new_preds: &[usize],
) {
    if new_preds.is_empty() {
        return;
    }
    if new_preds.len() == 1 {
        replace_phi_pred(blocks, target_bb, old_pred, new_preds[0]);
        return;
    }
    for inst in &mut blocks[target_bb] {
        if let LlvmInst::Phi { incoming, .. } = inst {
            let mut out = Vec::with_capacity(incoming.len() + new_preds.len());
            for &(v, pred) in incoming.iter() {
                if pred == old_pred {
                    for &np in new_preds {
                        out.push((v, np));
                    }
                } else {
                    out.push((v, pred));
                }
            }
            *incoming = out;
        } else {
            break;
        }
    }
}

/// Redirect terminator successor `old_target` -> `new_target` in block `u`.
fn redirect_term_edge(block: &mut [LlvmInst], old_target: usize, new_target: usize) {
    match block.last_mut() {
        Some(LlvmInst::Br { dest }) => {
            if *dest == old_target {
                *dest = new_target;
            }
        }
        Some(LlvmInst::BrCond {
            true_bb, false_bb, ..
        }) => {
            if *true_bb == old_target {
                *true_bb = new_target;
            }
            if *false_bb == old_target {
                *false_bb = new_target;
            }
        }
        Some(LlvmInst::Switch {
            default_bb, cases, ..
        }) => {
            if *default_bb == old_target {
                *default_bb = new_target;
            }
            for (_, bb) in cases.iter_mut() {
                if *bb == old_target {
                    *bb = new_target;
                }
            }
        }
        _ => {}
    }
}

/// Replace `u`'s terminator successor on a single branch slot (`Br` or `BrCond` arm).
fn term_targets(block: &[LlvmInst]) -> Vec<usize> {
    let mut out = Vec::new();
    match block.last() {
        Some(LlvmInst::Br { dest }) => out.push(*dest),
        Some(LlvmInst::BrCond {
            true_bb, false_bb, ..
        }) => {
            out.push(*true_bb);
            if *false_bb != *true_bb {
                out.push(*false_bb);
            }
        }
        Some(LlvmInst::Switch {
            default_bb, cases, ..
        }) => {
            out.push(*default_bb);
            for &(_, bb) in cases {
                if !out.contains(&bb) {
                    out.push(bb);
                }
            }
        }
        _ => {}
    }
    out
}

fn build_succs(blocks: &[Vec<LlvmInst>]) -> Result<Vec<Vec<usize>>, ShaderBridgeError> {
    let n = blocks.len();
    let mut succs = vec![Vec::new(); n];
    for (i, bb) in blocks.iter().enumerate() {
        match bb.last() {
            Some(LlvmInst::Br { dest }) => {
                if *dest >= n {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL branch target out of bounds",
                    ));
                }
                succs[i].push(*dest);
            }
            Some(LlvmInst::BrCond {
                true_bb, false_bb, ..
            }) => {
                if *true_bb >= n || *false_bb >= n {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL branch target out of bounds",
                    ));
                }
                succs[i].push(*true_bb);
                if *false_bb != *true_bb {
                    succs[i].push(*false_bb);
                }
            }
            Some(LlvmInst::Switch {
                default_bb, cases, ..
            }) => {
                if *default_bb >= n {
                    return Err(ShaderBridgeError::Malformed(
                        "DXIL branch target out of bounds",
                    ));
                }
                succs[i].push(*default_bb);
                for &(_, cbb) in cases {
                    if cbb >= n {
                        return Err(ShaderBridgeError::Malformed(
                            "DXIL branch target out of bounds",
                        ));
                    }
                    if !succs[i].contains(&cbb) {
                        succs[i].push(cbb);
                    }
                }
            }
            Some(LlvmInst::UnsupportedTerminator(_)) => {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "unsupported terminator in DXIL",
                ));
            }
            _ => {}
        }
    }
    Ok(succs)
}

struct DomInfo {
    reachable: Vec<bool>,
    rpo: Vec<usize>,
    rpo_pos: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    dom_tin: Vec<usize>,
    dom_tout: Vec<usize>,
}

fn compute_idom_from_rpo(
    n: usize,
    root: usize,
    rpo: &[usize],
    rpo_pos: &[usize],
    preds: &[Vec<usize>],
) -> Vec<usize> {
    let mut idom = vec![usize::MAX; n];
    idom[root] = root;
    let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
        while b1 != b2 {
            while rpo_pos[b1] > rpo_pos[b2] {
                b1 = idom[b1];
            }
            while rpo_pos[b2] > rpo_pos[b1] {
                b2 = idom[b2];
            }
        }
        b1
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo {
            if b == root {
                continue;
            }
            let mut iter = preds[b].iter().copied().filter(|&p| idom[p] != usize::MAX);
            let Some(first_p) = iter.next() else {
                continue;
            };
            let mut new_idom = first_p;
            for p in iter {
                new_idom = intersect(p, new_idom, &idom);
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

impl DomInfo {
    fn compute(succs: &[Vec<usize>]) -> Self {
        let n = succs.len();
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        reachable[0] = true;
        while let Some((u, idx)) = stack.last_mut() {
            let u = *u;
            if *idx < succs[u].len() {
                let v = succs[u][*idx];
                *idx += 1;
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(u);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = postorder.into_iter().rev().collect();
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let mut preds = vec![Vec::new(); n];
        for &u in &rpo {
            for &v in &succs[u] {
                if !preds[v].contains(&u) {
                    preds[v].push(u);
                }
            }
        }
        let idom = compute_idom_from_rpo(n, 0, &rpo, &rpo_pos, &preds);
        let mut dom_children = vec![Vec::new(); n];
        for &b in &rpo {
            if b != 0 && idom[b] != usize::MAX {
                dom_children[idom[b]].push(b);
            }
        }
        let mut dom_tin = vec![usize::MAX; n];
        let mut dom_tout = vec![0; n];
        let mut timer = 0usize;
        let mut dstack: Vec<(usize, usize)> = vec![(0, 0)];
        dom_tin[0] = timer;
        timer += 1;
        while let Some((u, idx)) = dstack.last_mut() {
            let u = *u;
            if *idx < dom_children[u].len() {
                let c = dom_children[u][*idx];
                *idx += 1;
                dom_tin[c] = timer;
                timer += 1;
                dstack.push((c, 0));
            } else {
                dom_tout[u] = timer;
                dstack.pop();
            }
        }
        Self {
            reachable,
            rpo,
            rpo_pos,
            preds,
            idom,
            dom_tin,
            dom_tout,
        }
    }

    #[inline]
    fn dominates(&self, a: usize, b: usize) -> bool {
        a < self.reachable.len()
            && b < self.reachable.len()
            && self.reachable[a]
            && self.reachable[b]
            && self.dom_tin[a] <= self.dom_tin[b]
            && self.dom_tout[b] <= self.dom_tout[a]
    }
}

struct LoopInfo {
    core_loop_body: HashMap<usize, HashSet<usize>>,
    loop_body: HashMap<usize, HashSet<usize>>,
    enclosing_loop: Vec<Option<usize>>,
    loop_headers_rpo: Vec<usize>,
    loop_latches: HashMap<usize, Vec<usize>>,
}

fn find_natural_loops(
    succs: &[Vec<usize>],
    dom: &DomInfo,
    extra_loop_body: &HashMap<usize, Vec<usize>>,
) -> Result<LoopInfo, ShaderBridgeError> {
    let n = succs.len();
    let mut dfs_state = vec![0u8; n];
    let mut loop_latches: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut rstack: Vec<(usize, usize)> = vec![(0, 0)];
    dfs_state[0] = 1;
    while let Some((u, idx)) = rstack.last_mut() {
        let u = *u;
        if *idx < succs[u].len() {
            let v = succs[u][*idx];
            *idx += 1;
            match dfs_state[v] {
                0 => {
                    dfs_state[v] = 1;
                    rstack.push((v, 0));
                }
                1 => {
                    if !dom.dominates(v, u) {
                        return Err(ShaderBridgeError::UnsupportedDxil(
                            "irreducible control flow in DXIL",
                        ));
                    }
                    let latches = loop_latches.entry(v).or_default();
                    if !latches.contains(&u) {
                        latches.push(u);
                    }
                }
                _ => {}
            }
        } else {
            dfs_state[u] = 2;
            rstack.pop();
        }
    }

    let mut core_loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
    for (&h, latches) in &loop_latches {
        let mut body = HashSet::new();
        body.insert(h);
        let mut wl = Vec::new();
        for &l in latches {
            if body.insert(l) {
                wl.push(l);
            }
        }
        while let Some(cur) = wl.pop() {
            for &p in &dom.preds[cur] {
                if dom.reachable[p] && body.insert(p) {
                    wl.push(p);
                }
            }
        }
        core_loop_body.insert(h, body.clone());
        if let Some(extras) = extra_loop_body.get(&h) {
            for &e in extras {
                if e < n && dom.reachable[e] {
                    body.insert(e);
                }
            }
        }
        loop_body.insert(h, body);
    }

    let mut enclosing_loop = vec![None; n];
    for &b in &dom.rpo {
        enclosing_loop[b] = loop_body
            .iter()
            .filter(|&(&h, body)| h != b && body.contains(&b))
            .max_by_key(|&(&h, _)| dom.rpo_pos[h])
            .map(|(&h, _)| h);
    }

    let mut loop_headers_rpo: Vec<usize> = loop_latches.keys().copied().collect();
    loop_headers_rpo.sort_by_key(|&h| dom.rpo_pos[h]);

    Ok(LoopInfo {
        core_loop_body,
        loop_body,
        enclosing_loop,
        loop_headers_rpo,
        loop_latches,
    })
}

/// Forward reachability from `start` without traversing backedges to any node
/// that dominates `anchor_bb`, and stopping when hitting any node in `stop_set`
/// (other than `start` itself).
fn forward_reachable_stopping_at(
    start: usize,
    anchor_bb: usize,
    succs: &[Vec<usize>],
    dom: &DomInfo,
    stop_set: &HashSet<usize>,
    scope: Option<&HashSet<usize>>,
) -> HashSet<usize> {
    let mut visited = HashSet::new();
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if let Some(body) = scope
                && !body.contains(&v)
            {
                if stop_set.contains(&v) {
                    visited.insert(v);
                }
                continue;
            }
            if dom.dominates(v, u) && dom.dominates(v, anchor_bb) {
                continue;
            }
            if v == anchor_bb {
                continue;
            }
            if visited.insert(v) && !stop_set.contains(&v) {
                stack.push(v);
            }
        }
    }
    visited
}

fn ensure_fn_i32_alloca(types: &mut Vec<LlvmType>, func: &mut LlvmFunction) -> usize {
    let ty_i32 = ensure_int_ty(types, 32);
    let zero_id = alloc_int_const(func, ty_i32, 0);
    let ptr_id = alloc_val(func, ty_i32);
    let alloca_inst = LlvmInst::Alloca {
        res_id: ptr_id,
        elem_ty: ty_i32,
    };
    let store_inst = LlvmInst::Store {
        ptr: ptr_id,
        val: zero_id,
    };
    // Insert right at the start of entry block 0 (entry block has no phis).
    func.blocks[0].insert(0, store_inst);
    func.blocks[0].insert(0, alloca_inst);
    ptr_id
}

fn emit_masked_cond_if_needed(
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

fn emit_eq_any(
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
fn lower_switches(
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
fn lower_switch_plain_dispatch(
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
fn lower_single_switch(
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
fn emit_case_b_fallthrough(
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
fn normalize_multi_exit_loops(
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

/// Whether `ty` lowers to a scalar SPIR-V type permitted in `OpPhi` by `emit_dxil_spirv`.
fn is_liftable_scalar_ty(types: &[LlvmType], ty: usize) -> bool {
    matches!(
        types.get(ty),
        Some(LlvmType::Float | LlvmType::Half | LlvmType::Double | LlvmType::Integer(_))
    )
}

#[allow(clippy::too_many_arguments)]
fn contract_backedge_target_cfg(
    u: usize,
    v: usize,
    loop_exit: &HashMap<usize, usize>,
    stop_header: Option<usize>,
    scope: Option<&HashSet<usize>>,
    dom: &DomInfo,
) -> Option<usize> {
    let mut cur = v;
    let mut seen = HashSet::new();
    while dom.dominates(cur, u) {
        if Some(cur) == stop_header {
            return None;
        }
        if !seen.insert(cur) {
            return None;
        }
        let ex = *loop_exit.get(&cur)?;
        if scope.is_some_and(|body| !body.contains(&ex)) {
            return Some(ex);
        }
        cur = ex;
    }
    if scope.is_some_and(|body| !body.contains(&cur)) {
        return None;
    }
    Some(cur)
}

fn compute_forward_ipdom_cfg(
    n: usize,
    dom: &DomInfo,
    succs: &[Vec<usize>],
    loop_exit: &HashMap<usize, usize>,
) -> Vec<usize> {
    let vexit = n;
    let mut rev_succs = vec![Vec::new(); n + 1];
    let mut rev_preds = vec![Vec::new(); n + 1];
    for &u in &dom.rpo {
        let mut has_fwd = false;
        for &v in &succs[u] {
            let dest = if dom.dominates(v, u) {
                contract_backedge_target_cfg(u, v, loop_exit, None, None, dom)
            } else {
                Some(v)
            };
            if let Some(d) = dest {
                if !rev_preds[u].contains(&d) {
                    rev_succs[d].push(u);
                    rev_preds[u].push(d);
                }
                has_fwd = true;
            }
        }
        if !has_fwd {
            rev_succs[vexit].push(u);
            rev_preds[u].push(vexit);
        }
    }

    let mut rev_visited = vec![false; n + 1];
    let mut rev_post = Vec::with_capacity(n + 1);
    let mut rev_stack: Vec<(usize, usize)> = vec![(vexit, 0)];
    rev_visited[vexit] = true;
    while let Some((u, idx)) = rev_stack.last_mut() {
        let u = *u;
        if *idx < rev_succs[u].len() {
            let v = rev_succs[u][*idx];
            *idx += 1;
            if !rev_visited[v] {
                rev_visited[v] = true;
                rev_stack.push((v, 0));
            }
        } else {
            rev_post.push(u);
            rev_stack.pop();
        }
    }
    let rev_rpo: Vec<usize> = rev_post.into_iter().rev().collect();
    let mut rev_rpo_pos = vec![usize::MAX; n + 1];
    for (pos, &b) in rev_rpo.iter().enumerate() {
        rev_rpo_pos[b] = pos;
    }
    compute_idom_from_rpo(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
}

fn compute_loop_ipdom_cfg(
    n: usize,
    header: usize,
    body: &HashSet<usize>,
    dom: &DomInfo,
    succs: &[Vec<usize>],
    loop_exit: &HashMap<usize, usize>,
) -> Vec<usize> {
    let vexit = n;
    let mut rev_succs = vec![Vec::new(); n + 1];
    let mut rev_preds = vec![Vec::new(); n + 1];
    for &u in body {
        let mut has_fwd = false;
        for &v in &succs[u] {
            if !body.contains(&v) {
                continue;
            }
            let dest = if dom.dominates(v, u) {
                if v == header {
                    None
                } else {
                    contract_backedge_target_cfg(u, v, loop_exit, Some(header), Some(body), dom)
                }
            } else {
                Some(v)
            };
            if let Some(d) = dest {
                if !rev_preds[u].contains(&d) {
                    rev_succs[d].push(u);
                    rev_preds[u].push(d);
                }
                has_fwd = true;
            }
        }
        if !has_fwd {
            rev_succs[vexit].push(u);
            rev_preds[u].push(vexit);
        }
    }

    let mut rev_visited = vec![false; n + 1];
    let mut rev_post = Vec::with_capacity(body.len() + 1);
    let mut rev_stack: Vec<(usize, usize)> = vec![(vexit, 0)];
    rev_visited[vexit] = true;
    while let Some((u, idx)) = rev_stack.last_mut() {
        let u = *u;
        if *idx < rev_succs[u].len() {
            let v = rev_succs[u][*idx];
            *idx += 1;
            if !rev_visited[v] {
                rev_visited[v] = true;
                rev_stack.push((v, 0));
            }
        } else {
            rev_post.push(u);
            rev_stack.pop();
        }
    }
    let rev_rpo: Vec<usize> = rev_post.into_iter().rev().collect();
    let mut rev_rpo_pos = vec![usize::MAX; n + 1];
    for (pos, &b) in rev_rpo.iter().enumerate() {
        rev_rpo_pos[b] = pos;
    }
    compute_idom_from_rpo(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
}

fn compute_loop_exits_cfg(
    n: usize,
    loops: &LoopInfo,
    succs: &[Vec<usize>],
    dom: &DomInfo,
) -> Result<HashMap<usize, usize>, ShaderBridgeError> {
    let mut pre_exit_ipdom: Option<Vec<usize>> = None;
    let mut loop_exit = HashMap::new();
    for &h in &loops.loop_headers_rpo {
        let body = &loops.loop_body[&h];
        let mut exits = Vec::new();
        for &u in body {
            for &v in &succs[u] {
                if !body.contains(&v) && !exits.contains(&v) {
                    exits.push(v);
                }
            }
        }
        if exits.len() == 1 {
            loop_exit.insert(h, exits[0]);
        } else if exits.is_empty() {
            let empty_exits = HashMap::new();
            let fallback = pre_exit_ipdom
                .get_or_insert_with(|| compute_forward_ipdom_cfg(n, dom, succs, &empty_exits));
            let m = fallback[h];
            if m < n && !body.contains(&m) {
                loop_exit.insert(h, m);
            }
        } else {
            return Err(ShaderBridgeError::UnsupportedDxil(
                "loop without structured exit in DXIL",
            ));
        }
    }
    Ok(loop_exit)
}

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
fn normalize_overlapping_selections(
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
fn normalize_irreducible_cfgs(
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
