//! CFG adjacency, dominator trees, natural loops, and post-dominator analysis.

use std::collections::{HashMap, HashSet};

use crate::dxil::LlvmInst;
use crate::shader::ShaderBridgeError;

pub(super) fn build_succs(blocks: &[Vec<LlvmInst>]) -> Result<Vec<Vec<usize>>, ShaderBridgeError> {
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

pub(super) struct DomInfo {
    pub(super) reachable: Vec<bool>,
    pub(super) rpo: Vec<usize>,
    pub(super) rpo_pos: Vec<usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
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
    pub(super) fn compute(succs: &[Vec<usize>]) -> Self {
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
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        a < self.reachable.len()
            && b < self.reachable.len()
            && self.reachable[a]
            && self.reachable[b]
            && self.dom_tin[a] <= self.dom_tin[b]
            && self.dom_tout[b] <= self.dom_tout[a]
    }
}

pub(super) struct LoopInfo {
    pub(super) core_loop_body: HashMap<usize, HashSet<usize>>,
    pub(super) loop_body: HashMap<usize, HashSet<usize>>,
    pub(super) enclosing_loop: Vec<Option<usize>>,
    pub(super) loop_headers_rpo: Vec<usize>,
    pub(super) loop_latches: HashMap<usize, Vec<usize>>,
}

pub(super) fn find_natural_loops(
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
pub(super) fn forward_reachable_stopping_at(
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

pub(super) fn compute_forward_ipdom_cfg(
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

pub(super) fn compute_loop_ipdom_cfg(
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

pub(super) fn compute_loop_exits_cfg(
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
