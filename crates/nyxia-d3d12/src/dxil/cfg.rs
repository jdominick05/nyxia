use std::collections::HashMap;

use crate::shader::ShaderBridgeError;

use super::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum NodeId {
    Real(usize),
    Synth(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SynthKind {
    /// Selection-merge trampoline (emits first for equal owner RPO position).
    SelMerge = 0,
    /// Loop synthetic continue block (sole back-edge block to `H_hdr`).
    Continue = 1,
    /// Loop-merge trampoline when the natural exit is shared or non-dominated.
    LoopMerge = 2,
}

#[derive(Clone, Debug)]
pub(super) struct SynthBlock {
    pub(super) kind: SynthKind,
    /// DXIL block whose RPO position governs emission ordering among sibling trampolines.
    pub(super) owner: usize,
    /// Real DXIL block after which this synthetic block is emitted.
    pub(super) anchor: usize,
    /// Ultimate real DXIL destination block (for bottom-up `OpPhi` resolution).
    pub(super) ultimate_dest: usize,
    /// Next emitted node, or `None` for unreachable `OpUnreachable` merge blocks.
    pub(super) target: Option<NodeId>,
}

pub(super) struct DxilCfg {
    pub(super) rpo: Vec<usize>,
    pub(super) rpo_pos: Vec<usize>,
    pub(super) reachable: Vec<bool>,
    #[allow(dead_code)]
    pub(super) idom: Vec<usize>,
    /// DFS entry/exit times on the dominator tree for O(1) dominance queries.
    pub(super) dom_tin: Vec<usize>,
    pub(super) dom_tout: Vec<usize>,
    #[allow(dead_code)]
    pub(super) loop_latches: HashMap<usize, Vec<usize>>,
    #[allow(dead_code)]
    pub(super) loop_body: HashMap<usize, std::collections::HashSet<usize>>,
    /// Logical natural exit block per loop header (pre-trampoline).
    #[allow(dead_code)]
    pub(super) loop_exit: HashMap<usize, usize>,
    /// Emitted `OpLoopMerge` merge target node per loop header.
    pub(super) loop_merge_node: HashMap<usize, NodeId>,
    /// Emitted `OpLoopMerge` continue target node per loop header.
    pub(super) loop_cont_node: HashMap<usize, NodeId>,
    /// Loop headers split into `H_hdr` (`OpLoopMerge` + `OpBranch`) and `H_body`.
    /// Ordered: the emitter allocates one label per header while walking it.
    pub(super) loop_hdr_split: std::collections::BTreeSet<usize>,
    /// Emitted `OpSelectionMerge` target node per selection header block (or split `H_body`).
    pub(super) sel_merge_node: HashMap<usize, NodeId>,
    /// Synthetic blocks (`SelMerge`, `Continue`, `LoopMerge`) and their emission metadata.
    pub(super) synth_blocks: Vec<SynthBlock>,
    /// Anchor real block -> ordered list of `SynthBlock` indices to emit immediately after it.
    pub(super) synth_after: HashMap<usize, Vec<usize>>,
    /// Effective emitted target for every original CFG edge `(u, v)`.
    pub(super) edge_target: HashMap<(usize, usize), NodeId>,
}

impl DxilCfg {
    fn compute_idom(
        num_nodes: usize,
        entry: usize,
        rpo: &[usize],
        rpo_pos: &[usize],
        preds: &[Vec<usize>],
    ) -> Vec<usize> {
        let mut idom = vec![usize::MAX; num_nodes];
        idom[entry] = entry;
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
                if b == entry {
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

    #[inline]
    fn dominates_ts(
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
        a: usize,
        b: usize,
    ) -> bool {
        a < reachable.len()
            && b < reachable.len()
            && reachable[a]
            && reachable[b]
            && dom_tin[a] <= dom_tin[b]
            && dom_tout[b] <= dom_tout[a]
    }

    #[allow(dead_code)]
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        Self::dominates_ts(&self.reachable, &self.dom_tin, &self.dom_tout, a, b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn contract_backedge_target(
        u: usize,
        target: usize,
        loop_exit: &HashMap<usize, usize>,
        stop_header: Option<usize>,
        scope: Option<&std::collections::HashSet<usize>>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
    ) -> Option<usize> {
        let mut cur = target;
        let mut steps = 0usize;
        while Self::dominates_ts(reachable, dom_tin, dom_tout, cur, u) {
            if steps >= loop_exit.len() {
                return None;
            }
            steps += 1;
            if Some(cur) == stop_header {
                return None;
            }
            let &ex = loop_exit.get(&cur)?;
            if ex == cur {
                return None;
            }
            if scope.is_some_and(|body| !body.contains(&ex)) {
                return None;
            }
            cur = ex;
        }
        if scope.is_some_and(|body| !body.contains(&cur)) {
            return None;
        }
        Some(cur)
    }

    fn compute_forward_ipdom(
        n: usize,
        rpo: &[usize],
        succs: &[Vec<usize>],
        loop_exit: &HashMap<usize, usize>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
    ) -> Vec<usize> {
        let vexit = n;
        let mut rev_succs = vec![Vec::new(); n + 1];
        let mut rev_preds = vec![Vec::new(); n + 1];
        for &u in rpo {
            let mut has_fwd = false;
            for &v in &succs[u] {
                let dest = if Self::dominates_ts(reachable, dom_tin, dom_tout, v, u) {
                    Self::contract_backedge_target(
                        u, v, loop_exit, None, None, reachable, dom_tin, dom_tout,
                    )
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
        Self::compute_idom(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_loop_ipdom(
        n: usize,
        header: usize,
        body: &std::collections::HashSet<usize>,
        succs: &[Vec<usize>],
        loop_exit: &HashMap<usize, usize>,
        reachable: &[bool],
        dom_tin: &[usize],
        dom_tout: &[usize],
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
                let dest = if Self::dominates_ts(reachable, dom_tin, dom_tout, v, u) {
                    if v == header {
                        None
                    } else {
                        Self::contract_backedge_target(
                            u,
                            v,
                            loop_exit,
                            Some(header),
                            Some(body),
                            reachable,
                            dom_tin,
                            dom_tout,
                        )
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
        Self::compute_idom(n + 1, vexit, &rev_rpo, &rev_rpo_pos, &rev_preds)
    }

    fn is_unredirected_cont(bb: usize, loop_cont_node: &HashMap<usize, NodeId>) -> bool {
        loop_cont_node
            .values()
            .any(|&node| node == NodeId::Real(bb))
    }

    #[allow(dead_code)]
    pub(super) fn analyze(blocks: &[Vec<LlvmInst>]) -> Result<Self, ShaderBridgeError> {
        let empty = crate::dxil_cfg::NormalizedCfgMeta::default();
        Self::analyze_with_meta_and_cas(blocks, &empty, &[])
    }

    #[allow(dead_code)]
    pub(super) fn analyze_with_meta(
        blocks: &[Vec<LlvmInst>],
        meta: &crate::dxil_cfg::NormalizedCfgMeta,
    ) -> Result<Self, ShaderBridgeError> {
        Self::analyze_with_meta_and_cas(blocks, meta, &[])
    }

    #[allow(dead_code)]
    pub(super) fn analyze_with_cas_blocks(
        blocks: &[Vec<LlvmInst>],
        block_has_cas: &[bool],
    ) -> Result<Self, ShaderBridgeError> {
        let empty = crate::dxil_cfg::NormalizedCfgMeta::default();
        Self::analyze_with_meta_and_cas(blocks, &empty, block_has_cas)
    }

    pub(super) fn analyze_with_meta_and_cas(
        blocks: &[Vec<LlvmInst>],
        meta: &crate::dxil_cfg::NormalizedCfgMeta,
        block_has_cas: &[bool],
    ) -> Result<Self, ShaderBridgeError> {
        use std::cmp::Reverse;
        use std::collections::HashSet;

        let n = blocks.len();
        if n == 0 {
            return Err(ShaderBridgeError::Malformed(
                "DXIL function has no basic blocks",
            ));
        }

        // Pass 1: CFG build, reachability, RPO, dominators, and O(1) dominance timestamps.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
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
                Some(LlvmInst::Switch { .. }) => {
                    return Err(ShaderBridgeError::Malformed(
                        "unnormalized switch terminator reached DxilCfg::analyze",
                    ));
                }
                Some(LlvmInst::UnsupportedTerminator(_)) => {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "unsupported terminator in DXIL",
                    ));
                }
                _ => {}
            }
        }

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

        let idom = Self::compute_idom(n, 0, &rpo, &rpo_pos, &preds);

        let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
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

        let mut edge_target: HashMap<(usize, usize), NodeId> = HashMap::new();
        for &u in &rpo {
            for &v in &succs[u] {
                edge_target.insert((u, v), NodeId::Real(v));
            }
        }

        // Pass 2: Iterative DFS reducibility check & natural loop discovery.
        let mut dfs_state = vec![0u8; n]; // 0 = unvisited, 1 = active, 2 = finished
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
                        if !Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, u) {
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

        for latches in loop_latches.values_mut() {
            latches.sort_by_key(|&l| rpo_pos[l]);
        }

        let mut core_loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
        let mut loop_body: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (&h, latches) in &loop_latches {
            let mut body: HashSet<usize> = HashSet::new();
            body.insert(h);
            let mut wl = Vec::new();
            for &l in latches {
                if body.insert(l) {
                    wl.push(l);
                }
            }
            while let Some(cur) = wl.pop() {
                for &p in &preds[cur] {
                    if reachable[p] && body.insert(p) {
                        wl.push(p);
                    }
                }
            }
            core_loop_body.insert(h, body.clone());
            if let Some(extras) = meta.extra_loop_body.get(&h) {
                for &e in extras {
                    if e < n && reachable[e] {
                        body.insert(e);
                    }
                }
            }
            loop_body.insert(h, body);
        }

        // Strictly enclosing loop for each block (`h != b`).
        let mut enclosing_loop: Vec<Option<usize>> = vec![None; n];
        for &b in &rpo {
            enclosing_loop[b] = loop_body
                .iter()
                .filter(|&(&h, body)| h != b && body.contains(&b))
                .max_by_key(|&(&h, _)| rpo_pos[h])
                .map(|(&h, _)| h);
        }

        // Pass 3: Loop exit resolution (outermost-to-innermost).
        let mut loop_headers_rpo: Vec<usize> = loop_latches.keys().copied().collect();
        loop_headers_rpo.sort_by_key(|&h| rpo_pos[h]);

        let mut pre_exit_ipdom: Option<Vec<usize>> = None;
        let mut loop_exit: HashMap<usize, usize> = HashMap::new();
        for &h in &loop_headers_rpo {
            let body = &loop_body[&h];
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
                let fallback = pre_exit_ipdom.get_or_insert_with(|| {
                    Self::compute_forward_ipdom(
                        n,
                        &rpo,
                        &succs,
                        &empty_exits,
                        &reachable,
                        &dom_tin,
                        &dom_tout,
                    )
                });
                let m = fallback[h];
                if m < n && !body.contains(&m) {
                    loop_exit.insert(h, m);
                }
                // Otherwise leave `loop_exit` absent: Pass 6 synthesizes an `OpUnreachable`
                // `LoopMerge` for return-only / unreachable-only / infinite loops.
            } else {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "loop without structured exit in DXIL",
                ));
            }
        }

        // Enforce single-level loop exit: an inner loop may not exit directly outside its
        // enclosing loop's body (e.g. direct multi-level break to an outer loop's merge block).
        for &h in &loop_headers_rpo {
            if let Some(h_out) = enclosing_loop[h]
                && let Some(&ex) = loop_exit.get(&h)
                && !loop_body[&h_out].contains(&ex)
            {
                return Err(ShaderBridgeError::UnsupportedDxil(
                    "loop without structured exit in DXIL",
                ));
            }
        }

        // Pass 4: Global forward post-dominators (lazy per-loop post-dominators cached below).
        let ipdom = Self::compute_forward_ipdom(
            n, &rpo, &succs, &loop_exit, &reachable, &dom_tin, &dom_tout,
        );
        let mut loop_ipdom_cache: HashMap<usize, Vec<usize>> = HashMap::new();

        // Pass 5: Header split detection (Shape B) & initial synthetic continue blocks (Shape A1).
        let mut loop_hdr_split = std::collections::BTreeSet::new();
        for &h in &loop_headers_rpo {
            let m_opt = loop_exit.get(&h).copied();
            let cas_in_h = block_has_cas.get(h).copied().unwrap_or(false);
            match blocks[h].last() {
                Some(LlvmInst::BrCond {
                    true_bb, false_bb, ..
                }) if true_bb != false_bb
                    && ((Some(*true_bb) != m_opt && Some(*false_bb) != m_opt) || cas_in_h) =>
                {
                    loop_hdr_split.insert(h);
                }
                Some(LlvmInst::Br { .. }) if cas_in_h => {
                    loop_hdr_split.insert(h);
                }
                _ => {}
            }
        }

        let mut synth_blocks: Vec<SynthBlock> = Vec::new();
        let mut loop_cont_node: HashMap<usize, NodeId> = HashMap::new();

        let ensure_synth_cont = |h: usize,
                                 loop_latches: &HashMap<usize, Vec<usize>>,
                                 rpo_pos: &[usize],
                                 synth_blocks: &mut Vec<SynthBlock>,
                                 loop_cont_node: &mut HashMap<usize, NodeId>,
                                 edge_target: &mut HashMap<(usize, usize), NodeId>|
         -> usize {
            if let Some(&NodeId::Synth(cid)) = loop_cont_node.get(&h) {
                return cid;
            }
            let latches = &loop_latches[&h];
            let anchor = latches
                .iter()
                .copied()
                .max_by_key(|&l| rpo_pos[l])
                .unwrap_or(h);
            let cid = synth_blocks.len();
            synth_blocks.push(SynthBlock {
                kind: SynthKind::Continue,
                owner: h,
                anchor,
                ultimate_dest: h,
                target: Some(NodeId::Real(h)),
            });
            loop_cont_node.insert(h, NodeId::Synth(cid));
            for &l in latches {
                edge_target.insert((l, h), NodeId::Synth(cid));
            }
            cid
        };

        for &h in &loop_headers_rpo {
            let latches = &loop_latches[&h];
            let latch_is_br_cond = matches!(
                blocks[latches[0]].last(),
                Some(LlvmInst::BrCond {
                    true_bb, false_bb, ..
                }) if true_bb != false_bb
            );
            let latch_is_loop_hdr = loop_latches.contains_key(&latches[0]);
            let latch_is_other_loop_exit = loop_exit.values().any(|&ex| ex == latches[0]);
            let latch_in_inner_loop = loop_body.iter().any(|(&h_in, body)| {
                h_in != h && rpo_pos[h_in] > rpo_pos[h] && body.contains(&latches[0])
            });
            let latch_has_cas = block_has_cas.get(latches[0]).copied().unwrap_or(false);
            let needs_synth_cont = latches.len() > 1
                || latches[0] == h
                || latch_is_br_cond
                || latch_is_loop_hdr
                || latch_is_other_loop_exit
                || latch_in_inner_loop
                || latch_has_cas;
            if needs_synth_cont {
                ensure_synth_cont(
                    h,
                    &loop_latches,
                    &rpo_pos,
                    &mut synth_blocks,
                    &mut loop_cont_node,
                    &mut edge_target,
                );
            } else {
                loop_cont_node.insert(h, NodeId::Real(latches[0]));
            }
        }

        // Pass 6: Outermost-to-innermost merge claiming & trampoline synthesis.
        let mut claimed_real_merges: HashSet<usize> = HashSet::new();
        let mut loop_merge_node: HashMap<usize, NodeId> = HashMap::new();
        let mut sel_merge_node: HashMap<usize, NodeId> = HashMap::new();

        let arm_is_staying = |h: usize,
                              s: usize,
                              loop_cont_node: &HashMap<usize, NodeId>,
                              core_loop_body: &HashMap<usize, HashSet<usize>>|
         -> bool {
            (s == h && matches!(loop_cont_node.get(&h), Some(NodeId::Synth(_))))
                || core_loop_body[&h].contains(&s)
        };

        let emit_sel_merge_for_target =
            |b: usize,
             m: usize,
             encl: Option<usize>,
             lmerge_node_opt: Option<NodeId>,
             rpo: &[usize],
             rpo_pos: &[usize],
             succs: &[Vec<usize>],
             reachable: &[bool],
             dom_tin: &[usize],
             dom_tout: &[usize],
             loop_latches: &HashMap<usize, Vec<usize>>,
             loop_cont_node: &mut HashMap<usize, NodeId>,
             claimed_real_merges: &mut HashSet<usize>,
             synth_blocks: &mut Vec<SynthBlock>,
             edge_target: &mut HashMap<(usize, usize), NodeId>,
             sel_merge_node: &mut HashMap<usize, NodeId>| {
                let mut dom_m_sources = Vec::new();
                for &u in rpo {
                    if Self::dominates_ts(reachable, dom_tin, dom_tout, b, u)
                        && succs[u].contains(&m)
                    {
                        dom_m_sources.push(u);
                    }
                }
                let eff_m = dom_m_sources
                    .first()
                    .map(|&u| edge_target[&(u, m)])
                    .unwrap_or(NodeId::Real(m));
                let all_share_eff = dom_m_sources.iter().all(|&u| edge_target[&(u, m)] == eff_m);

                let can_claim_directly = all_share_eff
                    && eff_m == NodeId::Real(m)
                    && b != m
                    && Self::dominates_ts(reachable, dom_tin, dom_tout, b, m)
                    && !claimed_real_merges.contains(&m)
                    && !loop_latches.contains_key(&m)
                    && Some(NodeId::Real(m)) != lmerge_node_opt;

                if can_claim_directly {
                    let unredir_owner = loop_cont_node
                        .iter()
                        .find(|&(_, &node)| node == NodeId::Real(m))
                        .map(|(&lh, _)| lh);
                    if let Some(h2) = unredir_owner {
                        if encl == Some(h2) {
                            ensure_synth_cont(
                                h2,
                                loop_latches,
                                rpo_pos,
                                synth_blocks,
                                loop_cont_node,
                                edge_target,
                            );
                            claimed_real_merges.insert(m);
                            sel_merge_node.insert(b, NodeId::Real(m));
                            return Ok(());
                        }
                    } else {
                        claimed_real_merges.insert(m);
                        sel_merge_node.insert(b, NodeId::Real(m));
                        return Ok(());
                    }
                }

                // Shape D (or shared / non-dominated / loop-header / unrelated-continue merge):
                // synthesize a dedicated selection-merge trampoline anchored at the latest
                // redirected source block in RPO.
                let mut redir_edges: Vec<(usize, usize)> = Vec::new();
                for &u in rpo {
                    if !Self::dominates_ts(reachable, dom_tin, dom_tout, b, u) {
                        continue;
                    }
                    for &v in &succs[u] {
                        let cur = edge_target[&(u, v)];
                        if cur == eff_m && Some(cur) != lmerge_node_opt {
                            redir_edges.push((u, v));
                        }
                    }
                }
                if redir_edges.is_empty() {
                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ));
                }
                let anchor = redir_edges
                    .iter()
                    .map(|&(u, _)| u)
                    .max_by_key(|&u| rpo_pos[u])
                    .unwrap_or(b);
                let sid = synth_blocks.len();
                synth_blocks.push(SynthBlock {
                    kind: SynthKind::SelMerge,
                    owner: b,
                    anchor,
                    ultimate_dest: m,
                    target: Some(eff_m),
                });
                sel_merge_node.insert(b, NodeId::Synth(sid));
                for (u, v) in redir_edges {
                    edge_target.insert((u, v), NodeId::Synth(sid));
                }
                Ok(())
            };

        for &b in &rpo {
            // 1. If `b` is a loop header, claim or synthesize its `OpLoopMerge` target.
            if let Some(&ex) = loop_exit.get(&b) {
                let body = &loop_body[&b];
                let mut exit_sources: Vec<usize> = Vec::new();
                for &u in body {
                    if succs[u].contains(&ex) {
                        exit_sources.push(u);
                    }
                }
                exit_sources.sort_by_key(|&u| rpo_pos[u]);
                let eff_exit = exit_sources
                    .first()
                    .map(|&u| edge_target[&(u, ex)])
                    .unwrap_or(NodeId::Real(ex));
                let all_share_eff = exit_sources
                    .iter()
                    .all(|&u| edge_target[&(u, ex)] == eff_exit);

                let can_claim_loop_merge = all_share_eff
                    && eff_exit == NodeId::Real(ex)
                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, ex)
                    && b != ex
                    && !claimed_real_merges.contains(&ex)
                    && !Self::is_unredirected_cont(ex, &loop_cont_node)
                    && !loop_latches.contains_key(&ex);

                if can_claim_loop_merge {
                    claimed_real_merges.insert(ex);
                    loop_merge_node.insert(b, NodeId::Real(ex));
                } else {
                    let anchor = exit_sources
                        .iter()
                        .copied()
                        .max_by_key(|&u| rpo_pos[u])
                        .unwrap_or_else(|| {
                            body.iter()
                                .copied()
                                .max_by_key(|&u| rpo_pos[u])
                                .unwrap_or(b)
                        });
                    let mid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::LoopMerge,
                        owner: b,
                        anchor,
                        ultimate_dest: ex,
                        target: Some(eff_exit),
                    });
                    loop_merge_node.insert(b, NodeId::Synth(mid));
                    for u in exit_sources {
                        edge_target.insert((u, ex), NodeId::Synth(mid));
                    }
                }
            } else if loop_latches.contains_key(&b) {
                let body = &loop_body[&b];
                let anchor = body
                    .iter()
                    .copied()
                    .max_by_key(|&u| rpo_pos[u])
                    .unwrap_or(b);
                let mid = synth_blocks.len();
                synth_blocks.push(SynthBlock {
                    kind: SynthKind::LoopMerge,
                    owner: b,
                    anchor,
                    ultimate_dest: usize::MAX,
                    target: None,
                });
                loop_merge_node.insert(b, NodeId::Synth(mid));
            }

            // 2. If `b` needs `OpSelectionMerge`, resolve its merge target.
            let Some(LlvmInst::BrCond {
                true_bb, false_bb, ..
            }) = blocks[b].last()
            else {
                continue;
            };
            if true_bb == false_bb {
                continue;
            }
            if loop_latches.contains_key(&b) && !loop_hdr_split.contains(&b) {
                continue;
            }

            let t = *true_bb;
            let f = *false_bb;
            let encl = if loop_hdr_split.contains(&b) {
                Some(b)
            } else {
                enclosing_loop[b]
            };
            let lmerge_opt = encl.and_then(|h| loop_exit.get(&h).copied());
            let lmerge_node_opt = encl.map(|h| loop_merge_node[&h]);

            // Priority 1: Global forward post-dominator (when not colliding with loop exit).
            let mut skip_p1 = false;
            if let Some(h) = encl {
                let t_stay = arm_is_staying(h, t, &loop_cont_node, &core_loop_body);
                let f_stay = arm_is_staying(h, f, &loop_cont_node, &core_loop_body);
                if t_stay != f_stay || (!t_stay && !f_stay) {
                    skip_p1 = true;
                }
            }

            let m_global = ipdom[b];
            if !skip_p1
                && m_global < n
                && (encl.is_none()
                    || (Some(m_global) != lmerge_opt
                        && encl.is_some_and(|h| loop_body[&h].contains(&m_global))))
            {
                emit_sel_merge_for_target(
                    b,
                    m_global,
                    encl,
                    lmerge_node_opt,
                    &rpo,
                    &rpo_pos,
                    &succs,
                    &reachable,
                    &dom_tin,
                    &dom_tout,
                    &loop_latches,
                    &mut loop_cont_node,
                    &mut claimed_real_merges,
                    &mut synth_blocks,
                    &mut edge_target,
                    &mut sel_merge_node,
                )?;
                continue;
            }

            // Priority 2: Loop-scoped break/continue/local selection merge.
            if let Some(h) = encl {
                let t_stay = arm_is_staying(h, t, &loop_cont_node, &core_loop_body);
                let f_stay = arm_is_staying(h, f, &loop_cont_node, &core_loop_body);
                if t_stay != f_stay {
                    // Case 2a: One break/exit arm, one continuing/staying arm.
                    let cont_arm = if t_stay { t } else { f };
                    let cont_eff = edge_target[&(b, cont_arm)];
                    let cont_is_clean = cont_eff == NodeId::Real(cont_arm)
                        && cont_arm != h
                        && cont_arm != b
                        && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, cont_arm)
                        && !claimed_real_merges.contains(&cont_arm)
                        && !Self::is_unredirected_cont(cont_arm, &loop_cont_node)
                        && !loop_latches.contains_key(&cont_arm)
                        && Some(NodeId::Real(cont_arm)) != lmerge_node_opt;
                    if cont_is_clean {
                        claimed_real_merges.insert(cont_arm);
                        sel_merge_node.insert(b, NodeId::Real(cont_arm));
                    } else {
                        let sid = synth_blocks.len();
                        synth_blocks.push(SynthBlock {
                            kind: SynthKind::SelMerge,
                            owner: b,
                            anchor: b,
                            ultimate_dest: cont_arm,
                            target: Some(cont_eff),
                        });
                        sel_merge_node.insert(b, NodeId::Synth(sid));
                        edge_target.insert((b, cont_arm), NodeId::Synth(sid));
                    }
                    continue;
                } else if !t_stay && !f_stay {
                    // Case 2b: Both arms exit/break out of the loop.
                    let sid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::SelMerge,
                        owner: b,
                        anchor: b,
                        ultimate_dest: usize::MAX,
                        target: None,
                    });
                    sel_merge_node.insert(b, NodeId::Synth(sid));
                    continue;
                } else {
                    // Case 2c: Both arms stay inside loop `h`.
                    let body = &core_loop_body[&h];
                    let ipdom_h = loop_ipdom_cache.entry(h).or_insert_with(|| {
                        Self::compute_loop_ipdom(
                            n, h, body, &succs, &loop_exit, &reachable, &dom_tin, &dom_tout,
                        )
                    });
                    let m_h = ipdom_h[b];
                    if m_h < n && body.contains(&m_h) {
                        // `compute_loop_ipdom` skips backedges to `h`. If a block reachable
                        // from `b` inside `body` before `m_h` has a backedge to `h` already
                        // redirected to a synthetic trampoline owned outside `b`'s domination
                        // subtree (e.g. `Synth(sel_h)` created by a `loop_hdr_split` header),
                        // claiming `m_h` would leave that arm exiting `b`'s selection to a
                        // non-dominated outer block. Fall through to the `fwd_leaves`
                        // synthetic selection-merge path so those latch edges chain cleanly
                        // into `Synth(sel_h)`.
                        let mut valid_m_h = true;
                        let mut seen_chk = vec![false; n];
                        let mut cstack = vec![b];
                        seen_chk[b] = true;
                        while let Some(cur) = cstack.pop() {
                            if cur == m_h {
                                continue;
                            }
                            for &v in &succs[cur] {
                                if !body.contains(&v) {
                                    continue;
                                }
                                if v == h
                                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, h, cur)
                                {
                                    if let Some(&NodeId::Synth(sid)) = edge_target.get(&(cur, h))
                                        && loop_cont_node.get(&h) != Some(&NodeId::Synth(sid))
                                        && !Self::dominates_ts(
                                            &reachable,
                                            &dom_tin,
                                            &dom_tout,
                                            b,
                                            synth_blocks[sid].owner,
                                        )
                                    {
                                        valid_m_h = false;
                                        break;
                                    }
                                    continue;
                                }
                                if Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, cur) {
                                    continue;
                                }
                                if !seen_chk[v] {
                                    seen_chk[v] = true;
                                    cstack.push(v);
                                }
                            }
                            if !valid_m_h {
                                break;
                            }
                        }
                        if valid_m_h {
                            emit_sel_merge_for_target(
                                b,
                                m_h,
                                encl,
                                lmerge_node_opt,
                                &rpo,
                                &rpo_pos,
                                &succs,
                                &reachable,
                                &dom_tin,
                                &dom_tout,
                                &loop_latches,
                                &mut loop_cont_node,
                                &mut claimed_real_merges,
                                &mut synth_blocks,
                                &mut edge_target,
                                &mut sel_merge_node,
                            )?;
                            continue;
                        }
                    }

                    // Generalized per-branch `sel_merge_synth` when all forward leaves inside
                    // `loop_body[h]` reachable from `b` are latches of `h`.
                    let mut fwd_leaves = Vec::new();
                    let mut seen = vec![false; n];
                    let mut fstack = vec![b];
                    seen[b] = true;
                    while let Some(cur) = fstack.pop() {
                        let mut any_fwd = false;
                        for &v in &succs[cur] {
                            if !body.contains(&v) {
                                continue;
                            }
                            let dest =
                                if Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, cur) {
                                    if v == h {
                                        None
                                    } else {
                                        Self::contract_backedge_target(
                                            cur,
                                            v,
                                            &loop_exit,
                                            Some(h),
                                            Some(body),
                                            &reachable,
                                            &dom_tin,
                                            &dom_tout,
                                        )
                                    }
                                } else {
                                    Some(v)
                                };
                            if let Some(d) = dest {
                                any_fwd = true;
                                if !seen[d] {
                                    seen[d] = true;
                                    fstack.push(d);
                                }
                            }
                        }
                        if !any_fwd {
                            fwd_leaves.push(cur);
                        }
                    }

                    let latches = &loop_latches[&h];
                    if !fwd_leaves.is_empty()
                        && fwd_leaves.iter().all(|leaf| latches.contains(leaf))
                    {
                        ensure_synth_cont(
                            h,
                            &loop_latches,
                            &rpo_pos,
                            &mut synth_blocks,
                            &mut loop_cont_node,
                            &mut edge_target,
                        );
                        let latch_sources: Vec<usize> = latches
                            .iter()
                            .copied()
                            .filter(|&l| Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, l))
                            .collect();
                        if latch_sources.is_empty() {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "branch without structured merge block in DXIL",
                            ));
                        }
                        let eff_cont = edge_target[&(latch_sources[0], h)];
                        if latch_sources
                            .iter()
                            .any(|&l| edge_target[&(l, h)] != eff_cont)
                        {
                            return Err(ShaderBridgeError::UnsupportedDxil(
                                "branch without structured merge block in DXIL",
                            ));
                        }
                        let anchor = latch_sources
                            .iter()
                            .copied()
                            .max_by_key(|&l| rpo_pos[l])
                            .unwrap_or(b);
                        let sid = synth_blocks.len();
                        synth_blocks.push(SynthBlock {
                            kind: SynthKind::SelMerge,
                            owner: b,
                            anchor,
                            ultimate_dest: h,
                            target: Some(eff_cont),
                        });
                        sel_merge_node.insert(b, NodeId::Synth(sid));
                        for l in latch_sources {
                            edge_target.insert((l, h), NodeId::Synth(sid));
                        }
                        continue;
                    }

                    return Err(ShaderBridgeError::UnsupportedDxil(
                        "branch without structured merge block in DXIL",
                    ));
                }
            }

            // Priority 3: Outside any loop and no forward post-dominator.
            // Trap 4c: distinguish a private early-return arm (`preds.len() == 1`) from a
            // shared terminating merge block (`preds.len() > 1` reached from the other arm).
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
            let is_private_term = |x: usize| {
                !claimed_real_merges.contains(&x) && preds[x].len() == 1 && is_direct_term(x)
            };

            // Case 3b: Shared terminating merge block reachable from the opposite arm.
            let t_shared_merge = is_direct_term(t) && preds[t].len() > 1 && reaches_node(f, t);
            let f_shared_merge = is_direct_term(f) && preds[f].len() > 1 && reaches_node(t, f);
            if t_shared_merge != f_shared_merge {
                let m_shared = if t_shared_merge { t } else { f };
                emit_sel_merge_for_target(
                    b,
                    m_shared,
                    encl,
                    lmerge_node_opt,
                    &rpo,
                    &rpo_pos,
                    &succs,
                    &reachable,
                    &dom_tin,
                    &dom_tout,
                    &loop_latches,
                    &mut loop_cont_node,
                    &mut claimed_real_merges,
                    &mut synth_blocks,
                    &mut edge_target,
                    &mut sel_merge_node,
                )?;
                continue;
            }

            // Case 3a: One private terminating arm, one continuing arm.
            let t_priv = is_private_term(t);
            let f_priv = is_private_term(f);
            if t_priv != f_priv {
                let cont = if f_priv { t } else { f };
                let cont_eff = edge_target[&(b, cont)];
                let cont_is_clean = cont_eff == NodeId::Real(cont)
                    && cont != b
                    && Self::dominates_ts(&reachable, &dom_tin, &dom_tout, b, cont)
                    && !claimed_real_merges.contains(&cont)
                    && !Self::is_unredirected_cont(cont, &loop_cont_node)
                    && !loop_latches.contains_key(&cont);
                if cont_is_clean {
                    claimed_real_merges.insert(cont);
                    sel_merge_node.insert(b, NodeId::Real(cont));
                } else {
                    let sid = synth_blocks.len();
                    synth_blocks.push(SynthBlock {
                        kind: SynthKind::SelMerge,
                        owner: b,
                        anchor: b,
                        ultimate_dest: cont,
                        target: Some(cont_eff),
                    });
                    sel_merge_node.insert(b, NodeId::Synth(sid));
                    edge_target.insert((b, cont), NodeId::Synth(sid));
                }
                continue;
            }

            let sid = synth_blocks.len();
            synth_blocks.push(SynthBlock {
                kind: SynthKind::SelMerge,
                owner: b,
                anchor: b,
                ultimate_dest: usize::MAX,
                target: None,
            });
            sel_merge_node.insert(b, NodeId::Synth(sid));
        }

        // Pass 7: Placement ordering per anchor block.
        let mut synth_after: HashMap<usize, Vec<usize>> = HashMap::new();
        for (si, sb) in synth_blocks.iter().enumerate() {
            synth_after.entry(sb.anchor).or_default().push(si);
        }
        for list in synth_after.values_mut() {
            list.sort_by_key(|&si| {
                let sb = &synth_blocks[si];
                (Reverse(rpo_pos[sb.owner]), sb.kind as u8)
            });
        }

        let cfg = Self {
            rpo,
            rpo_pos,
            reachable,
            idom,
            dom_tin,
            dom_tout,
            loop_latches,
            loop_body,
            loop_exit,
            loop_merge_node,
            loop_cont_node,
            loop_hdr_split,
            sel_merge_node,
            synth_blocks,
            synth_after,
            edge_target,
        };
        cfg.verify_structured_selection_exits(blocks)?;
        Ok(cfg)
    }

    /// Post-analysis invariant check: no selection construct may exit to a block
    /// it does not dominate except via its own `sel_merge_node` or an enclosing
    /// loop's merge/continue target.
    fn verify_structured_selection_exits(
        &self,
        blocks: &[Vec<LlvmInst>],
    ) -> Result<(), ShaderBridgeError> {
        use std::collections::HashSet;

        for (&s, &sel_merge) in &self.sel_merge_node {
            let mut allowed_loop_nodes: HashSet<NodeId> = HashSet::new();
            for (&lh, body) in &self.loop_body {
                if (lh == s && self.loop_hdr_split.contains(&s)) || (lh != s && body.contains(&s)) {
                    if let Some(&lm) = self.loop_merge_node.get(&lh) {
                        allowed_loop_nodes.insert(lm);
                    }
                    if let Some(&lc) = self.loop_cont_node.get(&lh) {
                        allowed_loop_nodes.insert(lc);
                    }
                    allowed_loop_nodes.insert(NodeId::Real(lh));
                }
            }

            let mut seen_real: HashSet<usize> = HashSet::new();
            let mut seen_synth: HashSet<usize> = HashSet::new();
            seen_real.insert(s);
            let mut wl = vec![s];

            while let Some(u) = wl.pop() {
                let targets: [Option<usize>; 2] = match blocks[u].last() {
                    Some(LlvmInst::Br { dest }) => [Some(*dest), None],
                    Some(LlvmInst::BrCond {
                        true_bb, false_bb, ..
                    }) => {
                        if true_bb == false_bb {
                            [Some(*true_bb), None]
                        } else {
                            [Some(*true_bb), Some(*false_bb)]
                        }
                    }
                    _ => [None, None],
                };
                for v in targets.into_iter().flatten() {
                    let Some(&start_node) = self.edge_target.get(&(u, v)) else {
                        continue;
                    };
                    let mut node = start_node;
                    loop {
                        if node == sel_merge || allowed_loop_nodes.contains(&node) {
                            break;
                        }
                        match node {
                            NodeId::Real(w) => {
                                if !self.dominates(s, w) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "branch without structured merge block in DXIL",
                                    ));
                                }
                                if seen_real.insert(w) {
                                    wl.push(w);
                                }
                                break;
                            }
                            NodeId::Synth(sid) => {
                                if !seen_synth.insert(sid) {
                                    break;
                                }
                                let sb = &self.synth_blocks[sid];
                                if !self.dominates(s, sb.owner) {
                                    return Err(ShaderBridgeError::UnsupportedDxil(
                                        "branch without structured merge block in DXIL",
                                    ));
                                }
                                if let Some(next) = sb.target {
                                    node = next;
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
