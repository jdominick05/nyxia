# Design Plan: Bottom-Tested Loops, Header Selections, Latch Exits, and Nested Structured Merges in DXIL CFG

- **Issue:** `#199` (`feat(d3d12): support bottom-tested loops with header selections and latch exit branches in DXIL CFG`)
- **Status:** Planner design (0-CPU, read-only audit complete)
- **Scope:** `crates/nyxia-d3d12/src/dxil.rs`, new `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs`, `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` (append ignored E2E test), and `designs/dxil-cfg-do-while-plan.md`.
- **Clean-room basis:** Public SPIR-V 1.6 Specification (§2.11.1 Structured Control Flow), Khronos `spirv-val --target-env vulkan1.3` rules, and synthetic clean-room CFGs only.

---

## 1. Root-Cause Audit of Current `DxilCfg` and SPIR-V Emission

Auditing `DxilCfg::analyze` (`crates/nyxia-d3d12/src/dxil.rs`, lines 4240–4546), continue-block allocation (lines 5305–5325), and block/`OpPhi`/branch emission (lines 9897–10143) uncovered **six distinct structured-CFG defects** on valid, reducible DXIL shaders:

1. **Bottom-tested (`do-while`) latch with separate continue block (`Shape A2`) fails with `"branch without structured merge block in DXIL"`:**
   - CFG: `entry -> H; H -> ... -> L; L: br cond, exit, C; C: br H; exit: ret`.
   - `loop_latches[H] = [C]` and `loop_merge[H] = exit`.
   - Forward post-dominators drop the back-edge `C -> H`, so both `C` and `exit` connect to virtual exit `vexit`, giving `ipdom[L] = vexit`.
   - The fallback in `DxilCfg::analyze` checks `fwd_leaves.iter().all(|leaf| latches.contains(leaf))`. Because `fwd_leaves(L) = [exit, C]` and `exit` is not a latch, analysis errors with `"branch without structured merge block in DXIL"`.
2. **Bottom-tested (`do-while`) latch branching directly to `{exit, H}` (`Shape A1`) emits an illegal shared merge block (and breaks if redirected to `C_synth`):**
   - CFG: `entry -> H; H -> ... -> L; L: br cond, exit, H; exit: ret`.
   - Because `L -> H` is excluded as a back-edge, `L`'s sole forward successor is `exit`, so `ipdom[L] = exit` and current code records `sel_merge[L] = exit`.
   - That makes `exit` the merge block of **both** `H` (`OpLoopMerge %exit`) and `L` (`OpSelectionMerge %exit`), violating SPIR-V 1.6 unique-merge-block rules.
   - Redirecting `(L, H)` to a synthetic continue block without emitting a valid `OpSelectionMerge` on `L` also fails because `L` is then no longer a back-edge block.
3. **Early `break` inside a loop body (`Shape A3`) fails with `"branch without structured merge block in DXIL"`:**
   - CFG: `H -> ... -> B; B: br cond, exit, body_next; body_next -> ... -> C; C: br H`.
   - Same mechanism as Shape A2: `fwd_leaves(B) = [exit, C]`, so `ipdom[B] = vexit` and the latch-only fallback rejects `exit`.
   - The same failure occurs for multi-block break arms (`B: br cond, brk_block, body_next; brk_block -> ... -> exit`).
4. **Loop header with an interior conditional branch (`Shape B`) cannot hold both `OpLoopMerge` and `OpSelectionMerge`:**
   - CFG: `H` has a back-edge from `L`, `loop_merge[H] = exit`, and `H: br cond, arm_a, arm_b` where **both** `arm_a != exit` and `arm_b != exit`.
   - Current emission emits `OpLoopMerge %exit %cont; OpBranchConditional %cond %arm_a %arm_b` directly on `H` with no `OpSelectionMerge` and neither branch targeting `exit` or `%cont`.
   - In SPIR-V 1.6, one basic block cannot contain both `OpLoopMerge` and `OpSelectionMerge`; `H` must be split into `H_hdr` (`OpPhi`s + `OpLoopMerge` + `OpBranch %H_body`) and `H_body` (non-phi body + `OpSelectionMerge` + `OpBranchConditional`), with successor `OpPhi` predecessor labels remapped from `H` to `H_body`.
5. **Inner loop exit shared with an enclosing selection merge (`Shape C`) violates both strict dominance and unique merge blocks:**
   - CFG: `H_outer -> {A, J}; A -> H_in -> ... -> L_in -> {J, H_in}; J -> ... -> L_outer -> {exit, H_outer}`.
   - `H_outer_body` strictly dominates `J` and merges at `J`, while inner loop `H_in` has `exits = [J]`.
   - `H_in` does **not** strictly dominate `J` (bypassed by `H_outer_body -> J`), and `J` cannot simultaneously be the merge block of both `OpSelectionMerge` (`H_outer_body`) and `OpLoopMerge` (`H_in`).
   - `H_in` needs a synthetic loop-merge trampoline `M_loop[H_in] -> J`.
6. **Multiple early-exit / chained selection branches sharing an `ipdom` (`Shape D`) AND multiple `sel_merge_synth` branches inside one loop violate unique merge blocks and strict dominance:**
   - CFG: `B0: br c0, B1, E; B1: br c1, B2, E; B2: br c2, B3, E; B3 -> E; E: ret`.
   - `ipdom[B0] = ipdom[B1] = ipdom[B2] = E`. Only `B0` strictly dominates `E`; `B1` and `B2` neither strictly dominate `E` nor can share `E` as a merge block.
   - Similarly, `synth_pre_cont_lbl` in current `dxil.rs` is keyed by `loop_h` instead of the branch block `b`, so two branches inside the same loop hitting `sel_merge_synth` emit the same `OpSelectionMerge` target ID.
   - Each inner header requires its own dominated synthetic merge trampoline (`M_B2 -> M_B1 -> E`) with bottom-up `OpPhi` chain forwarding.

---

## 2. SPIR-V 1.6 §2.11.1 Structured Control Flow Invariants

Every emitted function must satisfy **all** of the following invariants under `spirv-val --target-env vulkan1.3`:

| # | Invariant | How This Design Guarantees It |
|---|---|---|
| I1 | Every `OpBranchConditional` with distinct targets is preceded by `OpLoopMerge` or `OpSelectionMerge`. | Every non-header `BrCond` (including latches in Shapes A1/A2 and split `H_body`) receives an `OpSelectionMerge`. Collapsed `t_lbl == f_lbl` emits `OpBranch` with no merge instruction. Zero reliance on the back-edge conditional exception. |
| I2 | No basic block contains both `OpLoopMerge` and `OpSelectionMerge`. | Any loop header `H` ending in `BrCond` where neither target equals `loop_merge[H]` is split into `H_hdr` (`OpLoopMerge` + `OpBranch %H_body`) and `H_body` (`OpSelectionMerge` + `OpBranchConditional`). |
| I3 | Every merge block is unique across all `OpLoopMerge` and `OpSelectionMerge` instructions in the function. | A `claimed_real_merges` set enforces at most one construct per real block ID; every additional or shared merge allocates a fresh synthetic trampoline ID. `M_sel` trampolines are keyed per branch block `b`, never per `loop_h`. |
| I4 | Every header strictly dominates its reachable merge block, and its loop header strictly dominates its continue target. | Claiming runs in RPO order (outermost-to-innermost). Any candidate not strictly dominated by its header (or already claimed, a continue target, or a loop header) receives a fresh trampoline strictly dominated by that header / loop body. |
| I5 | A continue target is never a merge block (of a selection or loop), is distinct from the loop merge block, and has the sole back-edge to the loop header whenever synthetic. | Loops with multiple latches, self-loops, conditional latches, loop-header latches, loop-merge latches, or latches selected as an inner `sel_merge` target get a dedicated `C_synth[H] -> H_hdr`. |
| I6 | Every selection construct nested inside a loop has its merge block inside that loop construct, and exits only through its merge block, an innermost-loop `break` (`loop_merge[H]`), `continue` (`cont[H]`), or function exit (`OpReturn`/`OpUnreachable`). | Loop-scoped selection analysis keeps `sel_merge` inside `loop_body[H]`; break arms jump directly to `loop_merge[H]` while the continuing arm merges at `M_sel[b]` outside the selection. Shape D trampolines prevent inner selections from jumping directly to an outer selection's merge block. |
| I7 | Block emission order places every block after its immediate dominator, and every `OpPhi` lists each actual emitted predecessor label exactly once with a dominating incoming value. | Real blocks emit in RPO; synthetic blocks emit after their anchor sorted by `(Reverse(rpo_pos[owner]), kind_rank)`. `OpPhi`s remap split-header outgoing edges (`H -> H_body`), resolve bottom-up across synthetic trampoline chains, deduplicate by emitted label, and emit coercions in the originating real block. |
| I8 | Irreducible CFGs, `switch` instructions, and loops without a structured exit are cleanly rejected as `UnsupportedDxil`. | An iterative DFS active-stack back-edge check rejects any cycle edge `(u, v)` where `!dominates(idom, 0, v, u)`. Multi-exit / multi-level-break loops are rejected rather than miscompiled. |

---

## 3. Data Structures and Unified Algorithm

All changes are internal to `crates/nyxia-d3d12/src/dxil.rs`.

### 3.1 New Internal Types

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NodeId {
    Real(usize),
    Synth(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SynthKind {
    /// Selection-merge trampoline (emits first for equal owner RPO position).
    SelMerge = 0,
    /// Loop synthetic continue block (sole back-edge block to `H_hdr`).
    Continue = 1,
    /// Loop-merge trampoline when the natural exit is shared or non-dominated.
    LoopMerge = 2,
}

struct SynthBlock {
    kind: SynthKind,
    /// DXIL block whose RPO position governs emission ordering among sibling trampolines.
    owner: usize,
    /// Real DXIL block after which this synthetic block is emitted.
    anchor: usize,
    /// Ultimate real DXIL destination block (for bottom-up `OpPhi` resolution).
    ultimate_dest: usize,
    /// Next emitted node, or `None` for unreachable `OpUnreachable` merge blocks.
    target: Option<NodeId>,
    /// Pre-allocated SPIR-V `OpLabel` ID.
    label: u32,
}
```

Updated `DxilCfg`:

```rust
struct DxilCfg {
    rpo: Vec<usize>,
    rpo_pos: Vec<usize>,
    reachable: Vec<bool>,
    idom: Vec<usize>,
    /// DFS entry/exit times on the dominator tree for O(1) dominance queries.
    dom_tin: Vec<usize>,
    dom_tout: Vec<usize>,
    loop_latches: HashMap<usize, Vec<usize>>,
    loop_body: HashMap<usize, HashSet<usize>>,
    innermost_loop: Vec<Option<usize>>,
    /// Logical natural exit block per loop header (pre-trampoline).
    loop_exit: HashMap<usize, usize>,
    /// Emitted `OpLoopMerge` merge target node per loop header.
    loop_merge_node: HashMap<usize, NodeId>,
    /// Emitted `OpLoopMerge` continue target node per loop header.
    loop_cont_node: HashMap<usize, NodeId>,
    /// Loop headers split into `H_hdr` (`OpLoopMerge` + `OpBranch`) and `H_body`.
    loop_hdr_split: HashSet<usize>,
    /// Emitted `OpSelectionMerge` target node per selection header block (or split `H_body`).
    sel_merge_node: HashMap<usize, NodeId>,
    /// Synthetic blocks (`SelMerge`, `Continue`, `LoopMerge`) and their emission metadata.
    synth_blocks: Vec<SynthBlock>,
    /// Anchor real block -> ordered list of `SynthBlock` indices to emit immediately after it.
    synth_after: HashMap<usize, Vec<usize>>,
    /// Effective emitted target for every original CFG edge `(u, v)`.
    edge_target: HashMap<(usize, usize), NodeId>,
}
```

> **Note:** `DxilCfg` remains private to `dxil.rs`; no public API changes are introduced. Replacing the old `loop_merge`/`sel_merge`/`sel_merge_synth` maps with unified `NodeId` maps removes the duplicated `synth_cont_lbl` / `synth_pre_cont_lbl` / `latch_redirect` plumbing from `emit_dxil_spirv`.

### 3.2 Pass-by-Pass Algorithm (`DxilCfg::analyze`)

All graph traversals are **iterative** (explicit `Vec` stacks; zero recursion) and bounded linearly in block count (synthetic blocks `<= 4 * n`).

#### Pass 1 — CFG Build, Reachability, RPO, Dominators, and O(1) Dominance Timestamps
- Validate terminator branch targets (`*dest < n`, `*true_bb < n`, `*false_bb < n`); reject `LlvmInst::UnsupportedSwitch`.
- Compute `succs`, `reachable`, `rpo`, `rpo_pos`, `preds`, and Cooper–Harvey–Kennedy `idom` (reusing existing `compute_idom`).
- Build dominator-tree children iteratively and record `dom_tin` / `dom_tout` so `dominates(a, b)` is `reachable[a] && reachable[b] && dom_tin[a] <= dom_tin[b] && dom_tout[b] <= dom_tout[a]`.
- Initialize `edge_target[(u, v)] = NodeId::Real(v)` for every reachable edge `(u, v)`.

#### Pass 2 — Reducibility Check & Natural Loop Discovery
- Run an iterative DFS from block `0` with `state: Vec<u8>` (`0 = unvisited`, `1 = active on stack`, `2 = finished`).
- For every edge `(u, v)` with `state[v] == 1` (true DFS back-edge):
  - If `!dominates(v, u)`, return `Err(ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL"))`.
  - Otherwise record `u` in `loop_latches[v]` (deduplicated).
- For each loop header `h`, compute `loop_body[h]` by iterative reverse walk from `loop_latches[h]` stopping at `h` (plus `h`).
- Assign `innermost_loop[b]` = loop `h` containing `b` with maximum `rpo_pos[h]`.

#### Pass 3 — Forward Post-Dominators & Lazy Loop-Scoped Post-Dominators
- Compute global forward post-dominators `ipdom` on reachable blocks with back-edges (`dominates(v, u)`) excluded, exactly as today.
- Provide a helper `compute_loop_ipdom(h)` (computed lazily and cached per loop `h` only when a branch inside `h` needs it):
  - Compute `can_reach_latch`: blocks in `loop_body[h]` that can reach any latch in `loop_latches[h]` via forward edges staying inside `loop_body[h]` (iterative reverse BFS from `loop_latches[h]` inside `loop_body[h]`).
  - Build the continuing-only subgraph over `can_reach_latch`: exclude back-edges to `h`, edges leaving `loop_body[h]`, and edges into pure break/exit blocks (`!can_reach_latch`).
  - Connect nodes with no remaining outgoing edges (i.e., latches of `h`) to virtual exit `vexit`, and compute `ipdom_h` with `compute_idom`.
- This cleanly ignores both pure `break` arms (`B -> exit`) and multi-block `break` arms (`B -> brk1 -> brk2 -> exit`) when locating the true continuing reconvergence point inside a loop.

#### Pass 4 — Loop Exit Resolution (`loop_exit[h]`)
- For each loop header `h` in ascending `rpo_pos[h]` (outermost-to-innermost):
  - Collect `exits`: distinct `v ∉ loop_body[h]` with an edge `(u, v)` from some `u ∈ loop_body[h]`.
  - If `exits.len() == 1`: set `loop_exit[h] = exits[0]`.
  - Else if `exits.is_empty()`:
    - If `ipdom[h] < n` and `!loop_body[h].contains(&ipdom[h])`, set `loop_exit[h] = ipdom[h]`.
    - Else return `Err(ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL"))`.
  - Else (`exits.len() > 1`):
    - Multi-exit loops (or direct multi-level breaks out of an inner loop to an outer loop's merge block) cannot be emitted directly in SPIR-V 1.6 without restructuring; return `Err(ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL"))`.
  - Verify single-level exit: for every inner loop `h_in` nested inside `h`, check `loop_exit[h_in] ∈ loop_body[h] || loop_exit[h_in] == loop_exit[h]` — wait: if an inner loop exits straight to `loop_exit[h]`, it is a **multi-level break** in SPIR-V 1.6 and must be rejected as `UnsupportedDxil("loop without structured exit in DXIL")` unless restructured through a break trampoline to `h`'s merge (rejecting it keeps this slice tight and provably sound).

#### Pass 5 — Header Split Detection (`Shape B`) & Initial Synthetic Continue Blocks (`Shape A1`)
- For each loop header `h` with `m = loop_exit[h]`:
  - If `blocks[h].last()` is `BrCond { true_bb, false_bb, .. }` with `true_bb != false_bb`:
    - If `*true_bb != m && *false_bb != m`:
      - Mark `loop_hdr_split.insert(h)` (`H` will be split into `H_hdr` and `H_body`).
- Initial `needs_synth_cont` set: insert loop header `h` if **any** of:
  - `latches.len() > 1` (multi-latch),
  - `latches[0] == h` (self-loop),
  - `blocks[latches[0]].last()` is `BrCond { true_bb, false_bb, .. }` with `true_bb != false_bb` (**Shape A1**: latch exit-vs-continue branch — eliminates reliance on the back-edge conditional exception),
  - `loop_latches.contains_key(&latches[0])` (latch is itself a loop header),
  - `loop_exit.values().any(|&ex| ex == latches[0])` (latch is a loop exit target of another loop).
- For every `h` in `needs_synth_cont`, call `ensure_synth_cont(h)`:
  - Allocates `SynthBlock { kind: Continue, owner: h, anchor: last_latch_rpo(h), ultimate_dest: h, target: Some(NodeId::Real(h)), .. }`.
  - Sets `loop_cont_node[h] = NodeId::Synth(cid)`.
  - For every `l` in `loop_latches[h]`, updates `edge_target[(l, h)] = NodeId::Synth(cid)`.
- For loops not in `needs_synth_cont`, `loop_cont_node[h] = NodeId::Real(latches[0])`.

#### Pass 6 — Outermost-to-Innermost Merge Claiming & Trampoline Synthesis (`Shapes A, B, C, D`)
Maintain `claimed_real_merges: HashSet<usize>` and `last_dom: Vec<usize>` (for each block `b`, the block `u` with `dominates(b, u)` having maximum `rpo_pos[u]`).

Iterate `b` in **`rpo` order** (outermost-to-innermost):

1. **If `b` is a loop header (`loop_exit.contains_key(&b)`):**
   - Inspect all exit edges `(u, ex)` where `u ∈ loop_body[b]` and `ex == loop_exit[b]`.
   - Find the set of distinct current effective exit targets `{ edge_target[(u, ex)] }`.
   - Note: because an enclosing selection `outer_b` (with `rpo_pos[outer_b] < rpo_pos[b]`) may already have redirected `edge_target[(u, ex)]` to `Synth(M_outer)` (Shape D wrapping a loop!), the common effective exit is `eff_exit`:
     - If `eff_exit == NodeId::Real(ex)` AND `dominates(b, ex)` AND `b != ex` AND `!claimed_real_merges.contains(&ex)` AND `!is_unredirected_cont(ex)` AND `!loop_latches.contains_key(&ex)`:
       - Claim `claimed_real_merges.insert(ex)`.
       - Set `loop_merge_node[b] = NodeId::Real(ex)`.
     - Else (**Shape C**, or exit is shared/non-dominated/loop-header/continue-target, or already redirected to `M_outer`):
       - Allocate `M_loop = SynthBlock { kind: LoopMerge, owner: b, anchor: last_in_body_rpo(b), ultimate_dest: ex, target: Some(eff_exit), .. }`.
       - Set `loop_merge_node[b] = NodeId::Synth(M_loop)`.
       - Redirect every `(u, ex)` with `u ∈ loop_body[b]` to `NodeId::Synth(M_loop)`.

2. **If `b` needs `OpSelectionMerge`** (i.e., `blocks[b].last()` is `BrCond { true_bb, false_bb, .. }` with `true_bb != false_bb`, AND either `!loop_latches.contains_key(&b)` OR `loop_hdr_split.contains(&b)`):
   - Let `encl = innermost_loop[b]` (for a split loop header `b`, **`encl = Some(b)`** because `H_body` is inside `b`'s loop construct!).
   - Let `lmerge_opt = encl.map(|h| loop_exit[h])`.
   - Let `lmerge_node_opt = encl.map(|h| loop_merge_node[h])`.
   - Determine whether `t = *true_bb` and `f = *false_bb` are **staying** or **break/exit** arms when `encl = Some(h)`:
     - An arm `s` is **continuing/staying** iff `(s == h && loop_cont_node[h].is_synth())` OR `(loop_body[h].contains(&s) && can_reach_latch[h].contains(&s))`.
     - Otherwise `s` is a **break/exit** arm.
   - **Priority 1 — Forward `ipdom[b]` exists (`m = ipdom[b] < n`):**
     - Check whether `m` is valid as a loop-exit collision (Shape A1: `encl.is_some() && Some(m) == lmerge_opt` OR one arm is break/exit and the other is staying). If so, **skip to Priority 2** (do **not** merge at the loop exit!).
     - Otherwise, check whether `encl` is `None` or `loop_body[h].contains(&m)`:
       - Let `eff_m = edge_target[(b, ...)]` if `b` directly targets `m`, else the common effective target of edges from `dom(b)` originally targeting `m` (usually `NodeId::Real(m)` or an enclosing `M_outer`).
       - If `eff_m == NodeId::Real(m)` AND `b != m` AND `dominates(b, m)` AND `!claimed_real_merges.contains(&m)` AND `!loop_latches.contains_key(&m)` AND `Some(NodeId::Real(m)) != lmerge_node_opt`:
         - If `m` is an unredirected sole latch of some loop `h2`:
           - If `encl == Some(h2)` (same loop, matching the existing `sole_latch_sel_merge_target` regression): call `ensure_synth_cont(h2)` so `m` is no longer a continue target, claim `m`, and set `sel_merge_node[b] = NodeId::Real(m)`.
           - Else: synthesize `M_sel` trampoline below (avoiding mutating an unrelated loop's continue target).
         - Else: claim `m`, set `sel_merge_node[b] = NodeId::Real(m)`.
       - Else (**Shape D** — shared, non-dominated, loop-header, or already-redirected merge `eff_m`):
         - Allocate `M_sel = SynthBlock { kind: SelMerge, owner: b, anchor: last_dom[b], ultimate_dest: m, target: Some(eff_m), .. }`.
         - Set `sel_merge_node[b] = NodeId::Synth(M_sel)`.
         - For every `u` with `dominates(b, u)` and every original edge `(u, v)` with `edge_target[(u, v)] == eff_m`:
           - Wait: do **not** redirect an edge `(u, v)` that is a loop-merge exit of `encl` itself unless `eff_m` is inside `encl` (already verified by `loop_body[h].contains(&m)`).
           - Update `edge_target[(u, v)] = NodeId::Synth(M_sel)`.
   - **Priority 2 — Inside loop `h` (`encl = Some(h)`), handle break/continue/loop-local merges (`Shapes A1, A2, A3, sel_merge_synth`):**
     - **Case 2a (Exactly one arm `brk_arm` is break/exit, and the other arm `cont_arm` is staying):**
       - Let `cont_eff = edge_target[(b, cont_arm)]`.
       - Can we merge directly at `cont_arm`? Only when `cont_eff == NodeId::Real(cont_arm)` AND `cont_arm != h` AND `dominates(b, cont_arm)` AND `!claimed_real_merges.contains(&cont_arm)` AND `!is_unredirected_cont(cont_arm)` AND `!loop_latches.contains_key(&cont_arm)` AND `Some(NodeId::Real(cont_arm)) != lmerge_node_opt`:
         - If yes: claim `cont_arm`, set `sel_merge_node[b] = NodeId::Real(cont_arm)`.
         - If no (**Shape A1** where `cont_eff == C_synth[h]`, **Shape A2** where `cont_arm == C` is a continue target, **Shape A3** where `cont_arm` is shared/loop-header/non-dominated):
           - Allocate `M_sel = SynthBlock { kind: SelMerge, owner: b, anchor: b, ultimate_dest: cont_arm_ultimate, target: Some(cont_eff), .. }` (where `cont_arm_ultimate = h` if `cont_arm == h`, else `cont_arm`).
           - Set `sel_merge_node[b] = NodeId::Synth(M_sel)`.
           - Redirect **only** `edge_target[(b, cont_arm)] = NodeId::Synth(M_sel)` (leaving `(b, brk_arm)` untouched as a direct break to `loop_merge[h]` or entry into the break arm!).
     - **Case 2b (Both arms are break/exit arms):**
       - Allocate unreachable merge block `M_unreach = SynthBlock { kind: SelMerge, owner: b, anchor: b, ultimate_dest: usize::MAX, target: None, .. }`.
       - Set `sel_merge_node[b] = NodeId::Synth(M_unreach)`.
     - **Case 2c (Both arms are staying inside `loop_body[h]`):**
       - Query `m_h = compute_loop_ipdom(h)[b]`.
       - If `m_h < n` and `loop_body[h].contains(&m_h)`:
         - Apply the exact same clean-claim-or-`M_sel`-trampoline logic as Priority 1 targeting `m_h` (with `anchor: last_dom_in_loop`).
       - Else check generalized `sel_merge_synth`: if all forward leaves reachable from `b` inside `can_reach_latch[h]` are in `loop_latches[h]`:
         - Call `ensure_synth_cont(h)` if not already created.
         - Let `eff_cont = current common effective target` of edges from `dom(b)` going to `loop_cont_node[h]` (handles nested `sel_merge_synth` branches inside the same loop!).
         - Allocate a **per-branch unique** `M_sel = SynthBlock { kind: SelMerge, owner: b, anchor: last_latch_dom(b, h), ultimate_dest: h, target: Some(eff_cont), .. }`.
         - Set `sel_merge_node[b] = NodeId::Synth(M_sel)`.
         - Redirect every `(u, h)` with `dominates(b, u)` whose `edge_target[(u, h)] == eff_cont` to `NodeId::Synth(M_sel)`.
       - Else: return `Err(ShaderBridgeError::UnsupportedDxil("branch without structured merge block in DXIL"))`.
   - **Priority 3 — Outside any loop (`encl == None`) and `ipdom[b] == vexit`:**
     - Both arms terminate the function (`OpReturn` / `OpUnreachable`) without reconverging (irreducible CFGs were already rejected in Pass 2).
     - Allocate unreachable merge block `M_unreach = SynthBlock { kind: SelMerge, owner: b, anchor: b, ultimate_dest: usize::MAX, target: None, .. }`.
     - Set `sel_merge_node[b] = NodeId::Synth(M_unreach)`.

#### Pass 7 — Placement Ordering (`synth_after`)
- For every real block `k`, sort `synth_after[k]` by **`(Reverse(rpo_pos[s.owner]), s.kind as u8)`**.
- Why this single sort key satisfies every trampoline edge:
  - Nested `M_sel[inner] -> M_sel[outer]`: `rpo_pos[inner] > rpo_pos[outer]` ⇒ `M_sel[inner]` emits first.
  - Break/latch `M_sel[L] -> C_synth[H]`: `rpo_pos[L] > rpo_pos[H]` ⇒ `M_sel[L]` emits first.
  - Inner loop exit `M_loop[H_in] -> M_sel[outer]`: `rpo_pos[H_in] > rpo_pos[outer]` ⇒ `M_loop[H_in]` emits first.
  - Nested continues `C_synth[H_in] -> ... -> C_synth[H_outer]`: `rpo_pos[H_in] > rpo_pos[H_outer]` ⇒ `C_synth[H_in]` emits first.
  - Same-owner split header: `M_sel` (0) < `C_synth` (1) < `M_loop` (2).
- Verify one edge case: when `b` is a `Case 2a` multi-block break arm (`b -> brk1 -> brk2 -> exit`, false arm `cont_arm`), `M_sel[b]` is anchored at `b`, so emission order is `b, M_sel[b], brk1, brk2, cont_arm`. `b` strictly dominates `M_sel[b]`, `brk1`, and `brk2`, so all dominance rules hold.

#### Pass 8 — Emission, Header Splitting, and Unified Bottom-Up `OpPhi` Resolution
1. **Label helper:**
   - `node_lbl(NodeId::Real(bb)) = bb_lbls[bb]`
   - `node_lbl(NodeId::Synth(i)) = synth_blocks[i].label`
   - `outgoing_lbl(NodeId::Real(bb)) = loop_hdr_body_lbl.get(&bb).copied().unwrap_or(bb_lbls[bb])`
   - `outgoing_lbl(NodeId::Synth(i)) = synth_blocks[i].label`
2. **Pre-allocate `loop_hdr_body_lbl[h]`** for each `h` in `loop_hdr_split`.
3. **Instruction & terminator emission per real block `bb`:**
   - `bb_hdr_term[bb]` (only when `loop_hdr_split.contains(&bb)`):
     - `OpLoopMerge <node_lbl(loop_merge_node[bb])> <node_lbl(loop_cont_node[bb])> None`
     - `OpBranch <loop_hdr_body_lbl[bb]>`
   - `bb_term[bb]`:
     - On `Br { dest }`: emit `OpLoopMerge` (only if loop header & unsplit), then `OpBranch <node_lbl(edge_target[(bb, dest)])>`.
     - On `BrCond { cond, true_bb, false_bb }`:
       - Compute `t_lbl = node_lbl(edge_target[(bb, true_bb)])`, `f_lbl = node_lbl(edge_target[(bb, false_bb)])`.
       - **Collapse safeguard:** if `t_lbl == f_lbl`, emit `OpBranch <t_lbl>` with **no** merge instruction.
       - Else emit:
         - If `loop_merge_node.contains_key(&bb) && !loop_hdr_split.contains(&bb)`: `OpLoopMerge <node_lbl(loop_merge_node[bb])> <node_lbl(loop_cont_node[bb])> None`.
         - Else if `sel_merge_node.contains_key(&bb)`: `OpSelectionMerge <node_lbl(sel_merge_node[bb])> None`.
         - Then `OpBranchConditional <cond_bool> <t_lbl> <f_lbl>`.
4. **Unified bottom-up `OpPhi` resolution:**
   - For each `(v, phi_id, dst_s, incoming)` in `pending_phis`:
     - Resolve & coerce each reachable `(val_id, pred_bb)` (inserting any needed `coerce_scalar` into `bb_insts[pred_bb]`, which executes in `H_body` if `pred_bb` is split — still dominating all successors!).
     - Seed `val_from_node[(NodeId::Real(pred_bb))] = coerced_id` (first entry wins if duplicate).
     - Gather all `SynthBlock` indices `S` with `S.ultimate_dest == v` and process them in topological order (respecting `S_prev.target == Some(NodeId::Synth(S_next))`, naturally matching emission order):
       - Collect incoming `(val, pred_node)` pairs for `S` from both `Real(u)` with `edge_target[(u, v)] == Synth(S)` and `Synth(p)` with `p.target == Some(Synth(S))`.
       - Deduplicate by `outgoing_lbl(pred_node)`.
       - `0` pairs → skip.
       - `1` pair `(val, _)` → forward `val_from_node[Synth(S)] = val` (no extra `OpPhi`).
       - `>= 2` pairs → allocate `tmp_id = b.alloc()`, emit `OpPhi [spv_ty, tmp_id, val_i, outgoing_lbl(pred_i), ...]` into `synth_phis[S]`, record `val_from_node[Synth(S)] = tmp_id`.
     - Finally, emit `v`'s `OpPhi` from all `Real(u)` with `edge_target[(u, v)] == Real(v)` and all `Synth(S)` with `S.target == Some(Real(v))`, deduplicated by `outgoing_lbl(pred_node)`.
5. **Final block assembly (`b.body`):**
   - For `(pos, &bb)` in `cfg.rpo.iter().enumerate()`:
     - Emit `OpLabel bb_lbls[bb]`, optional `fn_allocas` if `pos == 0`, `bb_phis[bb]`.
     - If `loop_hdr_split.contains(&bb)`:
       - Emit `bb_hdr_term[bb]` (`OpLoopMerge` + `OpBranch loop_hdr_body_lbl[bb]`).
       - Emit `OpLabel loop_hdr_body_lbl[bb]`.
     - Emit `bb_insts[bb]` and `bb_term[bb]`.
     - For `&si` in `cfg.synth_after.get(&bb)`:
       - Emit `OpLabel synth_blocks[si].label`, `synth_phis[si]`, and either `OpBranch <node_lbl(target)>` or `OpUnreachable` when `target.is_none()`.

> **Double-check `bb == 0` when block 0 is a loop header:** Placing `fn_allocas` in `H_hdr` (before `bb_hdr_term[0]`) keeps all `OpVariable` instructions in the function entry block as required by SPIR-V 1.6.

---

## 4. Formal Shape Traces

### 4.1 Shape A1 — Bottom-Tested Loop with Direct Latch Branch (`L -> {exit, H}`)

```text
Input DXIL:                    Emitted SPIR-V 1.6:
  E -> H                         E: OpBranch %H
  H: phi [v0, E], [vL, L]        H: %i = OpPhi [v0, %E], [vL, %C_H]
     ...                            OpLoopMerge %X %C_H None
     br L                           OpBranch %L
  L: vL = ...                    L: vL = ...
     br cond, X, H                  OpSelectionMerge %M_L None
  X: ret                            OpBranchConditional %cond %X %M_L
                                 M_L: OpBranch %C_H
                                 C_H: OpBranch %H
                                 X: OpReturn
```
- **Checks:** `H` dominates `C_H` and `X`; `L` dominates `M_L`; `X`, `M_L`, `C_H` are pairwise distinct; `L -> X` is a valid structured break from inside `L`'s selection to `loop_merge(H)`; `M_L -> C_H` exits `L`'s selection before entering the continue construct; `C_H` is the sole back-edge block.

### 4.2 Shape A2 — Bottom-Tested Loop with Separate Continue Block (`L -> {exit, C}; C -> H`)

```text
Input DXIL:                    Emitted SPIR-V 1.6:
  E -> H                         E: OpBranch %H
  H: phi [v0, E], [vC, C]        H: %i = OpPhi [v0, %E], [vC, %C]
     ...                            OpLoopMerge %X %C None
     br L                           OpBranch %L
  L: br cond, X, C               L: OpSelectionMerge %M_L None
  C: vC = ...                       OpBranchConditional %cond %X %M_L
     br H                        M_L: OpBranch %C
  X: ret                         C: vC = ... (if phi from L, pred is %M_L)
                                    OpBranch %H
                                 X: OpReturn
```
- **Checks:** `C` is not a merge block of any header; `M_L` is strictly dominated by `L`; `L -> X` is a direct break; `M_L -> C` enters `C` from `H`'s loop construct. If `C` also has an explicit `continue` edge from another block `P`, `P -> C` remains valid and any `OpPhi` in `C` maps `L -> M_L` and `P -> P`.

### 4.3 Shape A3 — Early `break` Inside Loop Body (`B -> {exit, next}; next -> ... -> C -> H`)

- `B` hits Case 2a with `brk_arm = exit` and `cont_arm = next`.
- If `next` is clean (strictly dominated by `B`, unclaimed, not a loop header, not a continue target): `B` emits `OpSelectionMerge %next; OpBranchConditional %cond %exit %next`.
- If `next` is shared/claimed/continue/loop-header: `B` emits `OpSelectionMerge %M_B; OpBranchConditional %cond %exit %M_B; M_B: OpBranch %next`.
- Multi-block break arms (`B -> brk1 -> brk2 -> exit`) work identically because `brk1` and `brk2` are not in `can_reach_latch[H]`.

### 4.4 Shape B — Loop Header with Interior Selection (`H -> {arm_a, arm_b}`, both inside `H`)

```text
Input DXIL:                    Emitted SPIR-V 1.6:
  E -> H                         E: OpBranch %H
  H: phi [v0, E], [vL, L]        H: %i = OpPhi [v0, %E], [vL, %L]
     x = ...                        OpLoopMerge %X %L None
     br c, A, J                     OpBranch %H_body
  A: y = ...                     H_body:
     br J                           x = ...
  J: z = phi [x, H], [y, A]         OpSelectionMerge %J None
     br L                           OpBranchConditional %c %A %J
  L: br exit_c, X, H             A: y = ...; OpBranch %J
  X: ret                         J: %z = OpPhi [x, %H_body], [y, %A]
                                    OpBranch %L
                                 (L uses M_L -> C_H as in Shape A1)
```
- **Checks:** `H` contains only `OpLoopMerge`; `H_body` contains only `OpSelectionMerge`; `J`'s `OpPhi` lists `%H_body` (not `%H`) via `outgoing_lbl(H)`; `H`'s `OpPhi` keeps `%E` and `%C_H`.

### 4.5 Shape C — Outer Loop with Header-`if`, Inner Loop 1 Sharing Join `J`, Inner Loop 2, and Outer Conditional Latch

```text
E -> H_out
H_out:   OpLoopMerge %X %C_out; OpBranch %H_out_body
H_out_body:
         OpSelectionMerge %J; OpBranchConditional %c_hdr %A %J
A:       (optional inner if) -> H_in1
H_in1:   OpLoopMerge %M_in1 %C_in1; OpBranch %L_in1
L_in1:   OpSelectionMerge %M_Lin1; OpBranchConditional %c1 %M_in1 %M_Lin1
M_Lin1:  OpBranch %C_in1
C_in1:   OpBranch %H_in1
M_in1:   OpBranch %J                 <-- loop-merge trampoline: keeps %J unique & strictly dominated!
J:       (phis remap L_in1 -> %M_in1, H_out -> %H_out_body) -> H_in2
H_in2:   OpLoopMerge %M_in2 %C_in2; OpBranch %L_in2
L_in2:   OpSelectionMerge %M_Lin2; OpBranchConditional %c2 %M_in2 %M_Lin2
M_Lin2:  OpBranch %C_in2
C_in2:   OpBranch %H_in2
M_in2:   OpBranch %L_out
L_out:   OpSelectionMerge %M_Lout; OpBranchConditional %c_out %X %M_Lout
M_Lout:  OpBranch %C_out
C_out:   OpBranch %H_out
X:       OpReturn
```
- **Checks:**
  - Merge blocks: `%X` (`H_out`), `%J` (`H_out_body`), `%M_in1` (`H_in1`), `%M_Lin1` (`L_in1`), `%M_in2` (`H_in2`), `%M_Lin2` (`L_in2`), `%M_Lout` (`L_out`) — **7 headers, 7 distinct merge blocks**.
  - Continue targets: `%C_out`, `%C_in1`, `%C_in2` — all distinct from every merge block.
  - Strict dominance holds for every header-merge and header-continue pair.

### 4.6 Shape D — Chained Early Exits Sharing `ipdom`

```text
Input DXIL:                    Emitted SPIR-V 1.6:
  B0: br c0, B1, E               B0: OpSelectionMerge %E; OpBranchConditional %c0 %B1 %E
  B1: br c1, B2, E               B1: OpSelectionMerge %M_B1; OpBranchConditional %c1 %B2 %M_B1
  B2: br c2, B3, E               B2: OpSelectionMerge %M_B2; OpBranchConditional %c2 %B3 %M_B2
  B3: ... -> E                   B3: ... -> OpBranch %M_B2
  E:  phi [v0,B0],[v1,B1],       M_B2: %p2 = OpPhi [v2,%B2],[v3,%B3]; OpBranch %M_B1
          [v2,B2],[v3,B3]        M_B1: %p1 = OpPhi [v1,%B1],[%p2,%M_B2]; OpBranch %E
      ret                        E: %p = OpPhi [v0,%B0],[%p1,%M_B1]; OpReturn
```
- **Checks:** `%E`, `%M_B1`, `%M_B2` are pairwise distinct and strictly dominated by `B0`, `B1`, `B2` respectively. Every edge exits at most one selection construct. `OpPhi` chains preserve exact per-arm values.

---

## 5. File-Touch Matrix

| File | Action | Scope |
|---|---|---|
| `designs/dxil-cfg-do-while-plan.md` | **Create** | This design plan. |
| `crates/nyxia-d3d12/src/dxil.rs` | **Modify** | Replace `DxilCfg` and emission merge/phi plumbing with Passes 1–8; add `#[cfg(test)] mod dxil_cfg_unit_tests` for direct `DxilCfg::analyze` assertions. No public API changes. |
| `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs` | **Create** | Self-contained synthetic DXIL bitcode builder + `compile_dxil_to_spirv` + `spirv-val --target-env vulkan1.3` validation tests covering Shapes A1/A2/A3, B, C, D, nested `sel_merge_synth`, multi-latch do-while, `OpPhi` chains, `t_lbl == f_lbl`, dual-return branches, and rejection of irreducible/switch/multi-exit CFGs. |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | **Modify (append only)** | Append one `#[ignore]` Vulkan 1.3 E2E compute test executing a synthetic nested Shape C + Shape D DXIL shader on `VkHost` with `VK_LAYER_KHRONOS_validation`, asserting bit-exact per-lane UAV output and `0` validation errors. |

No edits to `Cargo.toml`, `Cargo.lock`, `cmdlist.rs`, `dxil_tests.rs`, or `public_d3d12_gaps_tests.rs` (preserving isolation with concurrent work).

---

## 6. Test & Verification Matrix

### 6.1 Synthetic Unit & `spirv-val` Tests

| Test Case | File | Verifies |
|---|---|---|
| `cfg_shape_a1_do_while_direct_latch` | `dxil_cfg_tests.rs` | `L -> {exit, H}` gets `C_synth` + `M_L`; `spirv-val` passes; `OpPhi` in `H` uses `C_synth` and `OpPhi` in `exit` uses `L`. |
| `cfg_shape_a2_do_while_separate_continue` | `dxil_cfg_tests.rs` | `L -> {exit, C}; C -> H` (with optional `OpPhi` in `C` and second `continue` pred) passes `spirv-val`. |
| `cfg_shape_a3_early_break_single_and_multiblock` | `dxil_cfg_tests.rs` | Single-block `B -> {exit, next}` and multi-block `B -> brk1 -> brk2 -> exit` inside a loop pass `spirv-val`. |
| `cfg_shape_a_multi_latch_conditional` | `dxil_cfg_tests.rs` | Loop with two conditional exit-vs-continue latches merges values in `C_synth` with `M_L1`/`M_L2` predecessors. |
| `cfg_shape_b_loop_header_interior_selection` | `dxil_cfg_tests.rs` | Split `H_hdr` + `H_body`, `OpLoopMerge` only in `H_hdr`, `OpSelectionMerge` only in `H_body`, successor `OpPhi` references `H_body`. |
| `cfg_shape_b_header_if_with_self_loop` | `dxil_cfg_tests.rs` | Split header where one arm loops back to `H` routes through `C_synth` and references `H_body` in `C_synth`'s `OpPhi`. |
| `cfg_shape_c_nested_loops_shared_join_and_latches` | `dxil_cfg_tests.rs` | Full nested outer loop with header-`if`, inner loop 1 exiting to outer join `J` (`M_loop`), inner loop 2, and outer conditional latch passes `spirv-val` with pairwise-distinct merge blocks. |
| `cfg_shape_d_chained_early_exits_with_phis` | `dxil_cfg_tests.rs` | `B0 -> {B1, E}; B1 -> {B2, E}; B2 -> {B3, E}; B3 -> E` synthesizes `M_B2 -> M_B1 -> E` with exact bottom-up `OpPhi` chain. |
| `cfg_multiple_sel_merge_synth_same_loop` | `dxil_cfg_tests.rs` | Two branches inside one loop reaching only latches emit distinct `M_sel` targets (regression for `loop_h`-keyed collision). |
| `cfg_dual_return_branch_unreachable_merge` | `dxil_cfg_tests.rs` | `if (c) return; else return;` emits `OpSelectionMerge %M_unreach` ending in `OpUnreachable` and passes `spirv-val`. |
| `cfg_rejects_irreducible_cfg` | `dxil_cfg_tests.rs` | Two-entry cycle returns `Err(ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL"))`. |
| `cfg_rejects_multi_exit_and_multilevel_break` | `dxil_cfg_tests.rs` | Loop with two distinct external exits or direct exit to an enclosing loop's merge returns `Err(ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL"))`. |
| `dxil_cfg_unit_tests::*` | `dxil.rs` | Direct assertions on `DxilCfg` invariants (`dom_tin`/`dom_tout`, `loop_hdr_split`, pairwise-distinct merge IDs, `synth_after` ordering). |

### 6.2 Live Vulkan 1.3 E2E Test

- `dxil_cfg_nested_do_while_header_if_e2e` (appended `#[ignore]` test in `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`):
  - Synthetic SM 6.0 compute shader combining Shape D (chained early exits), Shape B (outer loop header `if`), Shape C (inner loops sharing join block), and Shape A1/A2 (bottom-tested latch exit-vs-continue branches), with scalar `OpPhi` accumulators crossing every trampoline boundary.
  - Dispatched with lanes exercising: (a) first early exit, (b) second early exit, (c) outer header-`if` false arm, (d) outer header-`if` true arm with multiple inner and outer iterations.
  - Asserts bit-exact UAV output for every lane and `0` `VK_LAYER_KHRONOS_validation` errors.

### 6.3 Required Verification Gate (Author, under machine locks)

- `cargo fmt --all -- --check`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- `cargo check --workspace --all-targets`
- `cargo test --workspace` (including existing `dxil_tests.rs` regressions: `dxil_loop_sole_latch_is_sel_merge_target_validates_spirv`, `dxil_multi_latch_deeper_dominator_validates_spirv`, `real_dxc_sm6_branch_loop_and_branch_ps_compile_to_spirv`, `dxil_blockinfo_define_abbrev_distinct_md_and_branch_rejection`)
- `cargo test --release -p nyxia-d3d12 --test vk_bridge_e2e dxil_cfg_nested_do_while_header_if_e2e -- --ignored --nocapture` (under `heavy.lock`)
- `cargo run --release -p nyxia-app -- --smoke --device 0 --validation` (under `heavy.lock`)
- `python3 -I tools/privacy_scan.py --self-test` and `python3 -I tools/privacy_scan.py .` (`0 hit(s)`)

---

## 7. Failure Modes & Mitigations

| Risk | Mitigation |
|---|---|
| `M_sel` or `M_loop` anchored before a block that branches to it? | All predecessors of `M_loop` lie in `loop_body[h]`, so anchoring at `last_in_body_rpo` places `M_loop` after all predecessors. All predecessors of Shape D `M_sel` lie in `dom(b)`, so anchoring at `last_dom[b]` places it after all predecessors. `Case 2a` `M_sel` is only targeted by `b`, so anchoring at `b` places it immediately after its sole predecessor. |
| `OpPhi` coercion needs to insert instructions when `pred_bb` is a split loop header | Coercion inserts into `bb_insts[pred_bb]`, which is emitted in `H_body` (before `OpSelectionMerge` + `OpBranchConditional`) and dominates all successors of `H`. |
| Duplicate incoming predecessor labels in `OpPhi` | Both trampoline `OpPhi`s and real-block `OpPhi`s deduplicate by `outgoing_lbl(pred_node)`. |
| `H_body` shares `edge_target` with a collapsed `t_lbl == f_lbl` branch | Checking `t_lbl == f_lbl` before emitting `OpSelectionMerge`/`OpLoopMerge` collapses it to `OpBranch <t_lbl>` cleanly. |
| Accidental loosening of irreducible CFG rejection | Iterative DFS active-stack back-edge dominance check rejects all irreducible cycles explicitly in Pass 2 before any merge allocation runs. |
| Unbounded stack or quadratic explosion on large shaders | All traversals are iterative; `dom_tin`/`dom_tout` make dominance checks `O(1)`; synthetic block count is bounded by `<= 4 * n`. |

---

## 8. Post-Implementation Notes

- `enclosing_loop[b]` tracks only strictly enclosing loops (`h != b`), while split loop headers explicitly pass `encl = Some(b)` in Pass 6 step 2.
- Pass 5 also synthesizes a dedicated continue block when a loop's sole latch resides inside a strictly nested inner loop (`latch_in_inner_loop`).
- Shape D / `LoopMerge` trampolines are anchored at the latest **redirected source block** in RPO (rather than blindly at `last_dom[b]`), guaranteeing trampolines always emit before their target even when `b` strictly dominates `m`.
- Synthetic SPIR-V `OpLabel` IDs are stored in `emit_dxil_spirv` (`synth_lbls`) so `DxilCfg::analyze` remains pure and directly unit-testable.
- Verified with `spirv-val --target-env vulkan1.3`, zero `Int64` capability, workspace gate checks, and live Vulkan 1.3 compute E2E execution with `0` validation errors.
