# DXIL CFG Backedge Contraction Plan (Nested Loops & Dedicated Continue Latches)

## 1. Root Cause Summary

In `crates/nyxia-d3d12/src/dxil.rs`, `DxilCfg::analyze` strips backedges `u -> v` (`v dom u`) without substituting the target loop's structured exit `loop_exit[v]` at three sites:

1. **`compute_forward_ipdom` (lines 4367–4417)**: When a dedicated continue/increment latch block `u` has only a backedge `u -> h`, stripping it leaves `has_fwd == false`, so `u` is connected spuriously to the virtual exit `vexit`. Any enclosing `if` or chained early-exit guard then computes `ipdom[b] == vexit` instead of the true merge block `M`, falling through to Priority 3 and synthesizing an invalid `OpUnreachable` `SelMerge` trampoline.
2. **`compute_loop_ipdom` (lines 4419–4469)**: Inside an outer loop `h`, backedges `u -> v` of an inner loop (`v != h`, `v in body[h]`) are stripped without substituting `loop_exit[v]`. Dedicated inner continue blocks connect spuriously to the outer loop's `vexit`, hiding inner-loop exits from outer post-dominator queries.
3. **Pass 6 Case 2c `fwd_leaves` (lines 5099–5121)**: Forward DFS inside `loop_body[h]` ignores backedges `cur -> v` (`v != h`) instead of continuing to `loop_exit[v]`. A dedicated inner continue block has `any_fwd == false`, is recorded as a false leaf of `h`, fails `latches.contains(leaf)`, and rejects valid nested CFGs with `"branch without structured merge block in DXIL"`.

Additionally, Pass 3 (`compute_forward_ipdom`, line 4659) currently runs before Pass 4 (`loop_exit` resolution and single-level exit validation, lines 4662–4706), even though Pass 4 only reads `ipdom[h]` in the `exits.is_empty()` fallback (line 4680).

## 2. Exact Changes in `crates/nyxia-d3d12/src/dxil.rs`

### 2.1 Add shared helper `DxilCfg::contract_backedge_target`

Add a private helper method on `DxilCfg` shared by all three call sites:

```rust
fn contract_backedge_target(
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
    while Self::dominates_ts(reachable, dom_tin, dom_tout, cur, u) {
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
```

Why the loop is required (not a single `loop_exit.get(&v)` lookup):
- Single-level exit validation permits an inner loop `h_in` nested in `h_out` to exit directly to `h_out` (since `h_out ∈ loop_body[h_out]`).
- For `u ∈ loop_body[h_in]`, both `h_in` and `h_out` dominate `u`. A single-step substitution `u -> h_out` would leave a backedge in the forward graph and create a cycle `h_out -> ... -> h_in -> ... -> u -> h_out`.
- Iteratively advancing `cur = loop_exit[cur]` while `cur dom u` resolves `u -> loop_exit[h_out]` globally, and returns `None` (terminating at `stop_header`) inside `compute_loop_ipdom` / `fwd_leaves` for `h_out`.

### 2.2 Update `compute_forward_ipdom` signature and body (lines 4367–4417)

New signature:

```rust
fn compute_forward_ipdom(
    n: usize,
    rpo: &[usize],
    succs: &[Vec<usize>],
    loop_exit: &HashMap<usize, usize>,
    reachable: &[bool],
    dom_tin: &[usize],
    dom_tout: &[usize],
) -> Vec<usize>
```

Edge insertion loop inside `for &u in rpo`:

```rust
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
```

### 2.3 Update `compute_loop_ipdom` signature and body (lines 4419–4469)

New signature:

```rust
fn compute_loop_ipdom(
    n: usize,
    header: usize,
    body: &std::collections::HashSet<usize>,
    succs: &[Vec<usize>],
    loop_exit: &HashMap<usize, usize>,
    reachable: &[bool],
    dom_tin: &[usize],
    dom_tout: &[usize],
) -> Vec<usize>
```

Edge insertion loop inside `for &u in body`:

```rust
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
```

### 2.4 Reorder Pass 3 and Pass 4 in `DxilCfg::analyze` (lines 4658–4706)

1. **Pass 3 (Loop exit resolution, outermost-to-innermost)**:
   - Keep `loop_headers_rpo` sorted by `rpo_pos`.
   - Maintain `let mut pre_exit_ipdom: Option<Vec<usize>> = None;`.
   - In the `else if exits.is_empty()` branch only, lazily compute:
     ```rust
     let empty_exits = HashMap::new();
     let fallback = pre_exit_ipdom.get_or_insert_with(|| {
         Self::compute_forward_ipdom(
             n, &rpo, &succs, &empty_exits, &reachable, &dom_tin, &dom_tout,
         )
     });
     let m = fallback[h];
     ```
   - Run the existing single-level loop-exit check immediately afterward (`!loop_body[&h_out].contains(&ex)` returns `UnsupportedDxil("loop without structured exit in DXIL")`).
2. **Pass 4 (Global forward post-dominators)**:
   - Compute `ipdom` once with the validated `loop_exit` map:
     ```rust
     let ipdom = Self::compute_forward_ipdom(
         n, &rpo, &succs, &loop_exit, &reachable, &dom_tin, &dom_tout,
     );
     let mut loop_ipdom_cache: HashMap<usize, Vec<usize>> = HashMap::new();
     ```
   - In Pass 6 Case 2c (line 5074), pass `h` and `&loop_exit` to `Self::compute_loop_ipdom`.

### 2.5 Update Pass 6 Case 2c `fwd_leaves` (lines 5099–5121)

Replace the inner loop over `&succs[cur]` with:

```rust
for &v in &succs[cur] {
    if !body.contains(&v) {
        continue;
    }
    let dest = if Self::dominates_ts(&reachable, &dom_tin, &dom_tout, v, cur) {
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
```

## 3. Correctness & Acyclicity Proof

### 3.1 Termination of `contract_backedge_target`
Whenever `cur dom u` and `ex = loop_exit[cur]` also satisfies `ex dom u`:
- `ex != cur` (natural loop exits are strictly outside `loop_body[cur]`, and `cur ∈ loop_body[cur]`).
- `cur` cannot strictly dominate `ex`: if it did, since every path from `cur` to `u ∈ loop_body[cur]` can be restricted to `loop_body[cur]` and `ex ∉ loop_body[cur]`, there would exist a path `0 ->* cur ->* u` avoiding `ex`, contradicting `ex dom u`.
- Since all dominators of `u` are totally ordered on the dominator tree path from entry `0` to `u`, `ex` must strictly dominate `cur`.
- Thus `dom_tin[ex] < dom_tin[cur]` strictly decreases on each iteration, so the loop terminates in at most the loop nesting depth.

### 3.2 Acyclicity of global `G_fwd`
For any loop header `h` with single exit `ex = loop_exit[h]` (`ex ∉ loop_body[h]`):
- In the original reducible CFG, `ex` cannot reach any node in `loop_body[h]`. Otherwise, `ex` could reach a latch of `h` without visiting `h` (putting `ex ∈ loop_body[h]`, contradiction) or reach `h` from outside `loop_body[h]` (contradicting reducibility unless `h dom ex`, in which case the predecessor of `h` is a latch and again `ex ∈ loop_body[h]`).
- This property persists under iterative contraction: a contracted edge leaving a node `y ∉ loop_body[h]` either targets a disjoint loop's exit (which cannot enter `loop_body[h]` by the original-CFG property) or exits an enclosing loop strictly containing `loop_body[h]` (landing strictly outside `loop_body[h]`).
- Suppose `G_fwd` contained a directed cycle `C`. Because a reducible CFG has no cycle of original non-backedges, `C` must contain a contracted edge `u -> w` produced by exiting some outermost walked header `h` (`u ∈ loop_body[h]`, `w = loop_exit[h]`, `!(w dom u)`). The remainder of `C` is a path in `G_fwd` from `w` to `u ∈ loop_body[h]`, contradicting the reachability property above.
- Therefore `G_fwd` is a DAG, and `G_fwd(h)` is a DAG because it is a subgraph of `G_fwd` restricted to `body[h]` with `h`'s own backedges removed.

### 3.3 Edge Deduplication & Self-Loops
- When a conditional latch `u -> {h_in, ex}` already has a direct forward edge `u -> ex`, contracting `u -> h_in` to `u -> ex` would insert duplicate edges; `!rev_preds[u].contains(&d)` prevents parallel edges in the reverse graph.
- Self-loops (`u -> u`) satisfy `dominates_ts(..., u, u)`, so they contract via `loop_exit[u]` globally (and strip cleanly if `u == header` inside `compute_loop_ipdom` / `fwd_leaves`).

### 3.4 Downstream Interaction Check (Emit, Split Headers, `synth_after`, `OpPhi`)
Tracing the chained early-exit + nested split-header bottom-tested loop topology through Passes 5–7 and `emit_dxil_spirv`:
- **Pass 5**: `H_out` is added to `loop_hdr_split` (neither arm equals `loop_exit[H_out]`); `loop_cont_node[H_out]` is synthetic (`L_out` is `BrCond` and equals `loop_exit[H_in2]`); `loop_cont_node[H_in1]` and `loop_cont_node[H_in2]` remain `Real(C_in1)` and `Real(C_in2)` (unconditional continue blocks).
- **Pass 6**:
  - `B0` claims `Real(Exit)` as `sel_merge_node[B0]`.
  - `B1` hits Shape D (`Exit` already claimed) and synthesizes `SelMerge(S_b1)` anchored at `L_out` (`owner = B1`, `ultimate_dest = Exit`, `target = Some(Real(Exit))`), redirecting `(B1, Exit)` and `(L_out, Exit)`.
  - `H_out` synthesizes `LoopMerge(LM_out)` anchored at `L_out` (`owner = H_out`, `ultimate_dest = Exit`, `target = Some(S_b1)`), redirecting `(L_out, Exit)`.
  - `H_out` claims `Real(J)` as `sel_merge_node[H_out]` via Priority 1 (`ipdom[H_out] == J`).
  - `H_in1` synthesizes `LoopMerge(LM_in1)` anchored at `H_in1` (`target = Some(Real(J))`), because `J` is already claimed by `H_out`.
  - `H_in2` claims `Real(L_out)` as `loop_merge_node[H_in2]` (unclaimed, not a loop header, not an unredirected continue target because `H_out`'s continue is synthetic).
  - `L_out` hits Priority 2a and synthesizes `SelMerge(S_latch)` anchored at `L_out` (`target = Some(C_out)`).
- **Pass 7 (`synth_after[L_out]`)**: Sorting by `(Reverse(rpo_pos[owner]), kind as u8)` emits `[S_latch, C_out, LM_out, S_b1]`.
  - `LM_out` precedes `S_b1` because `rpo_pos[H_out] > rpo_pos[B1]`.
  - `S_latch` precedes `C_out` because `rpo_pos[L_out] > rpo_pos[H_out]`.
- **`OpPhi` chains**: `synth_by_dest[Exit]` orders `LM_out` before `S_b1` (both by sort key and topological refinement). `LM_out` has one predecessor (`L_out`) and forwards its value directly; `S_b1` merges `(B1, LM_out)`; `Exit` merges `(B0, S_b1)`. Values defined in `L_out` dominate `LM_out`, so SPIR-V SSA dominance holds.
- **No emission bug found**: `emit_sel_merge_for_target`, `loop_hdr_split`, `synth_after` ordering, and bottom-up `OpPhi` chains require no changes beyond `DxilCfg::analyze`.
- **Out-of-scope note**: In Pass 6 Case 2c after `fwd_leaves`, `latch_sources` filters latches by `dominates_ts(..., b, l)`. Keep that check unchanged; it fails closed cleanly if a latch is shared with a path not dominated by `b`.

## 4. Synthetic Tests in `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs`

All tests must assert zero `OpCapability Int64` and validate with `spirv-val --target-env vulkan1.3` via `assert_structured_spirv_invariants`. Do not alter existing `SynthCs` value numbering; use local helper additions or a small local builder helper for extra constants/intrinsics.

1. **`cfg_outer_if_loop_with_dedicated_continue`**:
   - Topology: `0 -> {1, 4}`, `1 -> 2`, `2 -> {4, 3}`, `3 -> 1`, `4: ret` (with `OpPhi` in `1` and `4`).
   - Exercises global backedge contraction in `compute_forward_ipdom` (`3 -> 1` contracts to `3 -> 4`).
   - Assertions: `assert_structured_spirv_invariants` passes; zero `OpUnreachable` blocks emitted; `0`'s `OpSelectionMerge` targets the real exit block `4` (not a synthetic unreachable trampoline).

2. **`cfg_chained_early_exits_nested_bottom_tested_loops`**:
   - Topology (11 blocks):
     - `0 (B0) -> {1, 10}` (early exit 1)
     - `1 (B1) -> {10, 2}` (early exit 2)
     - `2 (H_out, split) -> {3, 6}`
     - `3 (B_pre1) -> 4`
     - `4 (H_in1) -> {6, 5}` (`5` is dedicated continue block `5 -> 4`)
     - `6 (J, shared join) -> 7`
     - `7 (H_in2) -> {9, 8}` (`8` is dedicated continue block `8 -> 7`)
     - `9 (L_out, outer conditional latch & exit of H_in2) -> {10, 2}`
     - `10 (Exit): ret`
   - `OpPhi` values flow across `H_out`, `H_in1`, `J`, `H_in2`, and `Exit` (including values from `B0`, `B1`, and `L_out` into `Exit`).
   - Assertions: `assert_structured_spirv_invariants` passes; zero `OpUnreachable` blocks; all selection/loop merges are unique and pairwise disjoint from continue targets; `Exit`'s `OpPhi` merges `B0` and the `S_b1` trampoline.

3. **`cfg_outer_loop_if_inner_loop_dedicated_continue_fwd_leaves`**:
   - Topology:
     - `0 -> 1`
     - `1 (H_out, split) -> {2, 5}`
     - `2 (H_in) -> {4, 3}` (`3` is dedicated continue block `3 -> 2`)
     - `4 (L1) -> 1`
     - `5 (L2) -> {6, 1}`
     - `6 (Exit): ret`
   - Includes `OpPhi` in `H_out` fed by `0`, `L1`, and `L2`, and `OpPhi` in `H_in` fed by `H_out` and `C_in`.
   - Exercises both `compute_loop_ipdom` and `fwd_leaves` inner-backedge contraction (`3 -> 2` contracts to `3 -> 4`).
   - Assertions: compiles without `"branch without structured merge block in DXIL"`; `assert_structured_spirv_invariants` passes; `H_out`'s header `OpPhi` references its synthetic continue block.

4. **`cfg_chained_early_exits_nested_loops_vk_e2e`** (`#[ignore = "requires Vulkan 1.3 ICD"]`):
   - Match the `VkHost` E2E pattern from `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`: `Context::new(true, None, None)`, capture `baseline = validation_errors()`, wrap in `VkHost::new(ctx)`, bind a single `RootParamMeta::Uav { shader_register: 0, register_space: 0 }` root signature via `NyrsRootSignature`, create compute PSO via `create_compute_pipeline_state` with the synthetic DXIL compute shader DXBC, dispatch `(8, 1, 1)` (default `thread_group = [1, 1, 1]`), copy UAV to readback buffer, and assert `validation_errors() == baseline`.
   - Build the same 11-block topology as Test 2, extending the DXIL builder with `dx.op.createHandle(57, 1, 0, 0, false)` and `dx.op.rawBufferStore.i32(140, handle, byte_off, undef, res, undef, undef, undef, 1)` in block `10 (Exit)` (with `byte_off = tid * 4`):
     - `B0`: if `tid == 0`, jump to `Exit` with `100`.
     - `B1`: if `tid == 1`, jump to `Exit` with `200`.
     - `H_out`: `outer_i = phi [0, 1], [outer_n, 9]`; if `(outer_i & 1) == 0` branch to `B_pre1`, else `J`.
     - `B_pre1`: `start1 = outer_i`; br `H_in1`.
     - `H_in1`: `in1_i = phi [start1, 3], [in1_n, 5]`; `in1_sum = in1_i + 1`; if `in1_sum >=u tid` exit to `J`, else `C_in1`.
     - `C_in1`: `in1_n = in1_i + 1`; br `H_in1`.
     - `J`: `j_val = phi [outer_i, 2], [in1_sum, 4]`; br `H_in2`.
     - `H_in2`: `in2_i = phi [j_val, 6], [in2_n, 8]`; `in2_sum = in2_i + 2`; if `in2_sum >=u (tid + 5)` exit to `L_out`, else `C_in2`.
     - `C_in2`: `in2_n = in2_i + 2`; br `H_in2`.
     - `L_out`: `outer_n = in2_sum + 1`; if `outer_n >=u 12` exit to `Exit`, else `H_out`.
     - `Exit`: `res = phi [100, 0], [200, 1], [outer_n, 9]`; store `res` at `u0[tid]`; ret.
   - Expected outputs for `tid = 0..=5`:
     - `tid = 0`: `100` (early exit 1)
     - `tid = 1`: `200` (early exit 2)
     - `tid = 2`: `12` (2 outer iters; exercises `C_in1`, `C_in2`, and `H_out` skip arm)
     - `tid = 3`: `14` (2 outer iters; both take `H_in1`)
     - `tid = 4`: `14` (2 outer iters; second skips `H_in1`)
     - `tid = 5`: `12` (1 outer iter; exercises `C_in1` and `C_in2`)

Also optionally add compact `DxilCfg::analyze` unit assertions in `dxil_cfg_unit_tests` (bottom of `crates/nyxia-d3d12/src/dxil.rs`) checking `assert_unique_merges(&cfg)` and exact merge classifications for topologies 1–3.

## 5. Verification Checklist

- [ ] `contract_backedge_target` handles iterative multi-level exit chains, `stop_header`, `scope`, and missing `loop_exit` entries.
- [ ] `compute_forward_ipdom` and `compute_loop_ipdom` deduplicate reverse edges (`!rev_preds[u].contains(&d)`).
- [ ] Pass 3 resolves `loop_exit` (with lazy `pre_exit_ipdom` fallback only when `exits.is_empty()`) and enforces single-level loop exit before Pass 4 runs `compute_forward_ipdom`.
- [ ] Pass 6 Case 2c `fwd_leaves` contracts inner backedges (`v != h`) via `contract_backedge_target`.
- [ ] No unintended edits outside `crates/nyxia-d3d12/src/dxil.rs` and `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs`.
- [ ] `cargo test -p nyxia-d3d12 --lib dxil_unit_tests` passes.
- [ ] `cargo test -p nyxia-d3d12 --test dxil_cfg_tests` passes (with `spirv-val --target-env vulkan1.3` active, zero `Int64`).
- [ ] `cargo test -p nyxia-d3d12 --test dxil_cfg_tests -- --ignored --nocapture` passes on Vulkan 1.3 with `validation_errors() == baseline` and exact readback values.
- [ ] `cargo fmt --check` and `cargo clippy -p nyxia-d3d12 --all-targets` pass cleanly.
