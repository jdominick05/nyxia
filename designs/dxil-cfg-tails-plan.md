# Design Plan: DXIL `switch` Terminators and Multi-Exit Structured Loops (Issue #225)

## 1. Scope & Goals

Enable strict compilation of two currently rejected DXIL control-flow constructs while preserving fail-closed behavior on genuinely irreducible CFGs and guaranteeing `spirv-val --target-env vulkan1.3` validity:

1. **LLVM 3.7 `FUNC_CODE_INST_SWITCH` (record code `12`)**: replace the stub `LlvmInst::UnsupportedSwitch` with full decoding, helper-inlining support, and structured lowering into valid Vulkan 1.3 SPIR-V (including `i1`/`i8`/`i16`/`i32`/`i64` selectors without `OpCapability Int64`, duplicate targets, `default`-to-merge, acyclic fallthrough, loop-embedded switches, and exact `OpPhi` predecessor remapping).
2. **`loop_without_structured_exit` patterns in `DxilCfg::analyze`**: resolve all three currently rejected exit conditions in `crates/nyxia-d3d12/src/dxil.rs` (lines 5830–5873):
   - multi-exit loops (`exits.len() > 1`),
   - single-level nested-loop exits jumping outside their enclosing loop body (multi-level `break`),
   - loops with no successor outside the loop body (`exits.is_empty()` with no forward post-dominator, e.g. return-only / unreachable-only / infinite loops).

Genuinely irreducible multi-entry loops (including mutual cycles entered from a `switch`) and bounded-cap violations must continue to fail closed.

---

## 2. LLVM 3.7 `FUNC_CODE_INST_SWITCH` Decoding & Structured Lowering

### 2.1 Bitcode Record Encoding (LLVM 3.7 / DXIL)

In `FUNCTION_BLOCK_ID`, record `FUNC_CODE_INST_SWITCH` (`12`) has two historical formats distinguished by the upper 16 bits of `ops[0]`:

1. **Standard LLVM 3.7 format** (always emitted by LLVM 3.7 / DXIL writers; `(ops[0] >> 16) != 0x4B5`):
   - Minimum length: `ops.len() >= 3` and `(ops.len() - 3) % 2 == 0` (otherwise `ShaderBridgeError::Malformed("truncated DXIL switch record")`).
   - `ops[0]`: `cond_ty` — type ID of the condition operand. Must resolve to `LlvmType::Integer(w)` with `1 <= w <= 64` (otherwise `Malformed` or `UnsupportedDxil`).
   - `ops[1]`: `cond` — **relative** value ID, decoded with `decode_rel(ops[1], func_next_val)` (matching `FUNC_CODE_INST_BR`).
   - `ops[2]`: `default_bb` — basic block index (`usize`), checked against `blocks.len()` during CFG analysis.
   - `ops[3 + 2*k]`: `case_val_abs_id` — **ABSOLUTE** value ID (NOT relative! Do **not** pass through `decode_rel`). Must resolve via `f.consts.get(&id).or_else(|| global_consts.get(&id))` to an integer constant (`LlvmConst::Int(ty, v)` or `LlvmConst::Null(ty)` -> `0`) whose type is a compatible integer type (matching `cond_ty` width `w`). Mask the integer bits to `w` bits (`!0u64 >> (64 - w)`). Fail closed on non-constant, `Undef`, float, aggregate, or width-mismatched case values.
   - `ops[3 + 2*k + 1]`: `case_bb` — target basic block index (`usize`).

   > **Critical decoding subtlety:** Applying `decode_rel` to `case_val` silently corrupts every case literal. Only `ops[1]` (`cond`) uses relative encoding; `ops[3 + 2*k]` (`case_val_abs_id`) is an absolute function value slot ID.

2. **Historical `SWITCH_INST_MAGIC` case-range header format** (`(ops[0] >> 16) == 0x4B5`):
   - Note that the historical magic constant is `0x4B5` (bits `16..31` of `ops[0]`), **not** `1`. It was reverted before LLVM 3.7 and is not emitted by DXIL writers.
   - Explicitly guard `if !ops.is_empty() && (ops[0] >> 16) == 0x4B5` and fail closed with `ShaderBridgeError::UnsupportedDxil("switch case-range format is not supported in DXIL")` so a magic-tagged header word is never misinterpreted as an out-of-bounds `cond_ty`.

3. **Validation & hard bounds**:
   - Reject duplicate case literals (after masking to `w` bits) with `ShaderBridgeError::Malformed("duplicate DXIL switch case literal")`.
   - Enforce a hard cap (`MAX_SWITCH_CASES`, e.g. `256`) so pathological records cannot explode block count or compile time; fail closed with `ShaderBridgeError::UnsupportedDxil("switch case count exceeds limit in DXIL")`.
   - Validate `default_bb < n` and every `case_bb < n` (matching `Br` / `BrCond` bounds checks).

### 2.2 IR Representation & Inlining Impact

Replace `LlvmInst::UnsupportedSwitch` with:

```rust
Switch {
    cond: usize,
    cond_ty: usize,
    default_bb: usize,
    cases: Vec<(u64, usize)>, // (width-masked literal bits, target_bb)
}
```

Resolving `case_val_abs_id` to `(u64, usize)` during `parse_dxil_bitcode_inner` eliminates constant-ID remapping during helper inlining (constants are emitted before basic blocks in LLVM bitcode). All exhaustive matches on `LlvmInst` in `crates/nyxia-d3d12/src/dxil.rs` update as follows:
- `enum LlvmInst` (line 918): replace `UnsupportedSwitch` with `Switch { cond, cond_ty, default_bb, cases }`.
- `FUNC_CODE_INST_SWITCH` (line 2363): decode standard format, check `0x4B5` magic, resolve case literals, push terminator.
- `substitute_value_in_inst` (line 4320): call `replace(cond)`.
- `inline_entry_calls` terminator check (line 4445): keep `LlvmInst::Switch { .. }` accepted.
- Helper cloning/remapping (line 4759): remap `cond` with `remap_v`, remap `default_bb` and every `case_bb` with `remap_b`.
- `DxilCfg::analyze` (lines 5667, 5886, 5934, 6139): consume the normalized `BrCond`-only CFG (see §2.3).
- `emit_dxil_spirv` (line 12058): unreachable after normalization (return `Err(Malformed)` defensively if encountered).
- Audit/scanner collector (line 13356): run the same CFG normalization/check on `LlvmInst::Switch` so `dxil_scan` reports only genuinely unsupported switches (magic `0x4B5`, over-cap, irreducible fallthrough) under `"switch_terminator"` and genuinely unsupported loops under `"loop_without_structured_exit"`.

### 2.3 Structured Lowering Strategy & `spirv-val --target-env vulkan1.3` Guarantees

#### Why NOT blindly use direct `OpSelectionMerge` + `OpSwitch` everywhere?
1. **`i64` selectors are illegal in `OpSwitch` without `OpCapability Int64`**: `nyxia-d3d12` explicitly forbids `CAP_INT64` and represents `i64` as `v2u32` (`SpirvScalarTy::U64`).
2. **Fallthrough rules in SPIR-V 1.6 §2.11.2 are fragile**: a case construct may branch to at most one other case construct, be entered from at most one other case construct, and `T_1` must immediately precede `T_2` in both the `OpSwitch` operand list and physical block layout. Conditional fallthrough (`if (p) goto B; else goto M;`) or diamond fallthrough (`A -> C`, `B -> C`) fails `spirv-val`.
3. **Mixed staying/exiting/header-split switches inside loops**: `DxilCfg` Priority 2 and `loop_hdr_split` are designed around 2-way `BrCond` terminators. Adding multi-way switch rules directly into Passes 3–6 duplicates all existing Shape A1/A2/B/C/D edge cases.

#### Recommended Two-Tier Pre-CFG Normalization (`lower_switches`)

Run `lower_switches` **before** `DxilCfg::analyze` (and identically in the scanner audit path) so `DxilCfg` operates strictly on `Br` / `BrCond` / `Ret` / `Unreachable`:

1. **Deduplication & grouping (always runs first)**:
   - Drop every case `(lit, bb)` where `bb == default_bb` (it already falls through to `default_bb`).
   - Group remaining cases by target block `bb`, preserving deterministic order (e.g. first appearance / RPO order).
   - **0 groups remaining**: replace `Switch` with `LlvmInst::Br { dest: default_bb }`. (No `phi` rewrite needed; `default_bb` still sees predecessor `switch_bb`.)

2. **Case A — Disjoint arms (no arm can reach another target block before reconverging)**:
   - Detect fallthrough via a bounded forward reachability scan from each unique target block `T_i` stopping at `T_j` (another target) or `default_bb` (excluding paths passing through a backedge to a dominating enclosing loop header, and excluding `T_i` itself).
   - Emit a **grouped `BrCond` cascade** `S_0, S_1, ..., S_{m-1}` (where `S_0` reuses `switch_bb` in place):
     - For group `k` targeting `T_k` with literals `[c_{k,0}, c_{k,1}, ...]`:
       - Test `cond == c_{k,j}` using equality (`OP_I_EQUAL`, or `split_u64` + `OP_I_EQUAL` + `OP_LOGICAL_AND` for `i64` — reusing existing `dxil.rs` `i64` `ICMP_EQ` lowering at lines 8892–8915!).
       - **Important `i1` OR trap**: `LlvmInst::BinOp` in `dxil.rs` (lines 8367, 8414) emits `OP_BITWISE_OR`, which is **invalid** on `OpTypeBool` in Vulkan 1.3 SPIR-V. Either:
         - *(Simplest, zero `BinOp` change)*: emit one `BrCond` block per literal `(c, T_k)` (`eq` -> `T_k`, else next test block), OR
         - *(More compact for duplicate targets)*: handle `target_s == SpirvScalarTy::Bool` with `OP_LOGICAL_OR` (opcode `166`, already defined at `dxil.rs:287`) / `OP_LOGICAL_AND` (opcode `167`) in `LlvmInst::BinOp` so grouped literals emit one `BrCond` per unique target block `T_k`.
       - For narrower integer widths (`i8`/`i16`), mask `cond` to `w` bits before comparing if the value may carry upper dirty bits; for `i1`, compare `bool` directly (or zero-extend to `u32`).
       - `S_k` terminates in `BrCond { cond: match_k, true_bb: T_k, false_bb: S_{k+1} }`, with `S_{m-1}`'s `false_bb = default_bb`.
   - **Exact `OpPhi` predecessor remapping**:
     - If grouped (one `S_k` per unique `T_k`), replace every `(val, switch_bb)` incoming pair in `T_k` with `(val, S_k)` and in `default_bb` with `(val, S_{m-1})`. Each destination sees at most one renamed predecessor (1-to-1 rename, zero duplicates).
     - If ungrouped (one test block per literal), replace `(val, switch_bb)` with one `(val, S_idx)` per test block that targets that destination.
   - **Large-switch consideration**: for disjoint switches with `> 16` unique targets and `<= 32`-bit selectors, either build a balanced binary search tree over sorted literals (O(log N) depth, still plain `BrCond`, handles `i64` too) or retain a future `OpSwitch` fast-path behind the same `DxilCfg` contract. For #225, the cascade (or balanced BST for `m > 8`) guarantees 100% `spirv-val` validity with minimal risk.
   - **Why this guarantees validity**: every non-`default_bb` target `T_k` is strictly dominated by its test node `S_k`; mixed stay/continue/break/return/unreachable arms inside loops reuse `DxilCfg` Priority 2 unchanged; switch-as-loop-header reuses `loop_hdr_split` unchanged; `default_bb == merge_bb` reuses Shape D `SelMerge` trampolines unchanged; `i64` never emits `OpCapability Int64`.

3. **Case B — Acyclic fallthrough between switch targets (`T_i` can reach `T_j` before merging)**:
   - **Why naive `BrCond` cascade fails here**: in `case 0 -> A`, `A -> B`, `case 1 -> B`, `default -> M`, `S_1` branches to `B` while `A` also branches to `B`. `S_1` does not dominate `B`, so `spirv-val` rejects the cross-construct branch into `S_1`'s `then` arm.
   - **Solution — Topological guarded `if (state == j)` chain (no extra loop needed!)**:
     - Build the target reachability DAG among the switch's unique targets `{T_0, ..., T_{r-1}}` (plus `default_bb` if reachable from another target).
     - If the DAG contains a **cycle** (e.g. `case 0 -> A`, `case 1 -> B`, `A -> B`, `B -> A`): that is a genuinely irreducible multi-entry loop → **fail closed** with `ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")`.
     - Otherwise, topologically sort the targets `T_0, T_1, ..., T_{r-1}`.
     - Allocate a `Function`-storage-class `u32` selector `state_var` (or carry `state: u32` as SSA `OpPhi` across `Next_j` merge blocks).
     - In `switch_bb`: compute the initial `state` index (`0..r`, with `r` = skip/default) using the Case A `BrCond` cascade and jump to `Check_0`.
     - For each `T_j` in topological order:
       - `Check_j`: `BrCond { cond: (state == j), true_bb: T_j, false_bb: Next_j }`.
       - Inside `T_j`'s dominated region, rewrite every fallthrough jump targeting a later `T_k` (`k > j`) to set `state = k` and branch to `Next_j`.
       - Rewrite any jump leaving the switch region (to `M`, loop break, return, etc.) to set `state = r` (sentinel) and branch to `Next_j` (or leave `return`/`unreachable` in place if `Next_j` is outside no conflicting selection).
       - Carry any `OpPhi` values originally flowing from `T_j` into `T_k` (or from `switch_bb` into `T_k`) via `Next_j` `OpPhi` (using typed zero on the bypassed edge) so SSA dominance holds strictly into `T_k`.
     - Every `Check_j` is a textbook `if (state == j) { ... }` diamond merging cleanly at `Next_j`. Zero `OpSwitch` ordering rules, zero cross-construct jumps, handles conditional fallthrough (`A -> {B, M}`) and diamond fallthrough (`A -> C`, `B -> C`).

---

## 3. Resolving `loop_without_structured_exit` Patterns in `DxilCfg::analyze`

Currently `crates/nyxia-d3d12/src/dxil.rs` returns `"loop without structured exit in DXIL"` at exactly three sites:

| Site | Current condition | Real-world pattern | Resolution |
|---|---|---|---|
| `dxil.rs:5853` | `exits.is_empty()` and `pre_exit_ipdom[h] >= n` (or inside `body`) | Return-only / unreachable-only loop, or pure infinite loop | Emit synthetic `LoopMerge` block with `target: None` (`OpUnreachable`) anchored at latest body block in RPO. |
| `dxil.rs:5858` | `exits.len() > 1` | Multi-exit loop (distinct post-loop targets, normal + early-return/unreachable, diamond or chained post-loop exits) | Unified per-loop `exit_selector` (`u32`) + exit-dispatch block `D_h` with exact `OpPhi` remapping (§3.1). |
| `dxil.rs:5870` | `enclosing_loop[h] == Some(h_out)` and `!loop_body[h_out].contains(&loop_exit[h])` | Nested loop multi-level `break` directly to an outer loop's exit (or 3+ levels out) | Innermost-to-outermost exit-dispatch routing: place `D_h` inside `h_out`'s loop scope so `h` has a single-level exit `D_h`, and `D_h` performs the exit from `h_out` (§3.2). |

### 3.1 Multi-Exit Loop Exit-Dispatch Transformation (`exits.len() > 1`)

Process natural loops **innermost-to-outermost** (descending `rpo_pos[h]`):

1. Collect distinct exit targets `exits = [E_0, E_1, ..., E_{k-1}]` where `u ∈ loop_body[h]` and `E_i ∉ loop_body[h]`, sorted deterministically by `(rpo_pos[E_i], E_i)`.
2. Enforce a bounded exit cap (`MAX_LOOP_EXITS`, e.g. `64`); fail closed with `"loop without structured exit in DXIL"` if exceeded.
3. **Handle non-dominated exit targets (Trap 4b)**:
   - For any `E_i` that is **not** dominated by `h` (meaning an external edge outside `loop_body[h]` also reaches `E_i`, e.g. `0 -> {1, E_0}`, `1 -> {2, E_0}`, `2 -> {1, E_1}`):
     - If `E_i` is a small loop-free terminating leaf block (e.g. `<= 8` instructions ending in `Ret` or `Unreachable`, no inner loops), clone `E_i` into a fresh private exit block `E_i'` reachable only from `D_h` (preserving `E_i` for external predecessors and updating `E_i`'s `OpPhi`s accordingly).
     - If `E_i` is non-trivial/contains a loop and cannot be cloned within budget, **fail closed** with `"loop without structured exit in DXIL"`.
4. **Allocate per-loop `exit_selector` and trampolines**:
   - Allocate a `Function`-storage-class `u32` local variable `exit_sel_h` in `fn_allocas` (emitted at entry `pos == 0` right after `OP_LABEL`, before `bb_phis[0]`; initialized to `0` at entry for defensive cleanliness). *(Note: a pure SSA `OpPhi` for `exit_sel_h` at `D_h` is an equivalent zero-alloca optimization and works identically for `k == 2` and `k > 2`.)*
   - Create a fresh unified exit-dispatch block `D_h` (which becomes loop `h`'s **sole** exit, so `DxilCfg` sees `exits == [D_h]` and assigns `loop_merge_node[h] = NodeId::Real(D_h)`).
   - For each exiting edge `(u, E_i)` (`u ∈ loop_body[h]`):
     - Create an edge-split trampoline `T_{u,i}`: `OpStore exit_sel_h, i; OpBranch D_h;` (or if `u` only exits to a single `E_i`, redirect `(u, E_i)` directly via a single `T_i` when no `OpPhi` disambiguation is needed — keeping one trampoline per `(u, E_i)` edge guarantees exact `OpPhi` provenance when `u` can exit to two distinct targets `E_0` and `E_1` via `BrCond`).
     - Redirect `(u, E_i)` to `T_{u,i}` and keep `T_{u,i}` in `h`'s loop body scope.
5. **Exact `OpPhi` predecessor remapping (Trap 4a)**:
   - For every block `E_i` containing `OpPhi` instructions with incoming edges from inside `loop_body[h]`:
     - **Why naive rewriting fails**: a value `v` defined inside an `if` arm `u` inside the loop does **not** dominate `D_h` or `E_i`.
     - **Sound SSA fix**: create a matching `OpPhi` in `D_h` receiving:
       - `(v, T_{u,i})` for every redirected exiting edge `(u, E_i)` that supplied `v`, and
       - `(zero_const_of_ty, T_{u',j})` for every other trampoline `T_{u',j}` (`j != i`) entering `D_h` (never selected at runtime; typed zero avoids `OpUndef` driver quirks and stays scalar).
     - In `E_i`'s `OpPhi`, replace all incoming pairs `(v, u)` with `u ∈ loop_body[h]` with the single pair `(d_h_phi_id, dispatch_pred_for_E_i)`.
     - Leave any external incoming pairs `(ext_v, ext_pred)` (for `ext_pred ∉ loop_body[h]`) untouched.
6. **Dispatch block `D_h` lowering (Traps 4c & 4d)**:
   - `D_h` loads `sel = OpLoad exit_sel_h` and dispatches to `E_0, ..., E_{k-1}`:
     - **Disjoint exits** (`E_i` cannot reach `E_j` before reconverging): emit a `BrCond` chain (or `OpSelectionMerge M` + `OpSwitch sel, E_0, 1 -> E_1, ...` where `M` is the common forward post-dominator or `SynthKind::SelMerge` with `target: None` if all terminate).
     - **Direct `E_0 -> E_1` (2-exit fallthrough, Trap 4d)**: `D_h` emits `OpSelectionMerge E_1; OpBranchConditional (sel == 0), E_0, E_1;`. Valid in `spirv-val` because `E_0` branches directly to the selection's merge block.
     - **General acyclic DAG fallthrough (`k >= 3`)**: reuse the exact topological guarded `if (state == j)` dispatch from §2.3 Case B.
     - **Cyclic post-loop entry**: if two exits `E_i`, `E_j` enter a mutual cycle outside `h` without a dominating loop header, fail closed as `"irreducible control flow in DXIL"`.
   - **Outer-selection merge protection (Trap 4c)**:
     - Consider `0 -> {1, 5}`, `1 -> {2, 3 (ret)}`, `2 -> {1, 4}`, `3: ret`, `4 -> 5`, `5: ret`.
     - After rewriting loop `1`, `D_1` branches to `3` (`ret`) and `4` (`br 5`). Currently `DxilCfg` Priority 3 sets `sel_merge_node[D_1] = Synth(OpUnreachable)` because `ipdom[D_1] == vexit`, which makes `4 -> 5` an illegal jump from inside `D_1`'s selection directly to outer selection `0`'s merge block `5`!
     - **Fix in `DxilCfg::analyze` Priority 3**: when a `BrCond` `b` has one arm that **only terminates** (`Ret` / `Unreachable`, no path to any outer merge) and the other arm `cont` continues onward, claim `cont` (or synthesize a `SelMerge` trampoline targeting `cont`) as `sel_merge_node[b]` instead of emitting `target: None` (`OpUnreachable`). `3: ret` is a legal exit of `D_1`, and `4 -> 5` now executes outside `D_1`'s selection construct inside `0`'s construct.

### 3.2 Nested-Loop Multi-Level Break Routing

When processing loop `h_in` with `enclosing_loop[h_in] == Some(h_out)` innermost-to-outermost:
- Partition `h_in`'s exits into local exits (`E ∈ loop_body[h_out]`) and outer exits (`E ∉ loop_body[h_out]`).
- If there are **any** outer exits:
  - **1 exit total (single outer exit `E_out`, no local exit)**: insert a single-exit trampoline `D_{h_in}` (`OpBranch E_out`) inside `h_out`'s loop scope (recording `D_{h_in}` in `h_out`'s scope membership so Condition 3 passes, `compute_loop_ipdom` treats `D_{h_in}` as a leaf exiting to `vexit`, and `h_out`'s Pass 3 collects `(D_{h_in}, E_out)` as an exit of `h_out`).
  - **2+ exits total (mix of local exits and outer exits, or multiple distinct outer exits)**: use §3.1's `D_{h_in}` placed inside `h_out`'s loop scope. Local exit arms are `staying` in `h_out` (e.g. `Case 2a`), outer exit arms exit `h_out` (and when `h_out` is processed next in the bottom-up pass, `h_out` collects those outer exits and wraps them into `D_{h_out}` if `h_out` now has `> 1` exit!).
- By induction over nesting depth, every loop level only ever emits single-level exits to its own merge block or enclosing loop's scope.

### 3.3 Loops With No Exiting Successor (`exits.is_empty()`)

For `exits.is_empty()` where `fallback[h]` is not a valid outside block (`fallback[h] >= n` or `body.contains(&fallback[h])`):
- Synthesize a `LoopMerge` block with `target: None` (`OpUnreachable`), anchored at the loop's latest body block in RPO.
- Verify with `spirv-val --target-env vulkan1.3` that zero-predecessor `OpUnreachable` `OpLoopMerge` targets pass cleanly (both top-level and nested inside an outer loop).
- Return-only loops still exit the shader normally via `OpReturn`; the `OpUnreachable` block is purely structural.

### 3.4 Irreducible Control Flow Remains Fail-Closed

- Pass 2 (`dxil.rs:5768`) continues to reject every backedge `(u, v)` where `v` does not dominate `u` with `ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")`.
- Neither switch lowering nor multi-exit loop dispatch relaxes dominator-based reducibility checking.

---

## 4. Module Decomposition & Parallel-Merge Safety

`crates/nyxia-d3d12/src/dxil.rs` is ~14k lines and is frequently edited by parallel slices. `DxilCfg` (`dxil.rs:5323–6388`) and its unit tests (`dxil.rs:14030–14322`) have zero dependency on `SpvBuilder`, `DxilModule`, or resource metadata—only `LlvmInst`, `ShaderBridgeError`, and `std::collections`.

**Recommended decomposition for Issue #225 (lowest merge-conflict risk):**
- Add a focused new module **`crates/nyxia-d3d12/src/dxil_cfg.rs`** containing the new, self-contained **Issue #225 logic** only:
  - switch deduplication/fallthrough analysis and `lower_switches` (Case A cascade + Case B topo guarded chain),
  - multi-exit / multi-level break normalization (`normalize_multi_exit_loops`),
  - bounded exit-tail cloning helper,
  - `pub(crate)` caps (`MAX_SWITCH_CASES`, `MAX_LOOP_EXITS`, `MAX_CLONED_EXIT_INSTS`).
- Keep existing `NodeId`, `SynthKind`, `SynthBlock`, and `DxilCfg` in place in `crates/nyxia-d3d12/src/dxil.rs` during #225 (touching only the switch parser/IR variant, the Trap 4c Priority 3 fix, the `exits.is_empty()` `OpUnreachable` merge fallback, optional `OpLogicalOr`/`OpLogicalAnd` for `Bool` in `BinOp`, the `lower_switches` + `normalize_multi_exit_loops` call sites, and the scanner audit).
- A clean follow-up pure-move PR (no behavior change) can relocate `DxilCfg` and its inline unit tests into `crates/nyxia-d3d12/src/dxil_cfg.rs`.

### Existing Tests Requiring Updates

- `crates/nyxia-d3d12/tests/dxil_calls_tests.rs` (lines 2668–2678): currently encodes truncated switch `[0, 0]` and asserts `"switch control flow is not supported in DXIL"` → update to assert `Malformed("truncated DXIL switch record")` and add a `SWITCH_INST_MAGIC` (`0x4B5`) `UnsupportedDxil` assertion.
- `crates/nyxia-d3d12/tests/dxil_scan_tests.rs` (lines 461, 576, 584): currently expects `"switch_terminator"` for a valid switch and `"loop_without_structured_exit"` for a 2-exit void-return loop → update those fixtures to use genuinely unsupported forms (e.g. `0x4B5` magic switch; complex non-dominated or over-cap multi-exit loop) while verifying valid forms no longer fire.
- `crates/nyxia-d3d12/src/dxil.rs` (lines 14170–14198): `cfg_unit_rejects_irreducible_multi_exit_and_multilevel_break` currently asserts `Err` for `multi_exit` and `multilevel` → assert `Ok` with `assert_unique_merges(&cfg)` after normalization, while keeping `irred` asserting `Err("irreducible control flow in DXIL")`.

---

## 5. Clean-Room Synthetic Test Plan (`crates/nyxia-d3d12/tests/dxil_cfg_tests.rs`)

All tests use synthetic LLVM 3.7 bitcode built via the existing `SynthCs` / `BitWriter` helpers, zero external shader data, and validate output with `assert_structured_spirv_invariants(name, &spv)` (checking no `CAP_INT64`, unique merge blocks, no merge/continue collisions, and running `spirv-val --target-env vulkan1.3` when available).

### 5.1 Switch Decoding & Rejection Tests
1. `switch_decode_standard_and_legacy_magic_rejected`: verifies relative `cond` ID vs **absolute** `case_val` ID in standard format; confirms `(0x4B5 << 16) | ty_id` fails closed with `UnsupportedDxil`.
2. `switch_malformed_and_cap_rejected`: truncated (`ops.len() < 3`), odd operand count, OOB `default_bb` / `case_bb`, non-integer `cond_ty`, non-constant/`Undef` `case_val`, duplicate case literal, and `cases.len() > MAX_SWITCH_CASES`.

### 5.2 Switch Structured Lowering Tests
3. `switch_basic_disjoint_with_phis`: 4-way `i32` switch (`0, 1, 2, default`) merging at a single block with `OpPhi`, asserting zero `OpUnreachable` blocks.
4. `switch_duplicate_targets_and_default_to_merge`: multiple case literals targeting one block, a case targeting `default_bb`, `default_bb == merge_bb`, and degenerate all-cases-to-default folding to `Br`.
5. `switch_i8_i16_and_i64_selectors`: bit-width masking for narrow ints and `i64` lowering with no `OpCapability Int64`.
6. `switch_negative_and_wide_case_values`: sign-rotated negative values (`-1`, `i32::MIN`) and `u32::MAX`.
7. `switch_acyclic_and_conditional_fallthrough`: linear `case 0 -> A -> B`, `case 1 -> B`, `default -> M`, plus conditional `A -> {B, M}` with `OpPhi` flowing into `B`.
8. `switch_cyclic_fallthrough_rejected_as_irreducible`: `case 0 -> A`, `case 1 -> B`, `A -> B`, `B -> A` → asserts `Err("irreducible control flow in DXIL")`.
9. `switch_inside_loop_mixed_arms_and_header`: switch in loop mixing body-stay, continue, break, and early-return arms, plus switch as the loop header (`loop_hdr_split`).
10. `switch_in_inlined_helper`: helper containing a `switch` inlined into `main`, verifying `cond` remapping, preserved `case_val` literals, shifted block indices, and `OpPhi` integrity.

### 5.3 Multi-Exit & Nested-Exit Loop Tests
11. `loop_multi_exit_distinct_returns_with_phis`: 2-exit and 3-exit loops exiting to distinct `ret` blocks with `OpPhi` values defined inside **non-dominating** inner-loop branches (covers Trap 4a).
12. `loop_multi_exit_reconverging_post_loop`: 2-exit loop whose exits merge at a common post-loop block `M` with `OpPhi`.
13. `loop_multi_exit_fallthrough_e0_to_e1`: `E_0 -> E_1 -> ret` (covers Trap 4d).
14. `loop_multi_exit_normal_plus_ret_inside_outer_if`: `0 -> {1, 5}`, `1 -> {2, 3 (ret)}`, `2 -> {1, 4}`, `4 -> 5`, `5: ret` (covers Trap 4c).
15. `loop_multi_exit_shared_external_leaf_exit`: `0 -> {1, E_0}`, `1 -> {2, E_0}`, `2 -> {1, E_1}` with `E_0: ret` (covers Trap 4b bounded cloning).
16. `loop_return_only_and_infinite_merge`: `exits.is_empty()` loop with `OpUnreachable` synthetic `LoopMerge` (top-level and nested).
17. `loop_nested_multilevel_break_and_continue`: 2-level and 3-level nested loops with inner loop having both a local exit and a direct break to outer/outermost exit (covers §3.2 bottom-up routing).
18. `loop_nested_break_with_switch`: switch inside inner loop targeting inner exit, outer continue, and outer exit.
19. `loop_rejects_irreducible_and_complex_non_dominated_exit`: irreducible 2-entry loop still returns `Err("irreducible control flow in DXIL")`; non-trivial shared external multi-exit exceeding clone cap and `exits.len() > MAX_LOOP_EXITS` fail closed cleanly.

### 5.4 Ignored Live Vulkan 1.3 Compute E2E Readback Tests
Mirror the existing `cfg_chained_early_exits_nested_loops_vk_e2e` harness in `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs` (8 compute lanes, `VkHost`, zero `OpUnreachable` blocks, asserting exact `[u32; 8]` UAV readback and `validation_errors == 0`):

20. `cfg_switch_and_fallthrough_vk_e2e` (`#[ignore = "requires Vulkan 1.3 ICD"]`): 8 lanes covering unique case, duplicate-target cases, linear fallthrough with `OpPhi`, conditional fallthrough, switch-inside-loop early break, and default lane.
21. `cfg_multi_exit_nested_loop_vk_e2e` (`#[ignore = "requires Vulkan 1.3 ICD"]`): 8 lanes covering 3-exit loop (early return with non-dominating `OpPhi`, mid-loop break into post-loop adjustment, normal completion) plus a nested inner loop performing a direct multi-level break to the outer loop's exit on selected lanes.
