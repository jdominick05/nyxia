# DXIL `alloca`, 32-bit Pointer Bitcast Punning, and Console Global-Load Intrinsics Plan (issue #197)

## 1. Context, provenance, and verified baseline

Base: `feat/197-dxil-alloca-global-loads` (off `main` at `2f0be7c`). This 0-CPU Planner inspected
`AGENTS.md`, `designs/dxil-global-stores-plan.md`, `crates/nyxia-d3d12/src/dxil.rs`,
`crates/nyxia-d3d12/tests/dxil_calls_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_i64_ops_tests.rs`, and
`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`. No builds, tests, `cargo`/`rustc` runs, GPU tools,
locks, commits, pushes, or edits outside this plan file were performed.

Clean-room and privacy provenance: all design decisions derive strictly from public LLVM 3.7
bitcode format rules (`FUNC_CODE_INST_ALLOCA`, `FUNC_CODE_INST_GEP`, `FUNC_CODE_INST_LOAD`,
`FUNC_CODE_INST_STORE`, `FUNC_CODE_INST_CAST`), public DXIL intrinsic contracts, public SPIR-V 1.6
(`Function` storage class, `SPV_KHR_physical_storage_buffer` / `PhysicalStorageBuffer64`),
Vulkan 1.3 buffer device address rules, and this repository's existing code/tests. No code,
structs, shaders, captures, or text were copied from external emulators, private runtimes, or
commercial titles. All tests use hand-built synthetic bitcode only. This plan uses repo-relative
paths only and contains zero title names, raw logs, addresses/RVAs, module names, bytecode sizes,
title struct names, machine paths, session IDs, or pinned live test counts.

### 1.1 Scope and non-goals

In scope:
1. LLVM 3.7 `FUNC_CODE_INST_ALLOCA` (record 19) bitcode parsing, validation, non-`dx.op` helper
   inlining (`inline_entry_calls`), and SPIR-V 1.6 `Function`-storage-class lowering (hoisted to
   the entry block, excluded from `OpEntryPoint` interface) for 32-bit scalars (`i32`, `f32`) and
   1D fixed arrays (`[N x i32]`, `[N x f32]`, `1 <= N <= MAX_ALLOCA_ELEMS`).
2. `getelementptr` (constant and dynamic `i32` indices), scalar `load`, scalar `store`, and
   32-bit pointer `bitcast` type punning (`float* <-> i32*`, plus `[N x float]* <-> [N x i32]*`
   and `[N x T]* -> T2*` element-0 views) on `alloca`, `Private`, and `Workgroup` pointers with
   **zero SPIR-V pointer `OpBitcast`**.
3. Declaration-only console global-load intrinsics (mirroring the existing
   `xbox.global_store_dword*_with_cache` contract):
   - `xbox.global_load_dword_with_cache`: `i32(i32, i64, i32, i32)`
   - `xbox.global_load_dwordx2_with_cache`: `{ i32, i32 }(i32, i64, i32, i32)`
   - `xbox.global_load_dwordx3_with_cache`: `{ i32, i32, i32 }(i32, i64, i32, i32)`
   - `xbox.global_load_dwordx4_with_cache`: `{ i32, i32, i32, i32 }(i32, i64, i32, i32)`
   Lowered via `add_u64_offset` (`OpIAddCarry` on `v2u32`, zero `Int64`) + `OpBitcast ptr_psb_u32`
   + `OpLoad ty_u32 ptr Aligned 4` + `OpBitcast ty_i32`, with `use_psb64` pre-scan updated to detect
   global loads even without a root signature or global stores.
4. Interoperability verification for `dx.op.rawBufferLoad.i64` + `add i64` + `xbox.global_load_*`
   + `extractvalue` + `alloca` + `bitcast float* <-> i32*` `store`/`load` + `dx.op.binary.f32`
   (`FMin`/`FMax`) + `dx.op.atomicBinOp.i32` (raw UAV) + `dx.op.rawBufferStore.i32` (masks `1`,
   `7`, `15`).
5. Removal of the superseded negative assertion `(19, "unsupported ALLOCA record in DXIL")` in
   `crates/nyxia-d3d12/tests/dxil_calls_tests.rs:2640`, new SPIR-V validation test suite
   `crates/nyxia-d3d12/tests/dxil_alloca_gload_tests.rs`, and one new ignored live Vulkan compute
   E2E test in `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`.

Out of scope (fail closed with `UnsupportedDxil`):
- Dynamic or non-unit `alloca` element counts (`count != 1`, `undef`, SSA instruction counts).
- `alloca` with `inalloca` (bit 5), reserved bit 7 (`ALLOCA_RESERVED_BIT7`, later assigned in LLVM 3.9+), or unknown flag bits (`ops[3] & !0xFF`).
- `alloca` of `i1`, `i8`, `i16`, `i64`, `half`, `double`, structs, vectors, pointers, nested
  arrays, zero-length arrays (`N == 0`), or arrays exceeding `MAX_ALLOCA_ELEMS` (1024).
- Non-32-bit or mismatched-width pointer bitcasts (`i64*`, `i8*`, `i16*`, `half*`, `double*`,
  struct/vector pointers, different array lengths `N1 != N2`, scalar-ptr to array-ptr), and
  `ptrtoint`/`inttoptr` (cast opcodes 9/10).
- `Phi` or `Select` of pointer values, `InsertVal` of pointer values, and whole-array `load`/`store`
  on an `alloca [N x T]*` root.
- Multi-dimensional GEPs (`indices.len() >= 3`), non-zero base GEP indices, and out-of-bounds
  constant GEP indices on `alloca [N x T]*`.
- Defined-body `xbox.global_load_*_with_cache` declarations and unknown `xbox.*` declarations.

### 1.2 Verified source baseline (`dxil.rs` and tests)

- **Parser (`crates/nyxia-d3d12/src/dxil.rs`):**
  - `FUNC_CODE_INST_ALLOCA` constant is already defined (`dxil.rs:91`, value `19`) and currently
    returns `Err(ShaderBridgeError::UnsupportedDxil("unsupported ALLOCA record in DXIL"))` at
    `dxil.rs:1946-1950`.
  - `FUNC_CODE_INST_CAST` (`dxil.rs:1440-1465`): decodes `[val_rel, dst_ty, opcode]`. `opcode == 11`
    is `bitcast`.
  - `FUNC_CODE_INST_GEP` (`dxil.rs:1666-1704`): decodes `[inbounds, pointee_ty, ptr_rel,
    idx_rels...]`. **Latent issue flagged:** lines `1685-1688` look up `LlvmType::Pointer(elem_ty)`
    in `types` and fall back to `.unwrap_or(0)`. If an explicit-type `alloca` or GEP references a
    pointer type absent from `types`, silently storing type `0` corrupts `f.val_types[res_id]`.
    Fix by appending `LlvmType::Pointer(elem_ty)` to `types` when missing (both in `ALLOCA` and
    `GEP`).
  - `FUNC_CODE_INST_LOAD` (`dxil.rs:1705-1730`): handles both 4-operand LLVM 3.7 explicit-type
    layout (`[ptr_rel, result_ty, align, is_volatile]`) and 3-operand legacy layout
    (`[ptr_rel, align, is_volatile]`, deriving result type from `LlvmType::Pointer(inner)`). Both
    resolve accurately when `f.val_types[ptr]` is a valid `Pointer(view_ty)`.
  - `FUNC_CODE_INST_STORE | FUNC_CODE_INST_STORE_OLD` (`dxil.rs:1731-1745`): decodes `[ptr_rel,
    val_rel, ...]`.
  - `LlvmType::Pointer(usize)` (`dxil.rs:686`) does not store address space; address space is
    tracked separately on `GlobalVarMeta` (`dxil.rs:844-847`).
- **Inliner (`dxil.rs:2707-3470`):**
  - `instruction_result_id` (`dxil.rs:2928-2942`): must include `LlvmInst::Alloca { res_id, .. }`
    so `inline_entry_calls` allocates a fresh result ID per inlined call site.
  - `substitute_value_in_inst` (`dxil.rs:2944-3002`): `LlvmInst::Alloca` has no SSA operands.
  - `inline_entry_calls` clone loop (`dxil.rs:3262-3427`): must clone and remap `res_id` for
    `LlvmInst::Alloca`. Helper body blocks are appended at `helper_entry = old_block_count + 1`
    (not block 0), so hoisting `OpVariable ... Function` from all reachable blocks into
    `cfg.rpo[0]` guarantees valid SPIR-V even when an `alloca` originates inside an inlined helper.
  - `callable_type_supported` (`dxil.rs:2429-2433`): already permits non-function pointer params.
- **Console intrinsic infrastructure (`dxil.rs:2194-2600`, `4382-4541`, `6942-7051`):**
  - `CONSOLE_GLOBAL_STORE_DWORD` (`dxil.rs:2194`) and `CONSOLE_GLOBAL_STORE_DWORDX4`
    (`dxil.rs:2195`), `ConsoleGlobalStoreKind` (`dxil.rs:2198-2201`), `CalleeClass`
    (`dxil.rs:2204-2208`), `console_global_store_kind` (`dxil.rs:2210-2216`), `classify_callee`
    (`dxil.rs:2449-2505`), and `validate_console_global_store_call` (`dxil.rs:2508-2600`).
  - `use_psb64` pre-scan (`dxil.rs:4382`, `4437-4439`, `4541`): currently checks only
    `root_sig.is_some() || uses_global_store` on the already-inlined entry function `func`.
  - Lowering (`dxil.rs:6942-7051`): validates `!use_psb64`, resolves `args[1]` as
    `DxilVal::Scalar(_, SpirvScalarTy::U64)`, ignores opaque `i32` hints (`args[0]`, `args[3]`,
    `args[4]`), and emits sequential 4-byte `add_u64_offset` + `OpBitcast ptr_psb_u32` +
    `OpStore ... Aligned 4`.
- **Emitter storage classes & pointer lowering (`dxil.rs:337-343`, `3548-3564`, `5243-5246`,
  `5985-6131`, `6475-6933`, `9156-9191`):**
  - `SC_PRIVATE = 6` (`dxil.rs:339`) and `SC_WORKGROUP = 4` (`dxil.rs:341`) exist; `SC_FUNCTION`
    (`7`) is **not yet defined**.
  - `DxilVal` (`dxil.rs:3548-3564`) has `{ Scalar, Aggregate, Handle, HeapHandle }`. The only
    exhaustive match outside `Handle`/`HeapHandle` consumers is `InsertVal` (`dxil.rs:6478`).
  - `gep_targets` (`dxil.rs:5243`), `global_spv_arrays` (`dxil.rs:5244`), and `workgroup_vars`
    (`dxil.rs:5245`) track `Private` and `Workgroup` globals.
  - `Cast` (`dxil.rs:5987-6000`) currently rejects any non-scalar operand with
    `UnsupportedDxil("non-scalar CAST in DXIL")`.
  - `Gep` (`dxil.rs:6515-6539`) requires `indices.len() == 2` and constant zero `indices[0]`,
    inserting into `gep_targets`.
  - `Load` (`dxil.rs:6540-6797`) supports `addrspace(3)` (`Workgroup`) and initialized `Private`
    `f32` global arrays.
  - `Store` (`dxil.rs:6798-6933`) supports `addrspace(3)` (`Workgroup`) only.
  - Function block assembly (`dxil.rs:9156-9182`) emits `fn_header` followed by
    `for &bb in &cfg.rpo { OP_LABEL, bb_phis[bb], bb_insts[bb], bb_term[bb] }`.
- **Existing test audit (`crates/nyxia-d3d12/tests/dxil*.rs`):**
  - Search for `ALLOCA|alloca|global_load|global_store` across all `tests/dxil*.rs` found **exact
    hit**: `crates/nyxia-d3d12/tests/dxil_calls_tests.rs:2640` contains
    `(19, "unsupported ALLOCA record in DXIL")`. No other `dxil*.rs` file asserts that refusal.
  - `dxil_global_stores_tests.rs` and `dxil_i64_ops_tests.rs` cover `xbox.global_store_*` and
    `rawBufferLoad.i64` only.
  - `vk_bridge_e2e.rs` already contains the `dxil_sm6_i64_ops_global_store_e2e` pattern
    (`vk_bridge_e2e.rs:6906+`) using `Context::new(true, None, None)`, `validation_errors()`, and
    hand-assembled DXIL compute shaders.

## 2. File-touch matrix (strict isolation from PR #196)

| File | Action | Scope |
|---|---|---|
| `designs/dxil-alloca-gload-plan.md` | Create | This design document (0-CPU Planner). |
| `crates/nyxia-d3d12/src/dxil.rs` | Edit | `SC_FUNCTION`, `MAX_ALLOCA_ELEMS`, `LlvmInst::Alloca`, `FUNC_CODE_INST_ALLOCA` parser + `GEP` pointer-type append fix, inliner hooks, `DxilVal::Ptr` + `DxilPtrKind`, `alloca`/`Gep`/`Load`/`Store`/`Cast` (32-bit ptr bitcast punning), `ConsoleGlobalLoadKind` + validator + `use_psb64` pre-scan + lowering. |
| `crates/nyxia-d3d12/tests/dxil_calls_tests.rs` | Edit (1 line) | Remove `(19, "unsupported ALLOCA record in DXIL")` from the `refused` array at line 2640. |
| `crates/nyxia-d3d12/tests/dxil_alloca_gload_tests.rs` | Create | Comprehensive synthetic DXIL + `spirv-val --target-env vulkan1.3` unit/negative test suite. |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | Edit (append) | New `#[ignore = ...]` live Vulkan compute E2E test `dxil_sm6_alloca_pun_global_load_e2e`. |

No edits to `device.rs`, `cmdlist.rs`, `heap.rs`, `dxbc.rs`, `Cargo.toml`, or any other crate.

## 3. Detailed design

### 3.1 LLVM 3.7 `FUNC_CODE_INST_ALLOCA` (record 19) decoding

Constants:
```rust
const MAX_ALLOCA_ELEMS: u64 = 1024;
const ALLOCA_ALIGN_MASK: u64 = 0x1F;      // bits 0..=4: 0 = default, 1..=30 => 1 << (v - 1)
const ALLOCA_INALLOCA_BIT: u64 = 1 << 5;  // 0x20: refused
const ALLOCA_EXPLICIT_TY_BIT: u64 = 1 << 6; // 0x40: ops[0] is allocated element T
const ALLOCA_RESERVED_BIT7: u64 = 1 << 7;  // 0x80: reserved in LLVM 3.7 (later assigned in LLVM 3.9+), refused
```

IR representation:
```rust
LlvmInst::Alloca {
    res_id: usize,
    elem_ty: usize, // resolved allocated element type T (scalar or [N x scalar])
}
```

Exact LLVM 3.7 record layout `[inst_ty_id, size_ty_id, size_val_id, align_and_flags]`:
1. `require_func(&mut active_func)?;`
2. Arity check:
   - `ops.len() < 4` -> `Err(ShaderBridgeError::Malformed("truncated DXIL ALLOCA record"))`
   - `ops.len() > 4` -> `Err(ShaderBridgeError::Malformed("invalid DXIL ALLOCA record"))`
3. Parse operands:
   - `inst_ty_id = ops[0] as usize` (must exist in `types`, else `Malformed("invalid DXIL ALLOCA type")`).
   - `size_ty_id = ops[1] as usize` (must exist in `types` and match `LlvmType::Integer(_)`, else
     `Malformed("invalid DXIL ALLOCA size type")`).
   - `size_val_id = ops[2] as usize` — **ABSOLUTE value ID** (must NOT call `decode_rel`! Per
     LLVM 3.7 `BitcodeReader::ParseFunctionBody`, `FUNC_CODE_INST_ALLOCA` calls
     `ValueList.getValueFwdRef(Record[2], SizeTy)` directly on the unencoded slot ID).
   - `align_field = ops[3]`.
4. Validate `align_and_flags`:
   - If `(align_field & (ALLOCA_INALLOCA_BIT | ALLOCA_RESERVED_BIT7)) != 0` or
     `(align_field & !0xFF) != 0`, return
     `Err(ShaderBridgeError::UnsupportedDxil("unsupported ALLOCA flags in DXIL"))`.
   - `let _align_enc = align_field & ALLOCA_ALIGN_MASK;` (note: implicit natural alignment on
     SPIR-V `Function` variables satisfies 4-byte scalar/array access).
   - `let explicit_type = (align_field & ALLOCA_EXPLICIT_TY_BIT) != 0;`
5. Validate `size_val_id` is constant integer `1`:
   - Look up `size_val_id` in `f.consts` then `global_consts`.
   - Accept only `Some(LlvmConst::Int(cty, 1))` where `types.get(*cty)` is `Some(LlvmType::Integer(_))`
     (note: `LlvmConst::Null` represents `0`, `Undef` is non-1, and non-constant SSA IDs are absent
     from `consts`).
   - Otherwise return `Err(ShaderBridgeError::UnsupportedDxil("dynamic or non-unit ALLOCA count in DXIL"))`.
6. Resolve `(elem_ty, ptr_ty)`:
   - If `explicit_type`:
     - `elem_ty = inst_ty_id`.
     - Find existing `LlvmType::Pointer(inner)` with `*inner == elem_ty`, else push
       `LlvmType::Pointer(elem_ty)` to `types` and use the new index as `ptr_ty` (never fall back
       to `0`).
   - Else (`explicit_type == false`):
     - `types.get(inst_ty_id)` must be `Some(LlvmType::Pointer(inner))`, else return
       `Err(ShaderBridgeError::Malformed("invalid DXIL ALLOCA pointer type"))`.
     - `elem_ty = *inner`, `ptr_ty = inst_ty_id`.
7. Validate allocated element type `elem_ty`:
   - Allowed:
     - `Some(LlvmType::Float | LlvmType::Integer(32))`
     - `Some(LlvmType::Array(inner_ty, count))` where `1 <= *count && *count <= MAX_ALLOCA_ELEMS`
       and `matches!(types.get(*inner_ty), Some(LlvmType::Float | LlvmType::Integer(32)))`
   - Anything else (including `count == 0`, `count > MAX_ALLOCA_ELEMS`, `i1`/`i8`/`i16`/`i64`,
     `half`/`double`, structs, nested arrays, vectors, pointers) returns
     `Err(ShaderBridgeError::UnsupportedDxil("unsupported ALLOCA type in DXIL"))`.
8. Allocate SSA value ID:
   - `let res_id = func_next_val; func_next_val += 1; f.val_types.push(ptr_ty);`
   - `f.push_inst(LlvmInst::Alloca { res_id, elem_ty }, false);`

Helper `ensure_ptr_type(types: &mut Vec<LlvmType>, pointee: usize) -> usize`: reuse this in both
`FUNC_CODE_INST_ALLOCA` and `FUNC_CODE_INST_GEP` (`dxil.rs:1685-1688`) to eliminate the latent
`.unwrap_or(0)` fallback.

### 3.2 `inline_entry_calls` integration

- `instruction_result_id` (`dxil.rs:2928-2942`): add `| LlvmInst::Alloca { res_id, .. }`.
- `substitute_value_in_inst` (`dxil.rs:2944-3002`): add `LlvmInst::Alloca { .. } => {}`.
- `inline_entry_calls` clone arm (`dxil.rs:3262-3427`):
  ```rust
  LlvmInst::Alloca { res_id, elem_ty } => cloned.push(LlvmInst::Alloca {
      res_id: remap_helper_result(*res_id, &value_map)?,
      elem_ty: *elem_ty,
  }),
  ```
- Multiple calls to the same helper with an `alloca` each receive a distinct `res_id` via
  `value_map`, producing distinct `OpVariable ... Function` slots in `fn_allocas`.
- **Documented caveat:** if a helper containing an `alloca` is called inside a loop, its hoisted
  `OpVariable ... Function` slot is shared across loop iterations (matching static-alloca hoisting
  semantics in LLVM/DXC). Because `emit_dxil_spirv` iterates `cfg.rpo`, unreachable blocks emit no
  dead `OpVariable`.

### 3.3 SPIR-V 1.6 lowering: `Function` storage class choice

Use **`SC_FUNCTION = 7`** (not `SC_PRIVATE = 6`):
- Matches LLVM `alloca` semantics 1:1 (per-invocation function-local storage, no module-global
  state).
- Must **not** be added to `OpEntryPoint` interface variables (`iface_vars`).
- Every `OpVariable %ptr_fn_ty %var_id Function` is appended to a dedicated `fn_allocas: Vec<u32>`
  buffer rather than `b.body`.
- During final function assembly (`dxil.rs:9156-9182`):
  ```rust
  for (pos, &bb) in cfg.rpo.iter().enumerate() {
      SpvBuilder::emit(&mut b.body, OP_LABEL, &[bb_lbls[bb]]);
      if pos == 0 {
          b.body.extend_from_slice(&fn_allocas);
      }
      b.body.extend_from_slice(&bb_phis[bb]);
      b.body.extend_from_slice(&bb_insts[bb]);
      b.body.extend_from_slice(&bb_term[bb]);
      ...
  }
  ```
- Deduplicate `Function` types in `emit_dxil_spirv`:
  - `fn_scalar_ptr_tys: HashMap<SpirvScalarTy, u32>` for `OpTypePointer %id Function %spv_scalar`
  - `fn_array_tys: HashMap<(SpirvScalarTy, u32), (u32, u32)>` for `(arr_ty, ptr_fn_arr_ty)`
- Uninitialized `OpVariable %ptr_fn_ty %var_id Function` (no initializer operand) is valid under
  `spirv-val --target-env vulkan1.3`.

### 3.4 Zero-`OpBitcast` 32-bit pointer type punning

Add:
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DxilPtrKind {
    Function,
    Private,
    Workgroup,
}
```
And add variant to `DxilVal`:
```rust
Ptr {
    spv_ptr_id: u32,
    backing_scalar_ty: SpirvScalarTy,
    view_scalar_ty: SpirvScalarTy,
    is_array_root: bool,
    array_len: Option<u32>,
    kind: DxilPtrKind,
},
```
Update the exhaustive match in `InsertVal` (`dxil.rs:6478`) to reject `DxilVal::Ptr { .. }` with
`UnsupportedDxil("unsupported INSERTVAL element value in DXIL")`.

Rules across instructions (emitting **ZERO** SPIR-V pointer `OpBitcast`s):

1. **`LlvmInst::Alloca { res_id, elem_ty }`:**
   - Scalar `Float` / `Integer(32)`:
     `backing = F32 / I32`, `ptr_ty = ensure_fn_scalar_ptr(backing)`, emit
     `OpVariable %ptr_ty %var_id Function` into `fn_allocas`, record
     `DxilVal::Ptr { spv_ptr_id: var_id, backing_scalar_ty: backing, view_scalar_ty: backing, is_array_root: false, array_len: None, kind: Function }`.
   - Array `Array(inner, count)`:
     `backing = F32 / I32`, `(arr_ty, ptr_arr_ty) = ensure_fn_array_ty(backing, count as u32)`,
     emit `OpVariable %ptr_arr_ty %var_id Function` into `fn_allocas`, record
     `DxilVal::Ptr { spv_ptr_id: var_id, backing_scalar_ty: backing, view_scalar_ty: backing, is_array_root: true, array_len: Some(count as u32), kind: Function }`.

2. **`LlvmInst::Gep { res_id, ptr, indices }`:**
   - If `vals.get(ptr)` is `Some(DxilVal::Ptr { .. })`:
     - If `is_array_root`:
       - Require `indices.len() == 2` and constant zero `indices[0]` (else `UnsupportedDxil`).
       - If `indices[1]` is a constant integer `idx_c`, validate `idx_c >= 0 && (idx_c as u64) < len`
         (else `Malformed("DXIL GEP index out of range")`).
       - Resolve `indices[1]` via `resolve_val` (supports both constant and dynamic `i32`/`u32`
         SSA values; reject `U64` via `reject_u64_dxop` / `UnsupportedDxil`).
       - Coerce index to `U32` (`coerce_scalar`).
       - Emit `OpAccessChain %ptr_sc_backing %ep %spv_ptr_id %idx_u32` **at the GEP site** (ensures
         exact SSA dominance if the index mutates later in a loop).
       - Insert `DxilVal::Ptr { spv_ptr_id: ep, backing_scalar_ty, view_scalar_ty, is_array_root: false, array_len: None, kind }` into `vals[*res_id]`.
     - Else (scalar root or already-indexed element pointer):
       - Allow `indices.len() == 1` with constant zero `indices[0]`: clone pointer into `vals[*res_id]`.
       - Any other shape fails closed with `UnsupportedDxil`.
   - Else: keep the existing `gep_targets` fast-path for `Private` / `Workgroup` globals.

3. **`LlvmInst::Cast { res_id, ty, val, opcode }` (`opcode == 11` `bitcast`):**
   - If `*opcode == 11` and operand is either `vals.get(val) == Some(DxilVal::Ptr { .. })` OR
     resolvable to a `Private` / `Workgroup` global (or `gep_targets` / `CeGep` entry — materialize
     its `OpAccessChain` into a `DxilVal::Ptr` if needed, verifying backing scalar is 32-bit
     `F32`/`I32`/`U32` and rejecting `Bool`/`U64`/`Void`):
     - Require both source type (`func.val_types[*val]`) and destination type (`*ty`) are
       `LlvmType::Pointer(src_inner)` and `LlvmType::Pointer(dst_inner)`.
     - Allow strictly:
       - **Scalar-to-scalar 32-bit pun:** `src_inner, dst_inner ∈ {Float, Integer(32)}` ->
         copy `DxilVal::Ptr` with `view_scalar_ty = scalar_of(dst_inner)`. **0 SPIR-V insts.**
       - **Array-to-array 32-bit pun (same length):**
         `src_inner = Array(s1, n1)`, `dst_inner = Array(s2, n2)` with `n1 == n2` and
         `s1, s2 ∈ {Float, Integer(32)}` -> copy `DxilVal::Ptr` with
         `view_scalar_ty = scalar_of(s2)` and `is_array_root = true`. **0 SPIR-V insts.**
       - **Array-root to element-0 32-bit pun:**
         `src_inner = Array(s1, _)`, `dst_inner = s2` with `s1, s2 ∈ {Float, Integer(32)}` ->
         emit `OpAccessChain %ptr_sc_backing %ep %spv_ptr_id %c_u32_0` (no `OpBitcast`!), return
         `DxilVal::Ptr { spv_ptr_id: ep, backing_scalar_ty, view_scalar_ty: scalar_of(s2), is_array_root: false, array_len: None, kind }`.
     - Reject all other pointer bitcasts (mismatched width, `i64*`, `i8*`, `i16*`, `half*`,
       `double*`, struct/vector pointers, mismatched array length, scalar-to-array) with
       `Err(ShaderBridgeError::UnsupportedDxil("unsupported pointer bitcast in DXIL"))`.
   - Reject `opcode == 9` (`ptrtoint`) and `opcode == 10` (`inttoptr`) on pointers with
     `UnsupportedDxil`.
   - All existing scalar `Cast` paths remain unchanged.

4. **`LlvmInst::Load { res_id, ty, ptr }`:**
   - If `vals.get(ptr)` is `Some(DxilVal::Ptr { spv_ptr_id, backing_scalar_ty, view_scalar_ty, is_array_root, .. })`:
     - If `is_array_root`: return `UnsupportedDxil("unsupported aggregate load from alloca in DXIL")`.
     - Compute `dst_s = llvm_ty_to_scalar(*ty)`. Reject `U64` / `Void` / `Bool` (only 32-bit
       `F32` / `I32` / `U32` allowed on punned pointers).
     - Verify `dst_s` matches `view_scalar_ty` up to `I32`/`U32` signedness equivalence (if mismatched,
       return `Malformed("mismatched pointer load type in DXIL")`).
     - Emit `OpLoad %backing_spv_ty %loaded %spv_ptr_id`.
     - Call `coerce_scalar(&mut b, loaded, backing_scalar_ty, dst_s)?` (emits a **value**
       `OpBitcast` if and only if `backing_scalar_ty != dst_s`, never a pointer `OpBitcast`).
     - Insert `DxilVal::Scalar(final_id, dst_s)` into `vals[*res_id]`.
   - Else: existing `Workgroup` / `Private` global paths run unchanged.

5. **`LlvmInst::Store { ptr, val }`:**
   - If `vals.get(ptr)` is `Some(DxilVal::Ptr { spv_ptr_id, backing_scalar_ty, view_scalar_ty, is_array_root, kind, .. })`:
     - If `is_array_root`: return `UnsupportedDxil("unsupported aggregate store to alloca in DXIL")`.
     - If `kind == DxilPtrKind::Private`: return `UnsupportedDxil("store to read-only global pointer in DXIL")`.
     - Resolve `*val` -> must be `DxilVal::Scalar(v_id, v_s)` with `v_s ∈ {F32, I32, U32}`.
     - Verify `v_s` matches `view_scalar_ty` up to `I32`/`U32` equivalence.
     - Coerce `v_id` from `v_s` to `backing_scalar_ty` via `coerce_scalar` (value `OpBitcast` only
       when types differ).
     - Emit `OpStore %spv_ptr_id %v_coerced`.
   - Else: existing `Workgroup` store path runs unchanged.

Note on `Private`/`Workgroup` materialization on `bitcast`:
- Materializing a `Workgroup` pointer into `DxilVal::Ptr` reuses `workgroup_vars` (emitting the
  `OpVariable ... Workgroup` lazily if not yet created).
- Materializing a `Private` pointer into `DxilVal::Ptr` reuses `global_spv_arrays` (initializing
  the `OpVariable ... Private` lazily if not yet created; `Store` remains rejected for `Private`).

### 3.5 Console global-load intrinsics (`xbox.global_load_dword{,x2,x3,x4}_with_cache`)

Constants and types:
```rust
const CONSOLE_GLOBAL_LOAD_DWORD: &str = "xbox.global_load_dword_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX2: &str = "xbox.global_load_dwordx2_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX3: &str = "xbox.global_load_dwordx3_with_cache";
const CONSOLE_GLOBAL_LOAD_DWORDX4: &str = "xbox.global_load_dwordx4_with_cache";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsoleGlobalLoadKind {
    Dword,
    DwordX2,
    DwordX3,
    DwordX4,
}

impl ConsoleGlobalLoadKind {
    const fn dword_count(self) -> usize {
        match self {
            Self::Dword => 1,
            Self::DwordX2 => 2,
            Self::DwordX3 => 3,
            Self::DwordX4 => 4,
        }
    }
}
```
Add `CalleeClass::ConsoleGlobalLoad(ConsoleGlobalLoadKind)` and `console_global_load_kind(&str)`.

1. **Classification (`classify_callee`, `dxil.rs:2470`):**
   - If `console_global_load_kind(name)` is `Some(kind)`:
     - Require `f.is_proto && f.blocks.is_empty()`, else return
       `Err(ShaderBridgeError::UnsupportedDxil("defined console intrinsic in DXIL"))`.
   - Unknown `xbox.*` names continue to fall through to
     `Err(ShaderBridgeError::UnsupportedDxil("call to function without a body in DXIL"))` without
     leaking function names.

2. **Signature validation (`validate_console_global_load_call`, mirroring
   `validate_console_global_store_call` at `dxil.rs:2508-2600`):**
   - Reject `vararg` (both callee type and optional call-site `fnty`).
   - If `fnty` is `Some(fid)`, verify types exist and match `ret` and `params` via
     `types_compatible`.
   - Require `res_id != usize::MAX`.
   - Return type check on both `ret` and `call_ty`:
     - `Dword`: `is_i32(ret)` and `is_i32(call_ty)`
     - `DwordX2` / `DwordX3` / `DwordX4`: `LlvmType::Struct(fields)` with
       `fields.len() == kind.dword_count() && fields.iter().all(|&ft| is_i32(ft))`
   - Require `params.len() == 4 && args.len() == 4`.
   - Require `is_i32(params[0]) && is_i64(params[1]) && is_i32(params[2]) && is_i32(params[3])`.
   - Require every `caller.val_types[args[i]]` is `types_compatible` with `params[i]`.
   - Hook into `validate_function` (`dxil.rs:2778-2785`).

3. **`use_psb64` pre-scan (`dxil.rs:4382`, `4437-4439`, `4541`):**
   - Rename `uses_global_store` -> `uses_global_mem`.
   - Set `uses_global_mem = true` when
     `console_global_store_kind(cname).is_some() || console_global_load_kind(cname).is_some()`.
   - `let use_psb64 = root_sig.is_some() || uses_global_mem;`
   - Because `func` is already inlined, global loads inside helper functions automatically enable
     `use_psb64` (even with `root_sig == None` and zero global stores).

4. **SPIR-V lowering (`dxil.rs:6942+`):**
   - Guard `*res_id == usize::MAX || args.len() != 4` -> `UnsupportedDxil`.
   - Guard `!use_psb64` -> `Malformed("PSB64 not enabled for console global load")`.
   - `args[0]`, `args[2]`, `args[3]` are opaque selector/cache hints: validated as `i32` and **never
     dereferenced** (zero SPIR-V instructions emitted for them).
   - Resolve `args[1]` -> must be `DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64)`.
   - Loop `for k in 0..kind.dword_count()`:
     - `elem_addr = if k == 0 { addr_uvec2 } else { let off = get_u32_const(&mut b, &mut u32_consts, (k * 4) as u32); add_u64_offset(&mut b, addr_uvec2, off) };`
     - `ptr = b.alloc(); OpBitcast %ptr_psb_u32 %ptr %elem_addr`
     - `w_u32 = b.alloc(); OpLoad %ty_u32 %w_u32 %ptr Aligned 4`
     - `w_i32 = b.alloc(); OpBitcast %ty_i32 %w_i32 %w_u32`
     - Collect `w_i32`.
   - Result insertion:
     - `count == 1`: `vals.insert(*res_id, DxilVal::Scalar(words[0], SpirvScalarTy::I32))`
     - `count >= 2`: `vals.insert(*res_id, DxilVal::scalar_aggregate(words.into_iter().map(|id| (id, SpirvScalarTy::I32)).collect()))`
   - Exact emitted counts (zero `Int64`):
     - `dword`: 0 `OpIAddCarry`, 1 `ptr_psb_u32` `OpBitcast`, 1 `OpLoad`, 1 `ty_i32` `OpBitcast`
     - `dwordx2`: 1 `OpIAddCarry` (`+4`), 2 `ptr_psb_u32` `OpBitcast`, 2 `OpLoad`, 2 `ty_i32` `OpBitcast`
     - `dwordx3`: 2 `OpIAddCarry` (`+4`, `+8`), 3 `ptr_psb_u32` `OpBitcast`, 3 `OpLoad`, 3 `ty_i32` `OpBitcast`
     - `dwordx4`: 3 `OpIAddCarry` (`+4`, `+8`, `+12`), 4 `ptr_psb_u32` `OpBitcast`, 4 `OpLoad`, 4 `ty_i32` `OpBitcast`

## 4. Interoperability audit

Audited the full chain `rawBufferLoad.i64` -> `add i64` -> `xbox.global_load_*` -> `extractvalue`
-> `bitcast float* -> i32*` `store` -> `float` `load` -> `dx.op.binary.f32` (`FMin`/`FMax`) ->
`dx.op.atomicBinOp.i32` -> `dx.op.rawBufferStore.i32`:

| Stage | Line(s) | Status | Notes |
|---|---|---|---|
| `dx.op.rawBufferLoad.i64` | `dxil.rs:7709-7940` | Clean | Uses `load_handle_base_va` + `add_u64_offset` + two `OpLoad ty_u32 Aligned 4` + `OpCompositeConstruct ty_v2u32`. Returns `DxilVal::Aggregate` of `SpirvScalarTy::U64`. |
| `xbox.global_load_*` -> `extractvalue` | New + `dxil.rs:6400-6446` | Clean | `DxilVal::scalar_aggregate` produces `DxilAggElem::Scalar(id, I32)` elements directly consumed by `ExtractVal`. |
| `extractvalue` -> `bitcast float* -> i32*` `store` -> `float` `load` | New | Clean | `Store` accepts `I32`, coerces via value `OpBitcast` to `F32` backing slot. `Load` loads `F32` directly with zero extra bitcast. |
| `dx.op.binary.f32` (`FMin`/`FMax`) | `dxil.rs:8760-8811` | Clean | Emits `GLSL.std.450` `FMin` (`37`) / `FMax` (`40`), coercing operands via `coerce_scalar` to `F32` and returning `DxilVal::Scalar(_, F32)`. |
| `dx.op.atomicBinOp.i32` (raw UAV) | `dxil.rs:8492-8680` | Clean | `handle_kind == 11` uses `coord0` directly as byte offset (`8526-8528`). Uses `add_u64_offset` + `OpBitcast ptr_psb_u32` + `OpAtomic*` (`Device` scope, `Relaxed` semantics) on `PhysicalStorageBuffer`, returning coerced `I32`. Supports ops `0..=8`. |
| `dx.op.rawBufferStore.i32` (masks `1`, `7`, `15`) | `dxil.rs:7992-8139` | Clean | Loops `ch in 0..4u32` skipping unset mask bits (`1` writes ch 0; `7` writes ch 0..2; `15` writes ch 0..3). `coerce_scalar(..., U32)` handles `I32`, `U32`, and `F32` values transparently. `undef` or `0` `elementOffset` both yield `byte_off = idx_u`. Emits `OpStore ... Aligned 4`. |
| `FUNC_CODE_INST_GEP` pointer type lookup | `dxil.rs:1685-1688` | **Latent bug flagged** | `.unwrap_or(0)` silently mis-types GEP results if `Pointer(elem_ty)` is absent from `types`. Fixed by `ensure_ptr_type`. |
| `use_psb64` pre-scan | `dxil.rs:4382, 4437, 4541` | **Gap fixed** | Previously checked `uses_global_store` only; updated to `uses_global_mem` covering both loads and stores. |

No other interoperability mismatches found in `dxil.rs`.

## 5. Invariants and failure modes

1. **No `Int64` capability:** every 64-bit address path (`rawBufferLoad.i64`, `add i64`,
   `xbox.global_load_*`, `rawBufferStore.i32`, `atomicBinOp.i32`) uses `v2u32` + `OpIAddCarry`.
2. **Zero SPIR-V pointer `OpBitcast`:** `bitcast` between 32-bit scalar/array pointers changes only
   `view_scalar_ty` in `DxilVal::Ptr` and coerces values on `OpLoad`/`OpStore`.
3. **SPIR-V `Function` variable placement:** every `OpVariable ... Function` appears strictly
   between the entry block's `OpLabel` and the first non-`OpVariable` instruction, and never appears
   in `OpEntryPoint`'s interface operand list.
4. **Absolute `ALLOCA` size value ID:** `ops[2]` is never passed through `decode_rel`.
5. **Dynamic GEP dominance:** `OpAccessChain` for `DxilVal::Ptr` arrays is emitted at the
   `LlvmInst::Gep` instruction site so dynamic indices are captured before any later loop mutation.
6. **Opaque hints never dereferenced:** `args[0]`, `args[2]`, `args[3]` of `xbox.global_load_*`
   emit zero SPIR-V instructions even when passed runtime SSA values or `undef`.
7. **Privacy-preserving errors:** unknown `xbox.*` declarations never leak callee names in error
   messages.
8. **Fail-closed boundaries:** unsupported `alloca` counts/flags/types, unsupported pointer
   bitcasts, out-of-bounds constant GEP indices, whole-array `alloca` load/store, and bad
   `xbox.global_load_*` signatures all return explicit `UnsupportedDxil` or `Malformed` errors
   without panicking.

## 6. Test matrix

### 6.1 Unit & SPIR-V validation suite: `crates/nyxia-d3d12/tests/dxil_alloca_gload_tests.rs`

Every positive test validates output with `spirv-val --target-env vulkan1.3` and asserts zero
`OpCapability Int64`, zero `OpTypeInt 64`, and zero `OpBitcast` whose result type is `OpTypePointer`.

Positive tests:
1. `alloca_scalar_explicit_and_legacy_forms_and_abs_size_id`: tests scalar `i32` and `f32` `alloca`
   with both `explicit_type = 1` and `explicit_type = 0`, placing constant `1` at a value ID whose
   relative decoding would differ from its absolute ID. Asserts `Function` `OpVariable` appears
   immediately after entry `OpLabel` and is absent from `OpEntryPoint`.
2. `alloca_array_const_and_dynamic_gep_indices`: `[4 x float]` and `[4 x i32]` with both constant
   and `threadId`-derived dynamic indices; verifies `OpAccessChain`, `OpStore`, `OpLoad`, and zero
   pointer `OpBitcast`.
3. `pointer_bitcast_punning_alloca_private_and_workgroup`: covers `float* -> i32*` (store `i32`,
   load `f32`), `i32* -> float*` (store `f32`, load `i32`), `[4 x float]* -> [4 x i32]*`, and
   `[4 x float]* -> i32*` (element-0 view) on `alloca`, `addrspace(3)` `Workgroup`, and
   initialized `Private` global arrays; asserts zero pointer `OpBitcast`.
4. `alloca_inside_helper_called_twice_hoists_distinct_slots`: non-`dx.op` helper with `alloca`
   called twice from `main`; asserts two distinct `OpVariable ... Function` hoisted to entry block.
5. `console_global_load_all_widths_without_root_sig`: `dword`, `dwordx2`, `dwordx3`, `dwordx4`
   without root signature or global stores; asserts `use_psb64` triple, exact `OpIAddCarry` counts
   `(0, 1, 2, 3)`, exact `ptr_psb_u32` `OpBitcast` counts `(1, 2, 3, 4)`, exact
   `OpLoad ... Aligned 4` counts `(1, 2, 3, 4)`, and exact `ty_i32` `OpBitcast` counts
   `(1, 2, 3, 4)`.
6. `console_global_load_ignores_opaque_hints_and_helper_enables_psb64`: sentinel/runtime/`undef`
   hints emit zero SPIR-V constants/instructions; global load inside helper enables `use_psb64`.
7. `interop_global_load_alloca_pun_fmin_fmax_atomic_raw_store`: full chain `rawBufferLoad.i64` +
   `add i64` + `xbox.global_load_dwordx4/x3` + `extractvalue` + `alloca [4 x float]` +
   `bitcast float* -> i32*` `store` + `load float` + `FMin`/`FMax` + `atomicBinOp.i32` (raw UAV) +
   `rawBufferStore.i32` (masks `1`, `7`, `15`).

Negative / fail-closed tests:
8. `alloca_malformed_and_unsupported_records`: truncated (`< 4`), over-long (`> 4`), dynamic/non-1
   counts (`0`, `2`, `undef`, SSA instruction), disallowed flags (`inalloca` bit 5, reserved bit 7,
   bit 7, reserved upper bit), disallowed types (`i1`, `i8`, `i64`, `half`, `double`, struct,
   nested array, `[0 x float]`, `[1025 x float]`), and `explicit_type = 0` with non-pointer
   `ops[0]`.
9. `pointer_bitcast_and_alloca_access_refusals`: `float* -> i64*`, `float* -> i8*`,
   `float* -> struct*`, `[4 x float]* -> [3 x float]*`, `float* -> [4 x float]*`, `ptrtoint` /
   `inttoptr`, whole-array `alloca` `load`/`store`, out-of-bounds constant GEP index, 3-index GEP,
   non-zero first GEP index, and `Store` to `Private` punned pointer.
10. `console_global_load_signature_and_declaration_refusals`: defined body, unknown `xbox.*` name
    (asserting zero name leak), arity 3 / arity 5, void return, wrong struct length, `f32` struct
    field, `i64` hint, `i32` address, `fnty` mismatch, varargs.

### 6.2 Existing test edit: `crates/nyxia-d3d12/tests/dxil_calls_tests.rs`

- Remove `(19, "unsupported ALLOCA record in DXIL"),` at line 2640 (record 19 with 0 operands now
  returns `Malformed("truncated DXIL ALLOCA record")`, covered by test 8 above).

### 6.3 Live Vulkan compute E2E test: `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`

Add `#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]`
test `dxil_sm6_alloca_pun_global_load_e2e` (following the `dxil_sm6_i64_ops_global_store_e2e`
structure at `vk_bridge_e2e.rs:6906+`):
- Resources:
  - SRV `t0` (raw buffer): stores `base_va` (chosen to force a 32-bit low-to-high carry when added
    to `carry_delta`) pointing to a 7-dword source buffer (`4` floats for `dwordx4` + `3` floats
    for `dwordx3`, including negative and fractional values so `FMin` and `FMax` are distinct).
  - UAV `u0` (raw buffer): output region for `rawBufferStore.i32` (masks `15`, `7`, and `1`) plus
    a dedicated 4-byte atomic counter slot initialized to `0`.
- Compute shader flow (`LANES = 16`):
  1. `dx.op.threadId.i32` -> lane index `tid`.
  2. `dx.op.rawBufferLoad.i64` + `add i64` (carry crossing) -> `src_va_4` and `src_va_3`.
  3. `xbox.global_load_dwordx4_with_cache` from `src_va_4` -> 4 `i32` words.
  4. `xbox.global_load_dwordx3_with_cache` from `src_va_3` -> 3 `i32` words.
  5. `alloca [4 x float]` -> GEP -> `bitcast float* -> i32*` -> `store i32` for all 4 words
     (exercising both constant and dynamic indices) -> `load float` back via `float*`.
  6. `dx.op.binary.f32` `FMin` and `FMax` across the 4 punned floats.
  7. `dx.op.atomicBinOp.i32` (`Add`, `+1`) on raw UAV `u0` counter offset, capturing returned old
     ticket.
  8. `dx.op.rawBufferStore.i32`:
     - mask `15`: 4 punned dwords
     - mask `7`: 3 dwords from `dwordx3`
     - mask `1`: scalar results (`FMin` bits, `FMax` bits, atomic ticket).
- Assertions: exact bit-for-bit readback for every lane and mask, final atomic counter equals
  `LANES`, captured tickets form exact permutation `0..LANES`, and
  `validation_errors() - baseline == 0` on both real GPU and `llvmpipe`.

## 7. Formal-soundness checklist

- [ ] `FUNC_CODE_INST_ALLOCA` enforces `ops.len() == 4`, decodes `ops[2]` as absolute value ID,
      enforces constant integer `1`, rejects bits 5/7 and unknown upper bits of `ops[3]`, handles
      both `explicit_type = 1` and `explicit_type = 0`, and bounds `1 <= N <= MAX_ALLOCA_ELEMS`.
- [ ] `ensure_ptr_type` eliminates silent `.unwrap_or(0)` fallback in both `ALLOCA` and `GEP`.
- [ ] `LlvmInst::Alloca` is wired into `instruction_result_id`, `substitute_value_in_inst`, and
      `inline_entry_calls` clone/remap.
- [ ] All `OpVariable ... Function` instructions are hoisted immediately after `cfg.rpo[0]`'s
      `OpLabel` and omitted from `OpEntryPoint`.
- [ ] `DxilVal::Ptr` tracks `(spv_ptr_id, backing_scalar_ty, view_scalar_ty, is_array_root,
      array_len, kind)` and emits zero SPIR-V pointer `OpBitcast` instructions.
- [ ] `InsertVal` rejects `DxilVal::Ptr`; `Store` rejects `DxilPtrKind::Private` and array roots;
      `Load` rejects array roots; `Cast` rejects non-32-bit/mismatched pointer bitcasts.
- [ ] `xbox.global_load_dword{,x2,x3,x4}_with_cache` enforce exact arity 4, `i32` opaque hints,
      `i64` address, exact return shape (`i32` or `{ i32; 2..=4 }`), declaration-only status, and
      privacy-safe errors for unknown `xbox.*`.
- [ ] `use_psb64` pre-scan (`uses_global_mem`) enables PSB64 for global loads even without a root
      signature or global stores.
- [ ] Verification gate passes under machine lock: `cargo fmt --all -- --check`,
      `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`,
      `cargo check --workspace --all-targets`, `cargo test --workspace`,
      ignored `dxil_sm6_alloca_pun_global_load_e2e` on GPU and `llvmpipe` with validation,
      `python3 -I tools/privacy_scan.py --self-test`, and `python3 -I tools/privacy_scan.py .`.

## 8. Post-implementation addendum

- Reused `ensure_ptr_type` in `MODULE_CODE_GLOBALVAR` explicit-type handling (in addition to
  `FUNC_CODE_INST_ALLOCA` and `FUNC_CODE_INST_GEP`) after synthetic pointer-bitcast tests surfaced
  the same fallback pattern on explicit-type `Private` and `Workgroup` globals when the pointer
  type is absent from the type table.
- Added `Hash` derive to `SpirvScalarTy` to deduplicate storage-class scalar pointer and function
  array types in `emit_dxil_spirv`.
- Kept `dxil_sm6_alloca_pun_global_load_e2e` computing `carry_delta` dynamically from `src_va` so
  the 64-bit address addition exercises a 32-bit low-to-high carry boundary on any Vulkan ICD.
