# DXIL Global-Store Intrinsics, `insertvalue`, and 64-bit Integer Values Plan (issue #189)

## 1. Context, provenance, and verified baseline

Base: `feat/189-dxil-global-stores` (after #188). This 0-CPU Planner inspected `AGENTS.md`,
issue #189, `designs/dxil-function-calls-plan.md`, `crates/nyxia-d3d12/src/dxil.rs`,
`crates/nyxia-d3d12/src/dxbc.rs`, `crates/nyxia-d3d12/tests/dxil_calls_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_tests.rs`, and read-only checks of the pinned `gantry-host`
dependency (`context.rs`, `vkhost/mod.rs`, `vkhost/pipelines.rs`, `vkhost/shaders.rs`).
No builds, tests, `cargo`/`rustc` runs, GPU tools, locks, commits, pushes, or edits outside this
plan file were performed.

Clean-room and privacy provenance: all design decisions derive strictly from public LLVM 3.7
bitcode format rules, public DXIL intrinsic contracts, public SPIR-V 1.6
(`SPV_KHR_physical_storage_buffer` / `PhysicalStorageBuffer64`), Vulkan 1.3 buffer device address
rules, this repository's existing code/tests, and the privacy-safe contract stated in issue #189.
No code, structs, shaders, captures, or text were copied from external emulators, private runtimes,
or commercial titles. All tests use hand-built synthetic bitcode only. This plan contains
repo-relative paths only, and no title names/identifiers, raw logs, addresses/RVAs, module names,
machine paths, session IDs, or pinned live test counts.

### 1.1 Privacy-safe observed contract (issue #189)

After #188 merged, the clean scratch `--boot-probe --stage entry` reaches Xbox-origin
`ID3D12Device` slot 62 `CreateComputePipelineStateX` with the observed ABI and returns `E_FAIL`
before reading `riid`, leading to a guest C++ exception and residual `BREAKPOINT` (no host/external
VEH fault or guest `ACCESS_VIOLATION`). Issue #189 identifies three reusable DXIL translator gaps
in the guest compute shader (`DXBC` with `DXIL` chunk, `void @main()`, no additional function
definitions besides `main`):

1. **`insertvalue` aggregate construction:** `FUNC_CODE_INST_INSERTVAL` (record 27) constructs a
   `{ i32, i32, i32, i32 }` aggregate from four 32-bit values. The parser currently rejects record
   27 with `UnsupportedDxil("unsupported INSERTVAL record in DXIL")`.
2. **64-bit integer (`i64`) address values:** a 64-bit store address is loaded via
   `dx.op.rawBufferLoad.i64` and extracted via `extractvalue 0`. Current `rawBufferLoad` lowering
   assumes 32-bit elements and `SpirvScalarTy`/`DxilVal` have no 64-bit scalar width.
3. **Two declaration-only console global-store intrinsics (void return, no bodies):**
   - `xbox.global_store_dwordx4_with_cache`:
     `void(i32, i64, { i32, i32, i32, i32 }, i32, i32)`
   - `xbox.global_store_dword_with_cache`:
     `void(i32, i64, i32, i32, i32)`
   Argument 1 (`i64`) is a raw GPU global virtual address (matching Nyxia's host buffer device
   addresses); argument 2 is the value; arguments 0, 3, and 4 (`i32`) are opaque selector/cache
   hints that must never be dereferenced. Current `classify_callee` refuses non-`dx.op.`
   declaration-only callees.

### 1.2 Verified source baseline in `dxil.rs`, `dxbc.rs`, and `gantry-host`

- **Vulkan 1.3 / Gantry feature verification (critical check):**
  - `gantry-host` `context.rs:1646`: `core.shader_int64 = s.shader_int64;` — **optional** feature,
    enabled only if supported by the physical device (not guaranteed on every backend such as
    MoltenVK).
  - `gantry-host` `context.rs:1656`: `enabled12.buffer_device_address = vk::TRUE;` — **always
    enabled** on every Gantry Vulkan 1.3 device.
  - `gantry-host` `vkhost/pipelines.rs:1463-1570`: Gantry's own compute shader uses pure 32-bit
    SPIR-V with `OpCapability PhysicalStorageBufferAddresses` (`5347`),
    `OpMemoryModel PhysicalStorageBuffer64 GLSL450` (`5348`), `uvec2` addresses, `OpIAddCarry` +
    `OpIAdd` for 64-bit carry arithmetic, and `OpBitcast` from `uvec2` to
    `OpTypePointer PhysicalStorageBuffer T`.
  - `dxil.rs:3742-3789`, `dxil.rs:4336-4368`, `dxil.rs:6115`, `dxil.rs:6251`, `dxil.rs:6675`:
    `dxil.rs` **already** uses `ty_v2u32` (`uvec2`), `ty_carry_struct` (`{ u32, u32 }`),
    `add_u64_offset` (`OP_I_ADD_CARRY` + `OP_I_ADD` + `OP_COMPOSITE_CONSTRUCT`), and `OP_BITCAST`
    to `ptr_psb_*` (`SC_PHYSICAL_STORAGE_BUFFER = 5349`) with **zero** `OpCapability Int64` and
    **zero** `OpTypeInt 64`.
- **Parser & bitcode decoding (`crates/nyxia-d3d12/src/dxil.rs`):**
  - `BitReader::read_vbr` (`dxil.rs:510-529`): currently loops `for _ in 0..12`. With `UNABBREV`
    payload width `VBR6` (5 data bits per chunk), 12 chunks hold only **60 bits** — a 64-bit integer
    constant whose sign-rotated encoding requires 61–64 bits needs 13 chunks (65 bits)! This must
    be widened (Section 4.1).
  - `decode_sign_rotated` (`dxil.rs:560-566`): uses `-((v >> 1) as i64)` for odd `v` (matching
    `dxil_tests.rs` and `dxil_calls_tests.rs`). Must be preserved to avoid breaking existing tests;
    sign-rotated edge-case documented in Section 4.1.
  - `FUNC_CODE_INST_EXTRACTVAL` (`dxil.rs:1481-1508`): parses only a single `ops[1]` index and
    does not handle forward type words.
  - `FUNC_CODE_INST_INSERTVAL` (`dxil.rs:1799-1803`): currently returns
    `UnsupportedDxil("unsupported INSERTVAL record in DXIL")`.
  - **Existing test assertion to update:** `crates/nyxia-d3d12/tests/dxil_calls_tests.rs:2642`
    contains `(27, "unsupported INSERTVAL record in DXIL")` in its table of refused function
    records. Removing that single entry is required once record 27 is implemented.
- **Module/inliner/classification (`dxil.rs:2062-3086`):**
  - `types_compatible` (`dxil.rs:2062-2118`) takes `&DxilModule`; factoring out
    `types_compatible_in(types: &[LlvmType], a, b)` lets both parser and inliner reuse it.
  - `classify_callee` (`dxil.rs:2183-2231`) returns `CalleeClass::{Intrinsic, Helper(usize)}`,
    accepting only `dx.op.*` prototypes and defined in-module helpers.
  - `validate_function` (`dxil.rs:2338-2419`) validates reachable functions and calls before
    inlining.
  - `inline_entry_calls` (`dxil.rs:2649-3086`), `instruction_result_id` (`dxil.rs:2551-2564`),
    and `substitute_value_in_inst` (`dxil.rs:2566-2620`) handle all `LlvmInst` variants; adding
    `InsertVal` and updating `ExtractVal` keeps inlining sound.
- **Emitter (`dxil.rs:3130-7261`):**
  - `SpirvScalarTy` (`dxil.rs:3131-3137`): `{ Void, Bool, I32, U32, F32 }` (no 64-bit variant).
  - `DxilVal` (`dxil.rs:3140-3156`): `Aggregate(Vec<(u32, SpirvScalarTy)>)` is flat only. Only 4
    producers construct it (`dxil.rs:5667`, `5793`, `5912`, `6127`) and 1 consumer reads it
    (`ExtractVal` at `dxil.rs:4969`).
  - `resolve_val` (`dxil.rs:4279-4329`): currently truncates `LlvmConst::Int` to `*v as i32`,
    maps `Null`/`Undef` of **any** non-float/non-bool type (including structs, arrays, and `i64`!)
    to `Scalar(0, U32)`, and rejects `LlvmConst::Aggregate` with
    `UnsupportedDxil("aggregate constant in DXIL")`.
  - `use_psb64` (`dxil.rs:3742`): currently `let use_psb64 = root_sig.is_some();`. Checked at
    `dxil.rs:3743`, `3763`, `4130`, and `b.finish(use_psb64)` at `dxil.rs:7260` — zero hidden
    assumptions that `root_sig` is `Some` when `use_psb64` is `true`.
  - `rawBufferLoad` (`dxil.rs:6000-6128`): line 6083 checks only `cname.ends_with(".f32")`,
    silently treating any other suffix (including `.i64`) as 32-bit `u32` with 4-byte channel
    stride!
  - `rawBufferStore` (`dxil.rs:6129-6260`): uses `OpBitcast ptr_psb_u32` +
    `OpStore ptr val Aligned 4` (matching our console global-store lowering).
  - `dxbc.rs:762-794`: `SpvBuilder::finish(use_psb64)` emits `SPIRV_VERSION_1_6` and
    `OpMemoryModel PhysicalStorageBuffer64 GLSL450` when `use_psb64` is `true`, else `Logical`.

### 1.3 Scope and non-goals

In scope:
- LLVM 3.7 `FUNC_CODE_INST_INSERTVAL` (record 27) parsing (including forward type words),
  validation, inliner cloning/remapping/substitution, and lowering into nested-capable aggregates,
  with `FUNC_CODE_INST_EXTRACTVAL` (record 26) updated for full consistency across flat and nested
  index paths and constant aggregate bases (`undef`, `zeroinitializer`/null, constant aggregate).
- Pure 32-bit `uvec2` (`SpirvScalarTy::U64` -> `ty_v2u32`) 64-bit integer scalar representation
  (no `OpCapability Int64` required), full `dx.op.rawBufferLoad.i64` lowering (8-byte element
  offsets, alignment, mask, 5-field `{ i64, i64, i64, i64, i32 }` result), `i64` constant/`undef`/
  `null` handling, VBR6 64-bit widening, and explicit refusal of unsupported 64-bit operations.
- Exact classification, validation, and PSB64 lowering of the two observed declaration-only console
  global-store intrinsics (`xbox.global_store_dword_with_cache` and
  `xbox.global_store_dwordx4_with_cache`), enabling `PhysicalStorageBuffer64` +
  `SPV_KHR_physical_storage_buffer` + `PhysicalStorageBufferAddresses` even when `root_sig` is
  `None`.
- Hand-built synthetic LLVM 3.7 bitcode tests in a new integration test file
  `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`, plus removing the obsolete record-27
  refusal row from `crates/nyxia-d3d12/tests/dxil_calls_tests.rs:2642`.

Out of scope (explicit non-goals):
- Other console shader intrinsics (loads, atomics, `s_load`, alignment, lane, min/max, etc.).
- General 64-bit arithmetic (`add`/`sub`/`mul`/`div`/shift/bitwise/cmp/cast on `i64`), `f64`,
  `rawBufferStore.i64`, or typed `bufferLoad.i64` — all explicitly refused rather than truncated.
- General LLVM IR coverage, optimizer/DCE, title-specific logic, or shader cache/DXBC/NYXS changes.
- Gantry API/feature/dependency changes, `nyxia-app`, `nyxia-hle`, or device slot-62 changes.
- Closing #185, #187, or #189 before post-merge live probe verification.

---

## 2. File-touch matrix

| File | Planned change |
|---|---|
| `designs/dxil-global-stores-plan.md` | This plan. Author may append a privacy-safe post-implementation addendum (no raw logs, addresses, names, machine paths, session IDs, or pinned test counts). |
| `crates/nyxia-d3d12/src/dxil.rs` | (1) Widen `BitReader::read_vbr` loop from `12` to `14` chunks with bit-64 overflow check for `VBR6` 64-bit integers. (2) Factor `types_compatible_in(&[LlvmType], a, b)`. (3) Add `parse_value_type_pair` helper and `resolve_aggregate_index_path` helper; implement `FUNC_CODE_INST_INSERTVAL` (record 27) and extend `FUNC_CODE_INST_EXTRACTVAL` (record 26) to `indices: Vec<usize>` with forward type words and structural validation. (4) Add `LlvmInst::InsertVal` and update `LlvmInst::ExtractVal` in parser, `instruction_result_id`, `substitute_value_in_inst`, and `inline_entry_calls`. (5) Add `CalleeClass::ConsoleGlobalStore(ConsoleGlobalStoreKind)`, `validate_console_global_store_call`, and `validate_function` dispatch. (6) Add `SpirvScalarTy::U64` (`ty_v2u32`), `DxilAggElem` recursive aggregate model, `u64_consts` / `c_v2u32_0`, constant materialization for `i64` and aggregate `Null`/`Undef`/`Aggregate`, explicit `U64` refusals at all non-supported ops (`BinOp`, `Cast`, `Cmp`, `BrCond`, `Load`/`Store`, non-supported `dx.op` paths). (7) Implement `dx.op.rawBufferLoad.i64` (`+0, +8, +16, +24` byte offsets, two `Aligned 4` `u32` loads -> `uvec2`, alignment/mask validation) and refuse unsupported `rawBufferLoad`/`rawBufferStore` suffixes. (8) Add `uses_global_store` scan, set `use_psb64 = root_sig.is_some() || uses_global_store`, and emit PSB64 `OpStore` (`Aligned 4`) for both console global-store intrinsics using `add_u64_offset` for `+4/+8/+12`. |
| `crates/nyxia-d3d12/tests/dxil_calls_tests.rs` | Single-line update at line 2642: remove obsolete `(27, "unsupported INSERTVAL record in DXIL")` entry from the `refused` instruction-record table. All other tests and assertions remain untouched. |
| `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs` (new) | Self-contained synthetic LLVM 3.7 bitcode builder (mirroring `dxil_calls_tests.rs` helpers without modifying shared test files) and full all-target test matrix (Section 8), including optional `spirv-val --target-env vulkan1.3`. |

> **Note on `dxil_calls_tests.rs:2642`:** This single-line removal is strictly required because
> issue #189 supersedes the prior refusal of `FUNC_CODE_INST_INSERTVAL` (record 27). Truncated and
> invalid `INSERTVAL` forms are thoroughly tested in `dxil_global_stores_tests.rs`. No other lines
> of `dxil_calls_tests.rs` are touched.

No-touch list: `dxbc.rs`, `shader.rs`, `root_sig.rs`, `device.rs`, `device_stubs.rs`,
`xbox_device.rs`, `trace.rs`, `pipeline.rs`, `com.rs`, `types.rs`, `resource.rs`, `lib.rs`,
`exports.rs`, `tests/dxil_tests.rs`, `tests/fixtures/**`, all other workspace crates
(`nyxia-vfs`, `nyxia-pack`, `nyxia-os`, `nyxia-hle`, `nyxia-app`), `gantry` crates,
`Cargo.toml`, `Cargo.lock`, `AGENTS.md`, `README.md`, `THIRD_PARTY.md`, `tools/**`, prior design
plans.

---

## 3. LLVM 3.7 `FUNC_CODE_INST_INSERTVAL` (27) & `EXTRACTVAL` (26)

### 3.1 IR representation

Update `LlvmInst` (`dxil.rs:702-771`):

```rust
ExtractVal {
    res_id: usize,
    agg: usize,
    indices: Vec<usize>,
},
InsertVal {
    res_id: usize,
    agg_ty: usize,
    agg: usize,
    val: usize,
    indices: Vec<usize>,
},
```

Helper updates:
- `instruction_result_id` (`dxil.rs:2551`): include `LlvmInst::InsertVal { res_id, .. }`.
- `substitute_value_in_inst` (`dxil.rs:2566`):
  - `LlvmInst::ExtractVal { agg, .. } => replace(agg)`
  - `LlvmInst::InsertVal { agg, val, .. } => { replace(agg); replace(val); }`
- `inline_entry_calls` (`dxil.rs:2940`):
  - `LlvmInst::ExtractVal { res_id, agg, indices }`: remap `res_id`, `agg`; clone `indices`.
  - `LlvmInst::InsertVal { res_id, agg_ty, agg, val, indices }`: remap `res_id`, `agg`, `val`;
    preserve `agg_ty`; clone `indices`.

### 3.2 Exact LLVM 3.7 bitcode operand decoding (`getValueTypePair`)

Per LLVM 3.7 `BitcodeWriter.cpp` / `BitcodeReader.cpp` (`USE_RELATIVE_IDS`):
- `FUNC_CODE_INST_INSERTVAL` (record code `27`):
  `[agg_rel, (agg_ty if forward), val_rel, (val_ty if forward), idx0, idx1, ...]`
- `FUNC_CODE_INST_EXTRACTVAL` (record code `26`):
  `[agg_rel, (agg_ty if forward), idx0, idx1, ...]`

Implement a shared private parser helper `parse_value_type_pair`:

```rust
fn parse_value_type_pair(
    ops: &[u64],
    slot: &mut usize,
    next_val: usize,
    val_types: &[usize],
    types: &[LlvmType],
    trunc_err: &'static str,
    bad_ty_err: &'static str,
    bad_val_err: &'static str,
) -> Result<(usize, usize), ShaderBridgeError> {
    let enc = *ops.get(*slot).ok_or(ShaderBridgeError::Malformed(trunc_err))?;
    *slot += 1;
    let enc_u32 = u32::try_from(enc).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    let next_u32 = u32::try_from(next_val).map_err(|_| ShaderBridgeError::Malformed(bad_val_err))?;
    if enc == 0 || enc > next_val as u64 {
        // Forward reference in LLVM 3.7 relative encoding: explicit type word follows immediately.
        let ty = *ops.get(*slot).ok_or(ShaderBridgeError::Malformed(trunc_err))? as usize;
        *slot += 1;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        let val = next_u32.wrapping_sub(enc_u32) as usize;
        Ok((val, ty))
    } else {
        let val = next_val - enc as usize;
        let ty = val_types
            .get(val)
            .copied()
            .ok_or(ShaderBridgeError::Malformed(bad_val_err))?;
        if types.get(ty).is_none() {
            return Err(ShaderBridgeError::Malformed(bad_ty_err));
        }
        Ok((val, ty))
    }
}
```

Key properties:
- Backward references (`1 <= enc <= next_val`): consume 1 operand, decode `next_val - enc`, look up
  type in `val_types`.
- Forward references (`enc == 0` or `enc > next_val`): consume 2 operands (`val_rel`, `ty_id`),
  validate `ty_id < types.len()`, decode using exact LLVM 3.7 32-bit wrapping subtraction
  `next_u32.wrapping_sub(enc_u32)`. Note: if a forward-referenced operand is never resolved by the
  time `emit_dxil_spirv` walks RPO blocks, `resolve_val` returns
  `Malformed("unresolved DXIL SSA value")`; value numbering remains strictly aligned.
- Remaining operands `ops[slot..]` are the index path (`indices`). Require `!indices.is_empty()`
  (else `Malformed("truncated DXIL INSERTVAL record")` / `"truncated DXIL EXTRACTVAL record"`).
- Reject index values that do not fit in `usize` (`Malformed`).
- Bound index path length (e.g., `MAX_AGGREGATE_DEPTH = 64`, matching `callable_type_supported`'s
  depth cap at `dxil.rs:2144`) -> `UnsupportedDxil("aggregate nesting depth exceeded in DXIL")`.

### 3.3 Type-hierarchy validation at parse time

Implement `resolve_aggregate_index_path(types: &[LlvmType], root_ty: usize, indices: &[usize], is_insert: bool) -> Result<usize, ShaderBridgeError>`:

1. Check `root_ty` exists in `types` (`Malformed` if missing).
2. Require root type is `LlvmType::Struct(_)` or `LlvmType::Array(_, _)`:
   - `LlvmType::Vector(_)` -> `UnsupportedDxil("unsupported INSERTVAL aggregate type in DXIL")`
     for insert (preserve existing `EXTRACTVAL` parse acceptance for vector only if needed, though
     emitter refuses non-aggregate).
   - Any other root type -> `Malformed("invalid DXIL INSERTVAL aggregate type")` /
     `"invalid DXIL EXTRACTVAL aggregate type"`.
3. For each `idx` in `indices`:
   - `LlvmType::Struct(fields)` -> require `idx < fields.len()`, else
     `Malformed("DXIL INSERTVAL index out of range")` / `"DXIL EXTRACTVAL index out of range"`;
     advance `cur = fields[idx]`.
   - `LlvmType::Array(elem_ty, count)` -> require `(idx as u64) < count`, else same out-of-range
     `Malformed` error; advance `cur = elem_ty`.
   - `LlvmType::Vector(_)` -> `UnsupportedDxil` (cannot index through vector in aggregate op).
   - Anything else while indices remain -> `Malformed` index out of range.
4. For `INSERTVAL`:
   - Check `types_compatible_in(types, val_ty, target_ty)`. On mismatch ->
     `Malformed("DXIL INSERTVAL value type mismatch")`.
   - Check `target_ty` is not `Void`/`Label`/`Metadata`/`Function`.
   - Result type pushed to `f.val_types` is `agg_ty` (exact type of base aggregate).
5. For `EXTRACTVAL`:
   - Result type pushed to `f.val_types` is `target_ty`.
6. Check `func_next_val` advances by `1` for both instructions.

### 3.4 Nested-capable aggregate value model & lowering

Replace `DxilVal::Aggregate(Vec<(u32, SpirvScalarTy)>)` (`dxil.rs:3142`) with a type-safe
recursive representation that cannot accidentally hold `Handle`/`HeapHandle`:

```rust
#[derive(Clone, Debug)]
enum DxilAggElem {
    Scalar(u32, SpirvScalarTy),
    Aggregate(Vec<DxilAggElem>),
}

// In DxilVal:
Aggregate(Vec<DxilAggElem>),
```

Add small private helpers:
- `DxilVal::scalar_aggregate(fields: Vec<(u32, SpirvScalarTy)>) -> DxilVal` — mechanical update
  for existing 4 flat producers (`cbufferLoadLegacy` at `5667`, `sample` at `5793`,
  `textureLoad` at `5912`, `rawBufferLoad` at `6127`).
- `MAX_AGGREGATE_DEPTH: usize = 64` and `MAX_AGGREGATE_LEAVES: usize = 256` (bounds stack/memory
  on maliciously nested structs or huge array types).
- `materialize_zero_or_undef(ty_id, ...)` — recursively constructs:
  - `Float` / `Half` / `Double` -> `Scalar(c_f32_0, F32)` (keep existing float mapping; note `f64`
    remains unsupported on `rawBufferLoad`/`insertvalue` if explicitly checked).
  - `Integer(1)` -> `Scalar(c_bool_false, Bool)`.
  - `Integer(64)` -> `Scalar(c_v2u32_0, U64)`.
  - `Integer(_)` -> `Scalar(c_u32_0, U32)`.
  - `Struct(fields)` -> `Aggregate(fields.iter().map(|&ft| ...))` (depth/leaf bounded).
  - `Array(elem_ty, count)` -> require `count <= MAX_AGGREGATE_LEAVES` and total leaves
    `<= MAX_AGGREGATE_LEAVES`, else `UnsupportedDxil("unsupported aggregate constant in DXIL")`;
    repeat element `count` times.
  - `Pointer`, `Vector`, `Opaque`, `Label`, `Metadata`, `Function`, `Void` ->
    `UnsupportedDxil("unsupported aggregate element type in DXIL")`.
- Update `resolve_val` (`dxil.rs:4295-4324`):
  - `LlvmConst::Null(ty) | LlvmConst::Undef(ty)`:
    - If `module.types.get(*ty)` is `Struct(_)` or `Array(_, _)` -> materialize `DxilVal::Aggregate`
      via `materialize_zero_or_undef`.
    - If `Integer(64)` -> `DxilVal::Scalar(c_v2u32_0, SpirvScalarTy::U64)`.
    - Otherwise existing scalar behavior (`F32`, `Bool`, `U32`).
  - `LlvmConst::Aggregate(elems)`:
    - If the value's LLVM type (`func.val_types.get(vid)`) is `Struct(fields)` or
      `Array(elem_ty, count)`, recursively materialize each child element ID against its expected
      field/element type (validating arity matches `elems.len()`, depth/leaf caps) and return
      `DxilVal::Aggregate`.
    - If type is missing or not `Struct`/`Array`, or `Data` / `CeGep` -> keep existing
      `UnsupportedDxil("aggregate constant in DXIL")`.
    - Note: `dx.op.annotateHandle` / `createHandleFromBinding` read `LlvmConst::Aggregate` directly
      from `func.consts` / `module.global_consts` (not through `resolve_val`), so their behavior is
      100% unchanged.
- **`LlvmInst::InsertVal` lowering:**
  1. Resolve `agg` via `resolve_val`; require `DxilVal::Aggregate(base_fields)` (else
     `Malformed("insertvalue on non-aggregate")`).
  2. Resolve `val` via `resolve_val`; convert to `DxilAggElem` (refuse `Handle`/`HeapHandle` with
     `UnsupportedDxil("unsupported INSERTVAL element value in DXIL")`).
  3. Clone `base_fields` (pure SSA immutable update — never mutates `vals[agg]`!).
  4. Walk `&indices[..]` recursively down `&mut [DxilAggElem]`:
     - Intermediate step `idx`: require `elems.get_mut(idx)` is `Some(DxilAggElem::Aggregate(sub))`,
       else `Malformed("insertvalue index out of range")` / `"insertvalue on non-aggregate"`.
     - Final step `idx`: require `elems.get_mut(idx)` exists (else
       `Malformed("insertvalue index out of range")`). Verify inserted `DxilAggElem` shape matches
       the replaced slot shape (scalar vs aggregate, scalar type compatibility — e.g. allow
       `I32`<->`U32` same 32-bit width via `coerce` or matching representation, refuse `U64` into
       32-bit slot or vice versa with `Malformed("DXIL INSERTVAL value type mismatch")`). Assign
       the slot.
  5. Insert `vals.insert(*res_id, DxilVal::Aggregate(updated_fields))`.
- **`LlvmInst::ExtractVal` lowering:**
  1. Resolve `agg` via `resolve_val` (supports both SSA aggregates and constant `Null`/`Undef`/
     `Aggregate` bases!). Require `DxilVal::Aggregate` (else
     `Malformed("extractvalue on non-aggregate")`).
  2. Walk `&indices[..]` down `&[DxilAggElem]`:
     - Intermediate step: require `Some(DxilAggElem::Aggregate(sub))`.
     - Final step: `Some(DxilAggElem::Scalar(id, ty))` -> `DxilVal::Scalar(*id, *ty)`;
       `Some(DxilAggElem::Aggregate(sub))` -> `DxilVal::Aggregate(sub.clone())`.
     - Out of range -> `Malformed("extractvalue index out of range")`.
  3. Insert into `vals[*res_id]`.

---

## 4. 64-bit integer (`i64`) scalar representation & `dx.op.rawBufferLoad.i64`

### 4.1 Chosen SPIR-V representation: `uvec2` (`ty_v2u32`), NO `OpCapability Int64`

| Criterion | Option A: `OpTypeInt 64 0` + `OpCapability Int64` | Option B (chosen): `uvec2` (`ty_v2u32`) |
|---|---|---|
| Gantry `VkHost` support | `core.shader_int64` is **optional** (`context.rs:1646`); unavailable on some backends | `buffer_device_address` is **mandatory** (`context.rs:1656`); `uvec2` works on 100% of Vulkan 1.3 devices |
| Match with existing `dxil.rs` | Conflicts with existing `uvec2` `load_buffer_base_va`, `add_u64_offset`, `OP_BITCAST` | **Exact match** with existing `dxil.rs` BDA pipeline and Gantry `vkhost/pipelines.rs:1463` |
| `OpCapability Int64` required? | Yes (extra capability validation surface) | **No** (pure 32-bit SPIR-V 1.6 + `PhysicalStorageBufferAddresses`) |
| `OpStore`/`OpLoad` at 4-byte alignment | `u64` requires `Aligned 8` unless split | Two `u32` `Aligned 4` loads/stores are strictly sound for both 4-byte and 8-byte aligned byte-address buffers |
| Carry-safe offset arithmetic | Native `OpIAdd` | Reuses existing `add_u64_offset` (`OpIAddCarry` + `OpIAdd` + `OpCompositeConstruct`) |
| `spirv-val --target-env vulkan1.3` | Valid only when Int64 supported | Universally valid |

Representation details:
- Add `SpirvScalarTy::U64` (`dxil.rs:3131`).
- `spv_ty_for_scalar`: `SpirvScalarTy::U64 => ty_v2u32` (component `0` = low 32 bits, component `1` =
  high 32 bits, little-endian matching Vulkan/D3D12 `uvec2` BDA layout).
- `llvm_ty_to_scalar`:
  ```rust
  Some(LlvmType::Float) | Some(LlvmType::Half) | Some(LlvmType::Double) => SpirvScalarTy::F32,
  Some(LlvmType::Integer(1)) => SpirvScalarTy::Bool,
  Some(LlvmType::Integer(64)) => SpirvScalarTy::U64,
  Some(LlvmType::Integer(_)) => SpirvScalarTy::I32,
  _ => SpirvScalarTy::Void,
  ```
- Pre-emit `c_v2u32_0`: `OpConstantComposite ty_v2u32 c_v2u32_0 c_u32_0 c_u32_0` (cached in
  `u64_consts: HashMap<u64, u32>` keyed by raw 64-bit bit pattern).
  - Add `OP_CONSTANT_COMPOSITE: u16 = 44;` constant in `dxil.rs` (verify exact opcode: SPIR-V
    `OpConstantComposite = 44`; emit if not already defined in `dxil.rs`).
  - `get_u64_const(b, u64_consts, u32_consts, bits: u64) -> u32`: returns cached ID or emits
    `lo = get_u32_const(..., bits as u32)`, `hi = get_u32_const(..., (bits >> 32) as u32)`,
    `OpConstantComposite [ty_v2u32, id, lo, hi]`.
- `resolve_val` for `LlvmConst::Int(ty, v)`:
  - `Integer(1)` -> existing `Bool` handling.
  - `Integer(64)` -> `let id = get_u64_const(..., *v as u64); DxilVal::Scalar(id, SpirvScalarTy::U64)`.
    Preserves all 64 bits; never casts to `i32`!
  - All other integer widths -> existing `i32` handling.
- **`BitReader::read_vbr` (`dxil.rs:518`) widening:**
  - Change `for _ in 0..12` to `for _ in 0..14` and check overflow before discarding bits when
    `shift >= 64` or `(chunk & mask)` has bits past bit 63 (`(chunk & mask) >> (64 - shift) != 0`
    -> `Malformed("VBR integer too wide")`).
  - Reason: `UNABBREV` `CST_CODE_INTEGER` encodes operands with `VBR6` (5 data bits/chunk). A
    64-bit integer requires up to `ceil(64 / 5) = 13` chunks (65 bits); `12` chunks silently rejects
    every 64-bit constant `>= 2^60` (sign-rotated `>= 2^59`).
- **Sign-rotation note:** Preserve existing `decode_sign_rotated` (`-((v >> 1) as i64)` for odd
  `v`) so `dxil_tests.rs` and `dxil_calls_tests.rs` remain unchanged. Synthetic tests encode
  negative/high-bit 64-bit constants using the matching `encode_sign_rotated` helper (note:
  `0x8000_0000_0000_0000` (`i64::MIN`) cannot be negated in signed `i64` and `CST_CODE_WIDE_INTEGER`
  record 5 is out of scope).

### 4.2 Guarding all 23 `llvm_ty_to_scalar` / `spv_ty_for_scalar` / `coerce_scalar` sites

Every non-supported operation on `U64` MUST return explicit `UnsupportedDxil` — never silently
truncate to 32 bits or emit lane-wise `uvec2` arithmetic (which lacks carry propagation!):

| Site in `dxil.rs` | Behavior with `SpirvScalarTy::U64` |
|---|---|
| `coerce_scalar` (`4644`) | `(U64, U64) => Ok(val)`. Any cross-width conversion involving `U64` hits `_ => Err(UnsupportedDxil("unsupported scalar bitcast in DXIL"))`. |
| `LlvmInst::BinOp` (`4698`) | If `l_ty == U64 \|\| r_ty == U64 \|\| llvm_ty_to_scalar(*ty) == U64` -> `Err(UnsupportedDxil("unsupported 64-bit integer operation in DXIL"))` (prevents lane-wise carry-less `OpIAdd` on `uvec2`). |
| `LlvmInst::Cast` (`4770`) | If `v_ty == U64 \|\| dst_s == U64` -> `Err(UnsupportedDxil("unsupported 64-bit integer cast in DXIL"))` (prevents silent pass-through in `0\|1\|2\|7\|8` arm and invalid `OpBitcast` width mismatch). |
| `LlvmInst::Cmp` (`4859`) | If `l_ty == U64 \|\| r_ty == U64` -> `Err(UnsupportedDxil("unsupported 64-bit integer comparison in DXIL"))`. |
| `LlvmInst::Select` (`4920`) | Supported natively: `OpSelect` accepts `ty_v2u32` directly when both arms are `U64` (`coerce_scalar` rejects mixed widths). |
| `LlvmInst::Phi` (`4679`, `7147`) | Supported natively: `OpPhi` accepts `ty_v2u32` directly when all incoming values are `U64` (`coerce_scalar` rejects mixed widths). |
| `LlvmInst::BrCond` (`7031`) | Rejected cleanly via `coerce_scalar` if condition is `U64`. |
| `LlvmInst::Load` / `Store` (`5043`, `5120`, `5235`, `5276`) | If `elem_s == U64` or `dst_s == U64` or stored value is `U64` -> `Err(UnsupportedDxil("unsupported 64-bit integer load/store in DXIL"))`. |
| `dx.op` scalar paths (`5386`, `6420`, `6456`, `6494`, `6583`, `6761`, `6881`) | Refuse `U64` with `UnsupportedDxil("unsupported 64-bit integer dx.op operand in DXIL")`. |
| `InsertVal` / `ExtractVal` (`4969`, new) | Full 64-bit preservation (`DxilAggElem::Scalar(v2u32_id, SpirvScalarTy::U64)`). |
| Helper argument passing & returns | Already supported: `LlvmType::Integer(_)` passes `callable_type_supported` (`2161`), `types_compatible` distinguishes `Integer(64)` from `Integer(32)`, and `inline_entry_calls` supports single-return `i64` substitution and multi-return `i64` scalar `OpPhi` (`3047`). |

### 4.3 `dx.op.rawBufferLoad.i64` lowering (`dxil.rs:6000-6128`)

DXIL signature:
`%dx.types.ResRet.i64 @dx.op.rawBufferLoad.i64(i32 139, %dx.types.Handle %srv, i32 %index, i32 %elementOffset, i8 %mask, i32 %alignment)`

Changes inside `DXOP_RAW_BUFFER_LOAD | DXOP_BUFFER_LOAD`:
1. Element-type dispatch (replace line 6083 `let is_f32 = cname.ends_with(".f32");`):
   - For `DXOP_RAW_BUFFER_LOAD`:
     - `.i64` -> `RawLoadElemTy::I64`
     - `.f32` -> `RawLoadElemTy::F32`
     - `.i32` | `.u32` -> `RawLoadElemTy::U32`
     - Any other suffix (e.g. `.f64`, `.i16`, `.f16`, or missing suffix) ->
       `Err(ShaderBridgeError::UnsupportedDxil("unsupported rawBufferLoad element type in DXIL"))`.
       *(Note: verify existing `dxil_tests.rs`, `dxil_calls_tests.rs`, and fixtures only use
       `.i32`/`.f32`; if an existing test omits the suffix on `DXOP_BUFFER_LOAD`, keep
       `DXOP_BUFFER_LOAD` defaulting to `.f32`/`U32` as before while refusing `.i64` on typed
       `DXOP_BUFFER_LOAD`.)*
   - For `DXOP_RAW_BUFFER_STORE`: if `cname.ends_with(".i64")` (or `.f64`/`.i16`/`.f16`), return
     `Err(ShaderBridgeError::UnsupportedDxil("unsupported rawBufferStore element type in DXIL"))`.
2. Return-type check for `RawLoadElemTy::I64`:
   - If `module.types.get(*ty)` is `Some(LlvmType::Struct(fields))`: require `fields.len() == 5`,
     `fields[0..4]` are exact `LlvmType::Integer(64)`, and `fields[4]` is exact
     `LlvmType::Integer(32)`. Else return
     `Malformed("rawBufferLoad.i64 result type mismatch")`.
3. Mask validation for `I64`:
   - Read `args[4]` as constant `u32` (default `1` only if missing? No: for `I64`, require `args.get(4)`
     present and constant `<= 0xF`, else `UnsupportedDxil("unsupported rawBufferLoad.i64 mask in DXIL")`
     or `Malformed`).
4. Alignment validation for `I64`:
   - If `args.get(5)` is present and not `Undef`: require it is a constant power of two `>= 4`
     (e.g., `4`, `8`, `16`, etc.); if `< 4` (e.g., `1`, `2`) or non-constant ->
     `UnsupportedDxil("unsupported rawBufferLoad.i64 alignment in DXIL")`.
5. Byte offset & component load loop for `I64`:
   - Keep existing `base_va` and `byte_off` calculation unchanged (`index` for raw buffers,
     `index * stride + elementOffset` for structured buffers; `dxil.rs:6001-6077`).
   - Channel stride is **8 bytes** (`ch * 8` -> `+0, +8, +16, +24`):
     - If `(mask & (1 << ch)) == 0`: push `DxilAggElem::Scalar(c_v2u32_0, SpirvScalarTy::U64)`.
     - Else:
       - `lo_off = byte_off` (if `ch == 0`) or `byte_off + (ch * 8)`.
       - `hi_off = byte_off + (ch * 8 + 4)`.
       - `lo_addr = add_u64_offset(&mut b, base_va, lo_off)`
       - `hi_addr = add_u64_offset(&mut b, base_va, hi_off)`
       - Bitcast each to `ptr_psb_u32`; emit `OpLoad ty_u32 lo_word lo_ptr Aligned 4` and
         `OpLoad ty_u32 hi_word hi_ptr Aligned 4`.
       - Emit `OpCompositeConstruct ty_v2u32 val64 lo_word hi_word`.
       - Push `DxilAggElem::Scalar(val64, SpirvScalarTy::U64)`.
   - Push status field `DxilAggElem::Scalar(c_i32_0, SpirvScalarTy::I32)`.
   - Insert `vals.insert(*res_id, DxilVal::Aggregate(fields))`.
   - Note: each 64-bit component is loaded as two 32-bit `Aligned 4` words, which is strictly sound
     for **both** 4-byte-aligned and 8-byte-aligned raw buffers and handles 64-bit low-word carry
     even across a `0x1_0000_0000` boundary!
   - Existing `i32`/`f32` `rawBufferLoad` paths (stride 4, single `OpLoad Aligned 4`, existing
     tests) remain completely unchanged.

---

## 5. Console global-store intrinsics

### 5.1 Recognized declarations & classification

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsoleGlobalStoreKind {
    Dword,
    DwordX4,
}

enum CalleeClass {
    Intrinsic,
    ConsoleGlobalStore(ConsoleGlobalStoreKind),
    Helper(usize),
}
```

Exact module-scope names (matched only when `f.is_proto && f.blocks.is_empty()`):
- `"xbox.global_store_dword_with_cache"` -> `ConsoleGlobalStoreKind::Dword`
  - Required signature: `void(i32, i64, i32, i32, i32)`
- `"xbox.global_store_dwordx4_with_cache"` -> `ConsoleGlobalStoreKind::DwordX4`
  - Required signature: `void(i32, i64, Struct([i32, i32, i32, i32]), i32, i32)`

Rules in `classify_callee` (`dxil.rs:2183`):
1. Alias check first (unchanged).
2. `dx.op.*` check (unchanged).
3. Exact match on either `xbox.global_store_*_with_cache` name:
   - If `f.is_proto && f.blocks.is_empty()` -> `Ok(CalleeClass::ConsoleGlobalStore(kind))`.
   - Else (has a body) -> `Err(UnsupportedDxil("defined console intrinsic in DXIL"))`.
4. Any other non-`dx.op.` declaration (including unknown `xbox.*` names or overloads like
   `xbox.global_store_dword_with_cache.f32`) falls through to
   `Err(UnsupportedDxil("call to function without a body in DXIL"))`.

### 5.2 Signature validation (`validate_console_global_store_call`)

Called from `validate_function` (`dxil.rs:2407`) for every reachable call to
`CalleeClass::ConsoleGlobalStore(kind)` (including calls inside helpers before inlining!):

1. Resolve callee `LlvmType::Function { ret, params, vararg }`; reject `vararg == true` with
   `UnsupportedDxil("varargs function call in DXIL")`.
2. If optional call-site explicit `fnty` is `Some(fid)`: validate `fnty` matches callee function
   type structurally (non-vararg, exact return and parameter types), else
   `UnsupportedDxil("unsupported console intrinsic signature in DXIL")`.
3. Require `ret` is `LlvmType::Void` and `res_id == usize::MAX` and `call_ty` is `LlvmType::Void`.
4. Require `params.len() == 5` and `args.len() == 5`.
5. Require exact parameter types:
   - `params[0]`, `params[3]`, `params[4]` are exact `LlvmType::Integer(32)` (opaque hints).
   - `params[1]` is exact `LlvmType::Integer(64)` (raw global address).
   - For `Dword`: `params[2]` is exact `LlvmType::Integer(32)`.
   - For `DwordX4`: `params[2]` is `LlvmType::Struct(fields)` with `fields.len() == 4` and every
     field exact `LlvmType::Integer(32)`.
6. For each `(arg, param)` in `args.zip(params)`:
   - Look up `caller.val_types.get(arg)` (`Malformed("missing call argument type in DXIL")` if
     absent).
   - Verify `types_compatible(module, arg_ty, param)`, else
     `UnsupportedDxil("unsupported console intrinsic signature in DXIL")`.
7. Any mismatch returns `UnsupportedDxil("unsupported console intrinsic signature in DXIL")`
   (never a silent cast or truncation).

### 5.3 Inliner interaction & usage scan

- `inline_entry_calls` (`dxil.rs:2691`): skips `CalleeClass::ConsoleGlobalStore(_)` just like
  `CalleeClass::Intrinsic`, keeping every call in place in exact program order with multiplicity
  preserved.
- Calls inside inlined helpers are cloned with remapped arguments (`remap_v`) and unchanged module
  `callee` ID; `substitute_value_in_inst` already updates `LlvmInst::Call { args, .. }` when a
  single-return helper supplies the `i64` address or `{ i32, i32, i32, i32 }` aggregate.
- Post-inlining check (`dxil.rs:3076-3084`): continues rejecting only `CalleeClass::Helper(_)`.
- Emitter usage scan (`dxil.rs:3598-3642`):
  - Track `let mut uses_global_store = false;`.
  - When `cname` is `"xbox.global_store_dword_with_cache"` or
    `"xbox.global_store_dwordx4_with_cache"`, set `uses_global_store = true;`.
  - Update line 3742 to:
    `let use_psb64 = root_sig.is_some() || uses_global_store;`
  - This guarantees that whenever either intrinsic is emitted — **even when `root_sig` is
    `None`** — `emit_dxil_spirv` emits:
    - `OpCapability PhysicalStorageBufferAddresses` (`5347`)
    - `OpExtension "SPV_KHR_physical_storage_buffer"`
    - `ptr_psb_u32` (`OpTypePointer PhysicalStorageBuffer ty_u32`) and `ty_carry_struct`
    - `OpMemoryModel PhysicalStorageBuffer64 GLSL450` (via `b.finish(use_psb64)`)

### 5.4 Emitter lowering (`dxil.rs:5358`)

In `LlvmInst::Call`, after the `dx.op.` branch, match the two exact names (re-checking
`res_id == usize::MAX`, `args.len() == 5`, `use_psb64 == true`):

- **Opaque hints (`args[0]`, `args[3]`, `args[4]`):**
  - **Explicitly ignored and NEVER dereferenced.** Do NOT call `resolve_val` on them and emit zero
    SPIR-V instructions for them (works cleanly for constants, `undef`, and runtime `i32` values).
  - Document in code comment: selector/cache words are opaque console cache hints; host Vulkan
    `PhysicalStorageBuffer` stores use coherent device-visible memory ordering per pipeline
    synchronization without per-store cache-policy operands.
- **Address (`args[1]`):**
  - Call `resolve_val(args[1], ...)`; require `DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64)`
    (else `Malformed("console global store address must be i64")`).
- **`xbox.global_store_dword_with_cache`:**
  - Call `resolve_val(args[2], ...)`; require `DxilVal::Scalar(val_id, val_s)` with
    `val_s == I32 || val_s == U32` (else `UnsupportedDxil("unsupported console intrinsic signature in DXIL")`).
  - `let v_u = coerce_scalar(&mut b, val_id, val_s, SpirvScalarTy::U32)?;`
  - Emit `OpBitcast [ptr_psb_u32, ptr, addr_uvec2]`.
  - Emit `OpStore [ptr, v_u, MEM_ACCESS_ALIGNED, 4]`.
- **`xbox.global_store_dwordx4_with_cache`:**
  - Call `resolve_val(args[2], ...)`; require `DxilVal::Aggregate(fields)` with `fields.len() == 4`
    (else `Malformed("console global store dwordx4 requires 4-field aggregate")`).
  - For `i` in `0..4usize`:
    - Require `fields[i]` is `DxilAggElem::Scalar(c_id, c_s)` with `c_s == I32 || c_s == U32`
      (else `UnsupportedDxil("unsupported console intrinsic signature in DXIL")`).
    - `let v_u = coerce_scalar(&mut b, c_id, c_s, SpirvScalarTy::U32)?;`
    - Address:
      - `i == 0`: `addr_uvec2` directly.
      - `i == 1..=3`: `let off = get_u32_const(&mut b, &mut u32_consts, (i * 4) as u32);`
        `add_u64_offset(&mut b, addr_uvec2, off)` (handles full 64-bit carry across `0xFFFF_FFFF`!).
    - Emit `OpBitcast [ptr_psb_u32, ptr, elem_addr]`.
    - Emit `OpStore [ptr, v_u, MEM_ACCESS_ALIGNED, 4]`.
- **Ordering & multiplicity:** Emit directly into `b.body` at the exact call site in block order;
  never deduplicate, coalesce, reorder, or drop repeated calls.

Why 4 × `OpStore u32 Aligned 4` instead of 1 × `OpStore v4u32 Aligned 16`:
- Console `dwordx4` addresses may be only 4-byte aligned; emitting `Aligned 16` on a 4-byte-aligned
  address is invalid/UB.
- Matches existing `dx.op.rawBufferStore` lowering (`dxil.rs:6236-6258`).
- Guarantees exact component order (`+0`, `+4`, `+8`, `+12`) and carry-safe 64-bit wraparound at
  every word boundary.

---

## 6. Explicit refusal matrix

All error payloads are static `&'static str` categories — no function names, shader bytes,
addresses, paths, or identifiers are formatted into errors.

| Input / condition | Error variant | Static category message |
|---|---|---|
| Truncated `INSERTVAL` / missing value, forward type, or index | `Malformed` | `"truncated DXIL INSERTVAL record"` |
| Truncated `EXTRACTVAL` / missing value, forward type, or index | `Malformed` | `"truncated DXIL EXTRACTVAL record"` |
| `INSERTVAL` / `EXTRACTVAL` invalid operand or out-of-range forward type ID | `Malformed` | `"invalid DXIL INSERTVAL operand"` / `"invalid DXIL INSERTVAL forward type"` (and `EXTRACTVAL` equivalents) |
| `INSERTVAL` root type is not `Struct`/`Array` (e.g., scalar/pointer) | `Malformed` | `"invalid DXIL INSERTVAL aggregate type"` |
| `INSERTVAL` root or intermediate type is `Vector` | `UnsupportedDxil` | `"unsupported INSERTVAL aggregate type in DXIL"` |
| `INSERTVAL` / `EXTRACTVAL` index out of bounds or traverses non-aggregate | `Malformed` | `"DXIL INSERTVAL index out of range"` / `"DXIL EXTRACTVAL index out of range"` |
| `INSERTVAL` inserted value type mismatches target field/sub-aggregate type | `Malformed` | `"DXIL INSERTVAL value type mismatch"` |
| `INSERTVAL` / `EXTRACTVAL` nesting depth > 64 | `UnsupportedDxil` | `"aggregate nesting depth exceeded in DXIL"` |
| `INSERTVAL` on non-aggregate runtime value / `Handle` element | `Malformed` / `UnsupportedDxil` | `"insertvalue on non-aggregate"` / `"unsupported INSERTVAL element value in DXIL"` |
| Constant aggregate with > 256 leaves, `Data`/`CeGep`, or unsupported element type | `UnsupportedDxil` | `"unsupported aggregate constant in DXIL"` / `"unsupported aggregate element type in DXIL"` / `"aggregate constant in DXIL"` |
| `VBR6` operand overflowing 64 bits | `Malformed` | `"VBR integer too wide"` |
| Unsupported 64-bit `BinOp` (`add`/`sub`/`mul`/div/shift/bitwise) | `UnsupportedDxil` | `"unsupported 64-bit integer operation in DXIL"` |
| Unsupported 64-bit `Cast` (`trunc`/`zext`/`sext`/`bitcast`/float conv) | `UnsupportedDxil` | `"unsupported 64-bit integer cast in DXIL"` |
| Unsupported 64-bit `Cmp` | `UnsupportedDxil` | `"unsupported 64-bit integer comparison in DXIL"` |
| Unsupported 64-bit `Load`/`Store` (TGSM/private array) or `BrCond` | `UnsupportedDxil` | `"unsupported 64-bit integer load/store in DXIL"` / `"unsupported scalar bitcast in DXIL"` |
| Unsupported 64-bit `dx.op` operand/return (e.g., `loadInput`, `atomicBinOp`, `waveOps`) | `UnsupportedDxil` | `"unsupported 64-bit integer dx.op operand in DXIL"` |
| `rawBufferLoad` with unsupported element suffix (e.g., `.f64`, `.i16`, `.f16`) | `UnsupportedDxil` | `"unsupported rawBufferLoad element type in DXIL"` |
| `rawBufferStore.i64` (or other unsupported suffix) | `UnsupportedDxil` | `"unsupported rawBufferStore element type in DXIL"` |
| Typed `bufferLoad.i64` | `UnsupportedDxil` | `"unsupported bufferLoad element type in DXIL"` |
| `rawBufferLoad.i64` wrong result struct shape | `Malformed` | `"rawBufferLoad.i64 result type mismatch"` |
| `rawBufferLoad.i64` non-constant / `> 0xF` mask | `UnsupportedDxil` | `"unsupported rawBufferLoad.i64 mask in DXIL"` |
| `rawBufferLoad.i64` explicit alignment `< 4`, non-power-of-two, or non-constant | `UnsupportedDxil` | `"unsupported rawBufferLoad.i64 alignment in DXIL"` |
| Console global-store intrinsic defined with a body (`!is_proto`) | `UnsupportedDxil` | `"defined console intrinsic in DXIL"` |
| Console global-store intrinsic with wrong arity, return type, arg types, struct shape, or `fnty` mismatch | `UnsupportedDxil` | `"unsupported console intrinsic signature in DXIL"` |
| Console global-store intrinsic declared `vararg = true` | `UnsupportedDxil` | `"varargs function call in DXIL"` |
| Unknown `xbox.*` declaration without body or unsupported overload | `UnsupportedDxil` | `"call to function without a body in DXIL"` |
| Any unresolved non-`dx.op`/non-console-store call reaching emitter | `Malformed` | `"unresolved non-dx.op call after inlining"` |

---

## 7. Formal-soundness checklist & SPIR-V 1.6 invariants

- [ ] **No `OpCapability Int64` / no `OpTypeInt 64`:** 64-bit scalars use `ty_v2u32` (`uvec2(lo, hi)`),
  compatible with all Gantry Vulkan 1.3 devices regardless of optional `core.shader_int64`.
- [ ] **Mandatory PSB64 header triple:** Whenever either console global-store intrinsic is emitted
  (including `root_sig == None`), the SPIR-V module contains **all three** of:
  1. `OpCapability PhysicalStorageBufferAddresses` (`5347`)
  2. `OpExtension "SPV_KHR_physical_storage_buffer"`
  3. `OpMemoryModel PhysicalStorageBuffer64 GLSL450` (`5348`, `1`)
- [ ] **Aligned memory operands on every PSB load/store:** Every `OpLoad` in `rawBufferLoad.i64`
  and every `OpStore` in both console global-store intrinsics emits `MEM_ACCESS_ALIGNED` (`0x02`)
  followed by literal alignment `4`.
- [ ] **64-bit carry safety:** Offsets `+4`, `+8`, `+12` for `dwordx4` and `+ch*8`, `+ch*8+4` for
  `rawBufferLoad.i64` use `add_u64_offset` (`OpIAddCarry` + `OpIAdd` + `OpCompositeConstruct`),
  propagating carry from low 32-bit word to high 32-bit word with zero truncation.
- [ ] **Zero silent truncation:** `LlvmConst::Int` for `Integer(64)` preserves all 64 bits;
  `BitReader::read_vbr` reads full 64-bit `VBR6` integers (up to 13 chunks) with overflow rejection;
  all unsupported 64-bit operations (`BinOp`, `Cast`, `Cmp`, `Load`/`Store`, `dx.op`) error
  explicitly.
- [ ] **Pure SSA aggregates & consistent `extractvalue`:** `insertvalue` clones the base aggregate
  and never mutates prior SSA values; `Null`/`Undef`/`Aggregate` constants materialize matching
  nested `DxilVal::Aggregate` trees (with depth `<= 64` and leaves `<= 256` bounds); `extractvalue`
  returns scalar for leaves and sub-aggregate for intermediate structs/arrays.
- [ ] **Value-numbering & inliner soundness:** `parse_value_type_pair` consumes forward type words
  so operand indices and `func_next_val` stay exact; `InsertVal`/`ExtractVal` are handled in
  `instruction_result_id`, `substitute_value_in_inst`, and `inline_entry_calls`; console store
  calls inside helpers clone with remapped args and preserve order/multiplicity.
- [ ] **Opaque hints never dereferenced:** `args[0]`, `args[3]`, `args[4]` are type-checked (`i32`)
  only; no `resolve_val`, no `OpBitcast`, no `OpLoad`/`OpStore` is emitted for them.
- [ ] **Privacy & clean-room:** All error strings are static categories; no names, raw logs,
  addresses/RVAs, module names, machine paths, or session IDs in code/tests/docs; no pinned live
  test counts in tracked docs.
- [ ] **Preservation:** Existing `i32`/`f32` `rawBufferLoad`/`rawBufferStore`, all `tests/fixtures/`,
  `dxil_tests.rs`, `dxil_calls_tests.rs` (except line 2642), `dxbc.rs`, `shader.rs`, and `gantry`
  remain unchanged and green.

---

## 8. Synthetic test matrix (`crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`)

All bitcode is hand-built in pure Rust (mirroring `BitWriter`/`ModuleBuilder`/`FunctionBody` from
`dxil_calls_tests.rs`, adding `insertval`, multi-index `extractval`, `ty_i64`, `ty_array`, and
`add_const_i64` helpers). All tests run on all targets; optional `spirv-val --target-env vulkan1.3`
is invoked only when present in `PATH`.

1. **`insertvalue` flat struct construction & `extractvalue` consistency:**
   - Build `{ i32, i32, i32, i32 }` from `undef` base via 4 chained `insertvalue` records; extract
     indices `0..4` and confirm SSA consistency and valid SPIR-V.
   - Same starting from `zeroinitializer` (`CST_CODE_NULL`) base with partial overwrite (indices
     `1` and `3`), verifying untouched lanes read `0`.
   - Same starting from a `CST_CODE_AGGREGATE` constant base.
   - Immutability test: keep intermediate `insertvalue` result `v1`, branch into `v2` overwriting
     index `0`, verify extracting index `0` from `v1` still yields original value.
2. **`insertvalue` / `extractvalue` nested aggregates & arrays:**
   - Nested struct `{ { i32, i32 }, i32 }` with multi-index `insertvalue [0, 1]` and
     `extractvalue [0, 1]`, plus `extractvalue [0]` returning a sub-aggregate followed by
     `extractvalue [1]`.
   - Fixed array `[4 x i32]` built from `undef`/`null` via `insertvalue [0..3]` and read back.
   - Forward type word test: `FUNC_CODE_INST_INSERTVAL` / `EXTRACTVAL` record encoding a forward
     reference with explicit type word decodes without shifting `indices` or `func_next_val`.
3. **`insertvalue` inside inlined helper:**
   - Internal helper builds `{ i32, i32, i32, i32 }` via `insertvalue` and returns it to `main`;
     `main` passes it directly to `xbox.global_store_dwordx4_with_cache`.
4. **64-bit integer (`i64`) scalar & `dx.op.rawBufferLoad.i64`:**
   - Compute shader with 1 SRV root param + `dx.op.rawBufferLoad.i64` with full mask `0xF` and
     `alignment = 8` (and another test with `alignment = 4`); assert SPIR-V contains:
     - NO `OpCapability Int64` (11) and NO `OpTypeInt 64`
     - `OpCapability PhysicalStorageBufferAddresses` (5347), `OpExtension "SPV_KHR_physical_storage_buffer"`,
       `OpMemoryModel PhysicalStorageBuffer64 GLSL450`
     - `OpIAddCarry` (149) for 8-byte channel offsets (`+0, +8, +16, +24` and `+4` high words)
     - `OpLoad` with `Aligned 4` operands (8 loads for mask `0xF`, 2 loads for mask `0x1`, 4 loads
       for mask `0x5`)
     - `OpCompositeConstruct` producing `uvec2` results
   - Partial mask (`0x1` and `0x5`): masked-out channels extract cleanly as zero `uvec2(0, 0)`.
   - `extractvalue 0` preserves full 64-bit `uvec2` when passed straight to console global store.
   - 64-bit constant address (including a value `>= 2^60` exercising the widened `VBR6` reader!)
     and `undef`/`null` `i64` constants preserve all 64 bits (assert `OpConstant` words match exact
     low 32 bits and high 32 bits).
   - `i64` `select` / `phi` and helper parameter/single-return/multi-return `i64` forwarding.
5. **Console global-store intrinsics (both `root_sig = None` and `root_sig = Some(...)`):**
   - `xbox.global_store_dword_with_cache` with `root_sig = None`: emits PSB64 capability, extension,
     `PhysicalStorageBuffer64` memory model, `OpBitcast` to `ptr_psb_u32`, and exactly 1
     `OpStore` with `Aligned 4`.
   - `xbox.global_store_dwordx4_with_cache` with `root_sig = None`: takes `insertvalue`-built
     `{ i32, i32, i32, i32 }` and `rawBufferLoad.i64` (in `Some(root_sig)` test) or constant `i64`
     address (in `None` test); emits 3 `OpIAddCarry` offset calculations (`+4, +8, +12`), 4
     `OpBitcast` to `ptr_psb_u32`, and 4 `OpStore` `Aligned 4` in exact component order `[0, 1, 2, 3]`.
   - Opaque hints test: pass arbitrary sentinel constants, `undef`, and runtime `tid`-derived `i32`
     values in args 0, 3, and 4; assert **zero** `OpBitcast`/`OpLoad`/`OpStore` target them.
   - Order & multiplicity test: emit `dword`, `dwordx4`, `dword` sequentially with distinct values;
     assert 6 `OpStore` instructions appear in exact call order (`1 + 4 + 1`) with none dropped or
     reordered.
   - Console store called inside an internal helper (proves inliner keeps declaration call,
     remaps args, and usage scan sets `uses_global_store = true` even when `entry` has no direct
     store call!).
   - End-to-end `DXBC` + `root_sig` shader-cache (`ShaderCache`) miss/hit parity check.
6. **Negative / refusal tests (matching Section 6 exactly):**
   - Truncated `INSERTVAL` (missing value, missing forward type, zero indices) and `EXTRACTVAL`.
   - Out-of-range index on flat struct, nested struct, and array.
   - Inserted value type mismatch (`i64` into `i32` field, `f32` into `i32` field, wrong struct).
   - `Vector` root type in `INSERTVAL`, nesting depth > 64, huge array `undef` (> 256 leaves).
   - Unsupported 64-bit `BinOp` (`add i64`), `Cast` (`trunc i64 to i32`), `Cmp` (`icmp eq i64`),
     `BrCond`, and `Load`/`Store`.
   - Unsupported `rawBufferLoad.f64`, `rawBufferStore.i64`, `bufferLoad.i64`, bad `rawBufferLoad.i64`
     result struct, mask `> 0xF`, alignment `< 4` (e.g., `2`).
   - Defined `xbox.global_store_dword_with_cache` (with body).
   - Signature mismatches: wrong arity (4 or 6 args), non-void return, wrong hint arg type (`i64`),
     wrong address arg type (`i32`), wrong `dwordx4` struct field count (`3`) or field type (`f32`),
     `vararg = true`, explicit `fnty` mismatch, unknown `xbox.other_store` declaration.
   - Privacy check: assert refusal error strings are fixed static categories and contain no
     synthetic function names from the test module.
7. **Regression preservation:** Existing `dxil_tests` and `dxil_calls_tests` (minus line 2642) and
   all checked-in `tests/fixtures/` remain green on Windows and Linux CI.

---

## 9. Verification gate, machine locks, and post-merge probe plan

### 9.1 Local verification gate (Author)

Run from the worktree using the MSVC Rust toolchain and shared `CARGO_TARGET_DIR`. Hold
`cpu-heavy.lock` atomically (exclusive `mkdir` / creation, released in `finally`) around all
`cargo` commands. Hold `heavy.lock` atomically for the GPU release smoke run (and `cpu-heavy.lock`
if `cargo` launches it). Use PowerShell 5.1 syntax (one command per line, check `$LASTEXITCODE`).
Do not run `cargo fmt --all` without `--check`; format only modified Rust files if needed.

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: every command exits 0; release smoke reports `validation_errors=0`; privacy self-test
passes 23/23 and scan reports `0 hit(s)`; `git diff --stat` shows only the files in Section 2.
Never pin exact test counts in tracked docs, plans, `AGENTS.md`, or `README.md`.

### 9.2 PR & post-merge live probe plan

- Open PR using **`Refs #189`** (not `Closes #189`) so #189, #187, and #185 remain open until
  live verification. Include privacy-safe `Demo:`, `Visual: N/A`, `Reuses:`, `Removes:` lines,
  gate summary (`validation_errors=0`, privacy self-test/scan), and live test counts only in the
  PR body.
- After squash-merge and worktree/branch cleanup:
  1. Build clean debug `nyxia-app` on merged `main` under `cpu-heavy.lock`.
  2. Under `heavy.lock` (with `VK_LOADER_LAYERS_DISABLE=~implicit~` as needed), run the clean
     scratch `--boot-probe --stage entry` storing raw output only in private OS temp files outside
     the repository.
  3. Report only privacy-safe categories: whether slot 62 `CreateComputePipelineStateX` returns
     `S_OK`, whether the host compute pipeline is created, whether the prior `E_FAIL`/C++ throw/
     `BREAKPOINT` chain clears, validation error count, and zero host/VEH faults / guest
     `ACCESS_VIOLATION` — or the next public API/slot/HRESULT/static refusal category if blocked.
  4. Close #189, #187, and #185 only after the post-merge clean probe confirms slot-62 success.
