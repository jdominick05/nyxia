# Plan: Lower 13 Standard `dx.op.*` Intrinsics and `llvm.copysign.f32` in DXIL Translator (Issue #217)

## 1. Scope & File Boundaries

Lower 13 standard SM 6.0+ `dx.op.*` intrinsics and 1 LLVM intrinsic (`llvm.copysign.f32`) in `nyxia-d3d12`'s pure-Rust DXIL -> SPIR-V 1.6 translator, extracted cleanly into a dedicated sibling module so `dxil.rs` stays manageable and future intrinsic batches can plug into the same layout.

### Files to Edit / Add (Author Slice)
- `crates/nyxia-d3d12/src/lib.rs` — add `mod dxil_ops;` (crate-private, no public API change).
- `crates/nyxia-d3d12/src/dxil_ops.rs` *(new)* — all 13 `dx.op.*` lowering helpers, `llvm.copysign.f32` validation/lowering, opcode constants, SPIR-V/GLSL constants local to this batch, and variant audit helper.
- `crates/nyxia-d3d12/src/dxil.rs` — minimal glue only:
  - Expose crate-private (`pub(crate)`) types/helpers needed by `dxil_ops.rs` (`SpirvScalarTy`, `DxilAggElem`, `DxilVal`, `DxilModule`, `LlvmFunction`, `LlvmType`, `llvm_function_type`, `types_compatible`, `reject_u64_dxop`, plus minimal `OP_*` / `CAP_*` / `DEC_BUILTIN` / `SC_INPUT` sharing or re-export).
  - Add `CalleeClass::LlvmIntrinsic(dxil_ops::LlvmIntrinsicKind)` and wire it into `classify_callee`, `validate_reachable_functions`, `collect_dxil_ir_audit_with_desync`, and `emit_dxil_spirv`.
  - Extend `is_supported_dxop` with `|| dxil_ops::is_std_op_batch1(opcode)`.
  - Add `local_invocation_index_var: Option<u32>` local slot in `emit_dxil_spirv` (mirrors existing `subgroup_lane_var` / `subgroup_size_var`).
  - Add one dispatch call to `dxil_ops::emit_std_dxop(...)` in `match dxop` before the unsupported arm, and one call to `dxil_ops::emit_llvm_intrinsic(...)` right after `console_global_load_kind` handling.
  - Add one call to `dxil_ops::audit_std_dxop_variant(...)` inside `collect_dxil_ir_audit_with_desync`.
- `crates/nyxia-d3d12/tests/dxil_scan_tests.rs` — update `ALL_SUPPORTED_DXOPS` (51 -> 64) and its length assertion.
- `crates/nyxia-d3d12/tests/dxil_std_ops_tests.rs` *(new)* — clean-room synthetic tests covering SPIR-V opcode/capability checks, `spirv-val --target-env vulkan1.3`, negative/fail-closed cases, and 1 `#[ignore]` live Vulkan 1.3 compute E2E readback test.

### Untouched Boundaries
- `crates/nyxia-d3d12/src/dxil_scan.rs` — **no edits required**. All 13 canonical names are already mapped in `dxil_op_name`, and `is_supported_dxil_opcode` delegates directly to `dxil::is_supported_dxop`.
- Zero edits to `nyxia-hle`, `boot_cli.rs`, `runtime.rs`, `device.rs`, `trace.rs`, or `boot_summary.rs`.

## 2. Target Intrinsics & Verified Spec Mappings

> **Note on SPIR-V version:** `SpvBuilder::finish` emits SPIR-V 1.6 (`0x0001_0600`), so all SPIR-V 1.3+ subgroup instructions are natively valid under `--target-env vulkan1.3` with the listed capabilities.

> **Critical spec traps caught during planning (do not regress):**
> 1. **`OpBitCount` opcode is `205`**, not `207` (`207` is `OpDPdx`).
> 2. **`dx.op.firstbitHi` (33) is MSB-relative** in DXIL (`0x8000_0000 -> 0`, `1 -> 31`, `0 -> -1`), whereas `GLSL.std.450 FindUMsb` (`75`) is **LSB-relative** (`0x8000_0000 -> 31`, `1 -> 0`, `0 -> -1`). Emit `select(val == 0, -1, 31 - FindUMsb(val))`! (This matches how DXC lowers HLSL `firstbithigh(x)` to `select(x != 0, 31 - dx.op.firstbitHi(x), -1)`.)
> 3. **`dx.op.ibfe` (51) / `dx.op.ubfe` (52) operand order** in DXIL is `(opcode, width, offset, value)` (`args[1]=width, args[2]=offset, args[3]=value`), whereas SPIR-V `OpBitFieldSExtract` (`202`) / `OpBitFieldUExtract` (`203`) expects `(ResultType, Result, Base=value, Offset, Count=width)`.
> 4. **`dx.op.ibfe` / `dx.op.ubfe` bounds:** Per the public DXIL spec, only the low 5 bits (`& 31`) of `width` and `offset` are used; when `width == 0`, the result is `0`; when `offset + width >= 32`, `ibfe`/`ubfe` shift right by `offset` (arithmetic/logical respectively). Note that masking `offset & 31` wraps `offset >= 32` per the DXIL spec rather than returning `0`. Clamping `count = min(width_m, 32 - offset_m)` makes `offset_m + count <= 32` unconditionally (eliminating SPIR-V UB while matching DXIL bit-for-bit for both `ibfe` and `ubfe`), and an explicit `select(width_m == 0, 0, extracted)` guards `width == 0`.
> 5. **`BuiltIn LocalInvocationIndex` (`29`) is Compute-only** in Vulkan 1.3. Reject `dx.op.flattenedThreadIdInGroup` (`96`) on Vertex/Fragment stages with `ShaderBridgeError::UnsupportedDxil`.
> 6. **`dx.op.firstbitSHi` (`34`) is signed** and is **out of scope** (remains unsupported).

| # | Intrinsic / Opcode | DXIL Args (`args[0]` = opcode) | Return Type | SPIR-V / GLSL.std.450 Lowering | Extra Capability | Stage Constraint |
|---|---|---|---|---|---|---|
| 1 | `dx.op.flattenedThreadIdInGroup` (`96`) | `(96)` | `i32` / `u32` | Lazy `Input uint` var with `BuiltIn LocalInvocationIndex` (`29`), `OpLoad` -> bitcast to `dst_s` | `Shader` | **Compute only** |
| 2 | `dx.op.countbits` (`31`) | `(31, val)` | `i32` / `u32` | `OpBitCount` (`205`) on `u32` -> coerce to `dst_s` | `Shader` | Any |
| 3 | `dx.op.firstbitLo` (`32`) | `(32, val)` | `i32` / `u32` | `OpExtInst GLSL.std.450 FindILsb` (`73`) on `i32` (`0 -> -1`, exact 1:1) -> coerce to `dst_s` | `Shader` | Any |
| 4 | `dx.op.firstbitHi` (`33`) | `(33, val)` | `i32` / `u32` | `msb = FindUMsb(75)(val_u32); inv = 31 - msb; out = select(val_u32 == 0, 0xFFFF_FFFF, inv)` -> coerce to `dst_s` | `Shader` | Any |
| 5 | `dx.op.ibfe` (`51`) | `(51, width, offset, value)` | `i32` / `u32` | Mask `width_m = w & 31`, `offset_m = o & 31`, `count = UMin(width_m, 32 - offset_m)`, `OpBitFieldSExtract` (`202`, `ty_i32`, `val_i32`, `offset_m`, `count`), `select(width_m == 0, 0, ext)` | `Shader` | Any |
| 6 | `dx.op.ubfe` (`52`) | `(52, width, offset, value)` | `i32` / `u32` | Same masking/clamping, `OpBitFieldUExtract` (`203`, `ty_u32`, `val_u32`, `offset_m`, `count`), `select(width_m == 0, 0, ext)` | `Shader` | Any |
| 7 | `dx.op.legacyF32ToF16` (`130`) | `(130, val_f32)` | `i32` / `u32` | `v = OpCompositeConstruct(v2f32, val_f32, 0.0f)`, `p = PackHalf2x16(58)(v)`, `OpBitwiseAnd(p, 0xFFFF)` -> coerce to `dst_s` | `Shader` (no `Float16`) | Any |
| 8 | `dx.op.legacyF16ToF32` (`131`) | `(131, val_bits)` | `f32` | `u = UnpackHalf2x16(62)(val_u32)`, `OpCompositeExtract(f32, u, 0)` | `Shader` (no `Float16`) | Any |
| 9 | `dx.op.waveIsFirstLane` (`110`) | `(110)` | `i1` (`Bool`) | `OpGroupNonUniformElect` (`333`, `ty_bool`, `Scope::Subgroup = 3`) | `GroupNonUniform` (`61`) | Any (CS primary) |
| 10 | `dx.op.waveActiveBallot` (`116`) | `(116, cond_i1)` | `{ i32, i32, i32, i32 }` | `b = OpGroupNonUniformBallot` (`339`, `ty_v4u32`, `Scope::Subgroup = 3`, `cond_bool`), extract lanes `0..4`, bitcast each to `i32`, store as `DxilVal::scalar_aggregate` | `GroupNonUniformBallot` (`64`) | Any (CS primary) |
| 11 | `dx.op.wavePrefixOp` (`121`) | `(121, val, op_kind, sop_kind)` | `f32` / `i32` / `u32` | `ExclusiveScan` (`2`) literal with `OP_GROUP_NON_UNIFORM_F_ADD` (`350`), `I_ADD` (`349`), `F_MUL` (`352`), `I_MUL` (`351`); `op_kind`: `0=Sum`, `1=Product`; fail closed on any other/dynamic `op_kind` | `GroupNonUniformArithmetic` (`63`) | Any (CS primary) |
| 12 | `dx.op.waveAllBitCount` (`135`) | `(135, cond_i1)` | `i32` / `u32` | `b = OpGroupNonUniformBallot(v4u32, 3, cond_bool)`, `OpGroupNonUniformBallotBitCount` (`342`, `ty_u32`, `3`, `Reduce = 0`, `b`) -> coerce to `dst_s` | `GroupNonUniformBallot` (`64`) | Any (CS primary) |
| 13 | `dx.op.wavePrefixBitCount` (`136`) | `(136, cond_i1)` | `i32` / `u32` | `b = OpGroupNonUniformBallot(v4u32, 3, cond_bool)`, `OpGroupNonUniformBallotBitCount` (`342`, `ty_u32`, `3`, `ExclusiveScan = 2`, `b`) -> coerce to `dst_s` | `GroupNonUniformBallot` (`64`) | Any (CS primary) |
| 14 | `llvm.copysign.f32` | `(mag_f32, sign_f32)` | `f32` | `mag_u = bitcast(mag)`, `sgn_u = bitcast(sign)`, `bitcast((mag_u & 0x7FFF_FFFF) \| (sgn_u & 0x8000_0000))` | `Shader` | Any |

### Operand & Type Validation Details
- **No `i64` operands or results:** None of the 13 `dx.op.*` ops allow `i64`. Leave all 13 out of `allows_i64_sig` in `collect_dxil_ir_audit_with_desync`, and call `reject_u64_dxop(...)` in `dxil_ops.rs` on every operand and return type.
- **Boolean conditions (`waveActiveBallot`, `waveAllBitCount`, `wavePrefixBitCount`):** Require `cond` to have `SpirvScalarTy::Bool` (`i1`), matching existing `DXOP_WAVE_ACTIVE_ANY_TRUE` / `DXOP_WAVE_ACTIVE_ALL_TRUE` (`coerce_scalar` does not convert `i32`/`u32` to `bool`). Fail closed on non-scalar or non-`Bool` arguments.
- **`waveActiveBallot` aggregate compatibility:** Existing `LlvmInst::ExtractVal` (`dxil.rs:9092-9146`) already extracts scalar elements from `DxilVal::Aggregate(Vec<DxilAggElem>)` without any change. Extracting elements `0..=3` returns `DxilVal::Scalar(id, SpirvScalarTy::I32)`.
- **`wavePrefixOp` validation:**
  - `op_kind` (`args[2]`) **must** be a constant integer `0` (Sum) or `1` (Product). Missing/dynamic or `> 1` fails closed with `ShaderBridgeError::UnsupportedDxil("unsupported dx.op.wavePrefixOp kind")`.
  - `sop_kind` (`args[3]`): `0` (Signed) or `1` (Unsigned); `IAdd`/`IMul` are identical mod $2^{32}$, so accept `0`/`1` and fail closed on `> 1` if constant.
  - Return/value type must be `F32`, `I32`, or `U32` (reject `Bool`, `Void`, `U64`).
  - `Execution` operand is `<id>` for `OpConstant u32 3` (`Scope::Subgroup`); `GroupOperation` operand is **literal** `2` (`ExclusiveScan`) — matches `DXOP_WAVE_ACTIVE_OP` (`dxil.rs:11484`).
- **`OpGroupNonUniformBallotBitCount` (`342`) result type:** SPIR-V requires a 32-bit unsigned integer scalar (`ty_u32`); `coerce_scalar` bitcasts to `ty_i32` when DXIL return type is `i32`.
- **`llvm.copysign.f32` validation (`validate_llvm_intrinsic_call`):**
  - Callee must be bodyless prototype (`f.is_proto && f.blocks.is_empty()`), else `UnsupportedDxil("defined LLVM intrinsic in DXIL")`.
  - Non-varargs, `fnty` (if present) compatible with callee function type.
  - Return type `LlvmType::Float`, `call_ty == LlvmType::Float`, `res_id != usize::MAX`.
  - Exactly 2 parameters and 2 arguments, both `LlvmType::Float`.
  - Preserves IEEE-754 `-0.0`, `+0.0`, `±inf`, and NaN payload bits with zero extra capabilities.
- **`legacyF32ToF16` / `legacyF16ToF32`:** `PackHalf2x16` writes `x` into bits `[15:0]` and `y` (`+0.0f` -> `0x0000`) into bits `[31:16]`. Masking with `0x0000_FFFF` guarantees exact zero-extension. Neither op uses `Float16`.

## 3. Modular Architecture (`crates/nyxia-d3d12/src/dxil_ops.rs`)

Declare `mod dxil_ops;` in `crates/nyxia-d3d12/src/lib.rs` (sibling to `dxil.rs`, zero `#[path]` hacks, zero public API change).

### Layout of `dxil_ops.rs`
1. **Batch-1 Opcode Constants & Predicate**
   - `DXOP_COUNTBITS = 31`
   - `DXOP_FIRSTBIT_LO = 32`
   - `DXOP_FIRSTBIT_HI = 33`
   - `DXOP_IBFE = 51`
   - `DXOP_UBFE = 52`
   - `DXOP_FLATTENED_THREAD_ID_IN_GROUP = 96`
   - `DXOP_WAVE_IS_FIRST_LANE = 110`
   - `DXOP_WAVE_ACTIVE_BALLOT = 116`
   - `DXOP_WAVE_PREFIX_OP = 121`
   - `DXOP_LEGACY_F32_TO_F16 = 130`
   - `DXOP_LEGACY_F16_TO_F32 = 131`
   - `DXOP_WAVE_ALL_BIT_COUNT = 135`
   - `DXOP_WAVE_PREFIX_BIT_COUNT = 136`
   - `pub(crate) fn is_std_op_batch1(opcode: u32) -> bool`
2. **Local SPIR-V & GLSL.std.450 Constants**
   - `OP_BIT_FIELD_S_EXTRACT: u16 = 202`
   - `OP_BIT_FIELD_U_EXTRACT: u16 = 203`
   - `OP_BIT_COUNT: u16 = 205` *(note comment: not 207)*
   - `OP_GROUP_NON_UNIFORM_ELECT: u16 = 333`
   - `OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339`
   - `OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342`
   - `GLSL_UMIN: u32 = 38`
   - `GLSL_PACK_HALF_2X16: u32 = 58`
   - `GLSL_UNPACK_HALF_2X16: u32 = 62`
   - `GLSL_FIND_I_LSB: u32 = 73`
   - `GLSL_FIND_U_MSB: u32 = 75`
   - `BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29`
   - `SCOPE_SUBGROUP: u32 = 3`
   - `GROUP_OP_REDUCE: u32 = 0`
   - `GROUP_OP_EXCLUSIVE_SCAN: u32 = 2`
   - Reuse existing `OP_*`, `CAP_*`, `DEC_BUILTIN`, `SC_INPUT` constants via `pub(crate)` in `dxil.rs`.
3. **LLVM Intrinsic Classification & Validation**
   - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub(crate) enum LlvmIntrinsicKind { CopysignF32 }`
   - `pub(crate) fn llvm_intrinsic_kind(name: &str) -> Option<LlvmIntrinsicKind>`
   - `pub(crate) fn validate_llvm_intrinsic_call(module, caller, res_id, call_ty, fnty, args, callee_idx, kind) -> Result<(), ShaderBridgeError>`
4. **Audit Helper**
   - `pub(crate) fn audit_std_dxop_variant(dxop: u32, args: &[usize], get_const_u32: impl Fn(usize) -> Option<u32>) -> Option<&'static str>`
     - Checks `DXOP_WAVE_PREFIX_OP` (`op_kind > 1` -> `Some("op_kind_gt_1")`, `sop_kind > 1` -> `Some("sop_kind_gt_1")`).
     - Extensible for future `xbox.*` audit rules without bloating `collect_dxil_ir_audit_with_desync`.
5. **Lowering Context (`DxilOpTypes` + `DxilOpCtx<'a>`)**
   - `DxilOpTypes` (`Copy`): `ty_bool`, `ty_u32`, `ty_i32`, `ty_f32`, `ty_v2f32`, `ty_v4u32`, `ptr_in_u32`, `glsl_ext`, `c_u32_0`, `c_f32_0`, `c_bool_false`, `c_v2u32_0`.
   - `DxilOpCtx<'a>`: borrows `b`, `emitted_caps`, `vals`, `u32_consts`, `i32_consts`, `f32_consts`, `u64_consts`, `iface_vars`, `local_invocation_index_var`, `module`, `func`, `stage`, `types`.
   - Small private helper methods on `DxilOpCtx`: `ensure_cap`, `u32_const`, `i32_const`, `resolve_scalar`, `coerce_scalar`, `llvm_ty_to_scalar`, `spv_ty_for_scalar`, `ensure_local_invocation_index`.
   - Avoid duplicating `resolve_val`: pass a small closure or extract `resolve_val` / `coerce_scalar` into a crate-private helper in `dxil.rs` with no behavior change.
6. **Dispatch Entry Points & Per-Op Helpers**
   - `pub(crate) fn emit_std_dxop(ctx: &mut DxilOpCtx<'_>, dxop: u32, res_id: usize, ret_ty: usize, args: &[usize]) -> Result<bool, ShaderBridgeError>`
     - Returns `Ok(true)` if handled, `Ok(false)` if not in Batch 1 (keeps `dxil.rs` dispatch to a single `if dxil_ops::emit_std_dxop(...)? { continue; }` or wildcard guard).
     - Delegates to focused helpers: `emit_flattened_tid`, `emit_countbits`, `emit_firstbit_lo`, `emit_firstbit_hi`, `emit_bfe(..., is_signed)`, `emit_legacy_f32_to_f16`, `emit_legacy_f16_to_f32`, `emit_wave_is_first_lane`, `emit_wave_active_ballot`, `emit_wave_prefix_op`, `emit_wave_ballot_bit_count(..., group_op)`.
   - `pub(crate) fn emit_llvm_intrinsic(ctx: &mut DxilOpCtx<'_>, kind: LlvmIntrinsicKind, res_id: usize, ret_ty: usize, args: &[usize]) -> Result<(), ShaderBridgeError>`
     - Delegates to `emit_copysign_f32`.

### Minimal Touchpoints in `dxil.rs`
1. `is_supported_dxop`: add `|| crate::dxil_ops::is_std_op_batch1(opcode)`.
2. `CalleeClass`: add `LlvmIntrinsic(crate::dxil_ops::LlvmIntrinsicKind)`.
3. `classify_callee`: match `crate::dxil_ops::llvm_intrinsic_kind(name)` (require `f.is_proto && f.blocks.is_empty()`).
4. `validate_reachable_functions`: add `CalleeClass::LlvmIntrinsic(kind)` arm calling `dxil_ops::validate_llvm_intrinsic_call(...)`.
5. `emit_dxil_spirv`:
   - Track `let mut local_invocation_index_var: Option<u32> = None;`.
   - Note: lazy emission into `b.types_consts`, `b.decorations`, and `iface_vars` works identically to `subgroup_lane_var` / `subgroup_size_var` because `OP_ENTRY_POINT` is emitted at the end of `emit_dxil_spirv`.
   - Before `!cname.starts_with("dx.op.")` bailout, dispatch `if let Some(kind) = crate::dxil_ops::llvm_intrinsic_kind(cname)`.
   - In `match dxop`, add `op if crate::dxil_ops::is_std_op_batch1(op) => { ... emit_std_dxop(...) ... }`.
   - Make `SpirvScalarTy`, `DxilAggElem`, `DxilVal`, `reject_u64_dxop`, `llvm_function_type`, `types_compatible`, and the reused `OP_*`/`CAP_*`/`DEC_BUILTIN`/`SC_INPUT` constants `pub(crate)`.
6. `collect_dxil_ir_audit_with_desync`:
   - Skip `llvm_intrinsic_kind(name).is_some()` in external bodyless symbol inventory (near line 12480).
   - Call `dxil_ops::audit_std_dxop_variant(dxop, args, |a| get_const_u32(f, a))` in the `CalleeClass::Intrinsic` match (near line 13120) and push `DxilVariantHit` if `Some(detail)`.
   - Add `Ok(CalleeClass::LlvmIntrinsic(kind))` arm validating signature (near line 13292).

### Extension Path for Wave 2 Batches
Future Wave 2 Batch 2 (`xbox.*` ALU/wave/lane) and Batch 3 (`xbox.*` memory/atomics) can follow the exact same sibling-module pattern (`dxil_xbox_ops.rs` or submodules under `dxil_ops/`) sharing `DxilOpCtx` and `DxilOpTypes` without growing `dxil.rs` further.

## 4. `dxil_scan_tests.rs` Update
- Add the 13 new opcodes to `ALL_SUPPORTED_DXOPS` (sorted):
  `31, 32, 33, 51, 52, 96, 110, 116, 121, 130, 131, 135, 136`.
- Update `assert_eq!(ALL_SUPPORTED_DXOPS.len(), 51);` -> `assert_eq!(ALL_SUPPORTED_DXOPS.len(), 64);`.
- Keep existing negative checks (`83`, `181`, `9999`) intact.

## 5. Clean-Room Synthetic Test Plan (`crates/nyxia-d3d12/tests/dxil_std_ops_tests.rs`)

Follow existing `dxil_cfg_tests.rs` / `dxil_root_constants_tests.rs` conventions (self-contained LLVM 3.7 bitcode builder, SPIR-V word inspector, `spirv-val --target-env vulkan1.3` helper that runs when installed).

### Unit / Translator / `spirv-val` Tests (Always Run)
1. **`std_bit_ops_compile_and_validate`**: Compute shader exercising `countbits(31)`, `firstbitLo(32)`, `firstbitHi(33)`, `ibfe(51)`, `ubfe(52)` with edge-case constants (`0`, `1`, `0x8000_0000`, `0xFFFF_FFFF`, `width=0`, `offset=28, width=10`, `offset=32, width=4`). Assert emitted opcodes `205` (not `207`), `202`, `203`, GLSL ext insts `73`, `75`, and `OpISub`/`OpSelect` inversion for `firstbitHi`. Pass `spirv-val --target-env vulkan1.3`.
2. **`std_fp16_legacy_compile_and_validate`**: Compute shader exercising `legacyF32ToF16(130)` and `legacyF16ToF32(131)` (including round-trip, `0.0`, `-0.0`, `1.5`, `65504.0`). Assert GLSL ext insts `58`, `62`, `OpCompositeExtract 0`, and **no** `Float16` capability emitted. Pass `spirv-val --target-env vulkan1.3`.
3. **`std_flattened_tid_cs_and_stage_rejection`**:
   - Compute shader emits `BuiltIn LocalInvocationIndex (29)` `Input uint` var listed in `OpEntryPoint`, passes `spirv-val --target-env vulkan1.3`.
   - Vertex and Fragment shaders calling `dx.op.flattenedThreadIdInGroup(96)` fail closed with `ShaderBridgeError::UnsupportedDxil`.
4. **`std_wave_ops_compile_and_validate`**: Compute shader exercising `waveIsFirstLane(110)`, `waveActiveBallot(116)` + `ExtractValue` on lanes `0..=3`, `wavePrefixOp(121)` (Sum & Product, both `i32` and `f32`), `waveAllBitCount(135)`, `wavePrefixBitCount(136)`. Assert capabilities `61`, `63`, `64` emitted without duplicates, opcodes `333`, `339`, `342` (literal `0` and `2`), `349..=352` (literal `2`). Pass `spirv-val --target-env vulkan1.3`.
5. **`llvm_copysign_f32_compile_and_validate`**: Compute shader exercising `llvm.copysign.f32` (positive/negative, `-0.0`, `+0.0`, NaN bit pattern). Assert `OpBitwiseAnd`/`OpBitwiseOr`/`OpBitcast` pattern, zero extra capabilities, and `spirv-val --target-env vulkan1.3`.
6. **`std_ops_fail_closed_cases`**:
   - `dx.op.firstbitSHi` (`34`) remains unsupported (`UnsupportedDxil`).
   - `dx.op.wavePrefixOp` (`121`) with `op_kind = 2` (unsupported) fails closed and is flagged `"op_kind_gt_1"` by audit.
   - `dx.op.wavePrefixOp` (`121`) with dynamic `op_kind` fails closed.
   - `dx.op.waveActiveBallot` / `waveAllBitCount` / `wavePrefixBitCount` with non-`Bool` (`i32`) condition fails closed.
   - `llvm.copysign.f32` with non-`f32` signature, wrong arity, varargs, or defined body fails closed.
   - `i64` operand/result on any of the 13 ops fails closed and is flagged by audit.

### Live Vulkan 1.3 Compute E2E Test (`#[ignore = "requires Vulkan 1.3 ICD"]`)
7. **`std_ops_batch1_vk_e2e`**:
   - Dispatch a compute shader with threadgroup `[8, 1, 1]` (or `[32, 1, 1]`) and one `RWByteAddressBuffer` UAV (`u0`) storing per-lane results for all 14 intrinsics (with Vulkan validation enabled, asserting zero new validation errors).
   - Verify exact numeric readback on every lane:
     - `flattenedThreadIdInGroup`: equals `lane`.
     - `countbits`: e.g. `0 -> 0`, `0xA5A5_5A5A -> 16`, `0xFFFF_FFFF -> 32`.
     - `firstbitLo`: `0 -> -1`, `1 -> 0`, `0x8000_0000 -> 31`, `0x0010_0000 -> 20`.
     - `firstbitHi`: `0 -> -1`, `0x8000_0000 -> 0`, `1 -> 31`, `0x0000_0010 -> 27`.
     - `ibfe` / `ubfe`: normal slice, sign-extension negative/positive, `width == 0 -> 0`, `offset = 28, width = 10` (arithmetic vs logical right shift by 28), `offset = 32, width = 4` (masked to `offset = 0`).
     - `legacyF32ToF16(1.5) == 0x3E00`, `legacyF32ToF16(-0.0) == 0x8000`, `legacyF16ToF32(0x3E00) == 1.5`.
     - `copysign.f32(3.5, -1.0) == -3.5`, `copysign.f32(0.0, -0.0).to_bits() == 0x8000_0000`, `copysign.f32(-0.0, 1.0).to_bits() == 0x0000_0000`, NaN payload bits preserved with target sign bit.
     - Wave ops (on active lanes `0..lane_count`): `waveIsFirstLane` == 1 iff `lane == 0`; `waveActiveBallot(lane % 2 == 0)` lane-0 word matches `(0..min(32, lane_count))` even-bit mask; `waveAllBitCount(even)` == count of even lanes in wave; `wavePrefixBitCount(even)` == count of even lanes `< lane`; `wavePrefixOp` Sum of `1` == `lane`, Sum of `1.0f` == `lane as f32`, Product of `2` (for small lanes) == `2^lane`.
