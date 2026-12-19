# Console ALU, Bit, Packed-F16, Wave, and Lane DXIL Intrinsics Plan (issue #223)

## 1. Context, provenance, and verified baseline

Branch: `feat/dxil-console-alu` (issue #223), designed to follow the modular sibling-module
architecture established by PR #222 (`crates/nyxia-d3d12/src/dxil_ops.rs` with `DxilOpTypes`
and `DxilOpCtx`).

This 0-CPU read-only Planner inspected `crates/nyxia-d3d12/src/lib.rs`,
`crates/nyxia-d3d12/src/dxil.rs`, `crates/nyxia-d3d12/src/dxil_scan.rs`,
`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`, and the PR #222 `dxil_ops.rs` /
`dxil_std_ops_tests.rs` design baseline. No builds, tests, `cargo`/`rustc` runs, GPU tools,
commits, pushes, or edits outside this plan file were performed.

Clean-room and privacy provenance: all lowering rules derive strictly from public LLVM 3.7
bitcode contracts, public DXIL rules, public GPU ISA documentation, and the Khronos SPIR-V 1.6
/ Vulkan 1.3 specification. No external emulator, private runtime, or title data was
consulted. All tests use hand-built synthetic LLVM 3.7 bitcode only. This document contains
repo-relative paths only, with zero title names, machine paths, raw bytecode sizes, raw
addresses, session IDs, or external repository names.

### 1.1 Goal (issue #223)

Lower 20 console `xbox.*` intrinsics in a dedicated sibling module
`crates/nyxia-d3d12/src/dxil_console_alu.rs` with:

- **ZERO `OpCapability Int64`** (11) and **ZERO `OpTypeInt 64`** (`i64` represented as `uvec2`
  via `SpirvScalarTy::U64` / `ty_v2u32`)
- **ZERO `OpCapability Float16`** (9) and **ZERO `OpTypeFloat 16`** (packed f16x2 lowered via
  `GLSL.std.450` `UnpackHalf2x16` / `FMax` or `FMin` / `PackHalf2x16`)
- Full `spirv-val --target-env vulkan1.3` compliance across all Vulkan 1.3 ICDs
- **At most one** `BuiltIn SubgroupLocalInvocationId` (41) input variable per module (shared
  with `dx.op.waveGetLaneIndex` via `DxilOpCtx`)
- Strict, fail-closed signature and mode validation in both compile and offline audit paths
- UB-free pure-32-bit shift counts (every shift strictly in `[0, 31]`)

### 1.2 Target intrinsic inventory (20 total)

- **Group A — ALU / bit / select / align / packed-f16 (12):**
  `xbox.V_CNDMASK_B32`, `xbox.BFI`, `xbox.Med3_F32`, `xbox.Max3_F32`, `xbox.Min3_F32`,
  `xbox.Med3_U32`, `xbox.Max3_U32`, `xbox.Min3_U32`, `xbox.V_ALIGNBYTE_B32`,
  `xbox.V_PK_MAX_F16`, `xbox.V_PK_MIN_F16`, `xbox.S_BCNT1_U64`.
- **Group B — Wave / lane (8):**
  `xbox.LaneSwizzle.i32`, `xbox.ReadLane.i32`, `xbox.GetLaneID`, `xbox.MakeUniform.i32`,
  `xbox.MakeUniform.i64`, `xbox.Ballot64`, `xbox.MBCNT64`, `xbox.WaveMin_U32`.

None of these 20 symbols currently exist in `crates/nyxia-d3d12/src/`.

### 1.3 Out of scope / non-goals

- No `Int64`, `Int16`, `Float16`, `StorageBuffer16BitAccess`, or `GroupNonUniformQuad`
  capabilities.
- Extended `xbox.LaneSwizzle.i32` modes (`(pattern & 0x8000) != 0`: quad-permute, rotate,
  broadcast/FFT) fail closed in v1.
- No changes to `dxbc.rs`, `shader.rs`, `dxil_scan.rs`, `root_sig.rs`, `device.rs`,
  `xbox_device.rs`, `pipeline.rs`, `resource.rs`, `Cargo.toml`, `Cargo.lock`, or CI workflows.
- None of the 20 intrinsics access PSB64 global memory, so `uses_global_mem` in `dxil.rs` must
  remain unchanged.

---

## 2. File-touch matrix & PR #222 reuse

| File | Planned change |
|---|---|
| `designs/dxil-console-alu-plan.md` | This plan. Author may append a privacy-safe post-implementation note. |
| `crates/nyxia-d3d12/src/lib.rs` | Add `mod dxil_console_alu;`. |
| `crates/nyxia-d3d12/src/dxil_ops.rs` | (1) Add `pub(crate) subgroup_lane_var: &'a mut Option<u32>` to `DxilOpCtx`. (2) Make existing `DxilOpCtx` helpers `pub(crate)`: `ensure_cap`, `u32_const`, `i32_const`, `get_const_u32`, `llvm_ty_to_scalar`, `spv_ty_for_scalar`, `resolve_scalar`, `coerce_scalar`, plus `require_res_id`, `require_int_ret`. (3) Add `pub(crate) fn ensure_subgroup_lane_id(&mut self) -> u32` emitting `CAP_GROUP_NON_UNIFORM` and lazily creating/caching the single `BuiltIn SubgroupLocalInvocationId` input `OpVariable`. |
| `crates/nyxia-d3d12/src/dxil_console_alu.rs` (new) | Define `ConsoleAluKind`, `console_alu_kind(name)`, `validate_console_alu_call(...)`, `audit_console_alu_variant(...)`, `emit_console_alu(...)`, and private lowering helpers for all 20 intrinsics. Keep batch-local opcodes/constants private here. |
| `crates/nyxia-d3d12/src/dxil.rs` | Minimal glue only: (1) Widen visibility to `pub(crate)` for shared opcodes/consts listed in Section 2.1. (2) Add `CalleeClass::ConsoleAlu(crate::dxil_console_alu::ConsoleAluKind)`. (3) Wire `classify_callee`, `validate_function`, `emit_dxil_spirv` (passing `subgroup_lane_var: &mut subgroup_lane_var` into `DxilOpCtx`), and `collect_dxil_ir_audit_with_desync` (inventory skip + call validation/variant check). |
| `crates/nyxia-d3d12/tests/dxil_console_alu_tests.rs` (new) | Synthetic LLVM 3.7 bitcode tests covering all 20 intrinsics, `spirv-val --target-env vulkan1.3`, zero `Int64`/`Float16`, single `SubgroupLocalInvocationId` deduplication, offline audit sync, and fail-closed negative matrix. |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | Append `#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]` compute E2E test verifying readback for all 20 intrinsics with `validation_errors == 0`. |

### 2.1 Existing vs newly-`pub(crate)` items in `dxil.rs`

Already `pub(crate)` after PR #222 (reuse directly):
- Opcodes: `OP_CAPABILITY` (17), `OP_EXT_INST` (12), `OP_CONSTANT` (43), `OP_VARIABLE` (59),
  `OP_LOAD` (61), `OP_DECORATE` (71), `OP_COMPOSITE_CONSTRUCT` (80), `OP_COMPOSITE_EXTRACT` (81),
  `OP_BITCAST` (124), `OP_I_SUB` (130), `OP_SELECT` (169), `OP_I_EQUAL` (170),
  `OP_BITWISE_OR` (197), `OP_BITWISE_AND` (199).
- Capabilities & constants: `CAP_GROUP_NON_UNIFORM` (61), `CAP_GROUP_NON_UNIFORM_ARITHMETIC` (63),
  `CAP_GROUP_NON_UNIFORM_BALLOT` (64), `SC_INPUT` (1), `DEC_BUILTIN` (11).
- Helpers/types: `DxilModule`, `LlvmFunction`, `LlvmType`, `LlvmConst`, `SpirvScalarTy`,
  `DxilVal`, `llvm_function_type`, `types_compatible`, `reject_u64_dxop`, `resolve_dxil_val`.
- `DxilOpTypes` already contains every SPIR-V type needed: `ty_void`, `ty_bool`, `ty_u32`,
  `ty_i32`, `ty_f32`, `ty_v2u32`, `ty_v2f32`, `ty_v4u32`, `ptr_in_u32`, `glsl_ext`, `c_u32_0`,
  `c_f32_0`, `c_bool_false`, `c_v2u32_0`.

Already defined in `dxil.rs` (widen to `pub(crate)`):
- `OP_I_ADD` (128), `OP_U_GREATER_THAN_EQUAL` (174), `OP_SHIFT_RIGHT_LOGICAL` (194),
  `OP_SHIFT_LEFT_LOGICAL` (196), `OP_BITWISE_XOR` (198)
- `OP_GROUP_NON_UNIFORM_BROADCAST_FIRST` (338), `OP_GROUP_NON_UNIFORM_SHUFFLE` (345),
  `OP_GROUP_NON_UNIFORM_U_MIN` (354)
- `CAP_GROUP_NON_UNIFORM_SHUFFLE` (65)
- `BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID` (41)
- `GLSL_FMIN` (37), `GLSL_UMIN` (38), `GLSL_FMAX` (40), `GLSL_UMAX` (41)

Batch-local constants in `dxil_console_alu.rs` (matching `dxil_ops.rs` convention):
- `const OP_NOT: u16 = 200;`
- `const OP_BIT_COUNT: u16 = 205;`
- `const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;`
- `const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;`
- `const GLSL_PACK_HALF_2X16: u32 = 58;`
- `const GLSL_UNPACK_HALF_2X16: u32 = 62;`
- `const SCOPE_SUBGROUP: u32 = 3;`
- `const GROUP_OP_REDUCE: u32 = 0;`
- *(Note: `OpBitFieldInsert` = 201 is NOT needed for the 3-arg mask form of `xbox.BFI`.)*

---

## 3. Exact LLVM signatures & SPIR-V 1.6 lowering specifications

> **Signature verification rule:** All 20 intrinsics use strict signature checking matching
> `validate_console_global_load_call` / `validate_llvm_intrinsic_call`: must be `is_proto &&
> blocks.is_empty()`, non-varargs, compatible `fnty` if present, non-void `res_id != usize::MAX`,
> exact parameter count, and exact LLVM parameter/return types. Any mismatch fails closed with
> `ShaderBridgeError::UnsupportedDxil("unsupported console intrinsic signature in DXIL")`.
> Section 6 lists the handful of ABI details the Author should double-check against target IR
> declarations before coding.

### 3.1 Group A — ALU / bit / select / align / packed-f16 (12)

| # | Symbol | Canonical LLVM Signature | Extra SPIR-V Caps | SPIR-V 1.6 Lowering Summary |
|---|---|---|---|---|
| 1 | `xbox.V_CNDMASK_B32` | `(i32 src0_false, i32 src1_true, i1 cond) -> i32` | none (`Shader`) | `OpSelect [ty_i32, res, cond_bool, src1_true, src0_false]`. **Operand-order trap:** RDNA `v_cndmask_b32` selects `src1` when `cond` is true and `src0` when false, which is reversed from `OpSelect(cond, true_obj, false_obj)`. |
| 2 | `xbox.BFI` | `(i32 mask, i32 insert, i32 base) -> i32` | none | RDNA `v_bfi_b32` mask form: `(mask & insert) \| (~mask & base)`. Emit `OpBitwiseAnd(mask_u, ins_u)`, `OpNot(mask_u)`, `OpBitwiseAnd(not_mask, base_u)`, `OpBitwiseOr`, then `OpBitcast` to `ty_i32`. Supports arbitrary non-contiguous masks. Reject 4-arg declarations unless explicitly verified (a 4-arg `(width, offset, insert, base)` form would instead use `OpBitFieldInsert` = 201 with `width & 31`, `offset & 31`, and `umin(width_m, 32 - offset_m)`). |
| 3 | `xbox.Med3_F32` | `(f32 a, f32 b, f32 c) -> f32` | none | `lo = FMin(a, b)`, `hi = FMax(a, b)`, `t = FMin(hi, c)`, `res = FMax(lo, t)` via `GLSL.std.450`. For a single NaN input, `FMin`/`FMax` select the non-NaN value consistently with DX10 non-IEEE behavior. |
| 4 | `xbox.Max3_F32` | `(f32 a, f32 b, f32 c) -> f32` | none | `FMax(FMax(a, b), c)` via `GLSL.std.450`. |
| 5 | `xbox.Min3_F32` | `(f32 a, f32 b, f32 c) -> f32` | none | `FMin(FMin(a, b), c)` via `GLSL.std.450`. |
| 6 | `xbox.Med3_U32` | `(i32 a, i32 b, i32 c) -> i32` | none | Bitcast args to `ty_u32`; `lo = UMin(a, b)`, `hi = UMax(a, b)`, `t = UMin(hi, c)`, `r = UMax(lo, t)` via `GLSL.std.450`; bitcast `r` to `ty_i32`. Preserves full unsigned ordering across `[0, u32::MAX]`. |
| 7 | `xbox.Max3_U32` | `(i32 a, i32 b, i32 c) -> i32` | none | Bitcast args to `ty_u32`; `UMax(UMax(a, b), c)`; bitcast to `ty_i32`. |
| 8 | `xbox.Min3_U32` | `(i32 a, i32 b, i32 c) -> i32` | none | Bitcast args to `ty_u32`; `UMin(UMin(a, b), c)`; bitcast to `ty_i32`. |
| 9 | `xbox.V_ALIGNBYTE_B32` | `(i32 src0_hi, i32 src1_lo, i32 byte_sel) -> i32` | none | Computes `({src0_hi, src1_lo} >> (8 * (byte_sel & 3))) & 0xFFFF_FFFF` in pure 32-bit UB-free ops (no `Int64`, no shift-by-32): see Section 3.3. |
| 10 | `xbox.V_PK_MAX_F16` | `(i32 a_pk, i32 b_pk) -> i32` | none (zero `Float16`) | Bitcast args to `ty_u32`; `va = UnpackHalf2x16(a_u)`, `vb = UnpackHalf2x16(b_u)`, `mx = FMax(va, vb)` (`ty_v2f32`), `pk = PackHalf2x16(mx)`, bitcast to `ty_i32`. |
| 11 | `xbox.V_PK_MIN_F16` | `(i32 a_pk, i32 b_pk) -> i32` | none (zero `Float16`) | Same as `V_PK_MAX_F16` using `GLSL.std.450 FMin` (37) instead of `FMax` (40). |
| 12 | `xbox.S_BCNT1_U64` | `(i64 mask) -> i32` | none (zero `Int64`) | `mask` is `ty_v2u32`: `lo = CompositeExtract(mask, 0)`, `hi = CompositeExtract(mask, 1)`, `c_lo = OpBitCount(lo)`, `c_hi = OpBitCount(hi)`, `sum = OpIAdd(c_lo, c_hi)`, bitcast to `ty_i32`. Exact for `[0, 64]`. |

Notes on `V_PK_MAX_F16` / `V_PK_MIN_F16`:
- `GLSL.std.450` `FMax` (40) and `FMin` (37) accept component-wise `vec2` float operands in
  SPIR-V 1.6 under `--target-env vulkan1.3`.
- Converting f16 inputs via `UnpackHalf2x16` to f32 represents all finite, subnormal, zero, and
  infinite half-precision values without loss, requires zero `Float16`/`Int16` capabilities, and
  returns canonical packed f16 results via `PackHalf2x16`. NaN payloads are canonicalized by
  `FMax`/`FMin` (returning the non-NaN lane when only one operand is NaN).

### 3.2 Group B — Wave / lane (8)

| # | Symbol | Canonical LLVM Signature | Extra SPIR-V Caps | SPIR-V 1.6 Lowering Summary |
|---|---|---|---|---|
| 13 | `xbox.GetLaneID` | `() -> i32` | `GroupNonUniform` (61) | `var = ctx.ensure_subgroup_lane_id()` (single cached `BuiltIn SubgroupLocalInvocationId` input variable); `u = OpLoad(ty_u32, var)`; bitcast to `ty_i32`. |
| 14 | `xbox.ReadLane.i32` | `(i32 val, i32 lane) -> i32` | `GroupNonUniformShuffle` (65) | `lane_u = coerce_scalar(lane, s, U32)`; `OpGroupNonUniformShuffle [ty_i32, res, sg_scope, val_i32, lane_u]`. |
| 15 | `xbox.MakeUniform.i32` | `(i32 val) -> i32` | `GroupNonUniformBallot` (64) | `OpGroupNonUniformBroadcastFirst [ty_i32, res, sg_scope, val_i32]`. Note: SPIR-V 1.6 mandates `GroupNonUniformBallot` (64) for `OpGroupNonUniformBroadcastFirst` (338). |
| 16 | `xbox.MakeUniform.i64` | `(i64 val) -> i64` | `GroupNonUniformBallot` (64) | Zero `Int64`. Preferred 1-instruction form: `OpGroupNonUniformBroadcastFirst [ty_v2u32, res, sg_scope, val_v2u32]`. Safe fallback (if any ICD exhibits vector-broadcast quirks): extract `lo`/`hi`, emit two scalar `ty_u32` `BroadcastFirst` ops, and `OpCompositeConstruct [ty_v2u32, lo_u, hi_u]`. |
| 17 | `xbox.Ballot64` | `(i1 cond) -> i64` | `GroupNonUniformBallot` (64) | Zero `Int64`. `b4 = OpGroupNonUniformBallot [ty_v4u32, sg_scope, cond_bool]`; `lo = CompositeExtract(b4, 0)` (lanes `0..31`); `hi = CompositeExtract(b4, 1)` (lanes `32..63`); `res = CompositeConstruct [ty_v2u32, lo, hi]`. On Wave32 devices, SPIR-V guarantees bits `>= SubgroupSize` are `0`, so `hi == 0`. |
| 18 | `xbox.MBCNT64` | `(i64 mask) -> i32` | `GroupNonUniform` (61) | Zero `Int64`. Exclusive prefix popcount of caller-supplied 64-bit `mask` below `SubgroupLocalInvocationId` using UB-free 32-bit masking + `OpBitCount`: see Section 3.4. |
| 19 | `xbox.WaveMin_U32` | `(i32 val) -> i32` | `GroupNonUniformArithmetic` (63) | Bitcast `val` to `ty_u32`; `m = OpGroupNonUniformUMin [ty_u32, sg_scope, GROUP_OP_REDUCE, val_u]`; bitcast `m` to `ty_i32`. |
| 20 | `xbox.LaneSwizzle.i32` | `(i32 val, i32 pattern) -> i32` | `GroupNonUniformShuffle` (65) (+ `GroupNonUniform` (61) for general BitMode) | Constant `pattern` only; BitMode (`pattern <= 0xFFFF && (pattern & 0x8000) == 0`) lowered via `ShuffleXor` (pure XOR fast path) or `Shuffle` preserving Wave64 bit 5 (`lane & 0x20`). Fail closed on dynamic patterns or extended modes: see Section 3.5. |

### 3.3 UB-free `xbox.V_ALIGNBYTE_B32` sequence

Because `OpShiftLeftLogical` by `32` is undefined behavior in SPIR-V 1.6 / Vulkan 1.3, guard the
`sel == 0` case with `OpSelect` so both shift counts remain strictly in `{0, 8, 16, 24}`:

```text
sel        = OpBitwiseAnd [ty_u32, byte_sel_u, 3]
shift      = OpShiftLeftLogical [ty_u32, sel, 3]        ; {0, 8, 16, 24}
is_zero    = OpIEqual [ty_bool, sel, 0]
lo_part    = OpShiftRightLogical [ty_u32, src1_lo_u, shift]
inv_shift  = OpISub [ty_u32, 32, shift]                 ; {32, 24, 16, 8}
safe_inv   = OpSelect [ty_u32, is_zero, 0, inv_shift]   ; {0, 24, 16, 8}
hi_shifted = OpShiftLeftLogical [ty_u32, src0_hi_u, safe_inv]
hi_part    = OpSelect [ty_u32, is_zero, 0, hi_shifted]
combined   = OpBitwiseOr [ty_u32, lo_part, hi_part]
res        = OpBitcast [ty_i32, combined]
```

Boundary check:
- `sel = 0`: `lo_part = src1_lo`, `hi_part = 0` -> `src1_lo`.
- `sel = 1`: `(src1_lo >> 8) | (src0_hi << 24)`.
- `sel = 2`: `(src1_lo >> 16) | (src0_hi << 16)`.
- `sel = 3`: `(src1_lo >> 24) | (src0_hi << 8)`.

### 3.4 UB-free `xbox.MBCNT64` sequence

Unlike `OpGroupNonUniformBallotBitCount` (which only counts the active-ballot result of a
predicate), `xbox.MBCNT64` takes an **arbitrary caller-supplied 64-bit `mask`** (`ty_v2u32`),
which may include bits from inactive lanes or prior `Ballot64` operations. Using the shared
`SubgroupLocalInvocationId` built-in plus `OpBitCount` handles both arbitrary masks and
`Ballot64` outputs identically without shift-by-32 UB or `Int64`:

```text
lo        = OpCompositeExtract [ty_u32, mask_v2u32, 0]
hi        = OpCompositeExtract [ty_u32, mask_v2u32, 1]
lane      = OpLoad [ty_u32, ensure_subgroup_lane_id()]
is_hi     = OpUGreaterThanEqual [ty_bool, lane, 32]
lane_mod  = OpBitwiseAnd [ty_u32, lane, 31]             ; strictly [0, 31]
bit_lt    = OpShiftLeftLogical [ty_u32, 1, lane_mod]    ; strictly [1, 0x8000_0000]
lt_mask   = OpISub [ty_u32, bit_lt, 1]                  ; 0, 1, 3, ..., 0x7FFF_FFFF
lo_cut    = OpBitwiseAnd [ty_u32, lo, lt_mask]
lo_masked = OpSelect [ty_u32, is_hi, lo, lo_cut]
hi_cut    = OpBitwiseAnd [ty_u32, hi, lt_mask]
hi_masked = OpSelect [ty_u32, is_hi, hi_cut, 0]
c_lo      = OpBitCount [ty_u32, lo_masked]
c_hi      = OpBitCount [ty_u32, hi_masked]
sum       = OpIAdd [ty_u32, c_lo, c_hi]
res       = OpBitcast [ty_i32, sum]
```

Boundary check:
- `lane = 0`: `lo_masked = 0`, `hi_masked = 0` -> `0`.
- `lane = 1`: `popcnt(lo & 1)`.
- `lane = 31`: `popcnt(lo & 0x7FFF_FFFF)`.
- `lane = 32`: `popcnt(lo) + popcnt(0)` -> `popcnt(lo)`.
- `lane = 63`: `popcnt(lo) + popcnt(hi & 0x7FFF_FFFF)`.
- With `mask = u64::MAX`: returns exact `lane` for all `lane in 0..64`.
- With `mask = Ballot64(cond)`: matches `OpGroupNonUniformBallotBitCount(ExclusiveScan, ballot)`.

### 3.5 `xbox.LaneSwizzle.i32` mode decoding & fail-closed rules

Per public AMD `DS_SWIZZLE_B32` / LLVM `AMDGPU::Swizzle` (`SIDefines.h`) BitMode encoding:

- `pattern` **must** be a compile-time constant integer (otherwise return
  `UnsupportedDxil("dynamic xbox.LaneSwizzle.i32 pattern")`).
- `pattern > 0xFFFF` or `(pattern & 0x8000) != 0` (quad-permute `0x8000..`, rotate `0xC000..`,
  etc.) **must fail closed** with
  `UnsupportedDxil("unsupported xbox.LaneSwizzle.i32 mode")`.
- BitMode (`(pattern & 0x8000) == 0`):
  - `and_mask = pattern & 0x1F` (bits `[4:0]`, `BITMASK_AND_SHIFT = 0`)
  - `or_mask  = (pattern >> 5) & 0x1F` (bits `[9:5]`, `BITMASK_OR_SHIFT = 5`)
  - `xor_mask = (pattern >> 10) & 0x1F` (bits `[14:10]`, `BITMASK_XOR_SHIFT = 10`)
  - Target lane within each 32-lane half-wavefront:
    `sub_lane = ((lane & and_mask) | or_mask) ^ xor_mask`
    `src_lane = sub_lane | (lane & 0x20)` (preserves Wave64 half-wavefront isolation; `lane & 0x20`
    is always `0` on Wave32).
  - **XOR butterfly fast path** (`and_mask == 0x1F && or_mask == 0`):
    - `ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE)` (65)
    - `OpGroupNonUniformShuffleXor [ty_i32, res, sg_scope, val_i32, u32_const(xor_mask)]` (346)
    - Because `xor_mask <= 0x1F`, `lane ^ xor_mask` automatically preserves bit 5 on Wave64.
  - **General BitMode path** (`and_mask != 0x1F || or_mask != 0`):
    - `ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE)` (65)
    - `lane = OpLoad [ty_u32, ensure_subgroup_lane_id()]` (also ensures `CAP_GROUP_NON_UNIFORM`)
    - `hi_bit = OpBitwiseAnd [ty_u32, lane, u32_const(0x20)]`
    - `t0 = OpBitwiseAnd [ty_u32, lane, u32_const(and_mask)]` (always clears bit 5 since
      `and_mask <= 0x1F`)
    - `t1 = if or_mask == 0 { t0 } else { OpBitwiseOr [ty_u32, t0, u32_const(or_mask)] }`
    - `t2 = if xor_mask == 0 { t1 } else { OpBitwiseXor [ty_u32, t1, u32_const(xor_mask)] }`
    - `src_lane = OpBitwiseOr [ty_u32, t2, hi_bit]`
    - `OpGroupNonUniformShuffle [ty_i32, res, sg_scope, val_i32, src_lane]` (345)

Inactive source-lane note: SPIR-V `OpGroupNonUniformShuffle` / `ShuffleXor` yield an undefined
value if the computed source lane is inactive (same standard Vulkan subgroup caveat as
`dx.op.waveReadLaneAt`).

---

## 4. `classify_callee`, validation, emit, and offline audit sync

All integration hooks in `crates/nyxia-d3d12/src/dxil.rs` mirror `ConsoleGlobalLoad` and
`LlvmIntrinsic`:

1. **`enum CalleeClass`:** add `ConsoleAlu(crate::dxil_console_alu::ConsoleAluKind)`.
2. **`classify_callee`:** check `crate::dxil_console_alu::console_alu_kind(name)`:
   - If `f.is_proto && f.blocks.is_empty()` -> `Ok(CalleeClass::ConsoleAlu(kind))`.
   - Else -> `Err(ShaderBridgeError::UnsupportedDxil("defined console intrinsic in DXIL"))`.
3. **`validate_function`:** handle `CalleeClass::ConsoleAlu(kind)` by calling
   `crate::dxil_console_alu::validate_console_alu_call(module, f, *res_id, *ty, *fnty, args, cidx, kind)?`.
   - Note: `emit_dxil_spirv`'s post-inlining check only rejects `CalleeClass::Helper(_)`, so
     `ConsoleAlu` passes directly to emission with zero inlining changes.
   - Note: `uses_global_mem` scan must NOT match `console_alu_kind`.
4. **`emit_dxil_spirv`:**
   - Pass `subgroup_lane_var: &mut subgroup_lane_var` into every `DxilOpCtx { ... }` construction.
   - Add `if let Some(kind) = crate::dxil_console_alu::console_alu_kind(cname)` before the
     `if !cname.starts_with("dx.op.")` bailout, calling `emit_console_alu(&mut ctx, kind, *res_id, *ty, args)?; continue;`.
   - `ensure_subgroup_lane_id` shares `subgroup_lane_var` with `DXOP_WAVE_GET_LANE_INDEX` so
     `BuiltIn SubgroupLocalInvocationId` is emitted at most once per module.
5. **`collect_dxil_ir_audit_with_desync`:**
   - External bodyless symbol inventory loop: skip when `console_alu_kind(name).is_some()`.
   - `match classify_callee(...)` arm `Ok(CalleeClass::ConsoleAlu(kind))`:
     - Skip if any arg is in `tainted_vals` (for signature checks); otherwise run
       `validate_console_alu_call(...)`, mapping errors to `DxilIntrinsicHit` + `DxilCallIssue`
       (`"varargs"` or `"bad_signature"`).
     - For `LaneSwizzleI32`, if `args[1]` is untainted, run `audit_console_alu_variant(kind, args, |a| get_const_u32(f, a))`:
       - Non-constant `pattern` -> `"dynamic_pattern"`
       - `pattern > 0xFFFF || (pattern & 0x8000) != 0` -> `"unsupported_swizzle_mode"`
       - Record in both `facts.unsupported_intrinsics` and `facts.call_issues` (keeping
         `DxilIrAuditFacts` schema and `dxil_scan.rs` completely unchanged).
     - *(Note: check `get_const_u32` on `i32` for `LaneSwizzle.i32` so negative constants like `-1`
       sign-extended to `u64` fail `> 0xFFFF` via the full `u64` value or `v as u32` = `0xFFFF_FFFF > 0xFFFF` —
       both exceed `0xFFFF` and cleanly fail closed!)*

---

## 5. Clean-room verification & test plan

### 5.1 Unit & SPIR-V validation tests (`crates/nyxia-d3d12/tests/dxil_console_alu_tests.rs`)

Hand-built synthetic LLVM 3.7 bitcode following `dxil_std_ops_tests.rs`:

- **SPIR-V validator gate:** run `spirv-val --target-env vulkan1.3` on every valid compiled
  module (skipping gracefully only when `spirv-val` is absent from `PATH`).
- **Global capability/type invariants** asserted on every module:
  - Zero `OpCapability Int64` (11), zero `OpTypeInt 64`
  - Zero `OpCapability Float16` (9), zero `OpTypeFloat 16`
- **Per-intrinsic structural tests (all 20):**
  - `V_CNDMASK_B32`: verify `OpSelect` operand order `(cond, src1_true, src0_false)`.
  - `BFI`: verify `OpNot` + `OpBitwiseAnd` x2 + `OpBitwiseOr`.
  - `Med3_F32` / `Max3_F32` / `Min3_F32`: verify `GLSL.std.450` `FMin`/`FMax` counts & types.
  - `Med3_U32` / `Max3_U32` / `Min3_U32`: verify `GLSL.std.450` `UMin`/`UMax` counts & types.
  - `V_ALIGNBYTE_B32`: verify `OpBitwiseAnd(3)` + `OpSelect` guard for `sel == 0` (no
    unguarded shift-by-32).
  - `V_PK_MAX_F16` / `V_PK_MIN_F16`: verify `UnpackHalf2x16` + `FMax`/`FMin` (`ty_v2f32`) +
    `PackHalf2x16` with zero `Float16`.
  - `S_BCNT1_U64`: verify two `OpCompositeExtract` (0 and 1) + two `OpBitCount` + `OpIAdd`.
  - `GetLaneID`: verify `CAP_GROUP_NON_UNIFORM` + `BuiltIn SubgroupLocalInvocationId`.
  - `ReadLane.i32`: verify `CAP_GROUP_NON_UNIFORM_SHUFFLE` + `OpGroupNonUniformShuffle`.
  - `MakeUniform.i32` / `MakeUniform.i64`: verify `CAP_GROUP_NON_UNIFORM_BALLOT` +
    `OpGroupNonUniformBroadcastFirst` (zero `Int64`).
  - `Ballot64`: verify `OpGroupNonUniformBallot` (`ty_v4u32`) + extracts `0`/`1` -> `ty_v2u32`.
  - `MBCNT64`: verify `OpUGreaterThanEqual(32)` + `OpBitwiseAnd(31)` + `OpBitCount` x2 + `OpIAdd`.
  - `WaveMin_U32`: verify `CAP_GROUP_NON_UNIFORM_ARITHMETIC` + `OpGroupNonUniformUMin`
    with `GROUP_OP_REDUCE = 0`.
  - `LaneSwizzle.i32`:
    - Pure XOR (`pattern = 0x041F`, `and=0x1F, or=0, xor=1`) -> emits
      `OpGroupNonUniformShuffleXor` (346).
    - General BitMode (`pattern = 0x005C`, `and=0x1C, or=2, xor=0`) -> emits
      `OpGroupNonUniformShuffle` (345) preserving `lane & 0x20`.
- **Single-builtin deduplication test:** combine `dx.op.waveGetLaneIndex` + `xbox.GetLaneID` +
  `xbox.LaneSwizzle.i32` (general BitMode) + `xbox.MBCNT64` in one shader; assert **exactly 1**
  `OpVariable` decorated with `BuiltIn SubgroupLocalInvocationId` (41) and valid
  `OpEntryPoint` interface list.
- **Offline audit sync (`DxilScanner`) tests:**
  - All 20 valid intrinsics in one module yield 0 `unsupported_intrinsics` and 0 `call_issues`.
  - Invalid calls report exact audit issue kinds: `"varargs"`, `"bad_signature"`,
    `"dynamic_pattern"`, `"unsupported_swizzle_mode"`.
- **Negative fail-closed matrix:**
  - Defined body on a console ALU intrinsic -> `UnsupportedDxil`.
  - Varargs signature -> `UnsupportedDxil`.
  - Void call (`res_id == usize::MAX`) -> `UnsupportedDxil`.
  - Wrong arity / arg type / return type (e.g., 4-arg `xbox.BFI`, `i32` instead of `i64` for
    `S_BCNT1_U64`/`MBCNT64`, `i32` instead of `i1` for `Ballot64`, `fnty` mismatch) ->
    `UnsupportedDxil`.
  - `xbox.LaneSwizzle.i32`: dynamic pattern, `0x8000` (QuadMode), `0xC001` (RotateMode),
    `0x1_0000` / `-1` (`> 0xFFFF`) -> `UnsupportedDxil`.

### 5.2 Live Vulkan 1.3 E2E test (`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`)

Add `#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]`
compute test dispatching a workgroup of 64 lanes `(64, 1, 1)` (exercising both Wave32 and Wave64
upper-half lanes cleanly, keying expectations on runtime `SubgroupSize`):

- Group A exact readback checks:
  - `V_CNDMASK_B32`: alternating `cond` verifies false-arm (`src0`) vs true-arm (`src1`).
  - `BFI`: contiguous and non-contiguous masks (e.g., `0x00FF_0F0F`).
  - `Med3_F32` / `Max3_F32` / `Min3_F32`: all 6 permutations + negative inputs.
  - `Med3_U32` / `Max3_U32` / `Min3_U32`: inputs including `0`, `0x7FFF_FFFF`, `0x8000_0000`,
    `0xFFFF_FFFF` (verifies unsigned comparison).
  - `V_ALIGNBYTE_B32`: byte selectors `0, 1, 2, 3, 4` (verifying `4` wraps to `0` and no shift UB).
  - `V_PK_MAX_F16` / `V_PK_MIN_F16`: packed pairs where lo half selects `a` and hi half selects
    `b` (including negative and subnormal values).
  - `S_BCNT1_U64`: `0 -> 0`, `u64::MAX -> 64`, mixed lo/hi pattern.
- Group B exact readback checks (with `validation_errors == 0`):
  - `GetLaneID`: equals `lane` in `0..SubgroupSize`.
  - `ReadLane.i32`: reading lane `0` and lane `1` yields exact source values.
  - `MakeUniform.i32` & `MakeUniform.i64`: every lane observes lane 0's `i32` / `uvec2` value.
  - `Ballot64`: odd-lane predicate yields exact 64-bit mask across `.x` (and `.y` when
    `SubgroupSize > 32`).
  - `MBCNT64`: `MBCNT64(u64::MAX) == lane`; `MBCNT64(Ballot64(cond))` equals prior matching
    lane count.
  - `WaveMin_U32`: matches minimum unsigned value across active lanes (including values
    `>= 0x8000_0000`).
  - `LaneSwizzle.i32`: XOR swap `pattern = 0x041F` swaps adjacent pairs `(2k, 2k+1)`; broadcast
    `pattern = 0x005C` (`and=0x1C, or=2, xor=0`) broadcasts lane `4k+2` within each quad while
    preserving Wave64 bit 5 (`lane & 0x20`).

---

## 6. Open signature checks for Author before coding

Because none of these 20 `xbox.*` symbols exist in this repository yet, the Author must verify
each canonical signature below against the actual target LLVM declarations (keeping strict
fail-closed rejection on any unverified variant):

1. `xbox.V_CNDMASK_B32`: confirm whether `src2` is `i1` or `i32` (and verify `src0` = false,
   `src1` = true).
2. `xbox.BFI`: confirm 3-arg mask form `(i32 mask, i32 insert, i32 base)` vs 4-arg
   `(i32 width, i32 offset, i32 insert, i32 base)`.
3. `xbox.S_BCNT1_U64` and `xbox.MBCNT64`: confirm single `i64` arg vs split `(i32 lo, i32 hi)`.
4. `xbox.Ballot64` and `xbox.MakeUniform.i64`: confirm `i64` vs `{ i32, i32 }` struct return
   (and `i64` arg for `MakeUniform.i64`).
5. `xbox.LaneSwizzle.i32`: confirm packed 16-bit `(i32 val, i32 pattern)` vs separate
   `(i32 val, i32 and_mask, i32 or_mask, i32 xor_mask)` args, and confirm `BITMASK_AND_SHIFT=0`,
   `OR_SHIFT=5`, `XOR_SHIFT=10` matches the bit encoding.
6. Confirm exact case/spelling of all 20 symbol names (e.g., `xbox.V_CNDMASK_B32`,
   `xbox.Med3_F32`, `xbox.LaneSwizzle.i32`, `xbox.WaveMin_U32`) and whether any overload
   suffixes occur.

---

## 7. Post-implementation note — verified LLVM signatures

All 20 `xbox.*` intrinsics carry a leading `i32` intrinsic opcode tag (`args[0]`). The
verified signatures implemented in `crates/nyxia-d3d12/src/dxil_console_alu.rs` are:

- `declare i32 @xbox.V_CNDMASK_B32(i32, { i32, i32 }, { i32, i32 })` — `(opcode, { mask_lo, mask_hi }, { src0_false, src1_true })`
- `declare i32 @xbox.BFI(i32, i32, i32, i32)` — `(opcode, mask, src1, src2)`
- `declare float @xbox.Min3_F32(i32, float, float, float)` / `Max3_F32` / `Med3_F32`
- `declare i32 @xbox.Min3_U32(i32, i32, i32, i32)` / `Max3_U32` / `Med3_U32`
- `declare i32 @xbox.V_ALIGNBYTE_B32(i32, i32, i32, i32)` — `(opcode, hi, lo, byte_sel)`
- `declare { half, half } @xbox.V_PK_MAX_F16(i32, { half, half }, { half, half })` / `V_PK_MIN_F16` — lowered elementwise on exact `f32` representations with zero `Float16` capability (and `CST_CODE_FLOAT` decodes `LlvmType::Half` literals via IEEE-754 binary16-to-binary32 conversion)
- `declare i32 @xbox.S_BCNT1_U64(i32, { i32, i32 })`
- `declare i32 @xbox.GetLaneID(i32)`
- `declare i32 @xbox.LaneSwizzle.i32(i32, i32, i32)` — `(opcode, value, pattern)`
- `declare i32 @xbox.ReadLane.i32(i32, i32, i32)` — `(opcode, value, lane_idx)` lowered via `OpGroupNonUniformShuffle` to support dynamic `lane_idx`
- `declare i32 @xbox.MakeUniform.i32(i32, i32)`
- `declare i64 @xbox.MakeUniform.i64(i32, i64)` — lowered via two scalar `u32` `OpGroupNonUniformBroadcastFirst` ops on `uvec2` lanes with zero `Int64` capability
- `declare { i32, i32 } @xbox.Ballot64(i32, i32)` — `(opcode, cond_i32)` testing `cond_i32 != 0`
- `declare i32 @xbox.MBCNT64(i32, { i32, i32 })`
- `declare i32 @xbox.WaveMin_U32(i32, i32)`

The ignored live Vulkan 1.3 compute E2E test is placed inside
`crates/nyxia-d3d12/tests/dxil_console_alu_tests.rs` (leaving `vk_bridge_e2e.rs` untouched),
and `validate_with_spirv_val` returns cleanly when `spirv-val` is absent from `PATH`.
