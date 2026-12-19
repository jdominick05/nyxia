# Offline DXIL Compatibility Scanner Plan (Issue #211)

## Scope & Ownership

This document specifies the design for an offline, read-only DXIL compatibility scanner that inventories DXBC shader containers across standalone files, recursive directories, and `.szvd` archives using bounded memory, runs a **non-short-circuiting** static IR + CFG + root-signature audit reusing `crates/nyxia-d3d12/src/dxil.rs`, optionally validates emitted SPIR-V 1.6 with `spirv-val --target-env vulkan1.3`, and emits a deterministic, privacy-safe JSON report (schema v1) plus a concise text summary.

### Exclusive files (Author touches only these)

- `designs/dxil-compat-scanner-plan.md` (this plan)
- `crates/nyxia-d3d12/src/dxil_scan.rs` (new; pure Rust, zero new crate dependencies — no `serde`)
- `crates/nyxia-d3d12/src/dxil.rs` (minimal additive `pub(crate)` hooks + opt-in non-short-circuiting audit mode; strict fail-closed runtime semantics of `parse_dxil_program_header`, `parse_dxil_bitcode`, and `compile_dxil_to_spirv*` remain 100% unchanged)
- `crates/nyxia-d3d12/src/lib.rs` (add `pub mod dxil_scan;`)
- `crates/nyxia-d3d12/tests/dxil_scan_tests.rs` (new; clean-room synthetic tests)
- `crates/nyxia-app/src/dxil_scan_cli.rs` (new; filesystem/`.szvd` streaming adapter, optional `spirv-val` runner, `serde` schema v1 JSON writer, text report renderer, CLI unit/E2E tests)
- `crates/nyxia-app/src/main.rs` (wire `--scan-dxil`, `--spirv-val`, `--max-containers`, reuse `--json-report`, update mutual exclusion & validation)

### Non-goals & untouched files

- No edits to `Cargo.toml` files (`nyxia-d3d12` stays `serde`-free; JSON serialization lives in `nyxia-app/src/dxil_scan_cli.rs`).
- No edits to `trace.rs`, `shader.rs`, `device.rs`, `cmdlist.rs`, `queue.rs`, `dxgi.rs`, `boot_summary.rs`, `boot_cli.rs`, or `nyxia-hle/*` (owned by parallel tracks).
- No title data, host file paths, raw bytecode sizes, raw offsets, raw addresses, or external repo references in code, tests, logs, or JSON reports.

---

## 1. Minimal `pub(crate)` Hooks & Non-Short-Circuiting Audit Mode in `dxil.rs`

### 1.1 Preservation of Strict Runtime Semantics

The existing public/runtime entry points remain strictly fail-closed and behaviorally identical:
- `pub fn parse_dxil_program_header(dxil_bytes: &[u8]) -> Result<(DxilProgramHeader, &[u8]), ShaderBridgeError>`
- `pub fn parse_dxil_bitcode(header: DxilProgramHeader, bitcode: &[u8]) -> Result<DxilModule, ShaderBridgeError>`
- `pub fn compile_dxil_to_spirv(...)`
- `pub(crate) fn compile_dxil_to_spirv_with_container(...)`

`parse_dxil_program_header` becomes a thin wrapper over `parse_dxil_program_header_raw` that rejects `raw.stage.is_none()` with the exact existing `ShaderBridgeError::UnsupportedDxil("unsupported DXIL shader kind")`. `parse_dxil_bitcode` becomes a thin wrapper calling `parse_dxil_bitcode_inner(header, bitcode, None)`.

### 1.2 Additive `pub(crate)` Types and Functions in `dxil.rs`

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DxilRawHeader {
    pub(crate) kind: u16,
    pub(crate) stage: Option<ShaderStage>, // Some for Pixel(0), Vertex(1), Compute(5)
    pub(crate) major: u8,
    pub(crate) minor: u8,
    pub(crate) size_in_uint32: u32,
    pub(crate) dxil_magic: u32,
    pub(crate) dxil_version: u32,
    pub(crate) bitcode_offset: u32,
    pub(crate) bitcode_size: u32,
}

impl DxilRawHeader {
    /// Returns a `DxilProgramHeader` using `stage.unwrap_or(ShaderStage::Compute)`
    /// solely so the bitcode parser can inspect unsupported shader kinds (GS/HS/DS/MS/AS/Lib).
    pub(crate) fn header_for_audit(self) -> DxilProgramHeader { ... }
}

pub(crate) fn parse_dxil_program_header_raw(
    dxil_bytes: &[u8],
) -> Result<(DxilRawHeader, &[u8]), ShaderBridgeError>;

/// Typed diagnostic emitted during non-short-circuiting bitcode parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DxilAuditIssue {
    UnsupportedModuleRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedConstRecord {
        code: u64,
        reason: &'static str,
    },
    UnsupportedFuncRecord {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
        may_desync_values: bool,
    },
    UnsupportedAlloca {
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
    UnsupportedTerminator {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
    UnsupportedAggregateOp {
        code: u64,
        reason: &'static str,
        function_index: usize,
        function_name: Option<String>,
        block_index: usize,
    },
}

/// Non-short-circuiting parser entry point for the offline scanner.
/// Structural framing errors (`ShaderBridgeError::Malformed`) still fail closed;
/// feature/record `UnsupportedDxil` errors are collected into the returned `Vec`.
pub(crate) fn parse_dxil_bitcode_for_audit(
    header: DxilProgramHeader,
    bitcode: &[u8],
) -> Result<(DxilModule, Vec<DxilAuditIssue>), ShaderBridgeError>;

/// Returns true if `opcode` is handled by `emit_dxil_spirv`'s `DXOP_*` match.
pub(crate) fn is_supported_dxop(opcode: u32) -> bool;

/// Complete static audit results collected directly from `DxilModule` without
/// exposing private IR structs (`LlvmType`, `LlvmInst`, `LlvmFunction`, `DxilCfg`).
#[derive(Clone, Debug, Default)]
pub(crate) struct DxilIrAuditFacts {
    pub(crate) uses_resource_heap: bool,
    pub(crate) uses_sampler_heap: bool,
    pub(crate) declared_external_symbols: Vec<String>,
    pub(crate) unsupported_dxops: Vec<DxilOpcodeHit>,
    pub(crate) unsupported_dxop_variants: Vec<DxilVariantHit>,
    pub(crate) unsupported_intrinsics: Vec<DxilIntrinsicHit>,
    pub(crate) unsupported_insts: Vec<DxilInstIssue>,
    pub(crate) call_issues: Vec<DxilCallIssue>,
    pub(crate) cfg_failures: Vec<DxilCfgIssue>,
    pub(crate) module_issues: Vec<&'static str>,
    pub(crate) reachable_functions: usize,
    pub(crate) total_defined_functions: usize,
}

pub(crate) fn collect_dxil_ir_audit(module: &DxilModule) -> DxilIrAuditFacts;
```

### 1.3 Minimal Private IR Adjustment for Audit Continuity

Add one enum and two tiny `LlvmInst` variants (never constructed when `audit.is_none()`):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuditTermKind {
    IndirectBr,
    Invoke,
    Resume,
}

// Added to LlvmInst:
AuditPlaceholder { res_id: Option<usize> },
UnsupportedTerminator(AuditTermKind),
```

Update the exhaustive `match` arms on `LlvmInst` in `instruction_result_id`, `substitute_value_in_inst`, `inline_entry_calls`, `DxilCfg::analyze`, and `emit_dxil_spirv` (rejecting them defensively with `UnsupportedDxil` if ever encountered in strict compilation).

### 1.4 Value-ID & Basic-Block Alignment Rules in `parse_dxil_bitcode_inner`

When `audit: Some(&mut issues)` is active, dropping an unsupported record silently would corrupt subsequent relative value references (`decode_rel`) and block indices (used by `PHI`). The audit parser preserves both:

| Bitcode record | Action in strict mode (`audit = None`) | Action in audit mode (`audit = Some`) | Advances `func_next_val`? | Advances `cur_bb`? |
|---|---|---|---|---|
| `MODULE_CODE_PURGEVALS (10)` | `Err(UnsupportedDxil)` | Push `UnsupportedModuleRecord` | n/a | n/a |
| `CST_CODE_WIDE_INTEGER (5)` (multi-word or width > 64) | `Err(UnsupportedDxil)` | Push `UnsupportedConstRecord`, insert `LlvmConst::Undef(cur_const_ty)` | Yes (const ID) | n/a |
| `FUNC_CODE_INST_EXTRACTVAL (26)` / `INSERTVAL (27)` (vector agg or depth > `MAX_AGGREGATE_DEPTH`) | `Err(UnsupportedDxil)` | Push `UnsupportedAggregateOp`, push `AuditPlaceholder { res_id: Some(id) }` | Yes (`val_types.push(agg_ty_or_0)`) | No |
| `FUNC_CODE_INST_ALLOCA (19)` (unsupported flags/count/type) | `Err(UnsupportedDxil)` | Push `UnsupportedAlloca`, push `AuditPlaceholder { res_id: Some(id) }` | Yes (`val_types.push(ptr_or_0)`) | No |
| `FUNC_CODE_INST_GEP_OLD (4)`, `INBOUNDS_GEP_OLD (30)`, `SELECT (5)`, `EXTRACTELT (6)`, `INSERTELT (7)`, `SHUFFLEVEC (8)`, `CMP (9)`, `VAARG (23)`, `CMPXCHG_OLD (37)`, `ATOMICRMW (38)`, `LOADATOMIC (41)`, `CMPXCHG (46)`, `LANDINGPAD_OLD (40)`, `LANDINGPAD (47)` | `Err(UnsupportedDxil)` | Push `UnsupportedFuncRecord { may_desync_values: false, .. }`, push `AuditPlaceholder { res_id: Some(id) }` | Yes (`val_types.push(0)`) | No |
| `FUNC_CODE_INST_FENCE (36)`, `STOREATOMIC_OLD (42)`, `STOREATOMIC (45)` | `Err(UnsupportedDxil)` | Push `UnsupportedFuncRecord { may_desync_values: false, .. }`, no placeholder | No | No |
| `FUNC_CODE_INST_SWITCH (12)` | Push `LlvmInst::UnsupportedSwitch` (terminator) | Same (reported later in `collect_dxil_ir_audit` per block, so multiple switches are all captured) | No | Yes |
| `FUNC_CODE_INST_INDIRECTBR (31)` | `Err(UnsupportedDxil)` | Push `UnsupportedTerminator { code: 31, .. }`, push `LlvmInst::UnsupportedTerminator(IndirectBr)` | No | Yes |
| `FUNC_CODE_INST_RESUME (39)` | `Err(UnsupportedDxil)` | Push `UnsupportedTerminator { code: 39, .. }`, push `LlvmInst::UnsupportedTerminator(Resume)` | No | Yes |
| `FUNC_CODE_INST_INVOKE (13)` | `Err(UnsupportedDxil)` | Best-effort decode `ccinfo`/`fnty`/callee return type to determine `is_void`; push `UnsupportedTerminator { code: 13, .. }`, push `UnsupportedTerminator(Invoke)` (and advance `func_next_val` if non-void) | Best-effort (if non-void) | Yes |
| Unknown `FUNC_CODE_*` | `Err(UnsupportedDxil)` | Push `UnsupportedFuncRecord { code, may_desync_values: true, .. }` | Unknown (flagged `may_desync_values`) | No |

Additionally, in audit mode, if `func.blocks.is_empty()` for a non-proto function (possible if parsing skipped corrupt content), fail closed with `Malformed`; otherwise continue scanning every remaining function block. In `parse_dxil_bitcode_inner`, track `tainted_vals` implicitly by checking `ty == 0` cautiously when validating calls/casts/binops so placeholder `val_types.push(0)` entries never cause spurious `Malformed` panics or false `mismatched_call_signature` errors if a later instruction references the placeholder result (e.g., flag only real mismatches when neither type is tainted, or record `value_tainted`).

> **Non-short-circuiting guarantee**: A single DXIL module containing an unsupported `shufflevector` (`FUNC_CODE_INST_SHUFFLEVEC`), an unsupported `dx.op.*` opcode, an unsupported bodyless external/Xbox intrinsic, an unsupported `alloca`, a `switch` terminator, and an `indirectbr` terminator reports **every single defect** in one pass.

---

## 2. Supported `DXOP_*` Table Check & Clean-Room Canonical Name Map

### 2.1 Exact Supported `DXOP_*` Set (51 constants in `dxil.rs:118-168`)

`pub(crate) fn is_supported_dxop(opcode: u32) -> bool` is generated directly alongside the `DXOP_*` constants in `dxil.rs` so it can never drift:

| ID | Constant | Canonical Name | Notes / Sub-constraints checked in `collect_dxil_ir_audit` |
|---:|---|---|---|
| 4 | `DXOP_LOAD_INPUT` | `loadInput` | Rejects `i64` result (`reject_u64_dxop`) |
| 5 | `DXOP_STORE_OUTPUT` | `storeOutput` | Rejects `i64` value |
| 6 | `DXOP_FABS` | `fAbs` | Rejects `i64` arg |
| 7 | `DXOP_SATURATE` | `saturate` | Rejects `i64` arg |
| 12 | `DXOP_COS` | `cos` | Rejects `i64` arg |
| 13 | `DXOP_SIN` | `sin` | Rejects `i64` arg |
| 21 | `DXOP_EXP` | `exp` | Rejects `i64` arg |
| 22 | `DXOP_FRC` | `frc` | Rejects `i64` arg |
| 23 | `DXOP_LOG` | `log` | Rejects `i64` arg |
| 24 | `DXOP_SQRT` | `sqrt` | Rejects `i64` arg |
| 25 | `DXOP_RSQRT` | `rsqrt` | Rejects `i64` arg |
| 27 | `DXOP_FLOOR` | `floor` | Rejects `i64` arg |
| 28 | `DXOP_CEIL` | `ceil` | Rejects `i64` arg |
| 35 | `DXOP_FMAX` | `fMax` | Rejects `i64` args |
| 36 | `DXOP_FMIN` | `fMin` | Rejects `i64` args |
| 37 | `DXOP_IMAX` | `iMax` | Rejects `i64` args |
| 38 | `DXOP_IMIN` | `iMin` | Rejects `i64` args |
| 39 | `DXOP_UMAX` | `uMax` | Rejects `i64` args |
| 40 | `DXOP_UMIN` | `uMin` | Rejects `i64` args |
| 46 | `DXOP_FMAD` | `fMad` | Rejects `i64` args |
| 54 | `DXOP_DOT2` | `dot2` | Rejects `i64` args |
| 55 | `DXOP_DOT3` | `dot3` | Rejects `i64` args |
| 56 | `DXOP_DOT4` | `dot4` | Rejects `i64` args |
| 57 | `DXOP_CREATE_HANDLE` | `createHandle` | — |
| 59 | `DXOP_CBUFFER_LOAD_LEGACY` | `cbufferLoadLegacy` | Under root constants, only `.f32`/`.i32`/`.u32`/`.i64` (2x`i64` struct) |
| 60 | `DXOP_SAMPLE` | `sample` | Rejects `i64` coords |
| 62 | `DXOP_SAMPLE_LEVEL` | `sampleLevel` | Rejects `i64` coords/LOD |
| 66 | `DXOP_TEXTURE_LOAD` | `textureLoad` | Rejects `i64` coords |
| 67 | `DXOP_TEXTURE_STORE` | `textureStore` | Rejects `i64` coords/values |
| 68 | `DXOP_BUFFER_LOAD` | `bufferLoad` | Rejects `.i64`/`.f64`/`.i16`/`.f16`; requires known element stride |
| 69 | `DXOP_BUFFER_STORE` | `bufferStore` | Requires known element stride; rejects `i64` args |
| 78 | `DXOP_ATOMIC_BIN_OP` | `atomicBinOp` | Only `bin_op` `0..=8` (IAdd, And, Or, Xor, IMin, IMax, UMin, UMax, Exchange) |
| 79 | `DXOP_ATOMIC_COMPARE_EXCHANGE` | `atomicCompareExchange` | Rejects `i64` args |
| 80 | `DXOP_BARRIER` | `barrier` | — |
| 93 | `DXOP_THREAD_ID` | `threadId` | — |
| 94 | `DXOP_GROUP_ID` | `groupId` | — |
| 95 | `DXOP_THREAD_ID_IN_GROUP` | `threadIdInGroup` | — |
| 111 | `DXOP_WAVE_GET_LANE_INDEX` | `waveGetLaneIndex` | — |
| 112 | `DXOP_WAVE_GET_LANE_COUNT` | `waveGetLaneCount` | — |
| 113 | `DXOP_WAVE_ACTIVE_ANY_TRUE` | `waveActiveAnyTrue` | Rejects `i64` cond |
| 114 | `DXOP_WAVE_ACTIVE_ALL_TRUE` | `waveActiveAllTrue` | Rejects `i64` cond |
| 117 | `DXOP_WAVE_READ_LANE_AT` | `waveReadLaneAt` | Rejects `i64` value/lane/result |
| 118 | `DXOP_WAVE_READ_LANE_FIRST` | `waveReadLaneFirst` | Rejects `i64` value/result |
| 119 | `DXOP_WAVE_ACTIVE_OP` | `waveActiveOp` | Only `op_kind` `0..=3` (Sum, Product, Min, Max); rejects `i64` |
| 120 | `DXOP_WAVE_ACTIVE_BIT` | `waveActiveBit` | Only `op_kind` `0..=2` (And, Or, Xor); rejects `i64` |
| 139 | `DXOP_RAW_BUFFER_LOAD` | `rawBufferLoad` | Only `.f32`/`.i32`/`.u32`/`.i64`; `.i64` requires `mask <= 0xF` and alignment 0 or power-of-two `>= 4` |
| 140 | `DXOP_RAW_BUFFER_STORE` | `rawBufferStore` | Rejects `.i64`/`.f64`/`.i16`/`.f16` |
| 160 | `DXOP_CREATE_HANDLE_FOR_LIB` | `createHandleForLib` | Requires previously resolved handle (not linked library global) |
| 216 | `DXOP_ANNOTATE_HANDLE` | `annotateHandle` | — |
| 217 | `DXOP_CREATE_HANDLE_FROM_BINDING` | `createHandleFromBinding` | Rejects dynamic (non-constant) index |
| 218 | `DXOP_CREATE_HANDLE_FROM_HEAP` | `createHandleFromHeap` | Marks `uses_resource_heap` (`is_sampler == 0`) or `uses_sampler_heap` (`is_sampler != 0`) |

### 2.2 Clean-Room Canonical DXIL Op Name Map

In `crates/nyxia-d3d12/src/dxil_scan.rs`, add `pub fn dxil_op_name(opcode: u32) -> &'static str` covering:
- All 51 supported opcodes above (verified by a unit test asserting no supported `DXOP_*` maps to `"unknown"`).
- Common unsupported opcodes from the public DXIL specification (e.g., `loadOutputControlPoint`, `storePatchConstant`, `domainLocation`, `emitStream`, `cutStream`, `derivCoarseX`/`Y`, `derivFineX`/`Y`, `discard`, `sampleBias`, `sampleGrad`, `sampleCmp`, `sampleCmpLevelZero`, `getDimensions`, `textureGather`, `calculateLOD`, `quadOp`, `quadReadLaneAt`, `waveIsFirstLane`, `waveActiveBallot`, `wavePrefixOp`, `waveMultiPrefixOp`, `waveMatch`, `traceRay`, `reportHit`, `callShader`, `rayQueryTraceRayInline`, `rayQueryProceed`, `setMeshOutputCounts`, `dispatchMesh`, `getMeshPayload`, `atomicBinOp` sub-ops, `fb` / `bfi` / `bfe` / `firstbitLo` / `firstbitHi` / `firstbitSHi` / `countbits` / `reversebits`, `isNaN`, `isInf`, `isFinite`, `isNormal`, `atan`/`tan`/`acos`/`asin`/`hc`/`sinh`/`cosh`/`tanh`, `roundNe`/`roundNi`/`roundPi`/`roundZ`, `dp2`/`dp3`/`dp4`/`dot4AddPacked`, `flattenedThreadIdInGroup`, `coverage`, `sampleIndex`, `isFrontFace`, `primitiveID`, `viewID`, `evalSnapped`/`evalSampleIndex`/`evalCentroid`, `barrierByMemoryType`, `barrierByMemoryHandle`, `barrierByNodeRecordHandle`).
- Fallback: `"unknown"` — reports always format both numeric ID and name, e.g., `dx.op.unknown (999)` or `dx.op.derivCoarseX (83)`.

Note: if a `dx.op.*` function is declared and called with a non-constant opcode argument (`args[0]` is not an integer literal), report `DxopMissingOrDynamicOpcode` under `unsupported_dxops` (with callee symbol name if present).

---

## 3. Exact Detection Rules for All Categories

Every category below is collected independently without early exit:

### 3.1 Unsupported LLVM Bitcode Records & IR Operations (`BlockerCategory::LlvmRecord`)
- Parse-time issues from `parse_dxil_bitcode_for_audit`:
  - Every `FUNC_CODE_INST_*` listed in Section 1.4 (`GEP_OLD`, `INBOUNDS_GEP_OLD`, `SELECT`, `EXTRACTELT`, `INSERTELT`, `SHUFFLEVEC`, `CMP`, `VAARG`, `FENCE`, `CMPXCHG_OLD`, `ATOMICRMW`, `LOADATOMIC`, `STOREATOMIC_OLD`, `STOREATOMIC`, `CMPXCHG`, `RESUME`, `LANDINGPAD_OLD`, `LANDINGPAD`, unknown `FUNC_CODE_*`).
  - `MODULE_CODE_PURGEVALS (10)`.
  - `CST_CODE_WIDE_INTEGER (5)` (multi-word or width > 64).
  - `FUNC_CODE_INST_ALLOCA (19)` unsupported flags (`ALLOCA_INALLOCA_BIT`, `ALLOCA_RESERVED_BIT7`, or bits above `0xFF`), dynamic/non-unit count, or element type outside `{f32, i32, [1..=1024 x (f32|i32)]}`.
  - `EXTRACTVAL` / `INSERTVAL` on vectors or exceeding `MAX_AGGREGATE_DEPTH (64)`.
- IR-level instruction checks in `collect_dxil_ir_audit` (matching `emit_dxil_spirv` rules across **all** defined functions):
  - `BINOP`: non-scalar operands; `i64` opcodes outside `{0, 1, 7, 8, 9, 10, 11, 12}` or mixed `i64`/non-`i64`; float opcodes outside `{0, 1, 2, 4, 6}`; int32 opcodes outside `0..=12`.
  - `CAST`: non-scalar; `ptrtoint (9)` on pointer/global; `inttoptr (10)`; `addrspacecast (12)`; pointer `bitcast (11)` outside supported 32-bit scalar/same-length array rules; `i64` casts outside the 7 explicit arms in `dxil.rs`; opcode outside `0..=8, 11`.
  - `CMP2`: non-scalar; mixed `i64`/non-`i64`; `i64` pred outside `32..=41`; non-`i64` pred outside `1..=6, 9..=14, 32..=41`.
  - `VSELECT`: non-scalar condition/operands.
  - `PHI`: non-scalar type.
  - `INSERTVAL`: handle/ptr element value.
  - `GEP`: non-2-index on array/global, non-zero base index, or unsupported GEP on scalar pointer (anything other than 1-index `[0]`), or non-`i32`/`u32` index type.
  - `LOAD`: aggregate load from alloca; `i64` load; non-`f32`/`i32` pointer load; non-`f32` load from private global array; load from non-TGSM/non-private/non-alloca pointer.
  - `STORE`: aggregate store to alloca; store to read-only private global; `i64` store; non-`f32`/`i32` pointer store; store to non-TGSM global (`addrspace != 3`).
  - Constant materialization: direct use of `CST_CODE_DATA (22)` or `CST_CODE_CE_GEP` outside supported pointer resolution.

### 3.2 Unsupported `dx.op.*` Opcodes & Variants (`BlockerCategory::DxilOp`)
- Any `dx.op.*` call where `!is_supported_dxop(opcode)` -> record `(opcode, dxil_op_name(opcode))`.
- Any `dx.op.*` call missing a constant opcode operand -> record `dynamic_or_missing_opcode`.
- Sub-opcode/variant/type rejections matching `emit_dxil_spirv` (see table in Section 2.1):
  - `waveActiveOp` with `op_kind > 3`
  - `waveActiveBit` with `op_kind > 2`
  - `atomicBinOp` with `bin_op > 8`
  - `rawBufferLoad` with suffix outside `.f32`/`.i32`/`.u32`/`.i64` or invalid `.i64` mask/alignment
  - `bufferLoad` with suffix `.i64`/`.f64`/`.i16`/`.f16` or missing stride
  - `rawBufferStore` with suffix `.i64`/`.f64`/`.i16`/`.f16`
  - `bufferStore` with missing stride
  - `cbufferLoadLegacy` under root constants with suffix outside `.f32`/`.i32`/`.u32`/`.i64`
  - `createHandleFromBinding` with non-constant index
  - `createHandleForLib` referencing an unmapped/library resource
  - `i64` scalar operands/results on `dx.op.*` calls outside `.i64` buffer/cbuffer paths

### 3.3 Unsupported Bodyless / External / Console Intrinsics & Calls (`BlockerCategory::IntrinsicOrCall`)
Reuse `classify_callee`, `validate_console_global_store_call`, `validate_console_global_load_call`, `validate_helper_call`, and `llvm_function_type` directly inside `collect_dxil_ir_audit`:
- Record every **declared external (bodyless) symbol** (`f.is_proto && f.blocks.is_empty()`) that is NOT a `dx.op.*` and NOT one of the 6 supported console intrinsics (`xbox.global_store_dword_with_cache`, `xbox.global_store_dwordx4_with_cache`, `xbox.global_load_dword_with_cache`, `xbox.global_load_dwordx2_with_cache`, `xbox.global_load_dwordx3_with_cache`, `xbox.global_load_dwordx4_with_cache`), preserving exact declared symbol name (e.g. `xbox.*`, `llvm.*`, vendor/external names).
- Record every **call site** to:
  - Unknown bodyless/external function (reports exact symbol name, or `<unnamed>` if absent from `VALUE_SYMTAB`)
  - Defined `dx.op.*` function (has a body)
  - Defined console intrinsic (has a body)
  - Supported console intrinsic with invalid/mismatched/varargs signature
  - Aliased function call (`module.aliases.contains_key(&callee)`)
  - Indirect / non-function call (`callee` is a local value, global const/var, or non-function value)
  - Varargs function or call
  - Helper call with mismatched signature or unsupported parameter/return type (`!callable_type_supported`)
  - Non-void or parameterized entry function
  - Recursive/cyclic call graph (iterative DFS across reachable functions) or inline expansion limit exceeded (`MAX_INLINED_INSTRUCTIONS` / `MAX_INLINED_BLOCKS`)

### 3.4 Unsupported Shader Kinds & Shader Models (`BlockerCategory::ShaderKind`)
From `parse_dxil_program_header_raw`:
- Record `(kind, kind_name, major, minor)` for every DXIL container.
- Supported kinds: `0` (`PS` / Pixel), `1` (`VS` / Vertex), `5` (`CS` / Compute).
- Unsupported kinds reported explicitly with SM `major.minor`:
  - `2` (`GS` / Geometry)
  - `3` (`HS` / Hull)
  - `4` (`DS` / Domain)
  - `6` (`Lib` / Library)
  - `7` (`RayGen`), `8` (`Intersection`), `9` (`AnyHit`), `10` (`ClosestHit`), `11` (`Miss`), `12` (`Callable`)
  - `13` (`MS` / Mesh)
  - `14` (`AS` / Amplification)
  - `15` (`Node`)
  - Any other -> `Unknown(<id>)`
- Even for unsupported kinds, continue parsing and auditing the LLVM bitcode via `raw.header_for_audit()` so blockers inside GS/HS/DS/MS/AS/Lib shaders are still inventoried!
- Non-DXIL DXBC containers (e.g., `SHEX`/`SHDR` SM4/5 or containers without a `DXIL`/`SHEX`/`SHDR` chunk) are classified under `container_kinds` (`dxil`, `dxbc_sm45`, `no_shader_chunk`) and are not falsely counted as DXIL errors.

### 3.5 Control-Flow Failures (`BlockerCategory::ControlFlow`)
Inside `collect_dxil_ir_audit`, iterate over **every defined function** (not just entry):
1. Scan every block's terminator independently and record **all** occurrences of:
   - `LlvmInst::UnsupportedSwitch` -> `switch_terminator`
   - `LlvmInst::UnsupportedTerminator(IndirectBr)` -> `indirectbr_terminator`
   - `LlvmInst::UnsupportedTerminator(Invoke)` -> `invoke_terminator`
   - `LlvmInst::UnsupportedTerminator(Resume)` -> `resume_terminator`
   - `Br`/`BrCond` with target `>= f.blocks.len()` -> `branch_target_oob`
2. If a function has no `switch`/`indirectbr`/`invoke`/`resume`/OOB-branch terminators that invalidate the successor graph, invoke `DxilCfg::analyze(&f.blocks)` and map any error directly:
   - `"irreducible control flow in DXIL"` -> `irreducible_cfg`
   - `"loop without structured exit in DXIL"` -> `loop_without_structured_exit`
   - `"branch without structured merge block in DXIL"` -> `branch_without_structured_merge`
   - Other -> `cfg_analyze_error`
3. If a function *does* have `switch`/`indirectbr`/`invoke`/`resume`, report every such terminator directly and skip `DxilCfg::analyze` on that function only (to avoid false-positive merge errors from missing switch/invoke edges), while still analyzing all other functions in the module.

### 3.6 Root-Signature Synthesis & Incompatibilities (`BlockerCategory::RootSignature`)
Build a clean-room fallback `NyrsRootSignature` in `dxil_scan.rs` from `module.resources: &[DxilResourceBinding]` + `facts.uses_resource_heap` + `facts.uses_sampler_heap`:
- Sort resources deterministically by `(class, space, register, range_id)`.
- Detect and report incompatibilities matching `emit_dxil_spirv` (`dxil.rs:5868-6005`, `6570-6635`):
  - `unbounded_or_oversized_range`: `r.count == 0 || r.count == u32::MAX || r.count > MAX_SYNTH_TABLE_COUNT` (`256`). Do **not** expand unbounded/huge counts into `NyrsRootSignature` (prevents OOM/hang in `emit_dxil_spirv`'s `for k in 0..r.count` loop).
  - `register_space_collision`: two bindings of class `0` (SRV), `1` (UAV), or `3` (Sampler) with overlapping `[register, register + count)` across different `space` values (`emit_dxil_spirv` keys `srv_sources`/`uav_sources`/`sampler_sources` solely by `register`, not `(register, space)`).
  - `overlapping_binding_range`: two bindings of the same class (and space for CBV) whose register ranges overlap.
  - `unknown_resource_class`: `class > 3`.
  - `root_block_exceeds_128b` (informational compatibility flag / separate counter, since Vulkan's guaranteed minimum `maxPushConstantsSize` is 128 bytes): compute exact push-constant byte size matching `dxil.rs`:
    - `Table` with 1 range: align to 8 bytes (`next_multiple_of(2)` dwords), +8 bytes.
    - `Cbv`/`Srv`/`Uav`/`ResourceHeap`/`SamplerHeap`: align to 16 bytes (`next_multiple_of(4)` dwords), +16 bytes.
    - Emit `RootParamMeta::Table` (1 range) for every valid bounded CBV/SRV/UAV/Sampler binding — note this satisfies `load_handle_desc_slot` (which requires `TableSlot` for textures/samplers) and uses half the push-constant budget of root descriptors (`8` vs `16` bytes), and handles buffer VAs via `load_buffer_base_va`.
  - Append `RootParamMeta::ResourceHeap` if `facts.uses_resource_heap`.
  - Append `RootParamMeta::SamplerHeap` if `facts.uses_sampler_heap`.
- Compilation attempt:
  - Only when `raw.stage.is_some()` AND `!root_sig_blocked_compile` (no `unbounded_or_oversized_range`), call `compile_dxil_to_spirv_with_container(&container, dxil_bytes, stage, Some(&synth_rs))`.
  - If compilation returns `Err(e)` while static audit found zero blockers, record a sanitized `BlockerCategory::EmitError` blocker with the static `ShaderBridgeError` variant/message so `compile_failed => !blockers.is_empty()` always holds.

### 3.7 Optional `--spirv-val` Validation (`BlockerCategory::SpirvVal`)
- When `--spirv-val` is requested and a unique DXIL shader compiles to SPIR-V words:
  - Probe `spirv-val --version` once per CLI invocation. If unavailable, set `spirv_val.requested = true, available = false`, increment `spirv_val.skipped` per compiled shader, and continue without failing the scan.
  - When available, pass emitted SPIR-V words via stdin to `spirv-val --target-env vulkan1.3 -` (no temp files, no host paths on command line).
  - Immediately drop the `Vec<u32>` buffer after validation so peak memory remains bounded.
  - Classify any non-zero exit into a sanitized canonical category (`invalid_spirv_id`, `structured_cfg`, `storage_class_or_layout`, `decoration`, `type_mismatch`, `capability_or_extension`, `other`) — never embed raw stderr lines that might echo unexpected tokens or paths.

---

## 4. Streaming DXBC Container Carver Design

### 4.1 Supported Inputs
1. **Standalone file**: any file path (no extension filter; scans raw bytes positionally).
2. **Recursive directory**: walk subdirectories recursively, skipping symlinks (loop/escape safety); sort entries by normalized relative path at each level for deterministic ordering.
3. **`.szvd` archive**: detected by `.szvd` extension (case-insensitive) or opening via `SzvdReader::open(path)`; walk recursively using `TitleVfs::read_dir` (sorted by `entry.name`), open each `VfsNodeKind::File` via `TitleVfs::open`, and stream using `TitleVfs::read_at`.

All three share one core streaming carver in `nyxia-d3d12/src/dxil_scan.rs`:

```rust
pub trait PositionalRead {
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<usize>;
}
```
- `nyxia-d3d12` implements `PositionalRead` for `&[u8]` and `std::fs::File` (using `FileExt::seek_read` on Windows / `FileExt::read_at` on Unix, mirroring `nyxia-vfs/src/vfs.rs:pread_some`).
- `nyxia-app/src/dxil_scan_cli.rs` implements `PositionalRead` for `(Arc<SzvdReader>, VfsFileHandle)` calling `TitleVfs::read_at`.

### 4.2 Bounded-Memory Chunking, Overlap Math & Caps

| Constant | Value | Rationale |
|---|---:|---|
| `SCAN_CHUNK_BYTES` | `4 * 1024 * 1024` (4 MiB) | Amortizes positional I/O & Zstd frame reads with low RSS |
| `DXBC_HEADER_BYTES` | `32` bytes | `magic(4) + digest(16) + version(4) + total_size(4) + chunk_count(4)` |
| `SCAN_OVERLAP_BYTES` | `31` bytes (`DXBC_HEADER_BYTES - 1`) | Guarantees any `"DXBC"` magic and its full 32-byte header straddling a chunk boundary appear contiguously in the next window |
| `MAX_DXBC_CONTAINER_BYTES` | `64 * 1024 * 1024` (64 MiB) | Hard cap rejecting absurd/corrupt `total_size` headers and bounding single-container buffer allocation |
| `MAX_DXBC_CHUNKS` | `1024` | Rejects corrupt `chunk_count` headers before table allocation/looping |

Window construction loop:
```
file_offset = 0
carry = Vec (len <= 31)
while file_offset < source_len && !limit_reached:
    read_len = min(SCAN_CHUNK_BYTES, source_len - file_offset)
    window = carry ++ chunk[..read_len]
    window_base = file_offset - carry.len()
    search_limit = window.len().saturating_sub(DXBC_HEADER_BYTES - 1) // keep trailing 31B for next window unless EOF
    if file_offset + read_len == source_len:
        search_limit = window.len() // at EOF, inspect every remaining offset >= 32B from end
    pos = 0
    while let Some(rel) = find_dxbc_magic(&window[pos..search_limit]):
        cand = pos + rel
        if cand + 32 > window.len(): break
        abs_off = window_base + cand
        if validate_dxbc_header_strict(&window[cand..cand+32], source_len - abs_off):
            read exact total_size into reusable container_buf (<= 64 MiB)
            if validate_dxbc_chunk_table_strict(&container_buf):
                process_container(&container_buf)
                advance abs cursor to abs_off + total_size:
                    if abs_off + total_size >= file_offset + read_len:
                        file_offset = abs_off + total_size
                        carry.clear()
                        continue outer loop
                    else:
                        pos = (abs_off + total_size - window_base) as usize
                        continue
        // Decoy magic or invalid chunk table: advance by exactly 1 byte!
        decoy_magic_hits += 1
        pos = cand + 1
    file_offset += read_len
    carry = trailing min(31, window.len()) bytes of window
```

### 4.3 Strict Header & Chunk-Table Validation

`parse_dxbc_container` in `dxbc.rs` checks `total_size <= bytes.len()` and `payload_end <= bytes.len()`, which is too permissive for carving from arbitrary binary streams. The carver additionally enforces before accepting a container:
1. Header (`32` bytes):
   - `bytes[0..4] == *b"DXBC"`
   - `total_size >= 32 && total_size <= MAX_DXBC_CONTAINER_BYTES`
   - `abs_off.checked_add(total_size) <= Some(source_len)`
   - `chunk_count <= MAX_DXBC_CHUNKS`
   - `table_end = 32 + chunk_count * 4` (checked) `<= total_size`
2. Chunk table (inside `container_buf[..total_size]`):
   - For each `i in 0..chunk_count`:
     - `offset >= table_end && offset + 8 <= total_size`
     - `fourcc` bytes are printable ASCII (`0x20..=0x7E`)
     - `payload_end = offset + 8 + size` (checked) `<= total_size`
   - Then pass `&container_buf[..total_size]` into `dxbc::parse_dxbc_container`.
3. Any failure treats the hit as a decoy magic, increments `decoy_magic_hits`, and resumes scanning at `cand + 1`.

Peak steady-state memory: `~4 MiB` scan window + `<= 64 MiB` single reusable container buffer + dedup map keyed by `[u8; 32]` BLAKE3 digest.

### 4.4 BLAKE3 Deduplication & `--max-containers` Semantics

- Dedup key: `blake3::hash(&container_buf[..total_size])` (exact 32-byte digest of the validated DXBC container).
- Maintain `seen: HashMap<[u8; 32], CachedScanResult>` (or per-digest `occurrences: u64` + the list of blocker keys recorded on first sight — compact, no retained container bytes!).
- On **first sight** of digest `d`:
  - Run container classification, non-short-circuiting static audit, root-sig synthesis, optional compile, and optional `spirv-val`.
  - Increment `containers_total += 1`, `containers_unique += 1`.
  - For each blocker key `k` on this shader: increment `k.unique_shaders += 1` and `k.total_occurrences += 1`.
- On **duplicate** digest `d`:
  - Skip re-parsing/re-compiling/re-validating.
  - Increment `containers_total += 1`, `duplicates_skipped += 1`.
  - For each blocker key `k` cached for `d`: increment `k.total_occurrences += 1` (do **not** increment `unique_shaders`).
- `--max-containers N`:
  - Must be `>= 1` (0 rejected in `validate_cli`).
  - Caps **`containers_total`** (total validated containers processed, including duplicates) so wall-clock time stays strictly bounded on giant archives regardless of duplicate ratio.
  - Once `containers_total >= N`, stop immediately and set `truncated = true`, `max_containers = Some(N)`.

---

## 5. `DxilScanSummary` JSON Schema v1 & Text Report

### 5.1 Privacy & Determinism Rules

- `schema_version: 1` (`DXIL_SCAN_SCHEMA_VERSION = 1`).
- **Strictly privacy-safe**: NO host paths, NO filenames, NO internal VFS paths, NO raw bytecode sizes, NO raw byte offsets, NO raw addresses, NO title names, NO raw `spirv-val` stderr strings. Unique shaders are identified solely by lowercase 64-char BLAKE3 hex digest.
- **Deterministic serialization**: every list is explicitly sorted with full tie-breaking before serialization (never relying on `HashMap` iteration order).
- All JSON maps use `BTreeMap` or sorted `Vec` entries.

### 5.2 JSON Schema v1 (`DxilScanSummaryJson`)

```json
{
  "schema_version": 1,
  "truncated": false,
  "max_containers": null,
  "files_scanned": 0,
  "files_failed_io": 0,
  "decoy_magic_hits": 0,
  "containers_total": 0,
  "containers_unique": 0,
  "duplicates_skipped": 0,
  "container_kinds": {
    "dxil": 0,
    "dxbc_sm45": 0,
    "no_shader_chunk": 0
  },
  "compile_outcomes": {
    "compiled_ok": 0,
    "compiled_failed": 0,
    "malformed_bitcode": 0,
    "skipped_unsupported_header": 0,
    "skipped_root_sig_blocked": 0,
    "skipped_non_dxil": 0
  },
  "compile_outcomes_unique": {
    "compiled_ok": 0,
    "compiled_failed": 0,
    "malformed_bitcode": 0,
    "skipped_unsupported_header": 0,
    "skipped_root_sig_blocked": 0,
    "skipped_non_dxil": 0
  },
  "spirv_val": {
    "requested": false,
    "available": false,
    "passed_unique": 0,
    "failed_unique": 0,
    "skipped_unique": 0,
    "failure_categories": []
  },
  "shader_models": [
    { "kind": "CS", "major": 6, "minor": 6, "supported": true, "unique": 0, "total": 0 }
  ],
  "unsupported_dxops": [
    { "opcode": 0, "name": "unknown", "unique": 0, "total": 0 }
  ],
  "unsupported_dxop_variants": [
    { "opcode": 0, "name": "unknown", "detail": "...", "unique": 0, "total": 0 }
  ],
  "unsupported_llvm_records": [
    { "record_code": 0, "name": "FUNC_CODE_INST_...", "unique": 0, "total": 0 }
  ],
  "unsupported_insts": [
    { "key": "...", "unique": 0, "total": 0 }
  ],
  "unsupported_intrinsics": [
    { "symbol": "...", "kind": "external_bodyless|aliased|indirect|bad_signature|defined_intrinsic|varargs|recursion|helper_sig", "unique": 0, "total": 0 }
  ],
  "cfg_failures": [
    { "reason": "switch_terminator|indirectbr_terminator|invoke_terminator|resume_terminator|branch_target_oob|irreducible_cfg|loop_without_structured_exit|branch_without_structured_merge", "unique": 0, "total": 0 }
  ],
  "root_sig_issues": [
    { "reason": "unbounded_or_oversized_range|register_space_collision|overlapping_binding_range|unknown_resource_class|root_block_exceeds_128b", "unique": 0, "total": 0 }
  ],
  "emit_errors": [
    { "reason": "...", "unique": 0, "total": 0 }
  ],
  "top_blockers": [
    { "category": "dxil_op|dxil_op_variant|llvm_record|llvm_inst|intrinsic_or_call|shader_kind|control_flow|root_signature|emit_error|spirv_val", "key": "...", "unique": 0, "total": 0 }
  ]
}
```

### 5.3 Deterministic Tie-Breaking Rules

- `shader_models`: `(kind ASC, major ASC, minor ASC)`
- `unsupported_dxops`: `(unique DESC, total DESC, opcode ASC)`
- `unsupported_dxop_variants`: `(unique DESC, total DESC, opcode ASC, detail ASC)`
- `unsupported_llvm_records`: `(unique DESC, total DESC, record_code ASC, name ASC)`
- `unsupported_insts`: `(unique DESC, total DESC, key ASC)`
- `unsupported_intrinsics`: `(unique DESC, total DESC, kind ASC, symbol ASC)`
- `cfg_failures`: `(unique DESC, total DESC, reason ASC)`
- `root_sig_issues`: `(unique DESC, total DESC, reason ASC)`
- `emit_errors`: `(unique DESC, total DESC, reason ASC)`
- `spirv_val.failure_categories`: `(unique DESC, total DESC, reason ASC)`
- `top_blockers` (all blocker entries merged across categories, capped to top 50 in JSON / top 15 in text): `(unique DESC, total DESC, category ASC, key ASC)`

### 5.4 Concise Human-Readable Text Report

Printed to stdout and flushed:
```text
[nyxia-dxil-scan] schema=1 containers_total=120 unique=42 duplicates=78 truncated=false
Files: scanned=3 io_errors=0 decoy_magics=5
Kinds: dxil=40 dxbc_sm45=2 no_shader_chunk=0 (unique)
Compile (unique): ok=25 failed=10 malformed=1 skipped_header=3 skipped_rootsig=1 skipped_non_dxil=2
Shader Models: CS 6.0 (12u/40t), PS 6.0 (10u/30t), VS 6.0 (15u/40t), MS 6.5* (3u/10t)
SPIR-V Val: skipped (pass --spirv-val to enable)
Top Blockers (unique/total):
  [dxil_op] dx.op.derivCoarseX (83): 6u / 18t
  [llvm_record] FUNC_CODE_INST_SHUFFLEVEC (8): 4u / 12t
  [control_flow] switch_terminator: 3u / 9t
  [intrinsic_or_call] external_bodyless:custom_vendor_op: 2u / 4t
```

Atomic JSON write: `dxil_scan_cli.rs` implements a small self-contained atomic writer (unique temp file in parent directory, write + `sync_all`, rename into place — no dependency on `boot_summary.rs`).

---

## 6. CLI Flag Parsing & Validation (`main.rs` & `dxil_scan_cli.rs`)

### 6.1 Flags added to `Cli` in `crates/nyxia-app/src/main.rs`

```rust
/// Offline DXIL compatibility scanner for a file, directory, or .szvd virtual disk.
#[arg(long = "scan-dxil", value_name = "PATH")]
scan_dxil: Option<PathBuf>,

/// Validate emitted SPIR-V 1.6 modules via `spirv-val --target-env vulkan1.3` during --scan-dxil.
#[arg(long = "spirv-val")]
spirv_val: bool,

/// Stop --scan-dxil after scanning at most N validated containers (including duplicates).
#[arg(long = "max-containers", value_name = "N")]
max_containers: Option<usize>,
```

Reuse the existing `--json-report <PATH>` flag (no new JSON path flag introduced).

### 6.2 `validate_cli` Rules

1. Add `u8::from(cli.scan_dxil.is_some())` to `modes` mutual-exclusion sum; update the bail message to include `--scan-dxil`.
2. Split the combined `if (cli.dump_dir.is_some() || cli.json_report.is_some()) && !cli.bench` guard into:
   - `if cli.dump_dir.is_some() && !cli.bench { bail!("--dump-dir requires --bench"); }`
   - `if cli.json_report.is_some() && !cli.bench && cli.scan_dxil.is_none() { bail!("--json-report requires --bench or --scan-dxil"); }`
3. If `cli.scan_dxil.is_some()` and `let Some(path) = &cli.json_report`, call existing `validate_output_file_path(path, "--json-report")?;`.
4. `if cli.spirv_val && cli.scan_dxil.is_none() { bail!("--spirv-val requires --scan-dxil"); }`
5. `if let Some(n) = cli.max_containers`:
   - `if cli.scan_dxil.is_none() { bail!("--max-containers requires --scan-dxil"); }`
   - `if n == 0 { bail!("--max-containers must be greater than 0"); }`
6. Ensure `--device`, `--validation`, `--dump-png`, `--entry`, `--stage`, `--timeout-ms`, `--trace-hle`, `--trace-d3d12`, `--verbose`, `--quiet`, `--probe-summary-json`, and `--dump-first-frame` continue to be rejected with `--scan-dxil`.

### 6.3 Dispatch in `main()`

```rust
if let Some(path) = cli.scan_dxil {
    return dxil_scan_cli::run_dxil_scan_cli(
        &path,
        cli.spirv_val,
        cli.max_containers,
        cli.json_report.as_deref(),
    );
}
```

---

## 7. Clean-Room Synthetic Test Plan

All synthetic LLVM 3.7 bitcode and DXBC containers are hand-encoded using the same clean-room `BitWriter` / `build_dxil_chunk` / `build_dxbc_container` helper pattern already in `crates/nyxia-d3d12/tests/dxil_tests.rs`. No external compilers, fixtures, or title data are used.

### 7.1 `crates/nyxia-d3d12/tests/dxil_scan_tests.rs`

1. **`dxop_name_map_covers_all_supported_opcodes`**:
   - Verifies every one of the 51 supported `DXOP_*` IDs satisfies `is_supported_dxop(id)` and maps to a non-`"unknown"` canonical name, and representative unsupported IDs map to `false` with readable names.
2. **`strict_parse_dxil_bitcode_remains_fail_closed`**:
   - Feeds synthetic bitcode with `FUNC_CODE_INST_SHUFFLEVEC (8)`, `FUNC_CODE_INST_INDIRECTBR (31)`, and `GS` header into strict `parse_dxil_program_header` / `parse_dxil_bitcode` and confirms `Err(ShaderBridgeError::UnsupportedDxil(_))` behavior is unchanged.
3. **`multi_defect_single_shader_reports_all_blockers_without_short_circuiting`**:
   - Single synthetic CS 6.0 DXIL containing ALL of:
     - unsupported LLVM record (`FUNC_CODE_INST_SHUFFLEVEC (8)`)
     - unsupported `alloca` (dynamic/non-unit count or `i64` elem)
     - unsupported `dx.op.*` opcode (e.g., `derivCoarseX (83)` or `rayQueryProceed (181)`)
     - unsupported bodyless external/Xbox intrinsic symbol (e.g., `xbox.unsupported_test_intrinsic`)
     - aliased call and indirect call
     - `FUNC_CODE_INST_SWITCH (12)` in block 0 and `FUNC_CODE_INST_INDIRECTBR (31)` in block 1
     - value-ID alignment check: place a valid `dx.op.*` call **after** a value-producing unsupported record (`SHUFFLEVEC`) and assert the scanner still resolves the call's callee symbol and opcode ID accurately!
   - Asserts every single category is populated from that single container.
4. **`unsupported_shader_kinds_report_kind_and_model_and_still_audit_bitcode`**:
   - Synthetic DXBC+DXIL containers for `GS` (2, SM 6.0), `HS` (3, SM 6.0), `DS` (4, SM 6.0), `Lib` (6, SM 6.3), `MS` (13, SM 6.5), `AS` (14, SM 6.5).
   - Confirms each reports exact `kind`, `major.minor`, `supported == false`, and still inventories an embedded unsupported `dx.op.*` inside its bitcode.
5. **`cfg_audit_reports_irreducible_and_multi_exit_and_multiple_functions`**:
   - Multi-function synthetic DXIL where function A has `switch`, function B has irreducible CFG, and function C has multi-exit loop — verifies all three are reported.
6. **`root_sig_synthesis_and_incompatibility_detection`**:
   - Valid CS 6.0 with CBV + SRV Texture2D + UAV Buffer + Sampler + `createHandleFromHeap` -> synthesizes clean `NyrsRootSignature` with `Table` entries + `ResourceHeap` + `SamplerHeap`, compiles cleanly to SPIR-V 1.6.
   - Unbounded resource range (`count == 0` and `count == u32::MAX`) -> flags `unbounded_or_oversized_range` and skips compile without hanging/OOM.
   - SRV/UAV/Sampler `register_space_collision` (`t0, space0` and `t0, space1`) -> flags `register_space_collision`.
   - Many bindings pushing root block over 128 bytes -> flags `root_block_exceeds_128b`.
7. **`dxil_valid_shader_compiles_cleanly_and_reports_zero_blockers`**:
   - Minimal valid CS 6.0 DXIL compiles via synthesized root sig with `compiled_ok == 1` and empty blocker lists.
8. **`carver_rejects_decoys_handles_chunk_boundary_straddle_and_deduplicates`**:
   - Constructs a synthetic byte stream spanning > `SCAN_CHUNK_BYTES` (4 MiB) containing:
     - decoy `"DXBC"` magic with garbage header
     - decoy `"DXBC"` magic with valid header size but out-of-bounds chunk offset
     - decoy `"DXBC"` followed 1 byte later by a real DXBC container (verifies `+1` advance)
     - real DXBC container whose `"DXBC"` magic straddles the 4 MiB chunk boundary (e.g., starts at `4 MiB - 2`)
     - real DXBC container whose 32-byte header straddles the 4 MiB chunk boundary (e.g., starts at `4 MiB - 20`)
     - exact duplicate copy of a valid DXBC container and a failing DXBC container
   - Asserts exact `containers_total`, `containers_unique`, `duplicates_skipped`, `decoy_magic_hits`, and that blocker `unique` counts each distinct shader once while `total` sums all occurrences.
9. **`carver_respects_max_containers_and_marks_truncated`**:
   - Stream with 5 valid containers scanned with `max_containers = Some(2)` -> `containers_total == 2`, `truncated == true`, `max_containers == Some(2)`.
10. **`carver_classifies_sm45_dxbc_and_no_shader_chunk_separately`**:
    - Ensures SM4/5 `SHEX` DXBC increments `dxbc_sm45` and empty/signature-only DXBC increments `no_shader_chunk` without counting as malformed DXIL.

### 7.2 `crates/nyxia-app/src/dxil_scan_cli.rs` & `main.rs` Tests

1. **CLI validation tests in `main.rs`**:
   - `--scan-dxil` mutually exclusive with `--smoke`, `--bench`, `--audit-imports`, `--dry-run-boot`, `--boot-probe`, etc.
   - `--spirv-val` rejected without `--scan-dxil`.
   - `--max-containers` rejected without `--scan-dxil` and rejected when `0`.
   - `--json-report` accepted with `--bench` and `--scan-dxil`, rejected with other modes, rejects directory/empty paths with `--scan-dxil`.
   - `--help` lists `--scan-dxil`, `--spirv-val`, `--max-containers`.
2. **E2E tests in `dxil_scan_cli.rs`**:
   - **Standalone file**: scans a temp `.bin` containing embedded DXBC+DXIL containers + decoys; verifies JSON output matches schema v1, contains zero host path substrings, and is byte-identical across two runs (determinism).
   - **Recursive directory**: scans nested subdirectories with multiple files and duplicate containers; verifies deterministic counts and privacy (no directory/file names in JSON).
   - **`.szvd` archive E2E**: packs synthetic files (including > 4 MiB boundary-straddling blob) with `SzvdWriter::pack_dir`, runs `run_dxil_scan_cli` on the `.szvd` with `--json-report`, parses JSON back, verifies `schema_version == 1`, exact unique/total counts, blockers, and zero host/archive paths in JSON.
   - **`--spirv-val` integration**: if `spirv-val` is on `PATH`, confirms valid synthetic CS 6.0 yields `available == true, passed_unique == 1, failed_unique == 0`; also unit-tests the unavailable path (`available == false`, scan still succeeds).
   - **Text report smoke test**: verifies concise stdout lines contain `[nyxia-dxil-scan] schema=1` and readable `dx.op.*` / `FUNC_CODE_INST_*` names.
