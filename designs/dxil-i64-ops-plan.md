# DXIL 64-bit Integer Arithmetic, Casts, and Comparisons over `uvec2` Plan (issue #191)

## 1. Context, provenance, and verified baseline

Base: `feat/191-dxil-i64-ops` (off `main`). This 0-CPU Planner inspected `AGENTS.md`,
`designs/dxil-global-stores-plan.md`, `crates/nyxia-d3d12/src/dxil.rs`,
`crates/nyxia-d3d12/src/dxbc.rs`, `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_calls_tests.rs`, and `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`.
No builds, tests, `cargo`/`rustc` runs, GPU tools, locks, commits, pushes, or edits outside this
plan file were performed.

Clean-room and privacy provenance: all design decisions derive strictly from public LLVM 3.7
bitcode format rules, public DXIL opcode/type contracts, public SPIR-V 1.6 arithmetic/logical/
comparison rules (`Vulkan 1.3` environment), and this repository's existing code and tests. No
external emulator, private runtime, or title code/data was consulted. All tests use hand-built
synthetic LLVM 3.7 bitcode only. This plan contains repo-relative paths only, with zero title
names, raw logs, addresses/RVAs, module names, machine paths, session IDs, or pinned live test
counts.

### 1.1 Goal (issue #191)

Issue #189 introduced pure-32-bit `uvec2` (`SpirvScalarTy::U64` -> `ty_v2u32`) support for
`dx.op.rawBufferLoad.i64`, `insertvalue`/`extractvalue`, `phi`/`select`, helper forwarding, and
console global-store intrinsics, while explicitly refusing `BinOp`, `Cast`, and `Cmp` on `i64`.
Issue #191 lowers reusable 64-bit integer arithmetic, casts, and comparisons over `uvec2` with:

- **ZERO `OpCapability Int64`** (11)
- **ZERO `OpTypeInt 64`**
- Full `spirv-val --target-env vulkan1.3` validity on all Gantry Vulkan 1.3 devices (regardless of
  optional `core.shader_int64` support)
- UB-free pure-32-bit shift lowering (every shift count strictly in `[0, 31]`)
- Explicit `UnsupportedDxil` refusal for unsupported 64-bit ops, casts, and predicates

### 1.2 Verified source baseline & audit findings

Auditing `crates/nyxia-d3d12/src/dxil.rs` and `crates/nyxia-d3d12/src/dxbc.rs` surfaced five
concrete findings that must be addressed in this slice:

1. **64-bit bitcode constants & latent bugs:**
   - `BitReader::read_vbr` (`dxil.rs:510-537`) is already widened to 14 chunks with bit-64 overflow
     checking (`shift >= 64` or `(payload >> (64 - shift)) != 0` ->
     `Malformed("VBR integer too wide")`).
   - **Latent bug — `decode_sign_rotated(1)` (`dxil.rs:568-574`):** Currently computes
     `-((v >> 1) as i64)` for odd `v`, so `v == 1` silently decodes to `0` instead of `i64::MIN`
     (`0x8000_0000_0000_0000`). Per LLVM 3.7 `BitcodeReader::decodeSignRotatedValue`, `v == 1`
     encodes `i64::MIN`. Checking `if v == 1 { return i64::MIN; }` fixes `i64::MIN` constants
     without changing any other value (`0 -> 0`, `2 -> 1`, `3 -> -1`, `u64::MAX -> i64::MIN + 1`).
     Existing test helpers (`encode_sign_rotated`) encode `0` as `0`, positive values as even `>= 2`,
     and negative values `> i64::MIN` as odd `>= 3`, so no existing test is affected.
   - **Latent bug — `CST_CODE_WIDE_INTEGER` (record 5, `dxil.rs:1248-1281`):** Currently undefined
     and silently falls through to `_ => LlvmConst::Undef(cur_const_ty)`. If a shader emits record 5
     for an `i64` constant (1 word) or wider integer (> 1 word), it silently turns into `Undef(0)`.
     Must explicitly decode 1-word `i64` (via `decode_sign_rotated`) and refuse empty (`Malformed`)
     or multi-word / `> 64`-bit (`UnsupportedDxil`) records.
   - `resolve_val` (`dxil.rs:5091-5110`) and `materialize_const_elem` (`dxil.rs:3767-3801`) both
     preserve all 64 bits for `LlvmType::Integer(64)` via `u64_consts` / `OP_CONSTANT_COMPOSITE`
     on `ty_v2u32`. `Null`/`Undef` of `Integer(64)` emits `c_v2u32_0`.
   - `get_const_u32` (`dxil.rs:4355-4361`) narrows `*v as u32`, which is only used for DXIL opcodes,
     masks, register indices, and flags (not `i64` arithmetic operands). `rawBufferLoad.i64`
     alignment validation (`dxil.rs:7326-7331`) checks the full `i64` value.

2. **Latent bug — `ty_carry_struct` emitted only when `use_psb64 == true` (`dxil.rs:4512-4559`):**
   - `ty_carry_struct` (`OpTypeStruct { ty_u32, ty_u32 }`) is currently allocated unconditionally at
     `dxil.rs:4532`, but its `OP_TYPE_STRUCT` instruction is emitted **only inside `if use_psb64`**
     (`dxil.rs:4533-4559`).
   - Any shader performing `add i64` or `sub i64` when `root_sig` is `None` and no
     `xbox.global_store_*` is present (`use_psb64 == false`) would emit `OpIAddCarry`/`OpISubBorrow`
     referencing an undefined type ID!
   - **Fix (SPIR-V section-order safe):** Cache `let mut ty_carry_struct: Option<u32> = None;` and
     add a lazy `ensure_carry_struct(b, &mut ty_carry_struct) -> u32` helper that allocates and emits
     `OpTypeStruct [id, ty_u32, ty_u32]` into `b.types_consts` on first use. Because
     `SpvBuilder::finish` (`dxbc.rs:762-794`) concatenates `b.types_consts` strictly before `b.body`,
     and `ty_u32` is already emitted into `b.types_consts` at `dxil.rs:4256`, lazy emission into
     `b.types_consts` always satisfies SPIR-V 1.6 section ordering and type-before-use, emits at
     most one `{ u32, u32 }` struct, and is shared by `add_u64_offset`, `add i64`, and `sub i64`.

3. **Missing SPIR-V opcode constants (`dxil.rs:226-255`):**
   - `OP_I_ADD_CARRY = 149` is already defined (`dxil.rs:226`).
   - Need to add:
     - `const OP_I_SUB_BORROW: u16 = 150;`
     - `const OP_LOGICAL_OR: u16 = 166;`
     - `const OP_LOGICAL_AND: u16 = 167;`
   - Already defined: `OP_I_ADD` (128), `OP_I_SUB` (130), `OP_SELECT` (169), `OP_I_EQUAL` (170),
     `OP_I_NOT_EQUAL` (171), `OP_U_GREATER_THAN` (172), `OP_S_GREATER_THAN` (173),
     `OP_U_GREATER_THAN_EQUAL` (174), `OP_S_GREATER_THAN_EQUAL` (175), `OP_U_LESS_THAN` (176),
     `OP_S_LESS_THAN` (177), `OP_U_LESS_THAN_EQUAL` (178), `OP_S_LESS_THAN_EQUAL` (179),
     `OP_SHIFT_RIGHT_LOGICAL` (194), `OP_SHIFT_RIGHT_ARITHMETIC` (195), `OP_SHIFT_LEFT_LOGICAL`
     (196), `OP_BITWISE_OR` (197), `OP_BITWISE_XOR` (198), `OP_BITWISE_AND` (199),
     `OP_COMPOSITE_CONSTRUCT` (80), `OP_COMPOSITE_EXTRACT` (81), `OP_BITCAST` (124).

4. **`llvm_ty_to_scalar` width collapse (`dxil.rs:5061-5071`):**
   - Maps `Integer(1) -> Bool`, `Integer(64) -> U64`, and **all other integer widths** (`i8`, `i16`,
     `i32`, `i128`, etc.) to `SpirvScalarTy::I32`.
   - Therefore, 64-bit `Cast` lowering must inspect exact LLVM types (`module.types.get(*ty)` and
     `func.val_types.get(*val)` — verified populated for all module globals/consts, params, local
     consts, and instructions at `dxil.rs:1004-1008`, `1285`, `1399`, `1426`, `1456`) so only exact
     `i1`/`i32` <-> `i64` casts are accepted and `i8`/`i16`/`i128` casts involving `i64` are
     explicitly refused.

5. **Existing negative test assertions in `dxil_global_stores_tests.rs`:**
   - `unsupported_i64_ops_and_vbr_overflow_are_refused` (`dxil_global_stores_tests.rs:1864-1998`)
     explicitly asserts refusal of:
     - `add i64` (lines 1906-1922) -> must replace with `mul i64` (`opcode = 2`)
     - `trunc i64 to i32` (lines 1924-1940) -> must replace with `sitofp i64 to f32` (`opcode = 6`)
     - `icmp eq i64` (lines 1942-1958) -> must replace with an unsupported `i64` cmp predicate
       (e.g., `pred = 42` or `pred = 1`)
   - VBR overflow (lines 1865-1904), `BrCond` on `i64` (lines 1960-1977), and TGSM `Load`/`Store`
     of `i64` (lines 1979-1997) stay untouched.
   - `dxil_calls_tests.rs` and `dxil_tests.rs` contain no assertions refusing `i64` ops/casts/cmps.

### 1.3 Scope and non-goals

In scope:
- Fix `decode_sign_rotated(1)` -> `i64::MIN` and handle `CST_CODE_WIDE_INTEGER` (record 5) cleanly.
- Refactor `ty_carry_struct` to a lazily emitted, cached `Option<u32>` shared by `add_u64_offset`,
  `add i64`, and `sub i64`.
- Lower `LlvmInst::BinOp` on `i64`: `add`, `sub`, `and`, `or`, `xor`, `shl`, `lshr`, `ashr`.
- Lower `LlvmInst::Cast` on `i64`: `zext` (`i1 -> i64`, `i32 -> i64`), `sext` (`i1 -> i64`,
  `i32 -> i64`), `trunc` (`i64 -> i32`, `i64 -> i1`), and identity `bitcast i64 -> i64`.
- Lower `LlvmInst::Cmp` (`icmp`) on `i64` for all 10 LLVM predicates (`eq`, `ne`, `ugt`, `uge`,
  `ult`, `ule`, `sgt`, `sge`, `slt`, `sle`).
- Explicitly refuse unsupported `BinOp` (`mul`, `udiv`, `sdiv`, `urem`, `srem`, mixed widths),
  unsupported `Cast` (`fptoui`, `fptosi`, `uitofp`, `sitofp`, `fptrunc`, `fpext`, `ptrtoint`,
  `inttoptr`, `addrspacecast`, cross-width `bitcast`, `i8`/`i16` <-> `i64`), and unsupported/mixed
  `Cmp` predicates on `i64`.
- Update the 3 superseded negative sub-cases in `dxil_global_stores_tests.rs`.
- Add comprehensive synthetic DXIL tests in `crates/nyxia-d3d12/tests/dxil_i64_ops_tests.rs`.
- Add a live Vulkan compute E2E test in `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` following the
  existing `#[ignore = "requires Vulkan 1.3 ICD ..."]` convention.

Out of scope:
- 64-bit `mul`, `udiv`, `sdiv`, `urem`, `srem`, `f64`, `i8`/`i16` <-> `i64` casts, or `i64`
  `sitofp`/`uitofp`/`fptosi`/`fptoui`.
- `rawBufferStore.i64`, typed `bufferLoad.i64`, `i64` TGSM/private-array `Load`/`Store`, `i64`
  `dx.op` scalar intrinsics (all remain explicitly refused).
- Vector `i64` ops (`<N x i64>`).
- Any change to `dxbc.rs`, `shader.rs`, `gantry` crates, `AGENTS.md`, `README.md`, or CI workflows.

---

## 2. File-touch matrix

| File | Planned change |
|---|---|
| `designs/dxil-i64-ops-plan.md` | This plan. Author may append a privacy-safe post-implementation addendum (no raw logs, addresses, names, machine paths, session IDs, or pinned test counts). |
| `crates/nyxia-d3d12/src/dxil.rs` | (1) Add `CST_CODE_WIDE_INTEGER = 5`, `OP_I_SUB_BORROW = 150`, `OP_LOGICAL_OR = 166`, `OP_LOGICAL_AND = 167`. (2) Fix `decode_sign_rotated(1)` -> `i64::MIN` (`dxil.rs:568-574`). (3) Handle `CST_CODE_WIDE_INTEGER` explicitly (`dxil.rs:1252-1281`). (4) Replace unconditional `ty_carry_struct` allocation/conditional emission (`dxil.rs:4532-4559`) with lazy cached `ty_carry_struct: Option<u32>` + `ensure_carry_struct` helper shared with `add_u64_offset` (`dxil.rs:5199-5231`). (5) Add small private `split_u64` / `pack_u64` helpers and lower `i64` `BinOp` (`add`, `sub`, `and`, `or`, `xor`, `shl`, `lshr`, `ashr`), `Cast` (`zext`/`sext` `i1`/`i32 -> i64`, `trunc` `i64 -> i32`/`i1`, identity `bitcast i64 -> i64`), and all 10 `icmp` predicates (`32..=41`), keeping explicit `UnsupportedDxil` refusals for everything else. |
| `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs` | Update 3 superseded sub-cases in `unsupported_i64_ops_and_vbr_overflow_are_refused` (`1906-1958`): `add i64` -> `mul i64`, `trunc i64 to i32` -> `sitofp i64 to f32`, `icmp eq i64` -> unsupported `i64` cmp predicate (`42`). Leave all other tests untouched. |
| `crates/nyxia-d3d12/tests/dxil_i64_ops_tests.rs` (new) | Self-contained clean-room synthetic LLVM 3.7 bitcode tests covering constants (`i64::MIN`, negative, high-bit `>= 2^60`, `CST_CODE_WIDE_INTEGER`), all casts, all 8 binops (carry/borrow + all shift boundaries `0, 1, 31, 32, 33, 63` + `ashr` sign), all 10 `icmp` predicates, full pipeline (`rawBufferLoad.i64` + `zext i32 -> i64` + `add i64` reg/imm + `insertvalue` + `xbox.global_store_dwordx4_with_cache`), `root_sig = None` carry-struct emission, `spirv-val --target-env vulkan1.3` + zero `Int64` checks, and negative refusal matrix. |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | Add `#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]` compute E2E test executing `rawBufferLoad.i64` + `zext i32 -> i64` + `add i64` (crossing a 32-bit carry boundary) + `sub i64` + shifts + `icmp` + `insertvalue` + `xbox.global_store_dwordx4_with_cache`, verifying exact readback bytes and `validation_errors == 0`. |

No-touch list: `dxbc.rs`, `shader.rs`, `root_sig.rs`, `device.rs`, `xbox_device.rs`, `pipeline.rs`,
`resource.rs`, `lib.rs`, `tests/dxil_tests.rs`, `tests/dxil_calls_tests.rs`, `tests/fixtures/**`,
all other workspace crates, `gantry` crates, `Cargo.toml`, `Cargo.lock`, `AGENTS.md`, `README.md`,
`tools/**`, `.github/**`.

---

## 3. Constants, bitcode parsing, and `ty_carry_struct` caching

### 3.1 `decode_sign_rotated` fix (`dxil.rs:568-574`)

```rust
fn decode_sign_rotated(v: u64) -> i64 {
    if (v & 1) == 0 {
        (v >> 1) as i64
    } else if v == 1 {
        i64::MIN
    } else {
        -((v >> 1) as i64)
    }
}
```

Verification:
- `v = 0` -> `0`
- `v = 1` -> `i64::MIN` (`-9223372036854775808`, raw bits `0x8000_0000_0000_0000`)
- `v = 2` -> `1`
- `v = 3` -> `-1` (`0xFFFF_FFFF_FFFF_FFFF`)
- `v = 0xFFFF_FFFF_FFFF_FFFE` -> `i64::MAX` (`0x7FFF_FFFF_FFFF_FFFF`)
- `v = 0xFFFF_FFFF_FFFF_FFFF` -> `-i64::MAX` (`i64::MIN + 1`, `0x8000_0000_0000_0001`)

Note for `PHI` relative decoding (`dxil.rs:1799`): LLVM encodes zero relative offset as `0` (even),
never `1`. If a malformed `PHI` ever passes `1`, `saturating_sub`/bounds check rejects it cleanly
rather than aliasing to `0`.

### 3.2 `CST_CODE_WIDE_INTEGER` (record 5, `dxil.rs:1248-1281`)

Add `const CST_CODE_WIDE_INTEGER: u64 = 5;` and handle it explicitly in `CONSTANTS_BLOCK_ID`:

- If `ops.is_empty()` -> `Err(ShaderBridgeError::Malformed("truncated DXIL WIDE_INTEGER constant"))`.
- If `ops.len() == 1` and `matches!(types.get(cur_const_ty), Some(LlvmType::Integer(w)) if *w <= 64)`:
  decode `LlvmConst::Int(cur_const_ty, decode_sign_rotated(ops[0]))`.
- Otherwise (`ops.len() > 1` or width `> 64`) ->
  `Err(ShaderBridgeError::UnsupportedDxil("unsupported wide integer constant in DXIL"))`.

(Never fall through silently to `LlvmConst::Undef`.)

### 3.3 Deduplicated `ty_carry_struct` (`OpTypeStruct { u32, u32 }`)

Both `OpIAddCarry` (149) and `OpISubBorrow` (150) require an `OpTypeStruct` with **exact two
`ty_u32` members**, NOT `ty_v2u32`.

Replace lines `4532` and `4554-4559` in `dxil.rs` with:

```rust
let mut ty_carry_struct: Option<u32> = None;
let ensure_carry_struct = |b: &mut SpvBuilder, slot: &mut Option<u32>| -> u32 {
    if let Some(id) = *slot {
        return id;
    }
    let id = b.alloc();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[id, ty_u32, ty_u32]);
    *slot = Some(id);
    id
};
```

Invariants:
- `ty_u32` is already emitted into `b.types_consts` at `dxil.rs:4256` before any instruction or
  helper call.
- `SpvBuilder::finish` (`dxbc.rs:762-794`) emits `b.types_consts` in full before `b.body`.
- Therefore emitting `OpTypeStruct [id, ty_u32, ty_u32]` lazily into `b.types_consts` is 100%
  section-order compliant under `spirv-val --target-env vulkan1.3`.
- Works identically when `use_psb64 == false` (`root_sig == None && !uses_global_store`) and when
  `use_psb64 == true`, emitting **at most one** `{ u32, u32 }` struct per SPIR-V module.
- Update `add_u64_offset` (`dxil.rs:5199-5231`) to take `ty_carry_struct: u32` (or `&mut Option<u32>`
  and call `ensure_carry_struct`) so PSB64 offset math and `add`/`sub i64` share the single type ID.

Note on `resolve_val` / `materialize_const_elem`:
- Keep `get_u64_const` (`dxil.rs:5029-5048`) emitting `OpConstantComposite [ty_v2u32, id, lo, hi]`
  with `lo = bits as u32` and `hi = (bits >> 32) as u32` (little-endian pair matching `uvec2` BDA).
- All 64-bit helper constants (`0u64`, `1u64`, `u64::MAX`) and 32-bit shift/mask constants
  (`0u32`, `1u32`, `31u32`, `32u32`, `63u32`) go through the existing deduplicated
  `get_u64_const` / `get_u32_const` caches.

---

## 4. SPIR-V 1.6 pure-32-bit `uvec2` lowering specifications

Shared private closures/helpers inside `emit_dxil_spirv`:
- `split_u64(b, v2_id) -> (u32, u32)`:
  - `lo = OpCompositeExtract [ty_u32, lo, v2_id, 0]`
  - `hi = OpCompositeExtract [ty_u32, hi, v2_id, 1]`
- `pack_u64(b, lo, hi) -> u32`:
  - `out = OpCompositeConstruct [ty_v2u32, out, lo, hi]`

### 4.1 Casts (`LlvmInst::Cast`, `dxil.rs:5643-5737`)

LLVM 3.7 cast opcodes: `0=trunc`, `1=zext`, `2=sext`, `3=fptoui`, `4=fptosi`, `5=uitofp`,
`6=sitofp`, `7=fptrunc`, `8=fpext`, `9=ptrtoint`, `10=inttoptr`, `11=bitcast`, `12=addrspacecast`.

When `v_ty == SpirvScalarTy::U64 || dst_s == SpirvScalarTy::U64`, inspect exact LLVM types:
`let src_llvm = func.val_types.get(*val).and_then(|&t| module.types.get(t));`
`let dst_llvm = module.types.get(*ty);`

| Cast | `opcode` | Exact `(src_llvm, dst_llvm)` | SPIR-V 1.6 sequence | Result `DxilVal` |
|---|---|---|---|---|
| `zext i1 -> i64` | `1` | `(Integer(1), Integer(64))` | `c1 = get_u64_const(1)`, `c0 = c_v2u32_0`, `out = OpSelect [ty_v2u32, out, v_id, c1, c0]` | `Scalar(out, U64)` |
| `zext i32 -> i64` | `1` | `(Integer(32), Integer(64))` | `lo = coerce(v_id, v_ty -> U32)`, `out = OpCompositeConstruct [ty_v2u32, out, lo, c_u32_0]` | `Scalar(out, U64)` |
| `sext i1 -> i64` | `2` | `(Integer(1), Integer(64))` | `c_all1 = get_u64_const(u64::MAX)`, `c0 = c_v2u32_0`, `out = OpSelect [ty_v2u32, out, v_id, c_all1, c0]` | `Scalar(out, U64)` |
| `sext i32 -> i64` | `2` | `(Integer(32), Integer(64))` | `v_i = coerce(v_id, v_ty -> I32)`, `c31 = get_u32_const(31)`, `hi_i = OpShiftRightArithmetic [ty_i32, hi_i, v_i, c31]`, `lo = OpBitcast [ty_u32, lo, v_i]`, `hi = OpBitcast [ty_u32, hi, hi_i]`, `out = OpCompositeConstruct [ty_v2u32, out, lo, hi]` | `Scalar(out, U64)` |
| `trunc i64 -> i32` | `0` | `(Integer(64), Integer(32))` | `lo = OpCompositeExtract [ty_u32, lo, v_id, 0]`, `out = OpBitcast [ty_i32, out, lo]` | `Scalar(out, I32)` |
| `trunc i64 -> i1` | `0` | `(Integer(64), Integer(1))` | `lo = OpCompositeExtract [ty_u32, lo, v_id, 0]`, `c1 = get_u32_const(1)`, `m = OpBitwiseAnd [ty_u32, m, lo, c1]`, `out = OpINotEqual [ty_bool, out, m, c_u32_0]` | `Scalar(out, Bool)` |
| `bitcast i64 -> i64` | `11` | `(Integer(64), Integer(64))` | Identity pass-through (`v_id`) | `Scalar(v_id, U64)` |
| Everything else | any | any other combo involving `U64` | `Err(UnsupportedDxil("unsupported 64-bit integer cast in DXIL"))` | — |

Key checks:
- **`OpShiftRightArithmetic` signedness rule (SPIR-V 1.6 §3.49.11):** `Base` and `Result Type` are
  both `ty_i32` (matching signed 32-bit); `Shift` is `c31` (`ty_u32`, `31 < 32`, strictly in
  bounds).
- **`zext`/`sext i1 -> i64`:** Uses `OpSelect` directly on `ty_v2u32` (valid in SPIR-V 1.6 /
  Vulkan 1.3; avoids extra `OpCompositeConstruct`).
- **`trunc i64 -> i32`:** Bitcasts `lo` to `ty_i32` to match `dst_s = llvm_ty_to_scalar(*ty)`
  (`SpirvScalarTy::I32`), consistent with existing cast lowering at `dxil.rs:5727-5736`.
- **`bitcast i64 -> i64`:** Allowed as a zero-cost identity when both exact LLVM types are
  `Integer(64)` (LLVM IR optimizers occasionally retain harmless identity bitcasts); cross-width
  bitcasts (e.g., `i64 <-> double`, `i64 <-> <2 x i32>`, `i64 <-> ptr`), `sitofp`, `uitofp`,
  `fptosi`, `fptoui`, `fptrunc`, `fpext`, `ptrtoint`, `inttoptr`, `addrspacecast`, and
  `i8`/`i16` <-> `i64` all return `UnsupportedDxil("unsupported 64-bit integer cast in DXIL")`.

### 4.2 Binary operations (`LlvmInst::BinOp`, `dxil.rs:5561-5642`)

When `l_ty == SpirvScalarTy::U64 || r_ty == SpirvScalarTy::U64 || llvm_ty_to_scalar(*ty) == SpirvScalarTy::U64`:
- First require `l_ty == SpirvScalarTy::U64 && r_ty == SpirvScalarTy::U64 && llvm_ty_to_scalar(*ty) == SpirvScalarTy::U64`;
  otherwise return `Err(UnsupportedDxil("unsupported 64-bit integer operation in DXIL"))`.

#### 4.2.1 `add i64` (`opcode == 0`)

```text
ty_carry = ensure_carry_struct(b, &mut ty_carry_struct)   // OpTypeStruct { u32, u32 }
(lo_a, hi_a) = split_u64(l_id)
(lo_b, hi_b) = split_u64(r_id)
sum   = OpIAddCarry          [ty_carry, sum,   lo_a, lo_b]   // opcode 149
lo    = OpCompositeExtract   [ty_u32,   lo,    sum,  0]
carry = OpCompositeExtract   [ty_u32,   carry, sum,  1]
hi_ab = OpIAdd               [ty_u32,   hi_ab, hi_a, hi_b]
hi    = OpIAdd               [ty_u32,   hi,    hi_ab, carry]
out   = OpCompositeConstruct [ty_v2u32, out,   lo,   hi]
```

SPIR-V 1.6 check: `OpIAddCarry` (149) takes two `ty_u32` operands and returns `OpTypeStruct { ty_u32, ty_u32 }`
where member 0 is `(lo_a + lo_b) mod 2^32` and member 1 is `1` iff unsigned `lo_a + lo_b >= 2^32`.
Exact for both signed and unsigned two's-complement 64-bit wraparound.

#### 4.2.2 `sub i64` (`opcode == 1`)

```text
ty_carry = ensure_carry_struct(b, &mut ty_carry_struct)   // OpTypeStruct { u32, u32 }
(lo_a, hi_a) = split_u64(l_id)
(lo_b, hi_b) = split_u64(r_id)
diff   = OpISubBorrow         [ty_carry, diff,   lo_a, lo_b]  // opcode 150
lo     = OpCompositeExtract   [ty_u32,   lo,     diff, 0]
borrow = OpCompositeExtract   [ty_u32,   borrow, diff, 1]
hi_ab  = OpISub               [ty_u32,   hi_ab,  hi_a, hi_b]
hi     = OpISub               [ty_u32,   hi,     hi_ab, borrow]
out    = OpCompositeConstruct [ty_v2u32, out,    lo,   hi]
```

SPIR-V 1.6 check: `OpISubBorrow` (150) takes two `ty_u32` operands and returns `OpTypeStruct { ty_u32, ty_u32 }`
where member 0 is `(lo_a - lo_b) mod 2^32` and member 1 is `1` iff unsigned `lo_a < lo_b`.
Reuses the exact same cached `ty_carry_struct`.
Boundary check: `0x1_0000_0000 - 1` gives `lo = 0xFFFF_FFFF, borrow = 1, hi = 1 - 0 - 1 = 0`;
`0 - 1` gives `lo = 0xFFFF_FFFF, borrow = 1, hi = 0 - 0 - 1 = 0xFFFF_FFFF`.

#### 4.2.3 Bitwise `and` (`10`), `or` (`11`), `xor` (`12`)

Per SPIR-V 1.6 §3.49.11, `OpBitwiseAnd` (199), `OpBitwiseOr` (197), and `OpBitwiseXor` (198)
accept vector integer types (`ty_v2u32`) directly:

```text
out = OpBitwiseAnd / OpBitwiseOr / OpBitwiseXor [ty_v2u32, out, l_id, r_id]
```

#### 4.2.4 UB-free shifts: `shl` (`7`), `lshr` (`8`), `ashr` (`9`)

In SPIR-V 1.6 §3.49.11, shifting a 32-bit value by a shift count `>= 32` is undefined behavior, and
`OpSelect` evaluates **both** arms eagerly. Every shift count emitted below is masked to `[0, 31]`
(or literal `31`) — **zero UB on any input**.

Common prelude:

```text
(lo_a, hi_a) = split_u64(l_id)
rhs_lo       = OpCompositeExtract [ty_u32, rhs_lo, r_id, 0]
c0  = c_u32_0
c31 = get_u32_const(31)
c32 = get_u32_const(32)
c63 = get_u32_const(63)

s          = OpBitwiseAnd          [ty_u32,  s,          rhs_lo, c63] // in [0, 63]
s_lo       = OpBitwiseAnd          [ty_u32,  s_lo,       s,      c31] // in [0, 31]
neg_s      = OpISub                [ty_u32,  neg_s,      c32,    s_lo] // in [1, 32]
inv        = OpBitwiseAnd          [ty_u32,  inv,        neg_s,  c31] // (32 - s_lo) & 31, in [0, 31]
is_zero_lo = OpIEqual              [ty_bool, is_zero_lo, s_lo,   c0]
ge32       = OpUGreaterThanEqual   [ty_bool, ge32,       s,      c32]
```

- **`shl` (`opcode == 7`):**
  ```text
  lo_small  = OpShiftLeftLogical  [ty_u32, lo_small,  lo_a, s_lo]
  hi_shift  = OpShiftLeftLogical  [ty_u32, hi_shift,  hi_a, s_lo]
  carry_raw = OpShiftRightLogical [ty_u32, carry_raw, lo_a, inv]
  carry     = OpSelect            [ty_u32, carry,     is_zero_lo, c0, carry_raw]
  hi_small  = OpBitwiseOr         [ty_u32, hi_small,  hi_shift, carry]
  out_lo    = OpSelect            [ty_u32, out_lo,    ge32, c0, lo_small]
  out_hi    = OpSelect            [ty_u32, out_hi,    ge32, lo_small, hi_small]
  out       = OpCompositeConstruct[ty_v2u32, out,     out_lo, out_hi]
  ```

- **`lshr` (`opcode == 8`):**
  ```text
  hi_small   = OpShiftRightLogical [ty_u32, hi_small,   hi_a, s_lo]
  lo_shift   = OpShiftRightLogical [ty_u32, lo_shift,   lo_a, s_lo]
  borrow_raw = OpShiftLeftLogical  [ty_u32, borrow_raw, hi_a, inv]
  borrow     = OpSelect            [ty_u32, borrow,     is_zero_lo, c0, borrow_raw]
  lo_small   = OpBitwiseOr         [ty_u32, lo_small,   lo_shift, borrow]
  out_lo     = OpSelect            [ty_u32, out_lo,     ge32, hi_small, lo_small]
  out_hi     = OpSelect            [ty_u32, out_hi,     ge32, c0, hi_small]
  out        = OpCompositeConstruct[ty_v2u32, out,      out_lo, out_hi]
  ```

- **`ashr` (`opcode == 9`):**
  ```text
  hi_i        = OpBitcast             [ty_i32, hi_i,        hi_a]
  hi_small_i  = OpShiftRightArithmetic[ty_i32, hi_small_i,  hi_i, s_lo]
  hi_small    = OpBitcast             [ty_u32, hi_small,    hi_small_i]
  sign_fill_i = OpShiftRightArithmetic[ty_i32, sign_fill_i, hi_i, c31]
  sign_fill   = OpBitcast             [ty_u32, sign_fill,   sign_fill_i]
  lo_shift    = OpShiftRightLogical   [ty_u32, lo_shift,    lo_a, s_lo]
  borrow_raw  = OpShiftLeftLogical    [ty_u32, borrow_raw,  hi_a, inv]
  borrow      = OpSelect              [ty_u32, borrow,      is_zero_lo, c0, borrow_raw]
  lo_small    = OpBitwiseOr           [ty_u32, lo_small,    lo_shift, borrow]
  out_lo      = OpSelect              [ty_u32, out_lo,      ge32, hi_small, lo_small]
  out_hi      = OpSelect              [ty_u32, out_hi,      ge32, sign_fill, hi_small]
  out         = OpCompositeConstruct  [ty_v2u32, out,       out_lo, out_hi]
  ```

**Boundary proof for input `(H, L)`** (all SPIR-V shift operands satisfy `0 <= count <= 31`):

| `s` | `s_lo` | `inv` | `is_zero_lo` | `ge32` | `shl (H, L)` | `lshr (H, L)` | `ashr (H, L)` (`F = H >>a 31`) |
|---|---|---|---|---|---|---|---|
| `0` | `0` | `0` | `true` | `false` | `(H, L)` (`carry=0`) | `(H, L)` (`borrow=0`) | `(H, L)` (`borrow=0`) |
| `1` | `1` | `31` | `false` | `false` | `((H<<1)\|(L>>u31), L<<1)` | `(H>>u1, (L>>u1)\|(H<<31))` | `(H>>a1, (L>>u1)\|(H<<31))` |
| `31` | `31` | `1` | `false` | `false` | `((H<<31)\|(L>>u1), L<<31)` | `(H>>u31, (L>>u31)\|(H<<1))` | `(H>>a31, (L>>u31)\|(H<<1))` |
| `32` | `0` | `0` | `true` | `true` | `(L, 0)` | `(0, H)` | `(F, H)` (`F=0` if `H>=0`, `0xFFFF_FFFF` if `H<0`) |
| `33` | `1` | `31` | `false` | `true` | `(L<<1, 0)` | `(0, H>>u1)` | `(F, H>>a1)` |
| `63` | `31` | `1` | `false` | `true` | `(L<<31, 0)` | `(0, H>>u31)` | `(F, F)` (`0` if `H>=0`, `-1` if `H<0`) |

(Notice: when `s == 0` or `s == 32`, `inv` evaluates to `(32 - 0) & 31 = 0`, NEVER `32`, and
`is_zero_lo` discards `carry_raw`/`borrow_raw`.)

#### 4.2.5 Refused `BinOp` on `U64`

`mul` (2), `udiv` (3), `sdiv` (4), `urem` (5), `srem` (6), any unknown opcode, or mixed-width
operands/result -> `Err(ShaderBridgeError::UnsupportedDxil("unsupported 64-bit integer operation in DXIL"))`.

### 4.3 Comparisons (`LlvmInst::Cmp` / `icmp`, `dxil.rs:5738-5805`)

When `l_ty == SpirvScalarTy::U64 || r_ty == SpirvScalarTy::U64`:
- Require `l_ty == SpirvScalarTy::U64 && r_ty == SpirvScalarTy::U64`, else
  `Err(UnsupportedDxil("unsupported 64-bit integer comparison in DXIL"))`.
- `(lo_a, hi_a) = split_u64(l_id)`, `(lo_b, hi_b) = split_u64(r_id)`.
- Signedness rule (SPIR-V 1.6 §3.49.12, matching existing `dxil.rs:5784-5793`):
  - High-word signed comparisons (`slt`, `sle`, `sgt`, `sge`) bitcast `hi_a`, `hi_b` to `ty_i32`
    and emit `OpSLessThan` / `OpSGreaterThan`.
  - **Low-word comparisons are ALWAYS unsigned** (`OpULessThan`, `OpULessThanEqual`,
    `OpUGreaterThan`, `OpUGreaterThanEqual` on `ty_u32`), even for signed 64-bit predicates!
    (Proof: `-2 = (0xFFFF_FFFF, 0xFFFF_FFFE)` vs `-1 = (0xFFFF_FFFF, 0xFFFF_FFFF)` requires
    `0xFFFF_FFFE <u 0xFFFF_FFFF`; and `0xFFFF_FFFF_8000_0000 >s 0xFFFF_FFFF_7FFF_FFFF` requires
    `0x8000_0000 >u 0x7FFF_FFFF`.)
  - Equality (`hi_eq`, `lo_eq`, `hi_ne`, `lo_ne`) uses `ty_u32`.

| Predicate | Code | Exact SPIR-V 1.6 formula (result `ty_bool`) |
|---|---|---|
| `eq` | `32` | `OpLogicalAnd(OpIEqual(hi_a, hi_b), OpIEqual(lo_a, lo_b))` |
| `ne` | `33` | `OpLogicalOr(OpINotEqual(hi_a, hi_b), OpINotEqual(lo_a, lo_b))` |
| `ugt` | `34` | `OpLogicalOr(OpUGreaterThan(hi_a, hi_b), OpLogicalAnd(hi_eq, OpUGreaterThan(lo_a, lo_b)))` |
| `uge` | `35` | `OpLogicalOr(OpUGreaterThan(hi_a, hi_b), OpLogicalAnd(hi_eq, OpUGreaterThanEqual(lo_a, lo_b)))` |
| `ult` | `36` | `OpLogicalOr(OpULessThan(hi_a, hi_b), OpLogicalAnd(hi_eq, OpULessThan(lo_a, lo_b)))` |
| `ule` | `37` | `OpLogicalOr(OpULessThan(hi_a, hi_b), OpLogicalAnd(hi_eq, OpULessThanEqual(lo_a, lo_b)))` |
| `sgt` | `38` | `OpLogicalOr(OpSGreaterThan(hi_a_i, hi_b_i), OpLogicalAnd(hi_eq, OpUGreaterThan(lo_a, lo_b)))` |
| `sge` | `39` | `OpLogicalOr(OpSGreaterThan(hi_a_i, hi_b_i), OpLogicalAnd(hi_eq, OpUGreaterThanEqual(lo_a, lo_b)))` |
| `slt` | `40` | `OpLogicalOr(OpSLessThan(hi_a_i, hi_b_i), OpLogicalAnd(hi_eq, OpULessThan(lo_a, lo_b)))` |
| `sle` | `41` | `OpLogicalOr(OpSLessThan(hi_a_i, hi_b_i), OpLogicalAnd(hi_eq, OpULessThanEqual(lo_a, lo_b)))` |
| other | any | `Err(UnsupportedDxil("unsupported 64-bit integer comparison in DXIL"))` |

### 4.4 Interoperability with existing `U64` ops (verified)

- `Phi` (`dxil.rs:5542`, `8544-8601`): uses `ty_v2u32` via `spv_ty_for_scalar(U64)` and accepts
  `U64 -> U64` in `coerce_scalar`. Works unchanged.
- `Select` (`dxil.rs:5806-5857`): `OpSelect` accepts `ty_v2u32` directly with `Bool` condition
  (including `icmp i64` results). Works unchanged.
- `InsertVal` / `ExtractVal` (`dxil.rs:5858-5978`): `DxilAggElem::Scalar(id, U64)` and
  `agg_elem_shape_compatible` accept `U64` unchanged.
- `rawBufferLoad.i64` (`dxil.rs:7311-7407`): produces `DxilAggElem::Scalar(val64, U64)`, which now
  feeds directly into `add`/`sub`/`and`/`or`/`xor`/`shl`/`lshr`/`ashr`/`icmp`/`trunc`/`bitcast`.
- `xbox.global_store_dword_with_cache` / `xbox.global_store_dwordx4_with_cache`
  (`dxil.rs:6406-6515`): accepts any `DxilVal::Scalar(addr_uvec2, U64)` as `args[1]` and `I32`/`U32`
  (including `trunc i64 to i32`) as stored data words.
- Unchanged intentional refusals: `Load`/`Store` to TGSM/private arrays (`dxil.rs:6040-6368`),
  `BrCond` on `U64` (`coerce_scalar`), `dx.op` scalar operands (`reject_u64_dxop`),
  `rawBufferStore.i64`, `bufferLoad.i64`, and non-scalar vector `i64` ops.

---

## 5. Explicit refusal matrix (delta vs #189)

| Condition | Error variant | Static category message |
|---|---|---|
| `CST_CODE_WIDE_INTEGER` with 0 operands | `Malformed` | `"truncated DXIL WIDE_INTEGER constant"` |
| `CST_CODE_WIDE_INTEGER` with > 1 word or width > 64 | `UnsupportedDxil` | `"unsupported wide integer constant in DXIL"` |
| `mul`, `udiv`, `sdiv`, `urem`, `srem`, unknown opcode, or mixed-width `BinOp` on `U64` | `UnsupportedDxil` | `"unsupported 64-bit integer operation in DXIL"` |
| `fptoui`/`fptosi`/`uitofp`/`sitofp`/`fptrunc`/`fpext`/`ptrtoint`/`inttoptr`/`addrspacecast`, cross-width `bitcast`, or `i8`/`i16` <-> `i64` cast | `UnsupportedDxil` | `"unsupported 64-bit integer cast in DXIL"` |
| Non-`32..=41` cmp predicate or mixed-width `Cmp` on `U64` | `UnsupportedDxil` | `"unsupported 64-bit integer comparison in DXIL"` |

---

## 6. Test matrix

### 6.1 Existing test updates (`crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`)

In `unsupported_i64_ops_and_vbr_overflow_are_refused`:
- Lines `1906-1922`: replace `add i64` (`opcode = 0`) with `mul i64` (`opcode = 2`), keeping
  `expect_unsupported(err, "unsupported 64-bit integer operation in DXIL")`.
- Lines `1924-1940`: replace `trunc i64 to i32` (`opcode = 0`) with `sitofp i64 to f32`
  (`opcode = 6`, target `f32_ty`), keeping
  `expect_unsupported(err, "unsupported 64-bit integer cast in DXIL")`.
- Lines `1942-1958`: replace `icmp eq i64` (`pred = 32`) with unsupported predicate (`pred = 42`),
  keeping `expect_unsupported(err, "unsupported 64-bit integer comparison in DXIL")`.

### 6.2 New synthetic unit/validation tests (`crates/nyxia-d3d12/tests/dxil_i64_ops_tests.rs`)

All tests assert zero `OpCapability Int64`, zero `OpTypeInt 64`, and run
`spirv-val --target-env vulkan1.3` when `spirv-val` is available on `PATH`:

1. **Constants & `CST_CODE_WIDE_INTEGER`:**
   - `i64::MIN` (`v = 1` sign-rotated -> `lo = 0, hi = 0x8000_0000`), negative `i64` (`-1`,
     `-0x1_0000_0001`), high-bit positive `>= 2^60`, and 1-word `CST_CODE_WIDE_INTEGER` for `i64`.
   - Assert exact `OpConstantComposite` `(lo, hi)` pairs in emitted SPIR-V.
2. **Casts:**
   - `zext i1 -> i64`, `zext i32 -> i64`, `sext i1 -> i64`, `sext i32 -> i64`,
     `trunc i64 -> i32`, `trunc i64 -> i1`, and identity `bitcast i64 -> i64`.
   - Verify `OpShiftRightArithmetic` uses `ty_i32` and literal `31` for `sext i32 -> i64`.
3. **Binary ops & carry-struct caching without `root_sig`:**
   - `add i64` and `sub i64` compiled with `root_sig = None` and NO `xbox.global_store_*`
     (verifies lazy `ty_carry_struct` emission in `Logical` addressing mode, exactly one
     `OpTypeStruct { u32, u32 }`, and `OpIAddCarry` / `OpISubBorrow`).
   - `add i64` and `sub i64` across `0xFFFF_FFFF` carry/borrow boundary (`0xFFFF_FFFF + 1`,
     `0x1_0000_0000 - 1`, `0 - 1`).
   - `and`, `or`, `xor` emitting direct `ty_v2u32` bitwise ops.
   - `shl`, `lshr`, `ashr` covering shift counts `0, 1, 31, 32, 33, 63` (and runtime `tid`-based
     shift count), plus positive and negative `hi` for `ashr`; assert every SPIR-V shift instruction
     has a masked shift count (no literal `>= 32`).
4. **All 10 `icmp` predicates:**
   - `eq`, `ne`, `ugt`, `uge`, `ult`, `ule`, `sgt`, `sge`, `slt`, `sle` fed into `select i64` and
     `br_cond`.
   - Assert high word uses `OpS*` for `s*` preds and low word uses `OpU*` for ALL 8 ordered preds.
5. **Full DXIL pipeline:**
   - `rawBufferLoad.i64` + `zext i32 -> i64` (`tid`) + `add i64` (register + large immediate) +
     `insertvalue` + `xbox.global_store_dwordx4_with_cache` with matching SRV root signature.
   - Assert PSB64 triple, zero `Int64`, exact `OpStore Aligned 4` count, and valid SPIR-V.
6. **Negative refusal matrix:**
   - `mul`, `udiv`, `sdiv`, `urem`, `srem` on `i64`; mixed `i64`/`i32` `BinOp`.
   - `fptoui`, `fptosi`, `uitofp`, `sitofp`, `ptrtoint`, `inttoptr`, `bitcast i64 -> f64`,
     `zext i8 -> i64`, `sext i16 -> i64`, `trunc i64 -> i8`.
   - Unsupported `icmp` predicate (`42`), `fcmp` on `i64` (`1`), mixed `i64`/`i32` `Cmp`.
   - Truncated `CST_CODE_WIDE_INTEGER` (0 ops) and multi-word `CST_CODE_WIDE_INTEGER` (2 ops).

### 6.3 Live Vulkan compute E2E test (`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`)

Add `dxil_sm6_i64_ops_global_store_e2e` marked with
`#[ignore = "requires Vulkan 1.3 ICD (run via ci linux-lavapipe or local GPU with --ignored)"]`
(skipped by default during offline `cargo test --workspace`, executed on `linux-lavapipe` and local
Vulkan 1.3 GPUs with `VK_LAYER_KHRONOS_validation` active):

- Resources: `upload_srv` -> `srv` (DEFAULT, 1 SRV root param holding 2 `u64` entries), `uav`
  (DEFAULT, `ALLOW_UNORDERED_ACCESS`), `readback` (READBACK).
- Pre-populate `srv[0]` with `uav_va.wrapping_sub(CARRY_DELTA)` where `CARRY_DELTA` forces a
  low-to-high 32-bit carry when added back in shader (for any `uav_va` with `uav_va_lo < 0xFFFF_FF00`,
  `CARRY_DELTA = 0x0000_0000_FFFF_FF00`; otherwise test the carry arithmetic in the stored payload
  and use `uav_va` directly with `add i64` offset).
- Compute shader (hand-built synthetic DXIL SM 6.0):
  1. `rawBufferLoad.i64` loads `base` from `srv[0]`.
  2. `zext i32 -> i64` widens `tid.x` (`* 16`) and adds via `add i64` to compute the per-lane
     `dwordx4` target address (crossing the 32-bit carry boundary).
  3. Computes 4 deterministic `i32` payload words exercising:
     - Word 0: `trunc i64 -> i32` of `(0x0000_0000_FFFF_FFFF + zext(tid + 1))` (expected `tid`)
     - Word 1: `trunc i64 -> i32` of `lshr(0x0000_0000_FFFF_FFFF + zext(tid + 1), 32)` (expected `1`,
       proving carry into `hi`!)
     - Word 2: `trunc i64 -> i32` of `ashr(i64::MIN, 32)` or `sub i64` borrow result
       (`0x0000_0001_0000_0000 - 1` high word = `0`, low word = `0xFFFF_FFFF`)
     - Word 3: `select` driven by `icmp slt i64 (-1, 0)` (expected sentinel `0x5A5A_0001` vs `0`)
  4. Packs all 4 words via `insertvalue` into `{ i32, i32, i32, i32 }`.
  5. Writes via `xbox.global_store_dwordx4_with_cache`.
- Read back `readback` buffer from host memory and assert exact byte-for-byte equality across all
  lanes (e.g., 16 or 64 lanes) and `validation_errors == 0`.

---

## 7. Formal-soundness checklist

- [ ] **Zero `OpCapability Int64` / zero `OpTypeInt 64`:** every `i64` value and op lowers purely
  over 32-bit `uvec2` / `u32` / `i32` / `bool`.
- [ ] **Carry struct soundness:** `ty_carry_struct` (`OpTypeStruct { u32, u32 }`) is cached once
  and emitted into `b.types_consts` whenever `use_psb64` OR `add i64` OR `sub i64` is used.
- [ ] **Zero shift UB:** every SPIR-V shift count passed to `OpShiftLeftLogical`,
  `OpShiftRightLogical`, or `OpShiftRightArithmetic` is strictly in `[0, 31]` (no eager-arm UB in
  `OpSelect`).
- [ ] **Signedness exactness:** `sext i32 -> i64` and `ashr i64` use `ty_i32` for
  `OpShiftRightArithmetic`; `icmp s*` uses `ty_i32` for `hi` and `ty_u32` for `lo`; `icmp u*` uses
  `ty_u32` for both `hi` and `lo`.
- [ ] **Constant preservation:** `decode_sign_rotated(1)` returns `i64::MIN`; `CST_CODE_WIDE_INTEGER`
  is explicitly decoded (1-word `<= 64`-bit) or refused (never silently `Undef`); no truncation of
  `i64` immediates.
- [ ] **Strict refusals:** unsupported `BinOp`, `Cast`, and `Cmp` variants on `U64` (including
  `i8`/`i16` <-> `i64` and mixed widths) return exact static `UnsupportedDxil` messages.
- [ ] **Privacy & clean-room:** zero title names, raw logs, machine paths, session IDs, or pinned
  workspace test counts.

---

## 8. Verification gate (Author)

Run under `cpu-heavy.lock` (and `heavy.lock` for GPU runs) on MSVC toolchain:

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
cargo test --release -p nyxia-d3d12 --test vk_bridge_e2e -- --ignored --nocapture
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

All commands must exit 0, `validation_errors=0`, privacy scan `0 hit(s)`, and `git diff --stat`
limited to the Section 2 file-touch matrix.
