# DXIL Console Memory/Atomic Intrinsics, `rawBuffer` Element Types, and LLVM `atomicrmw` Plan (issue #224)

## 1. Context, provenance, and verified baseline

Base branch: `feat/dxil-console-mem` (worktree for issue #224). This 0-CPU Planner inspected
`crates/nyxia-d3d12/src/dxil.rs`, `crates/nyxia-d3d12/src/lib.rs`,
`crates/nyxia-d3d12/src/dxbc.rs`, `crates/nyxia-d3d12/src/dxil_scan.rs`,
`crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_calls_tests.rs`,
`crates/nyxia-d3d12/tests/dxil_scan_tests.rs`,
`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`, and the sibling `dxil_ops.rs` Batch-1 module
layout (read-only). No `cargo` commands, builds, tests, GPU tools, locks, commits, pushes, or
edits outside this plan file were performed.

Clean-room and privacy provenance: every design choice derives strictly from public LLVM 3.7
bitcode format rules (`FUNC_CODE_INST_ATOMICRMW`, `RMWOperations`, `AtomicOrdering`,
`SynchronizationScope`), public DXIL intrinsic contracts (`rawBufferLoad`/`rawBufferStore`),
public SPIR-V 1.6 (`SPV_KHR_physical_storage_buffer` / `PhysicalStorageBuffer64`, core atomics,
structured control flow), Vulkan 1.3 buffer device address rules, and this repository's existing
code and tests. This document uses repo-relative paths only and contains zero title names, raw
bytecode sizes, raw addresses/RVAs, machine paths, or external repository references. All tests
use hand-built synthetic LLVM 3.7 bitcode only.

### 1.1 Scope

Target additions extracted into a dedicated sibling module
`crates/nyxia-d3d12/src/dxil_console_mem.rs` (mirroring the `dxil_ops.rs` Batch-1 layout so
`dxil.rs` does not grow into a godfile):

1. **Console memory intrinsics** (PSB64 lowering reusing existing `add_u64_offset`,
   `load_handle_base_va`, and `OpBitcast ptr_psb_u32` helpers):
   - `xbox.s_load_dword_with_cache`
   - `xbox.global_store_dwordx3_with_cache`
   - `xbox.TypedLoad.i32`
2. **Console global atomic intrinsics** (PSB64, pure Vulkan 1.3 core atomics, ZERO extra
   extensions):
   - `xbox.global_atomic_add`
   - `xbox.global_atomic_sub`
   - `xbox.global_atomic_fmax` (core `OpAtomicCompareExchange` CAS loop — **NO**
     `SPV_EXT_shader_atomic_float_min_max`)
   - `xbox.global_atomic_fmin` (core `OpAtomicCompareExchange` CAS loop — **NO**
     `SPV_EXT_shader_atomic_float_min_max`)
3. **`dx.op.rawBufferLoad` (139) & `dx.op.rawBufferStore` (140) extended element types** (pure
   32-bit SPIR-V, zero `Int64`/`Float16`/`Int16`/`Int8`/`Float64` capabilities):
   - Load: add `.i16`, `.u16`, `.f16`, `.i8`, `.u8` (alongside existing `.i32`, `.u32`, `.f32`,
     `.i64`); keep `.f64` and unknown/typed-struct suffixes fail-closed.
   - Store: add `.i64`, `.i16`, `.u16`, `.f16`, `.i8`, `.u8` (alongside `.i32`, `.u32`, `.f32`);
     convert store suffix check from blocklist to explicit allowlist so unknown/struct suffixes
     fail closed.
4. **LLVM `FUNC_CODE_INST_ATOMICRMW` (record 38)** parsing, validation, inliner plumbing,
   structured lowering (`xchg`, `add`, `sub`, `and`, `nand`, `or`, `xor`, `max`, `min`, `umax`,
   `umin` -> `OpAtomic*` / CAS loop for `nand`), and audit sync.

### 1.2 Verified source baseline in `dxil.rs` and tests

- **Existing console global-memory helpers (`dxil.rs`):**
  - Constants & enums (`dxil.rs:3371-3428`): `CONSOLE_GLOBAL_STORE_{DWORD,DWORDX4}`,
    `CONSOLE_GLOBAL_LOAD_{DWORD,DWORDX2,DWORDX3,DWORDX4}`, `ConsoleGlobalStoreKind`,
    `ConsoleGlobalLoadKind`, `CalleeClass::{Intrinsic, ConsoleGlobalStore, ConsoleGlobalLoad, Helper}`.
  - Signature validators (`dxil.rs:3727-3913`): `validate_console_global_store_call` and
    `validate_console_global_load_call` verify non-vararg, matching call-site `fnty`, return
    arity/type, parameter count/types, and caller argument compatibility.
  - Call-site classifier & pre-scan (`dxil.rs:3681-3696`, `4095-4106`, `6602-6605`):
    `uses_global_mem = true` forces `use_psb64 = root_sig.is_some() || uses_global_mem`
    (`dxil.rs:6708`), emitting `OpCapability PhysicalStorageBufferAddresses` (5347),
    `OpExtension "SPV_KHR_physical_storage_buffer"`, and `ptr_psb_{v4u32,v4f32,u32,f32}`
    (`dxil.rs:6709-6748`).
  - Existing PSB64 lowering (`dxil.rs:9735-9890`): `add_u64_offset` (`dxil.rs:7445`, using
    `OpIAddCarry` + `OpIAdd` on `uvec2`, zero `Int64`) + `OpBitcast ptr_psb_u32` +
    `OpLoad`/`OpStore ... Aligned 4`.
  - Existing buffer handle lowering (`dxil.rs:7598-7640`): `load_handle_base_va(handle, is_uav)`
    resolves `DxilVal::Handle` and `DxilVal::HeapHandle` to a `uvec2` base VA.
- **Existing `rawBufferLoad` / `rawBufferStore` (`dxil.rs:10759-11195`, `13131-13205`):**
  - `DXOP_RAW_BUFFER_LOAD` (139): allowlists `.i64` (already lowered as `uvec2`, 8-byte stride,
    mask `<= 0xF`, align `0` or power-of-two `>= 4`), `.f32`, `.i32`, `.u32`; rejects everything
    else (`unsupported rawBufferLoad element type in DXIL`).
  - `DXOP_RAW_BUFFER_STORE` (140): currently uses a **blocklist** rejecting `.i64`, `.f64`,
    `.i16`, `.f16`; `.i8`/`.u8` or unknown suffixes fall through into 4-byte `u32` stores
    silently! Must be converted to an explicit allowlist in both lowering and audit.
  - `DXOP_BUFFER_LOAD` (68) stays unchanged (out of scope).
- **Existing `DXOP_ATOMIC_BIN_OP` / `DXOP_ATOMIC_COMPARE_EXCHANGE` (`dxil.rs:11542-11740`):**
  - Uses `Scope::Device` (`1`) and `MemorySemantics::None` (`0`) on `ptr_psb_u32`.
  - Already defines SPIR-V opcodes: `OP_ATOMIC_EXCHANGE` (229), `OP_ATOMIC_COMPARE_EXCHANGE`
    (230), `OP_ATOMIC_I_ADD` (234), `OP_ATOMIC_S_MIN` (236), `OP_ATOMIC_U_MIN` (237),
    `OP_ATOMIC_S_MAX` (238), `OP_ATOMIC_U_MAX` (239), `OP_ATOMIC_AND` (240), `OP_ATOMIC_OR`
    (241), `OP_ATOMIC_XOR` (242).
  - Typed-buffer fallback multiplies element index by `4` (`dxil.rs:11622`).
- **Existing `FUNC_CODE_INST_ATOMICRMW` (38) stub (`dxil.rs:3007-3058`):**
  - Grouped with records `37, 38, 41, 42, 45, 46`; returns
    `UnsupportedDxil("unsupported atomic record in DXIL")` outside audit mode, or pushes
    `AuditPlaceholder { res_id: Some(res_id) }` in audit mode.
- **Existing CFG & block-emission structure (`dxil.rs:7205-7225`, `8031`, `12080-12281`):**
  - **CRITICAL:** `emit_dxil_spirv` buffers every instruction of real block `bb` into
    `bb_insts[bb]`. When finalizing `OpPhi`s (`dxil.rs:12185-12242`), `outgoing_lbl(NodeId::Real(bb))`
    currently returns `loop_hdr_body_lbl.get(&bb).copied().unwrap_or(bb_lbls[bb])`.
  - If a mid-block CAS loop emits new `OpLabel`s ending in `%loop_merge`, downstream `OpPhi`s
    (and outer-loop back-edge `OpPhi`s) **MUST** see `%loop_merge` instead of `bb_lbls[bb]`.
    Section 6 specifies the exact `cur_block_lbl` + `bb_exit_lbl` fix.
- **Existing negative tests that must be updated:**
  - `crates/nyxia-d3d12/tests/dxil_calls_tests.rs:2644` contains
    `(38, "unsupported atomic record in DXIL"),` in `refused` — remove this single entry.
  - `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs:2012` asserts
    `"dx.op.rawBufferStore.i64"` fails with `"unsupported rawBufferStore element type in DXIL"`
    — replace with an actually-unsupported suffix such as `"dx.op.rawBufferStore.f64"` (or a
    typed-struct suffix).
  - `crates/nyxia-d3d12/tests/dxil_scan_tests.rs` has no conflicts (`xbox.unsupported_test_intrinsic`
    remains refused).
- **Branch-base note vs sibling `dxil_ops.rs`:**
  - `dxil_ops.rs` (Batch 1) may not yet be merged onto `feat/dxil-console-mem`. Keep
    `dxil_console_mem.rs` self-contained with its own `ConsoleMemCtx<'a>` + `ConsoleMemTypes`
    (mirroring `DxilOpCtx` / `DxilOpTypes` naming and boundaries) and zero hard import on
    `dxil_ops.rs` so the two branches merge cleanly in either order.

---

## 2. File ownership and modular architecture

| File | Action | Purpose |
|---|---|---|
| `crates/nyxia-d3d12/src/dxil_console_mem.rs` | New | All Batch-3 constants, classifiers, signature validators, `ConsoleMemCtx`, PSB64 memory/atomic lowering, shared 4-block CAS loop emitter, `rawBufferLoad`/`rawBufferStore` extended element lowering, `atomicrmw` lowering, and audit variant helper. |
| `crates/nyxia-d3d12/src/lib.rs` | Edit (1 line) | Add `mod dxil_console_mem;` next to `pub mod dxil;`. |
| `crates/nyxia-d3d12/src/dxil.rs` | Edit (minimal glue) | Expose minimal `pub(crate)` types/helpers; add `LlvmInst::AtomicRmw`; parse record 38; wire `CalleeClass::ConsoleMem`; add `cur_block_lbl` + `bb_exit_lbl` to `emit_dxil_spirv`; dispatch `rawBufferLoad`/`rawBufferStore` extensions and `AtomicRmw`; sync audit collector. |
| `crates/nyxia-d3d12/tests/dxil_calls_tests.rs` | Edit (1 line) | Remove superseded record-38 negative entry (`line 2644`). |
| `crates/nyxia-d3d12/tests/dxil_global_stores_tests.rs` | Edit (few lines) | Replace `"dx.op.rawBufferStore.i64"` negative assertion (`line 2012`) with `"dx.op.rawBufferStore.f64"`. |
| `crates/nyxia-d3d12/tests/dxil_console_mem_tests.rs` | New | Hand-built synthetic LLVM 3.7 bitcode tests + `spirv-val --target-env vulkan1.3` + audit-sync tests + CAS-loop CFG/PHI tests. |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | Edit (append) | `#[ignore]` live Vulkan 1.3 compute E2E tests (run under GPU lock by authorized verifier). |

No edits to `dxil_scan.rs`, `device.rs`, `trace.rs`, or other crates.

---

## 3. Console memory and global atomic intrinsics (`dxil_console_mem.rs`)

### 3.1 Classification and canonical signatures

```rust
pub(crate) const CONSOLE_SCALAR_LOAD_DWORD: &str = "xbox.s_load_dword_with_cache";
pub(crate) const CONSOLE_GLOBAL_STORE_DWORDX3: &str = "xbox.global_store_dwordx3_with_cache";
pub(crate) const CONSOLE_TYPED_LOAD_I32: &str = "xbox.TypedLoad.i32";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_ADD: &str = "xbox.global_atomic_add";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_SUB: &str = "xbox.global_atomic_sub";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_FMAX: &str = "xbox.global_atomic_fmax";
pub(crate) const CONSOLE_GLOBAL_ATOMIC_FMIN: &str = "xbox.global_atomic_fmin";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConsoleMemIntrinsic {
    ScalarLoadDword,
    GlobalStoreDwordX3,
    TypedLoadI32,
    GlobalAtomicAdd,
    GlobalAtomicSub,
    GlobalAtomicFMax,
    GlobalAtomicFMin,
}
```

All 7 symbols must be bodyless prototypes (`f.is_proto && f.blocks.is_empty()`). Defined bodies fail
closed with `UnsupportedDxil("defined console intrinsic in DXIL")`. Non-matching arity, varargs,
call-site `fnty` mismatch, or type mismatch fail closed with
`UnsupportedDxil("unsupported console intrinsic signature in DXIL")` (or
`"varargs function call in DXIL"`).

| Intrinsic | Canonical LLVM Signature (matching existing `xbox.global_*_with_cache` family) | Lowering Contract |
|---|---|---|
| `xbox.s_load_dword_with_cache` | `i32(i32 selector, i64 addr, i32 hint0, i32 hint1)` | PSB64 `OpBitcast ptr_psb_u32 addr` -> `OpLoad ty_u32 ptr Aligned 4` -> `OpBitcast ty_i32`. Opaque `i32` hints validated, never dereferenced. |
| `xbox.global_store_dwordx3_with_cache` | `void(i32 selector, i64 addr, { i32, i32, i32 } data, i32 hint0, i32 hint1)` | Three sequential 4-byte aligned PSB64 stores at `addr + 0`, `addr + 4`, `addr + 8` via `add_u64_offset` (`OpIAddCarry`, zero `Int64`). Opaque hints ignored. |
| `xbox.TypedLoad.i32` | `{ i32, i32, i32, i32, i32 }(i32 opcode, %dx.types.Handle handle, i32 index, i32 flags)` | Reuses `load_handle_base_va(handle, /*is_uav=*/false)` -> `byte_off = index * (handle_stride \| 4)` -> loads 4 consecutive `i32` words at `byte_off + ch * 4` via PSB64 `OpLoad ty_u32 ptr Aligned 4` + status `0`. Opaque `opcode`/`flags` validated, never dereferenced. |
| `xbox.global_atomic_add` | `i32(i32 opcode, i64 addr, i32 val)` | `ptr = OpBitcast ptr_psb_u32 addr`, `OpAtomicIAdd` (234), `Scope::Device` (1), `MemorySemantics::None` (0), bitcast result to `i32`. Returns old value. |
| `xbox.global_atomic_sub` | `i32(i32 opcode, i64 addr, i32 val)` | `neg = OpISub ty_u32 c_0 val_u`, `OpAtomicIAdd` (234) on `ptr_psb_u32`, `Scope::Device` (1), `MemorySemantics::None` (0), bitcast result to `i32`. Exact two's-complement mod 2^32 subtraction, zero driver quirks with `OpAtomicISub`. |
| `xbox.global_atomic_fmax` | `float(i32 opcode, i64 addr, float val)` | `ptr = OpBitcast ptr_psb_u32 addr`, pure Vulkan 1.3 core `OpAtomicCompareExchange` (230) 4-block CAS loop (§6), `Scope::Device` (1), `MemorySemantics::None` (0), `u32 <-> f32` `OpBitcast`, returns old `f32` value. **Zero** `SPV_EXT_shader_atomic_float_min_max`. |
| `xbox.global_atomic_fmin` | `float(i32 opcode, i64 addr, float val)` | Identical CAS loop with `fmin` ordered comparator (§6). **Zero** `SPV_EXT_shader_atomic_float_min_max`. |

### 3.2 Signature verification note (fail-closed policy)

Unlike `xbox.global_store_dword{,x4}_with_cache` and `xbox.global_load_dword{,x2,x3,x4}_with_cache`,
the 7 symbols above have zero pre-existing definitions in this repository. Signatures above are
updated to the verified generic platform LLVM declarations (leading `i32` opcode tag; 3-parameter
`global_atomic_*` without trailing cache hints; 4-parameter `TypedLoad.i32` returning 5-field
`ResRet.i32`). `validate_console_mem_call` enforces strict validation and **fails closed** on any
unexpected arity or type (never guessing or silently dropping arguments, never dereferencing opaque
`i32` opcode/cache-hint/flags operands).

### 3.3 `use_psb64` pre-scan and audit integration

- In `emit_dxil_spirv` (`dxil.rs:6602`): extend `uses_global_mem = true` to include
  `console_mem_kind(cname).is_some()`.
  This ensures `OpCapability PhysicalStorageBufferAddresses`,
  `OpExtension "SPV_KHR_physical_storage_buffer"`, and `ptr_psb_u32` are always emitted even when
  `root_sig` is `None`.
- In `collect_dxil_ir_audit_with_desync` (`dxil.rs:12480`, `13242`):
  - Skip `console_mem_kind(name).is_some()` in the `declared_external_symbols` /
    `external_bodyless` loop.
  - Validate `CalleeClass::ConsoleMem(kind)` calls via `validate_console_mem_call`, emitting
    `DxilIntrinsicHit` + `DxilCallIssue` (`"varargs"` or `"bad_signature"`) on failure.

---

## 4. `dx.op.rawBufferLoad` (139) and `dx.op.rawBufferStore` (140) element types

All extended element types run in pure 32-bit SPIR-V with **zero** `Int64`, `Float16`, `Int16`,
`Int8`, or `Float64` capabilities.

### 4.1 Explicit element-type allowlist (`RawBufferElemTy`)

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawBufferElemTy {
    U32, // .i32 | .u32 (4-byte stride)
    F32, // .f32        (4-byte stride)
    I64, // .i64        (8-byte stride, uvec2)
    U16, // .u16        (2-byte stride, zero-extended in u32/i32)
    I16, // .i16        (2-byte stride, sign-extended in i32 on load; low 16 bits on store)
    F16, // .f16        (2-byte stride, UnpackHalf2x16 / PackHalf2x16 <-> f32)
    U8,  // .u8         (1-byte stride, zero-extended in u32/i32)
    I8,  // .i8         (1-byte stride, sign-extended in i32 on load; low 8 bits on store)
}
```

Suffixes `.f64`, structs, vectors, and any suffix outside the table above fail closed with:
- Load: `UnsupportedDxil("unsupported rawBufferLoad element type in DXIL")`
- Store: `UnsupportedDxil("unsupported rawBufferStore element type in DXIL")`

`dx.op.bufferLoad` (68) and `dx.op.bufferStore` (69) remain untouched.

### 4.2 Alignment and mask validation

For both `rawBufferLoad` and `rawBufferStore`:
- Mask (`args[4]` on load, `args[8]` on store): must be constant `<= 0xF` (fail closed otherwise).
- Alignment (`args[5]` on load, `args[9]` on store): allow `undef`, `null`/`0`, or power-of-two
  meeting the element floor:
  - `.i64`: `>= 4` (existing rule; `uvec2` is loaded/stored as two aligned `u32` words)
  - `.i32`/`.u32`/`.f32`: existing rule (unchanged)
  - `.i16`/`.u16`/`.f16`: `>= 2`
  - `.i8`/`.u8`: `>= 1`
  Reject non-constant, non-power-of-two, or below-floor alignments.

### 4.3 `rawBufferLoad` extended lowering (139)

Let `base_va` and `byte_off` be computed identically to existing `DXOP_RAW_BUFFER_LOAD`
(`dxil.rs:10815-10895`). Result is always the 5-field `{ T, T, T, T, i32 }` aggregate with status
`0` (`c_i32_0`).

- **`.i64`**: keep existing 2-word `u32` load -> `OpCompositeConstruct ty_v2u32`.
- **`.i16` / `.u16` / `.f16`** (2-byte channel stride):
  - `total_off = byte_off + ch * 2`
  - `word_off = total_off & !3u32`
  - `half_shift = (total_off & 2u32) << 3` (`0` or `16`)
  - `word_ptr = OpBitcast ptr_psb_u32 (add_u64_offset(base_va, word_off))`
  - `word = OpLoad ty_u32 word_ptr Aligned 4`
  - For `.u16`: `OpBitFieldUExtract (203) ty_u32 word half_shift 16` -> `SpirvScalarTy::U32` (or
    `I32` matching LLVM return field type).
  - For `.i16`: `OpBitFieldSExtract (202) ty_i32 (bitcast word) half_shift 16` -> `SpirvScalarTy::I32`.
  - For `.f16`: `shifted = OpShiftRightLogical ty_u32 word half_shift`;
    `pair = OpExtInst GLSL.std.450 UnpackHalf2x16 (62) ty_v2f32 shifted`;
    `val = OpCompositeExtract ty_f32 pair 0` -> `SpirvScalarTy::F32`.
- **`.i8` / `.u8`** (1-byte channel stride):
  - `total_off = byte_off + ch`
  - `word_off = total_off & !3u32`
  - `byte_shift = (total_off & 3u32) << 3` (`0, 8, 16, 24`)
  - `word = OpLoad ty_u32 (OpBitcast ptr_psb_u32 (add_u64_offset(base_va, word_off))) Aligned 4`
  - For `.u8`: `OpBitFieldUExtract (203) ty_u32 word byte_shift 8`.
  - For `.i8`: `OpBitFieldSExtract (202) ty_i32 (bitcast word) byte_shift 8`.
- **Return-field type sanity:** check `module.types.get(*ty)` is a 5-field `Struct` whose fields
  `0..4` match the expected scalar LLVM width (`i64`, `i32`/`i16`/`i8`, or `float`/`half`) and field
  `4` is `i32`. Note: `llvm_ty_to_scalar` maps `Half -> F32` and `Integer(8|16|32) -> I32`, matching
  the zero-cap representation.

> **Base-VA alignment note:** `word_off = total_off & !3u32` preserves 64-bit carry cleanly from
> `add_u64_offset(base_va, word_off)` assuming Vulkan buffer / sub-allocation base addresses are
> at least 4-byte aligned (standard Vulkan `minStorageBufferOffsetAlignment` / BDA guarantee).

### 4.4 `rawBufferStore` extended lowering (140)

- **`.i32` / `.u32` / `.f32`**: keep existing 4-byte aligned `OpStore` path.
- **`.i64`** (8-byte channel stride):
  - Resolve `args[4 + ch]` as `DxilVal::Scalar(v64, SpirvScalarTy::U64)`.
  - `lo = OpCompositeExtract ty_u32 v64 0`, `hi = OpCompositeExtract ty_u32 v64 1`.
  - Emit two 4-byte aligned `OpStore`s at `base_byte_off + ch * 8` and `base_byte_off + ch * 8 + 4`.
- **Sub-dword stores (`.i16`, `.u16`, `.f16`, `.i8`, `.u8`) — race-free atomic CAS required:**
  - **Do NOT emit non-atomic `OpLoad` + mask + `OpStore`.** Adjacent threads writing neighboring
    16-bit halves or 8-bit bytes of the same 32-bit word would silently overwrite each other.
  - Use the shared structured 4-block CAS helper `emit_cas_masked_update_u32(ptr, shift_bits, width_mask, new_bits)` (§6):
    - `desired = (expected & !(width_mask << shift_bits)) | ((new_bits & width_mask) << shift_bits)`
    - `.i16`/`.u16`: `stride = 2`, `word_off = total_off & !3`, `shift = (total_off & 2) << 3`,
      `width_mask = 0xFFFF`.
    - `.f16`: convert `f32 -> u16` via `OpCompositeConstruct ty_v2f32 (v_f32, 0.0)` +
      `OpExtInst GLSL.std.450 PackHalf2x16 (58)` + `& 0xFFFF`, then same masked CAS with
      `width_mask = 0xFFFF`.
    - `.i8`/`.u8`: `stride = 1`, `word_off = total_off & !3`, `shift = (total_off & 3) << 3`,
      `width_mask = 0xFF`.
  - **Audit sync:** update `DXOP_RAW_BUFFER_LOAD` (`dxil.rs:13131`) and `DXOP_RAW_BUFFER_STORE`
    (`dxil.rs:13178`) audit arms to call `audit_console_mem_raw_buffer_variant` so scanner and
    compiler accept/reject the exact same suffixes, masks, and alignments.

---

## 5. LLVM `FUNC_CODE_INST_ATOMICRMW` (record 38)

### 5.1 IR representation and enum

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtomicRmwOp {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Nand = 4,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

// Added to LlvmInst in dxil.rs:
AtomicRmw {
    res_id: usize,
    ty: usize,       // pointee scalar type of `ptr` (must be i32 for lowering)
    ptr: usize,
    val: usize,
    op_code: u64,    // raw LLVM RMWOperations code (validated <= 10 at lowering/audit)
    volatile: bool,
    ordering: u64,   // raw LLVM AtomicOrdering code (2..=6)
    synch_scope: u64,
},
```

### 5.2 Bitcode parsing (LLVM 3.7 record 38)

Record layout: `[ptr_rel, (ptr_ty if forward ref), val_rel, operation, volatile, ordering, synchscope]`.

1. `require_func(&mut active_func)?;`
2. Parse `(ptr, ptr_ty)` with existing `parse_value_type_pair` (`dxil.rs:3430`).
3. Verify `ops.len() >= slot + 5`, else `Err(ShaderBridgeError::Malformed("truncated DXIL ATOMICRMW record"))`.
4. Decode `val = decode_rel(ops[slot], func_next_val)` (matches `FUNC_CODE_INST_STORE` at
   `dxil.rs:2193`); note `val` carries no explicit forward type word in LLVM 3.7.
5. Read `op_code = ops[slot + 1]`, `volatile = ops[slot + 2] != 0`, `ordering = ops[slot + 3]`,
   `synch_scope = ops[slot + 4]`.
6. Resolve result `ty` from `types.get(ptr_ty)`: must be `LlvmType::Pointer(inner)`, else
   `Err(ShaderBridgeError::Malformed("DXIL ATOMICRMW pointer type is invalid"))`.
7. Allocate `res_id = func_next_val; func_next_val += 1; f.val_types.push(ty);` and push
   `LlvmInst::AtomicRmw { ... }`.
8. Remove `FUNC_CODE_INST_ATOMICRMW` from the `UnsupportedFuncRecord` arm (`dxil.rs:3008`).

> **Note:** In audit mode, malformed truncation still fails closed (`Malformed`), while unsupported
> `op_code > 10`, non-`i32` pointee type, or unsupported `ordering` (`< 2 || > 6`) are recorded
> cleanly as `DxilInstIssue` without desyncing SSA value numbering!

### 5.3 Inliner and helper-call plumbing (`dxil.rs`)

Add `LlvmInst::AtomicRmw` to all exhaustive/non-exhaustive matches alongside `LlvmInst::Store` /
`LlvmInst::Load`:
1. `instruction_result_id` (`dxil.rs:4249`): return `Some(*res_id)`.
2. `substitute_value_in_inst` (`dxil.rs:4267`): `replace(ptr); replace(val);`.
3. `inline_entry_calls` clone loop (`dxil.rs:4701`): remap `res_id`, `ptr`, and `val`.
4. `collect_dxil_ir_audit_with_desync`:
   - Taint propagation (`dxil.rs:12565`): mark `res_id` tainted if `ptr` or `val` is tainted.
   - Issue checks: emit `DxilInstIssue` keys for:
     - `"atomicrmw_unsupported_op"` (`op_code > 10`)
     - `"atomicrmw_unsupported_type"` (`!is_i32_ty(*ty)`)
     - `"atomicrmw_bad_ordering"` (`!matches!(*ordering, 2..=6)`)
     - `"atomicrmw_unsupported_pointer"` (pointer not targeting `addrspace(3)` TGSM or valid
       global PSB64 pointer).

### 5.4 Lowering rules and memory semantics

- **Operand validation:**
  - `AtomicRmwOp::from_u64(op_code)` else `UnsupportedDxil("unsupported atomicrmw operation in DXIL")`.
  - Result type `*ty` and operand `val` scalar type must be 32-bit integer (`i32` / `u32`); reject
    `i64`, `f32`, `i16`, `i8`, aggregates with `UnsupportedDxil("unsupported atomicrmw type in DXIL")`.
  - Ordering must be in `2..=6`:
    - `2` (`Monotonic`) -> `Relaxed` (`0x0`)
    - `3` (`Acquire`) -> `Acquire` (`0x2`)
    - `4` (`Release`) -> `Release` (`0x4`)
    - `5` (`AcquireRelease`) -> `AcquireRelease` (`0x8`)
    - `6` (`SequentiallyConsistent`) -> `SequentiallyConsistent` (`0x10`)
    - Otherwise fail closed with `UnsupportedDxil("unsupported atomicrmw ordering in DXIL")`.
- **Pointer target resolution & scope:**
  1. **Workgroup / TGSM (`addrspace(3)`):** resolve `ptr` via `gep_targets` / `CeGep` `[0, idx]` or
     direct `global_var_metas[ptr]` (reusing `ensure_workgroup_var`, `dxil.rs:7830`, checking
     `meta.addrspace == 3`). Emit `OP_ACCESS_CHAIN` to `ptr_wg_elem` (`SC_WORKGROUP`).
     - `scope = Scope::Workgroup (2)` (never `CrossDevice = 0`).
     - `sc_mem_bit = 0x100` (`WorkgroupMemory`).
  2. **Global PSB64 pointer:** if `use_psb64` and `vals.get(ptr)` resolves to
     `DxilVal::Scalar(addr_uvec2, SpirvScalarTy::U64)`, emit `OpBitcast ptr_psb_u32 addr_uvec2`.
     - `scope = Scope::Device (1)`.
     - `sc_mem_bit = 0x40` (`UniformMemory`).
  3. **All others** (`Function` alloca, read-only `Private` `addrspace(0)`, unknown): fail closed
     with `UnsupportedDxil("unsupported atomicrmw pointer in DXIL")`.
- **Memory semantics masks:**
  - Single-op atomics: `sem = if base_ord == 0 { 0 } else { base_ord | sc_mem_bit }`.
  - `Nand` CAS loop (`OpAtomicCompareExchange`): **never** put `Release` or `AcquireRelease` in
    `unequal_sem` (forbidden by SPIR-V/Vulkan 1.3):
    - `Monotonic` -> `eq = 0`, `uneq = 0`
    - `Acquire` -> `eq = 0x2 | sc_mem_bit`, `uneq = 0x2 | sc_mem_bit`
    - `Release` -> `eq = 0x4 | sc_mem_bit`, `uneq = 0`
    - `AcquireRelease` -> `eq = 0x8 | sc_mem_bit`, `uneq = 0x2 | sc_mem_bit`
    - `SequentiallyConsistent` -> `eq = 0x10 | sc_mem_bit`, `uneq = 0x2 | sc_mem_bit`
- **Opcode mapping (all operating on `ty_u32`, bitcasting result to `i32`):**
  - `Xchg` -> `OP_ATOMIC_EXCHANGE` (229)
  - `Add` -> `OP_ATOMIC_I_ADD` (234)
  - `Sub` -> `neg = OpISub ty_u32 c_0 val_u`, then `OP_ATOMIC_I_ADD` (234)
  - `And` -> `OP_ATOMIC_AND` (240)
  - `Or` -> `OP_ATOMIC_OR` (241)
  - `Xor` -> `OP_ATOMIC_XOR` (242)
  - `Max` -> `OP_ATOMIC_S_MAX` (238)
  - `Min` -> `OP_ATOMIC_S_MIN` (236)
  - `UMax` -> `OP_ATOMIC_U_MAX` (239)
  - `UMin` -> `OP_ATOMIC_U_MIN` (237)
  - `Nand` -> shared 4-block CAS loop (§6) computing `desired = OpNot(OpBitwiseAnd(expected, val_u))`.

---

## 6. Structured CAS Loop CFG and `spirv-val --target-env vulkan1.3` Validity

All three CAS-based operations (`xbox.global_atomic_fmax`/`fmin`, sub-dword `rawBufferStore`, and
`atomicrmw nand`) share one helper `emit_cas_loop_u32`:

```rust
/// Emits a structured 4-block OpAtomicCompareExchange loop computing `desired`
/// from `expected` via `compute_desired(ctx, expected_u32) -> desired_u32`.
/// Returns the old memory word (`u32`) in `%loop_merge`, and updates
/// `ctx.cur_block_lbl` to `%loop_merge`.
```

### 6.1 Emitted SPIR-V CFG (4 blocks, strict structured control flow)

```text
; Active block is `pre_lbl` (= ctx.cur_block_lbl)
%init = OpAtomicLoad %u32 %ptr %scope %load_sem     ; opcode 227, Relaxed (0) or Acquire | sc_bit
OpBranch %loop_hdr

%loop_hdr = OpLabel
  %expected  = OpPhi %u32 %init %pre_lbl %observed %loop_cont
  %desired   = <compute_desired(expected)>
  %no_change = OpIEqual %bool %desired %expected
  OpLoopMerge %loop_merge %loop_cont 0              ; LoopControl::None
  OpBranchConditional %no_change %loop_merge %loop_body

%loop_body = OpLabel
  %observed  = OpAtomicCompareExchange %u32 %ptr %scope %eq_sem %uneq_sem %desired %expected
  %succeeded = OpIEqual %bool %observed %expected
  OpBranchConditional %succeeded %loop_merge %loop_cont

%loop_cont = OpLabel
  OpBranch %loop_hdr

%loop_merge = OpLabel
  %old_bits  = OpPhi %u32 %expected %loop_hdr %observed %loop_body
; ctx.cur_block_lbl is now updated to %loop_merge
```

### 6.2 `spirv-val` proof checklist (every rule checked)

1. **Single entry to `%loop_hdr` from outside:** only `%pre_lbl` enters `%loop_hdr` from outside;
   only `%loop_cont` is a back-edge.
2. **`OpLoopMerge` placement:** immediately precedes `OpBranchConditional` in `%loop_hdr`.
3. **Structured exits:** `%loop_hdr -> %loop_merge` and `%loop_body -> %loop_merge` both branch to
   the enclosing loop's merge block; `%loop_body -> %loop_cont` branches to the continue target.
   No `OpSelectionMerge` is needed or emitted in `%loop_body`.
4. **SSA dominance:**
   - `%init` is defined in `%pre_lbl` (dominates `%loop_hdr`).
   - `%observed` is defined in `%loop_body`, which is the sole predecessor of `%loop_cont`, so
     `%observed` dominates the end of `%loop_cont` (valid back-edge operand in `%loop_hdr`'s `OpPhi`).
   - `%expected` is defined in `%loop_hdr` (dominates `%loop_hdr -> %loop_merge`).
   - `%observed` is defined in `%loop_body` (dominates `%loop_body -> %loop_merge`).
   - Every predecessor of `%loop_hdr` (`%pre_lbl`, `%loop_cont`) and `%loop_merge` (`%loop_hdr`,
     `%loop_body`) appears **exactly once** in its `OpPhi`.
5. **No extension capabilities:** uses only core SPIR-V 1.0 instructions (`OpAtomicLoad` 227,
   `OpAtomicCompareExchange` 230, `OpIsNan` 156, `OpLogicalNot` 168, `OpNot` 200, `OpSelect` 169,
   `OpBitcast` 124, `OpIEqual` 170, `OpFOrdGreaterThan` 186, `OpFOrdLessThan` 184, `OpPhi` 245,
   `OpLoopMerge` 246). Zero `SPV_EXT_shader_atomic_float_min_max`.
6. **Note on `load_sem`:** for `emit_cas_loop_u32`, use `load_sem = if uneq_sem != 0 { uneq_sem } else { 0 }`
   (never `Release`/`AcquireRelease`, which are invalid on `OpAtomicLoad`!).

### 6.3 `fmax` / `fmin` ordered float comparison & NaN / signed-zero semantics

Inside `compute_desired` for `fmax` / `fmin`:
1. `%cur_f = OpBitcast %f32 %expected`
2. `%better = OpFOrdGreaterThan %bool %op_f %cur_f` (for `fmax`) or `OpFOrdLessThan` (for `fmin`)
3. `%cur_nan = OpIsNan %bool %cur_f`; `%op_nan = OpIsNan %bool %op_f`;
   `%not_op_nan = OpLogicalNot %bool %op_nan`;
   `%replace_nan = OpLogicalAnd %bool %cur_nan %not_op_nan` (IEEE 754 `fmaxNum`/`fminNum`:
   non-NaN operand replaces NaN; NaN operand never corrupts a finite memory value!)
4. Signed-zero canonicalization (`fmax(-0.0, +0.0) = +0.0`, `fmin(+0.0, -0.0) = -0.0`):
   - For `fmax`: `sz_fix = (%expected == 0x8000_0000) && (%op_bits == 0x0000_0000)`
   - For `fmin`: `sz_fix = (%expected == 0x0000_0000) && (%op_bits == 0x8000_0000)`
5. `%take_op = OpLogicalOr %bool (OpLogicalOr %bool %better %replace_nan) %sz_fix`
6. `%desired_f = OpSelect %f32 %take_op %op_f %cur_f`
7. `%desired = OpBitcast %u32 %desired_f`
8. **Termination:** if `%desired == %expected` (already at extremum, `op` is NaN, both NaN, or
   equal signed zero), `%no_change` is `true` and the loop exits with zero CAS writes. Otherwise
   `%desired != %expected` strictly progresses; under uncontended execution CAS succeeds in 1
   attempt.

### 6.4 Required `dxil.rs` integration: `cur_block_lbl` and `bb_exit_lbl`

In `emit_dxil_spirv`:
1. Declare `let mut bb_exit_lbl: HashMap<usize, u32> = HashMap::new();` before the `for &bb in &cfg.rpo` loop.
2. Update `outgoing_lbl` (`dxil.rs:7219`):
   ```rust
   let outgoing_lbl = |node: NodeId| -> u32 {
       match node {
           NodeId::Real(bb) => bb_exit_lbl
               .get(&bb)
               .copied()
               .or_else(|| loop_hdr_body_lbl.get(&bb).copied())
               .unwrap_or(bb_lbls[bb]),
           NodeId::Synth(si) => synth_lbls[si],
       }
   };
   ```
3. At the start of each `for &bb in &cfg.rpo` iteration, initialize:
   ```rust
   let mut cur_block_lbl = loop_hdr_body_lbl.get(&bb).copied().unwrap_or(bb_lbls[bb]);
   ```
4. Pass `&mut cur_block_lbl` into `ConsoleMemCtx`. Whenever `emit_cas_loop_u32` completes, it sets
   `cur_block_lbl = merge_lbl`.
5. After each instruction that may update `cur_block_lbl` (or unconditionally at end of the block's
   instruction loop before `bb_insts[bb] = std::mem::take(&mut b.body)`), if
   `cur_block_lbl != loop_hdr_body_lbl.get(&bb).copied().unwrap_or(bb_lbls[bb])`, record
   `bb_exit_lbl.insert(bb, cur_block_lbl);`.
6. **Multiple CAS loops in one BB:** works automatically — loop 2 uses loop 1's `%merge_lbl` as its
   `%pre_lbl`, and `bb_exit_lbl` updates to loop 2's `%merge_lbl`.
7. **CAS loop inside an outer `loop_hdr_split` block:** `bb_hdr_term[bb]` branches into
   `loop_hdr_body_lbl[&bb]`, which is the initial `cur_block_lbl`; the outer loop's back-edge `OpPhi`
   reads `outgoing_lbl(NodeId::Real(bb))` == final `%merge_lbl`.
8. **Late `OpPhi` coercion (`dxil.rs:12162`):** appends coercion instructions to `bb_insts[pred_bb]`,
   which ends inside the final `%merge_lbl` right before `bb_term[pred_bb]` — valid SPIR-V.

---

## 7. Required `pub(crate)` exports from `dxil.rs`

Keep minimal and aligned with sibling `dxil_ops.rs`:
- Constants: `OP_CAPABILITY`, `OP_BITCAST`, `OP_BITWISE_AND`, `OP_BITWISE_OR`, `OP_BITWISE_XOR`,
  `OP_COMPOSITE_CONSTRUCT`, `OP_COMPOSITE_EXTRACT`, `OP_CONSTANT`, `OP_EXT_INST`,
  `OP_F_ORD_GREATER_THAN`, `OP_F_ORD_LESS_THAN`, `OP_I_ADD`, `OP_I_EQUAL`, `OP_I_SUB`,
  `OP_LOAD`, `OP_LOGICAL_AND`, `OP_LOGICAL_OR`, `OP_SELECT`, `OP_SHIFT_LEFT_LOGICAL`,
  `OP_SHIFT_RIGHT_LOGICAL`, `OP_STORE`, `OP_ATOMIC_EXCHANGE`, `OP_ATOMIC_COMPARE_EXCHANGE`,
  `OP_ATOMIC_I_ADD`, `OP_ATOMIC_S_MIN`, `OP_ATOMIC_U_MIN`, `OP_ATOMIC_S_MAX`, `OP_ATOMIC_U_MAX`,
  `OP_ATOMIC_AND`, `OP_ATOMIC_OR`, `OP_ATOMIC_XOR`, `OP_PHI`, `OP_LOOP_MERGE`, `OP_LABEL`,
  `OP_BRANCH`, `OP_BRANCH_CONDITIONAL`, `OP_ACCESS_CHAIN`, `MEM_ACCESS_ALIGNED`,
  `SC_PHYSICAL_STORAGE_BUFFER`, `SC_WORKGROUP`.
- Types/helpers: `DxilModule`, `LlvmFunction`, `LlvmType`, `LlvmConst`, `DxilVal`, `DxilAggElem`,
  `SpirvScalarTy`, `llvm_function_type`, `types_compatible`, `reject_u64_dxop`.
- Add `OP_ATOMIC_LOAD = 227`, `OP_IS_NAN = 156`, `OP_LOGICAL_NOT = 168`, `OP_NOT = 200`,
  `OP_BIT_FIELD_S_EXTRACT = 202`, `OP_BIT_FIELD_U_EXTRACT = 203`, `GLSL_PACK_HALF_2X16 = 58`,
  `GLSL_UNPACK_HALF_2X16 = 62` privately inside `dxil_console_mem.rs`.

---

## 8. Test plan

### 8.1 Unit / `spirv-val --target-env vulkan1.3` tests (`crates/nyxia-d3d12/tests/dxil_console_mem_tests.rs`)

All modules constructed with pure-Rust synthetic LLVM 3.7 bitcode builders (zero fixtures, zero
title data):

1. **Console memory intrinsics:**
   - `xbox.s_load_dword_with_cache` with `root_sig = None` -> emits PSB64 capability/extension,
     `OpLoad ... Aligned 4`, zero `Int64`, passes `spirv-val --target-env vulkan1.3`.
   - `xbox.global_store_dwordx3_with_cache` -> emits exactly 3 `OpStore ... Aligned 4` at offsets
     `+0`, `+4`, `+8` via `OpIAddCarry`, zero `Int64`, passes `spirv-val`.
   - `xbox.TypedLoad.i32` -> reuses handle VA resolution, emits `OpLoad ... Aligned 4`, passes
     `spirv-val`.
   - Negative tests: defined body, varargs, `fnty` mismatch, wrong arity/type -> `UnsupportedDxil`.
2. **Console global atomic intrinsics:**
   - `xbox.global_atomic_add` -> emits `OpAtomicIAdd` with `Scope::Device` (1), passes `spirv-val`.
   - `xbox.global_atomic_sub` -> emits `OpISub(0, val)` + `OpAtomicIAdd`, passes `spirv-val`.
   - `xbox.global_atomic_fmax` and `xbox.global_atomic_fmin` -> emit `OpAtomicCompareExchange` +
     `OpLoopMerge` + `OpIsNan` + `OpFOrdGreaterThan`/`OpFOrdLessThan` + `OpBitcast`, assert **NO**
     `SPV_EXT_shader_atomic_float_min_max` and **NO** `OpAtomicFMaxEXT`/`OpAtomicFMinEXT`, pass
     `spirv-val --target-env vulkan1.3`.
   - **Multi-loop & CFG tests:**
     - Two back-to-back CAS loops inside the same basic block.
     - CAS loop inside a conditional `if`/`else` branch feeding a downstream `OpPhi` (proves
       `bb_exit_lbl` updates `outgoing_lbl`!).
     - CAS loop inside an outer loop header (`loop_hdr_split`) feeding the outer loop's back-edge
       `OpPhi`.
     - All pass `spirv-val --target-env vulkan1.3`.
3. **`dx.op.rawBufferLoad` (139) & `dx.op.rawBufferStore` (140):**
   - Load `.i16`, `.u16`, `.f16`, `.i8`, `.u8` (including odd offsets `2`/`1`/`3`, mask `0xF`,
     zero `Int16`/`Float16`/`Int8`/`Int64` caps) -> pass `spirv-val`.
   - Store `.i64` (2-word aligned stores, zero `Int64` cap) -> pass `spirv-val`.
   - Store `.i16`, `.u16`, `.f16`, `.i8`, `.u8` -> assert `OpAtomicCompareExchange` + `OpLoopMerge`
     present (no non-atomic RMW race), zero `Int16`/`Float16`/`Int8` caps -> pass `spirv-val`.
   - Negative tests: `.f64`, unknown/struct suffixes, mask `> 0xF`, bad alignment (e.g., `3` for
     `.i16`, `2` for `.i64`) -> `UnsupportedDxil`.
4. **`FUNC_CODE_INST_ATOMICRMW` (38):**
   - All 11 ops (`xchg`, `add`, `sub`, `and`, `nand`, `or`, `xor`, `max`, `min`, `umax`, `umin`)
     on `addrspace(3)` TGSM scalar & array GEP (`[0, idx]`), including forward-reference `ptr` type
     word -> pass `spirv-val --target-env vulkan1.3`.
   - All orderings `2..=6` (`Monotonic`, `Acquire`, `Release`, `AcquireRelease`, `SeqCst`) -> verify
     `unequal_sem` never contains `Release`/`AcquireRelease`, pass `spirv-val`.
   - `atomicrmw` inside an inlined helper function (verifies `instruction_result_id`,
     `substitute_value_in_inst`, and `inline_entry_calls`).
   - Negative tests: `op_code == 11`, `i64`/`f32` pointee, `ordering == 0` or `7`, `alloca`
     (`Function`) pointer, read-only `Private` global pointer -> `UnsupportedDxil`.
5. **Audit-sync tests (`parse_dxil_bitcode_for_audit` + `collect_dxil_ir_audit_with_desync`):**
   - Supported new console intrinsics produce zero `external_bodyless` / `unsupported_intrinsics` hits.
   - Supported `rawBufferLoad`/`rawBufferStore` suffixes and `atomicrmw` (ops `0..=10`, `i32`, TGSM)
     produce zero audit issues.
   - Unsupported variants (`.f64`, unknown suffix, `atomicrmw op=11`, `atomicrmw i64`,
     `atomicrmw ordering=1`) produce the exact matching `DxilVariantHit` / `DxilInstIssue` keys.
6. **Existing test updates:**
   - `dxil_calls_tests.rs:2644`: remove `(38, "unsupported atomic record in DXIL")`.
   - `dxil_global_stores_tests.rs:2012`: replace `"dx.op.rawBufferStore.i64"` with
     `"dx.op.rawBufferStore.f64"`.

### 8.2 Live Vulkan 1.3 E2E tests (`crates/nyxia-d3d12/tests/vk_bridge_e2e.rs`, `#[ignore]`)

Run explicitly under the machine GPU lock (never during 0-CPU builds):
1. **Console global atomics (`add`, `sub`, `fmax`, `fmin`):** dispatch 64 threads updating a shared
   buffer via PSB64 addresses (seeded with `-1.0`, `-0.0`, `+0.0`, `NaN`, finite values) and assert
   exact final `u32` sum/difference, `fmax`, `fmin` (including NaN-ignored & signed-zero results),
   and zero Vulkan validation errors.
2. **Sub-dword `rawBufferStore` + `rawBufferLoad` race test:** dispatch 64 threads writing distinct
   adjacent `.u16`/`.f16`/`.u8` lanes inside shared 32-bit words, read back all lanes, and assert zero
   lost updates across all 64 threads and zero validation errors.
3. **TGSM `atomicrmw` (`add`, `nand`, `max`, `umin`, `xchg`):** dispatch a single workgroup of 64
   threads reducing into `addrspace(3)` TGSM via `FUNC_CODE_INST_ATOMICRMW`, barrier, store final
   results + old-value invariants to output UAV, assert exact values and zero validation errors.

### 8.3 Verification gates for the Author

- `cargo fmt --all -- --check`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
- `cargo check --workspace --all-targets --locked`
- `cargo clippy -p nyxia-d3d12 --all-targets --locked` (0 warnings in touched/new lines)
- `cargo test -p nyxia-d3d12 --locked --test dxil_console_mem_tests --test dxil_calls_tests --test dxil_global_stores_tests --test dxil_scan_tests`
- Privacy scan with 0 hits (`python tools/privacy_scan.py --self-test` and `python tools/privacy_scan.py .`)
- Confirm `spirv-val --target-env vulkan1.3` ran (not silently skipped) in test output.
