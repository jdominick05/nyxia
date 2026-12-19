# Implementation Plan: Lower DXIL `cbufferLoadLegacy` from `RootParamMeta::Constants`

Issue: `jdominick05/nyxia#207`
Branch: `feat/dxil-root-constants-cbv`

## 1. Problem Statement

`crates/nyxia-d3d12/src/dxil.rs` reserves push-constant `u32` members for `RootParamMeta::Constants`, but never inserts those slots into `cbv_sources`. Any DXIL shader that calls `dx.op.cbufferLoadLegacy` on a root-constants register fails with `ShaderBridgeError::Unsupported("CBV slot not mapped in root signature")`.

Three related bugs exist in the same code path:

1. **Missing `cbv_sources` entry**: `RootParamMeta::Constants { dword_count, .. }` pushes `dword_count` `ty_u32` push-constant members and advances `at_dwords`, dropping `shader_register`, `register_space`, and the starting `member_idx`.
2. **Missing register-space disambiguation for CBVs**: `cbv_sources` is keyed by `u32` (`shader_register` only) instead of `(u32, u32)` (`(shader_register, register_space)`), and `DxilVal::Handle` drops `space` in both `DXOP_CREATE_HANDLE` and `DXOP_CREATE_HANDLE_FROM_BINDING`. Two CBV root parameters sharing a register across different spaces (for example `Constants(b0, space=0)` and `Constants(b0, space=1)`, or `Cbv(b0, space=0)` and `Constants(b0, space=1)`) collide.
3. **Silent dropping of dynamic `regIndex`**: `DXOP_CBUFFER_LOAD_LEGACY` computes `args.get(2).and_then(|&a| get_const_u32(a)).unwrap_or(0)`, which silently treats any non-constant SSA `regIndex` as row `0`.

## 2. Push-Constant Byte-Offset Verification

Checked byte-for-byte across `crates/nyxia-d3d12/src/dxil.rs`, `crates/nyxia-d3d12/src/root_sig.rs`, `crates/nyxia-d3d12/src/cmdlist.rs`, and the pinned `gantry-host` `src/vkhost/roots.rs` (`root_layout_of` and `RootLayout::members`):

| Root parameter | `gantry-host` (`root_layout_of` / `RootLayout::members`) | `dxil.rs` push-constant block | Alignment match |
|---|---|---|---|
| `Constants { dword_count, .. }` | No pre-alignment; `dword_count` × `Member::U32` at `4 * (at + i)`; `at += dword_count` | No pre-alignment; `dword_count` × `ty_u32` at `at_dwords * 4`; `at_dwords += 1` per dword | Exact match |
| `Cbv` / `Srv` / `Uav` | `at = align(at, 4)`; `Member::UVec4` at `4 * at`; `at += 4` | `at_dwords = at_dwords.next_multiple_of(4)`; `ty_v4u32` at `at_dwords * 4`; `at_dwords += 4` | Exact match |
| `Table { ranges, .. }` | `at = align(at, 2)`; one `Member::UVec2` per range at `4 * (at + 2 * i)`; `at += 2 * ranges.len()` | `at_dwords = at_dwords.next_multiple_of(2)`; one `ty_v2u32` per range at `at_dwords * 4`; `at_dwords += 2` per range | Exact match |
| `ResourceHeap` / `SamplerHeap` | `at = align(at, 4)`; `Member::UVec4` at `4 * at`; `at += 4` | `at_dwords = at_dwords.next_multiple_of(4)`; `ty_v4u32` at `at_dwords * 4`; `at_dwords += 4` | Exact match |
| `static_samplers` (non-empty) | `at = align(at, 2)`; `Member::UVec2` at `4 * at`; `at += 2` | `at_dwords = at_dwords.next_multiple_of(2)`; `ty_v2u32` at `at_dwords * 4` | Exact match |
| Empty layout | Single `Member::U32` at offset `0` | Single `ty_u32` at offset `0` | Exact match |

Additional verified facts:
- `gantry-host`'s `RootState::constants` writes `constants.data` directly into `self.shadow[at .. at + data.len()]` with no extra padding or byte-swapping.
- `root_sig.rs::NyrsRootSignature::create_on_host` passes `shader_register`, `register_space`, and `dword_count` (and `ranges` in order) unchanged to `RootParameter::*`.
- `root_sig.rs` preserves `register_space` across `NYRS` encode/decode and D3D12 root signature parsing.
- `cmdlist.rs::record_root_constants` maintains a zero-initialized `Vec<u32>` shadow of length `dword_count`, copies validated writes into `dest_offset..dest_offset + count`, and forwards the full `shadow` slice to `host.set_root_constants`.
- `gantry-host`'s overlap check tracks `(class, register_space, first, end)`, so identical `shader_register` values in distinct `register_space`s are legal.

**Conclusion**: No changes are required in `crates/nyxia-d3d12/src/root_sig.rs` or `crates/nyxia-d3d12/src/cmdlist.rs`. All production changes live in `crates/nyxia-d3d12/src/dxil.rs`.

## 3. Exact Changes in `crates/nyxia-d3d12/src/dxil.rs`

### 3.1 Separate `CbvSource` enum (matches `dxbc.rs` convention)

Keep `BufferSource` strictly for GPU-VA-backed buffers (`RootDescriptor`, `TableSlot`) so `load_buffer_base_va` cannot be called on inline push constants (no `Result` churn and no `unreachable!()`). Add:

```rust
#[derive(Clone, Copy)]
enum CbvSource {
    Buffer(BufferSource),
    Constants {
        base_member_idx: usize,
        dword_count: u32,
    },
}
```

### 3.2 Add `space: u32` to `DxilVal::Handle`

Update `enum DxilVal`:

```rust
Handle {
    class: u8,
    register: u32,
    space: u32,
    stride: u32,
    kind: u32,
},
```

Update the two construction sites:
- `DXOP_CREATE_HANDLE`: extract `(r.register, r.space, r.stride, r.kind)` from `module.resources.iter().find(|r| r.class == class && r.range_id == range_id)`, defaulting to `(range_id, 0, 0, 0)` when absent, and store `space`.
- `DXOP_CREATE_HANDLE_FROM_BINDING`: forward the already-parsed `space` local into `DxilVal::Handle { class, register, space, stride, kind }`.

All other `DxilVal::Handle` matches (`DXOP_ANNOTATE_HANDLE`, `DXOP_CREATE_HANDLE_FOR_LIB`, `DXOP_TEXTURE_LOAD`, `DXOP_RAW_BUFFER_LOAD`/`DXOP_BUFFER_LOAD`, `DXOP_RAW_BUFFER_STORE`/`DXOP_BUFFER_STORE`, `DXOP_ATOMIC_*`, `INSERTVAL`, `load_handle_base_va`, `load_handle_desc_slot`) already use `..` or clone/mutate in place and need no behavioral changes.

### 3.3 Key `cbv_sources` by `(register, space)` and record `Constants`

Change the map type:

```rust
let mut cbv_sources: HashMap<(u32, u32), CbvSource> = HashMap::new();
```

Update all three CBV insertion sites in the push-constant layout loop:

1. `RootParamMeta::Constants`:
   ```rust
   RootParamMeta::Constants {
       shader_register,
       register_space,
       dword_count,
   } => {
       let base_member_idx = pc_member_types.len();
       for _ in 0..*dword_count {
           pc_member_types.push(ty_u32);
           pc_member_offsets.push(at_dwords * 4);
           at_dwords += 1;
       }
       cbv_sources.insert(
           (*shader_register, *register_space),
           CbvSource::Constants {
               base_member_idx,
               dword_count: *dword_count,
           },
       );
   }
   ```
   Keeping the `pc_member_types` emission as `dword_count` individual `ty_u32` members preserves exact 1:1 parity with `gantry-host`'s `RootLayout::members()`, even when multiple `Constants` parameters appear or when `at_dwords` is not 4-dword aligned.

2. `RootParamMeta::Cbv`:
   ```rust
   RootParamMeta::Cbv {
       shader_register,
       register_space,
   } => {
       at_dwords = at_dwords.next_multiple_of(4);
       let member_idx = pc_member_types.len();
       pc_member_types.push(ty_v4u32);
       pc_member_offsets.push(at_dwords * 4);
       at_dwords += 4;
       cbv_sources.insert(
           (*shader_register, *register_space),
           CbvSource::Buffer(BufferSource::RootDescriptor { member_idx }),
       );
   }
   ```

3. `RootParamMeta::Table` (`DescriptorKind::ConstantBufferView` arm):
   Capture `register_space` in the match arm and insert:
   ```rust
   cbv_sources.insert(
       (base_reg + k, *register_space),
       CbvSource::Buffer(slot),
   );
   ```

Keep `srv_sources`, `uav_sources`, and `sampler_sources` unchanged (out of scope for this slice).

### 3.4 Lazily emit `ptr_pc_u32`

After `ptr_pc_v4u32` setup in `emit_dxil_spirv`, track:

```rust
let mut ptr_pc_u32: Option<u32> = None;
let mut ensure_ptr_pc_u32 = |b: &mut SpvBuilder| -> u32 {
    *ptr_pc_u32.get_or_insert_with(|| {
        let id = b.alloc();
        SpvBuilder::emit(
            &mut b.types_consts,
            OP_TYPE_POINTER,
            &[id, SC_PUSH_CONSTANT, ty_u32],
        );
        id
    })
};
```

This avoids altering SPIR-V output for shaders that never load from root constants, works regardless of `use_psb64`, and emits the pointer type at most once per module (matching the existing `ensure_carry_struct` pattern).

### 3.5 Lower `DXOP_CBUFFER_LOAD_LEGACY` for `CbvSource::Constants`

Extract `register` and `space` from `DxilVal::Handle`, look up `cbv_sources.get(&(register, space)).copied()`, and require `args.get(2)` (`regIndex`).

Match on `cb_src`:

- **`CbvSource::Buffer(buf_src)`**:
  Keep the existing PSB64 `load_buffer_base_va` path unchanged (still preserving `.f32` vs default 32-bit `U32` behavior).

- **`CbvSource::Constants { base_member_idx, dword_count }`**:
  Classify the overload from `cname`:
  - `.f32` → 4 × `SpirvScalarTy::F32` (load `u32`, `OpBitcast` to `ty_f32`; tail zero = `c_f32_0`).
  - `.i32` / `.u32` → 4 × `SpirvScalarTy::U32` (load `u32` directly; tail zero = `c_u32_0`). This matches `DXOP_RAW_BUFFER_LOAD` and the existing `cbufferLoadLegacy` `U32` convention, which `coerce_scalar` and integer ops seamlessly accept as `I32`/`U32`.
  - `.i64` → 2 × `SpirvScalarTy::U64` (`uvec2`, zero `Int64` capability!). Verify `module.types.get(*ty)` is a 2-element struct of `Integer(64)` (returning `ShaderBridgeError::Malformed` otherwise), load `(lo_dword, hi_dword)` pairs per lane, and pack with `pack_u64(&mut b, lo, hi)` (using `c_u32_0` for any OOB half).
  - `.f64` / `.i16` / `.f16` (or any other suffix) → return `ShaderBridgeError::UnsupportedDxil("unsupported cbufferLoadLegacy element type in DXIL")` rather than silently returning wrong-width `4 × u32`.

  Define a tiny local helper `load_pc_u32(b, member_idx, u32_consts)`:
  ```rust
  let p_ty = ensure_ptr_pc_u32(b);
  let m_c = get_u32_const(b, u32_consts, member_idx as u32);
  let ptr = b.alloc();
  SpvBuilder::emit(&mut b.body, OP_ACCESS_CHAIN, &[p_ty, ptr, var_pc, m_c]);
  let val = b.alloc();
  SpvBuilder::emit(&mut b.body, OP_LOAD, &[ty_u32, val, ptr]);
  val
  ```

  Now handle `reg_idx_vid = *args.get(2).ok_or(ShaderBridgeError::Malformed("cbufferLoadLegacy missing regIndex"))?;`:

  1. **Compile-time constant `regIndex`** (`let Some(reg_idx) = get_const_u32(reg_idx_vid)`):
     - `row_base = reg_idx.checked_mul(4)`.
     - For each dword lane `d_off in 0..4`:
       - `let dword_idx = row_base.and_then(|rb| rb.checked_add(d_off));`
       - If `dword_idx.is_some_and(|d| d < dword_count)`:
         `dwords[d_off] = load_pc_u32(&mut b, base_member_idx + d as usize, &mut u32_consts);`
       - Else:
         `dwords[d_off] = c_u32_0;` (no `OpAccessChain` emitted — zero OOB push-constant access).
     - Convert `dwords` into `fields`:
       - `.f32`: for each `w`, if `w == c_u32_0` use `c_f32_0`, else emit `OP_BITCAST` to `ty_f32`.
       - `.i32`/`.u32`: `(w, SpirvScalarTy::U32)`.
       - `.i64`: for `lane in 0..2`, `pack_u64(&mut b, dwords[lane * 2], dwords[lane * 2 + 1])` (or `c_v2u32_0` if both halves are `c_u32_0`), `SpirvScalarTy::U64`.

  2. **Dynamic (non-constant SSA) `regIndex`**:
     - Resolve `reg_idx_vid` via `resolve_val`, call `reject_u64_dxop`, and coerce to `SpirvScalarTy::U32` (`reg_u`).
     - Compute `row_count = dword_count.div_ceil(4)`.
     - If `row_count == 0`, return four `c_u32_0` lanes immediately (zero push-constant accesses).
     - Precompute one `OP_I_EQUAL` boolean per row (`row_eq[row] = (reg_u == row)`) so comparisons are shared across all 4 lanes.
     - For each dword lane `d_off in 0..4`:
       - Start with `acc = c_u32_0`.
       - For `row in 0..row_count`:
         - `let d = row * 4 + d_off;`
         - If `d >= dword_count`, skip (preserves `c_u32_0` for tail lanes!).
         - `let v = load_pc_u32(&mut b, base_member_idx + d as usize, &mut u32_consts);`
         - Emit `acc = OP_SELECT ty_u32 row_eq[row] v acc`.
       - Note: out-of-bounds `regIndex >= row_count` (including negative `i32` values wrapped to large `u32`), out-of-bounds tail lanes `d >= dword_count`, and `dword_count == 0` all deterministically evaluate to typed `0` with zero OOB reads.
     - Convert `dwords` into `fields` exactly as in the constant case (bitcasting to `f32` once per lane after selection for `.f32`, packing two `uvec2` lanes for `.i64`).

  **Why `OpSelect` over individual `u32` members instead of `[u32; N]`?**
  - Keeps the push-constant struct layout 100% member-for-member identical to `gantry-host`'s `RootLayout::members()` (no `ArrayStride 4` divergence).
  - Avoids dynamic push-constant indexing quirks across Vulkan drivers.
  - Bounds-checks every tail lane and OOB row by construction (`d < dword_count` enforced in Rust at compile time).
  - Small and branchless: D3D12 caps a single `Constants` parameter at `64` dwords (`row_count <= 16`).

### 3.6 `dx.op.cbufferLoad` (opcode 58) & existing limitations (out of scope)

- `dxil.rs` currently defines only `DXOP_CBUFFER_LOAD_LEGACY = 59`; `dx.op.cbufferLoad` (opcode 58, byte-offset variant) is not implemented anywhere in the repository and is intentionally left out of scope for this slice.
- `DXOP_CREATE_HANDLE` currently uses `r.register` from `dx.resources` and ignores the `index` argument (`args.get(3)`), which works for single-register `b#` ranges (`count == 1`); changing multi-element handle array indexing is out of scope so existing SRV/UAV behavior is untouched.
- `DXOP_CBUFFER_LOAD_LEGACY` on `CbvSource::Buffer` (VA-backed `Cbv`/`TableSlot`) still uses `get_const_u32(...).unwrap_or(0)` and is left unchanged in this slice; it can be addressed separately if dynamic row indexing on VA-backed CBVs is needed.

## 4. Test Plan

Create `crates/nyxia-d3d12/tests/dxil_root_constants_tests.rs` using the same pure-Rust LLVM 3.7 / DXIL / DXBC builder and `spirv-val --target-env vulkan1.3` validation pattern used in `crates/nyxia-d3d12/tests/dxil_alloca_gload_tests.rs`, plus the `VkHost` E2E pattern from `crates/nyxia-d3d12/tests/dxil_cfg_tests.rs`.

All generated SPIR-V modules must assert:
- Valid `SPIRV_MAGIC` header.
- Zero `OpCapability Int64` instructions.
- `spirv-val --target-env vulkan1.3` passes (skipping cleanly only if `spirv-val` is not installed).
- Push-constant struct `MemberDecorate Offset` values match the exact expected byte offsets from `gantry-host`'s `root_layout_of`.

Planned tests:

1. **`root_constants_multi_row_i32_and_f32_spirv`**
   - Root sig: `Srv(t0, 0) + Uav(u0, 0) + Constants(b0, 0, 16)`.
   - Push-constant offsets asserted: `Srv` at `0` (`uvec4`), `Uav` at `16` (`uvec4`), `Constants` dwords `0..16` at `32, 36, ..., 92` (`u32`).
   - Compute shader reads rows `0..3` via both `cbufferLoadLegacy.i32` and `cbufferLoadLegacy.f32`, bitcasts/combines, and stores via `rawBufferStore` to `u0`.
   - Asserts `OpAccessChain` targets push-constant members `2..18` directly with no `OpSelect`.

2. **`root_constants_non_multiple_of_4_tail_zero_fill`**
   - Root sig: `Srv(t0, 0) + Uav(u0, 0) + Constants(b0, 0, 6)`.
   - Compute shader reads row `0` (dwords `0..3`) and row `1` (dwords `4..5` + tail lanes `6..7`), plus row `2` (all OOB → zero).
   - Asserts push-constant `OpAccessChain` indices are strictly in `2..8` (never `8` or `9` or higher) and that tail lanes emit `OpConstant 0` without any push-constant load.

3. **`root_constants_dynamic_reg_index_spirv`**
   - Root sig: `Srv(t0, 0) + Uav(u0, 0) + Constants(b0, 0, 6)`.
   - Compute shader loads dynamic `regIndex` from `threadId.x` (or SRV `t0`), passes it to `cbufferLoadLegacy.i32` and `.f32`, and writes the 4 lanes to `u0`.
   - Asserts `OpIEqual` + `OpSelect` chain is emitted, all push-constant `OpAccessChain` member indices stay within `2..8` (never `8`/`9`), and `spirv-val --target-env vulkan1.3` succeeds with zero `Int64`.

4. **`root_constants_multi_space_and_mixed_cbv`**
   - Root sig: `Constants(b0, space=0, 4) + Cbv(b1, space=0) + Constants(b0, space=1, 4) + Uav(u0, space=0)`.
   - Also cover a non-4-dword-aligned `Constants` boundary (for example `Constants(b0, 0, 3) + Constants(b1, 0, 5) + Uav(u0, 0)` asserting `b1` starts at byte offset `12`, NOT `16`, and `Table` followed by `Constants` starting at byte offset `8`).
   - Compute shader uses `createHandle` / `createHandleFromBinding` across `(b0, space=0)`, `(b1, space=0)`, and `(b0, space=1)` simultaneously.
   - Asserts `(b0, 0)` loads members `0..4`, `(b1, 0)` uses the PSB64 VA path from member `4`, and `(b0, 1)` loads members `5..9` with zero cross-space collision.

5. **`root_constants_i64_and_unsupported_element_types`**
   - Verifies `cbufferLoadLegacy.i64` packs `{ uvec2, uvec2 }` from 4 push-constant `u32`s with zero `Int64` capability (including tail-zero half when `dword_count = 3`).
   - Verifies `cbufferLoadLegacy.f64` / `.i16` / `.f16` on a `Constants` CBV returns `ShaderBridgeError::UnsupportedDxil`.
   - Verifies unmapped `(b0, space=2)` fails with `ShaderBridgeError::Unsupported`.

6. **`root_constants_vk_e2e`** (`#[ignore = "requires Vulkan 1.3 ICD"]`)
   - Root sig: `Srv(t0, 0) + Uav(u0, 0) + Constants(b0, 0, 16)`.
   - Creates `VkHost` with validation enabled, recording `baseline = validation_errors()`.
   - Allocates default SRV buffer, default UAV buffer, and readback buffer; encodes `NYRS` root signature and creates compute PSO.
   - Calls `set_compute_root_signature`, `set_compute_root_shader_resource_view` (slot 0), `set_compute_root_unordered_access_view` (slot 1), and `set_compute_root_32bit_constants` (slot 2, all 16 dwords — testing both `i32` patterns and `f32` bit patterns across rows `0..3`).
   - Dispatches, barriers UAV to `COPY_SOURCE`, copies to readback buffer, waits on fence, reads back all 16 dwords, asserts exact bitwise equality for every dword, releases COM objects, and asserts `validation_errors().saturating_sub(baseline) == 0`.

## 5. Verification Commands (for Implementer)

- `cargo test -p nyxia-d3d12 --test dxil_root_constants_tests`
- `cargo test -p nyxia-d3d12 --test dxil_tests --test dxil_alloca_gload_tests --test dxil_cfg_tests --test dxil_i64_ops_tests`
- `cargo test -p nyxia-d3d12 --test dxil_root_constants_tests -- --ignored` (on a Vulkan 1.3 ICD / lavapipe runner)
