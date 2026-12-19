# D3D12 Pipeline State Stream Plan (`ID3D12Device2::CreatePipelineState`, slot 47 — issue #226)

## 1. Context, provenance, and scope

Branch: `feat/d3d12-pipeline-state-stream`. This 0-CPU Planner inspected repository source files and
public Microsoft Direct3D 12 documentation only. No builds, tests, `cargo`/`rustc` invocations,
commits, pushes, or writes outside this design document were performed.

Clean-room provenance: all enum values, struct layouts, alignment rules, and validation semantics
derive solely from public Microsoft Win64 D3D12 documentation and this repository's existing
conventions. No title names, machine paths, raw bytecode sizes, raw addresses, or external
repository references appear in this plan or in the planned implementation/tests.

### 1.1 Exclusive file ownership

The Author edits only the following files (zero overlap with `dxil.rs`, `dxil_scan.rs`, `dxbc.rs`,
`nyxia-hle`, or `nyxia-app`):

- `designs/d3d12-pipeline-state-stream-plan.md` (this plan)
- `crates/nyxia-d3d12/src/types.rs`
- `crates/nyxia-d3d12/src/device.rs`
- `crates/nyxia-d3d12/src/device_stubs.rs` (remove the slot-47 `E_NOTIMPL` stub)
- `crates/nyxia-d3d12/src/trace.rs` (privacy-safe slot-47 trace formatter and bounded emitter)
- `crates/nyxia-d3d12/tests/pipeline_stream_tests.rs` (new clean-room synthetic test suite)

### 1.2 Verified baseline

- `crates/nyxia-d3d12/src/device.rs`:
  - `ID3D12DeviceVtbl::create_pipeline_state` (slot 47) is currently declared as a 4-register stub
    `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT` and wired in
    `device_vtbl!` to `device_stubs::dev_create_pipeline_state` for both `DEVICE_VTBL` and
    `XBOX_DEVICE_VTBL`.
  - Slot 11 (`dev_create_compute_pipeline_state`) and Xbox slot 62
    (`dev_xbox_create_compute_pipeline_state_x`) already share
    `validate_compute_pipeline_state` and `create_compute_pipeline_state_object`, which handles
    shader caching, opt-in `NYXIA_TRACE_D3D12` PSO diagnostics (`trace_pso_diag`), and
    `record_successful_compute_pso()`.
  - Slot 10 (`dev_create_graphics_pipeline_state`) currently keeps validation, shader compilation,
    graphics pipeline creation, paired Vertex/Pixel `trace_pso_diag` events, and
    `record_successful_graphics_pso()` inline.
- `crates/nyxia-d3d12/src/device_stubs.rs`:
  - Slot 47 is `hresult_notimpl_stub!(dev_create_pipeline_state, 47, "CreatePipelineState")`.
- `crates/nyxia-d3d12/src/types.rs`:
  - Already defines `D3D12_SHADER_BYTECODE`, `D3D12_COMPUTE_PIPELINE_STATE_DESC`,
    `D3D12_GRAPHICS_PIPELINE_STATE_DESC`, `D3D12_INPUT_ELEMENT_DESC`, `D3D12_INPUT_LAYOUT_DESC`,
    `D3D12_RENDER_TARGET_BLEND_DESC`, `D3D12_BLEND_DESC`, `D3D12_RASTERIZER_DESC`,
    `D3D12_DEPTH_STENCILOP_DESC`, `D3D12_DEPTH_STENCIL_DESC`, and `DXGI_SAMPLE_DESC`.
  - `D3D12_BLEND_DESC::default()`, `D3D12_RASTERIZER_DESC::default()`,
    `D3D12_DEPTH_STENCIL_DESC::default()`, `D3D12_INPUT_LAYOUT_DESC::default()`, and
    `DXGI_SAMPLE_DESC::default()` (`count: 1, quality: 0`) already match public D3D12 defaults.
- `crates/nyxia-d3d12/tests/xbox_device_tests.rs`:
  - Asserts `assert_slot_offset!(47, create_pipeline_state);`. Changing the field's function
    pointer signature keeps its size at 8 bytes and its vtable offset unchanged.
- Existing clean-room shader fixtures under `crates/nyxia-d3d12/tests/fixtures/` include
  `fill_cs_6_0.dxil`, `tri_vs_6_0.dxil`, and `tri_ps_6_0.dxil`.

### 1.3 Non-goals

- Supporting GS, HS, DS, AS, MS, Stream Output, View Instancing, `DEPTH_STENCIL2`, `RASTERIZER1`,
  `RASTERIZER2`, or `SERIALIZED_ROOT_SIGNATURE` subobjects (all fail closed with `E_NOTIMPL`).
- Supporting non-zero `DEPTH_STENCIL1::depth_bounds_test_enable` or non-zero `IB_STRIP_CUT_VALUE`
  (fail closed with `E_NOTIMPL`).
- Supporting `CACHED_PSO` blob replay (accepted/ignored after null-vs-size validation, matching
  slots 10 and 11).
- Changing Xbox-origin vs Windows-origin dispatch for slot 47: both origins expose the public
  `ID3D12Device2::CreatePipelineState` contract on slot 47.

---

## 2. Public Win64 ABI types and constants (`crates/nyxia-d3d12/src/types.rs`)

### 2.1 Stream descriptor

```rust
/// `D3D12_PIPELINE_STATE_STREAM_DESC` (16 bytes, align 8 on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_PIPELINE_STATE_STREAM_DESC {
    /// Size of the subobject stream buffer in bytes.
    pub size_in_bytes: usize,
    /// Pointer to the pointer-aligned (`align_of::<*mut c_void>()`) subobject stream.
    pub p_pipeline_state_subobject_stream: *mut c_void,
}
```

### 2.2 Subobject type discriminant constants

`pub type D3D12_PIPELINE_STATE_SUBOBJECT_TYPE = u32;`

Values match public Microsoft Direct3D 12 documentation (note value `23` is intentionally
unassigned/reserved between `VIEW_INSTANCING = 22` and `AS = 24`):

| Value | Constant |
|------:|----------|
| `0` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE` |
| `1` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS` |
| `2` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS` |
| `3` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS` |
| `4` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS` |
| `5` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS` |
| `6` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS` |
| `7` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT` |
| `8` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND` |
| `9` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK` |
| `10` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER` |
| `11` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL` |
| `12` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT` |
| `13` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE` |
| `14` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY` |
| `15` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS` |
| `16` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT` |
| `17` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC` |
| `18` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK` |
| `19` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO` |
| `20` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS` |
| `21` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1` |
| `22` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING` |
| `23` | *(reserved / unassigned — reject as `E_INVALIDARG`)* |
| `24` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS` |
| `25` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS` |
| `26` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2` |
| `27` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1` |
| `28` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2` |
| `29` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE` |
| `30` | `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MAX_VALID` |

### 2.3 Additional POD structs needed for supported/validated subobjects

```rust
/// `D3D12_RT_FORMAT_ARRAY` (36 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_RT_FORMAT_ARRAY {
    pub rt_formats: [DXGI_FORMAT; 8],
    pub num_render_targets: u32,
}

/// `D3D12_CACHED_PIPELINE_STATE` (16 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_CACHED_PIPELINE_STATE {
    pub p_cached_blob: *const c_void,
    pub cached_blob_size_in_bytes: usize,
}

impl Default for D3D12_CACHED_PIPELINE_STATE {
    fn default() -> Self {
        Self {
            p_cached_blob: std::ptr::null(),
            cached_blob_size_in_bytes: 0,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC1` (56 bytes, align 4).
///
/// The first 52 bytes match `D3D12_DEPTH_STENCIL_DESC` field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12_DEPTH_STENCIL_DESC1 {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: D3D12_DEPTH_STENCILOP_DESC,
    pub back_face: D3D12_DEPTH_STENCILOP_DESC,
    pub depth_bounds_test_enable: i32,
}
```

Include `Default` for `D3D12_DEPTH_STENCIL_DESC1` mirroring `D3D12_DEPTH_STENCIL_DESC::default()`
with `depth_bounds_test_enable: 0`, and a helper `prefix(&self) -> D3D12_DEPTH_STENCIL_DESC`.

Unsupported subobject structs (`STREAM_OUTPUT`, `VIEW_INSTANCING`, `DEPTH_STENCIL2`,
`RASTERIZER1`, `RASTERIZER2`, `SERIALIZED_ROOT_SIGNATURE`) do not need full Rust struct
definitions in `types.rs`; the parser keeps their verified Win64 `(payload_align, payload_size)`
pairs so it can accurately advance past them and detect trailing duplicates or `CS`+graphics
conflicts before returning `E_NOTIMPL`.

---

## 3. Exact Win64 stream ABI layout and parser design

### 3.1 Framing rule (matches `CD3DX12_PIPELINE_STATE_STREAM_SUBOBJECT`)

On Win64 (`STREAM_ALIGN = align_of::<*mut c_void>() == 8`):

1. Each subobject begins at a `cursor` aligned to `STREAM_ALIGN` (8 bytes).
2. The first 4 bytes at `cursor` are the `u32` `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` discriminant.
3. The payload starts at `payload_off = checked_align_up(cursor + 4, payload_align)`:
   - When `payload_align == 4`: **0 bytes** of padding after the discriminant (`cursor + 4`).
   - When `payload_align == 8`: **4 bytes** of padding after the discriminant (`cursor + 8`).
4. The payload ends at `payload_end = payload_off.checked_add(payload_size)`.
5. The next subobject starts at `next_cursor = checked_align_up(payload_end, STREAM_ALIGN)`:
   - Any tail padding required to reach an 8-byte boundary sits between `payload_end` and
     `next_cursor`.

Critical trap avoided: **`DXGI_SAMPLE_DESC` has natural alignment 4 (not 8)** even though its
size is 8 bytes. Its payload starts at `cursor + 4`, ends at `cursor + 12`, and has 4 bytes of
tail padding to `cursor + 16`. Similarly, `D3D12_BLEND_DESC` has alignment 4, size 328
(`8 + 8 * 40`, where each `D3D12_RENDER_TARGET_BLEND_DESC` has 3 bytes of internal trailing pad
after `render_target_write_mask: u8`), so its payload starts at `cursor + 4`, ends at
`cursor + 332`, and has 4 bytes of tail padding to `cursor + 336`.

### 3.2 Complete subobject layout table (Win64)

| Id | Subobject | Payload type | Align | Payload size | Payload offset | Payload end | Tail pad | Total size | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | `ROOT_SIGNATURE` | `*mut c_void` | 8 | 8 | +8 | +16 | 0 | 16 | Supported (required) |
| 1 | `VS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Supported (graphics) |
| 2 | `PS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Supported (graphics) |
| 3 | `DS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |
| 4 | `HS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |
| 5 | `GS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |
| 6 | `CS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Supported (compute) |
| 7 | `STREAM_OUTPUT` | `D3D12_STREAM_OUTPUT_DESC` | 8 | 32 | +8 | +40 | 0 | 40 | Unsupported (`E_NOTIMPL`) |
| 8 | `BLEND` | `D3D12_BLEND_DESC` | 4 | 328 | +4 | +332 | 4 | 336 | Supported (graphics) |
| 9 | `SAMPLE_MASK` | `u32` | 4 | 4 | +4 | +8 | 0 | 8 | Supported (graphics) |
| 10 | `RASTERIZER` | `D3D12_RASTERIZER_DESC` | 4 | 44 | +4 | +48 | 0 | 48 | Supported (graphics) |
| 11 | `DEPTH_STENCIL` | `D3D12_DEPTH_STENCIL_DESC` | 4 | 52 | +4 | +56 | 0 | 56 | Supported (graphics) |
| 12 | `INPUT_LAYOUT` | `D3D12_INPUT_LAYOUT_DESC` | 8 | 16 | +8 | +24 | 0 | 24 | Supported (graphics) |
| 13 | `IB_STRIP_CUT_VALUE` | `u32` | 4 | 4 | +4 | +8 | 0 | 8 | `0` accepted; `1\|2` -> `E_NOTIMPL`; `>2` -> `E_INVALIDARG` |
| 14 | `PRIMITIVE_TOPOLOGY` | `u32` | 4 | 4 | +4 | +8 | 0 | 8 | `1\|2\|3` supported; `4` (patch) -> `E_NOTIMPL`; `0\|>4` -> `E_INVALIDARG` |
| 15 | `RENDER_TARGET_FORMATS` | `D3D12_RT_FORMAT_ARRAY` | 4 | 36 | +4 | +40 | 0 | 40 | Supported (graphics, `num <= 8`) |
| 16 | `DEPTH_STENCIL_FORMAT` | `DXGI_FORMAT` (`u32`) | 4 | 4 | +4 | +8 | 0 | 8 | Supported (graphics) |
| 17 | `SAMPLE_DESC` | `DXGI_SAMPLE_DESC` | 4 | 8 | +4 | +12 | 4 | 16 | Supported (graphics, `count >= 1`) |
| 18 | `NODE_MASK` | `u32` | 4 | 4 | +4 | +8 | 0 | 8 | Supported (both) |
| 19 | `CACHED_PSO` | `D3D12_CACHED_PIPELINE_STATE` | 8 | 16 | +8 | +24 | 0 | 24 | Ignored (both; null ptr + nonzero size -> `E_INVALIDARG`) |
| 20 | `FLAGS` | `u32` | 4 | 4 | +4 | +8 | 0 | 8 | Supported (both) |
| 21 | `DEPTH_STENCIL1` | `D3D12_DEPTH_STENCIL_DESC1` | 4 | 56 | +4 | +60 | 4 | 64 | `depth_bounds_test_enable == 0` lowered; `!= 0` -> `E_NOTIMPL` |
| 22 | `VIEW_INSTANCING` | `D3D12_VIEW_INSTANCING_DESC` | 8 | 24 | +8 | +32 | 0 | 32 | Unsupported (`E_NOTIMPL`) |
| 23 | *(reserved)* | — | — | — | — | — | — | — | Unknown (`E_INVALIDARG`) |
| 24 | `AS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |
| 25 | `MS` | `D3D12_SHADER_BYTECODE` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |
| 26 | `DEPTH_STENCIL2` | `D3D12_DEPTH_STENCIL_DESC2` | 4 | 60 | +4 | +64 | 0 | 64 | Unsupported (`E_NOTIMPL`) |
| 27 | `RASTERIZER1` | `D3D12_RASTERIZER_DESC1` | 4 | 44 | +4 | +48 | 0 | 48 | Unsupported (`E_NOTIMPL`) |
| 28 | `RASTERIZER2` | `D3D12_RASTERIZER_DESC2` | 4 | 40 | +4 | +44 | 4 | 48 | Unsupported (`E_NOTIMPL`) |
| 29 | `SERIALIZED_ROOT_SIGNATURE` | `D3D12_SERIALIZED_ROOT_SIGNATURE_DESC` | 8 | 16 | +8 | +24 | 0 | 24 | Unsupported (`E_NOTIMPL`) |

Note on `DEPTH_STENCIL_DESC2` size check: `depth_enable` (4) + `depth_write_mask` (4) +
`depth_func` (4) + `stencil_enable` (4) + 2 × `D3D12_DEPTH_STENCILOP_DESC1` (2 × 20 = 40; four
`u32` + two `u8` + 2 bytes pad) + `depth_bounds_test_enable` (4) = 60 bytes, align 4.

Note on `D3D12_STREAM_OUTPUT_DESC` size check: ptr (8) + `u32` (4) + pad (4) + ptr (8) + `u32` (4)
+ `u32` (4) = 32 bytes, align 8.

Note on `D3D12_VIEW_INSTANCING_DESC` size check: `u32` (4) + pad (4) + ptr (8) + `u32` (4) + tail
pad (4) = 24 bytes, align 8.

Compile-time assertions (`const _: () = assert!(...)`) should be added in `types.rs` (or unit tests)
for every existing and new struct listed above to guarantee exact Win64 field layout.

### 3.3 Two-phase validation and precedence order

#### Phase 0: Top-level pointer and device checks

1. `trace_device_slot(47, "CreatePipelineState", this);`
2. If `pp_pipeline_state.is_null()` -> return `E_POINTER`.
3. If `!(pp_pipeline_state as usize).is_multiple_of(align_of::<*mut c_void>())` -> return `E_INVALIDARG`.
4. Zero `*pp_pipeline_state = std::ptr::null_mut()`.
5. If `!is_active_device(this)` -> return `E_INVALIDARG`.
6. Resolve `dev = unsafe { ID3D12Device::from_raw(this) }` (else `E_INVALIDARG`).
7. If `desc.is_null()` -> return `E_INVALIDARG`.
8. Copy `stream_desc = unsafe { std::ptr::read_unaligned(desc) }`.
9. If `stream_desc.size_in_bytes == 0 || stream_desc.p_pipeline_state_subobject_stream.is_null()` ->
   return `E_INVALIDARG`.
10. If `stream_desc.size_in_bytes > isize::MAX as usize` -> return `E_INVALIDARG`.
11. If `!(stream_desc.p_pipeline_state_subobject_stream as usize).is_multiple_of(align_of::<*mut c_void>())`
    -> return `E_INVALIDARG`.
12. Check `(stream_desc.p_pipeline_state_subobject_stream as usize).checked_add(stream_desc.size_in_bytes).is_some()`
    (else `E_INVALIDARG`).

#### Phase 1: Full sequential stream scan (`parse_pipeline_state_stream`)

Maintain `seen_mask: u32 = 0`, `saw_unsupported: bool = false`, and optional parsed fields.
Read each subobject directly via `ptr::read_unaligned(base.add(off).cast::<T>())` after bounds
checking — never construct a `&[u8]` slice spanning unparsed bytes.

For `while cursor < size_in_bytes`:

1. Require `size_in_bytes - cursor >= 4` (else `E_INVALIDARG`).
2. Read `subobject_type: u32` at `cursor`.
3. Reject unknown/reserved discriminants (`subobject_type == 23 || subobject_type >= 30`) with
   `E_INVALIDARG`.
4. Duplicate check: `bit = 1u32 << subobject_type`. If `seen_mask & bit != 0` -> `E_INVALIDARG`.
   Record `seen_mask |= bit`.
5. Alias-family conflict checks (`E_INVALIDARG`):
   - At most one of `{DEPTH_STENCIL (11), DEPTH_STENCIL1 (21), DEPTH_STENCIL2 (26)}`.
   - At most one of `{RASTERIZER (10), RASTERIZER1 (27), RASTERIZER2 (28)}`.
6. Look up `(payload_align, payload_size)` for `subobject_type`.
7. Compute `payload_off = checked_align_up(cursor + 4, payload_align)` and
   `payload_end = payload_off.checked_add(payload_size)` (overflow -> `E_INVALIDARG`).
8. Bounds check: if `payload_end > size_in_bytes` -> `E_INVALIDARG` (truncated payload).
9. Decode/validate payload per type:
   - Supported types copy their `#[repr(C)]` value via `read_unaligned`.
   - `CACHED_PSO`: if `p_cached_blob.is_null() && cached_blob_size_in_bytes != 0` ->
     `E_INVALIDARG`.
   - `INPUT_LAYOUT`: if `num_elements > 0 && input_element_descs.is_null()` -> `E_INVALIDARG`.
   - `RENDER_TARGET_FORMATS`: if `num_render_targets > 8` -> `E_INVALIDARG`.
   - `SAMPLE_DESC`: if `count == 0` -> `E_INVALIDARG`.
   - `IB_STRIP_CUT_VALUE`: `0` ok; `1 | 2` sets `saw_unsupported = true`; `> 2` -> `E_INVALIDARG`.
   - `PRIMITIVE_TOPOLOGY`: `1 | 2 | 3` ok; `4` (patch) sets `saw_unsupported = true`;
     `0 | > 4` -> `E_INVALIDARG`.
   - `DEPTH_STENCIL1`: if `depth_bounds_test_enable != 0` sets `saw_unsupported = true`, else
     stores `desc.prefix()`.
   - Unsupported types (`3, 4, 5, 7, 22, 24, 25, 26, 27, 28, 29`): set `saw_unsupported = true`.
10. Advance `next_cursor = checked_align_up(payload_end, align_of::<*mut c_void>())` (overflow ->
    `E_INVALIDARG`).
11. Trailing garbage check: if `next_cursor > size_in_bytes && payload_end < size_in_bytes` ->
    `E_INVALIDARG`. (Allows both standard `align(8)`-padded streams where `next_cursor ==
    size_in_bytes` and tightly packed final payloads where `payload_end == size_in_bytes`, while
    rejecting 1..3-byte dangling tails.)
12. Set `cursor = next_cursor`.

Because duplicate subobject types fail immediately, the loop terminates in at most 29 iterations.

#### Phase 2: Pipeline classification and precedence

1. Compute stage flags:
   - `has_cs = seen_mask & (1 << CS) != 0`
   - `has_gfx_shader = seen_mask & ((1 << VS) | (1 << PS) | (1 << DS) | (1 << HS) | (1 << GS) | (1 << AS) | (1 << MS)) != 0`
   - `has_gfx_only_state = seen_mask & ((1 << STREAM_OUTPUT) | (1 << BLEND) | (1 << SAMPLE_MASK) | (1 << RASTERIZER) | (1 << DEPTH_STENCIL) | (1 << INPUT_LAYOUT) | (1 << IB_STRIP_CUT_VALUE) | (1 << PRIMITIVE_TOPOLOGY) | (1 << RENDER_TARGET_FORMATS) | (1 << DEPTH_STENCIL_FORMAT) | (1 << SAMPLE_DESC) | (1 << DEPTH_STENCIL1) | (1 << VIEW_INSTANCING) | (1 << DEPTH_STENCIL2) | (1 << RASTERIZER1) | (1 << RASTERIZER2)) != 0`
2. **Mixed compute + graphics**: if `has_cs && (has_gfx_shader || has_gfx_only_state)` -> return
   `E_INVALIDARG` *(takes precedence over `E_NOTIMPL` for cases like `CS + GS`)*.
3. **Unsupported subobjects**: if `saw_unsupported` -> return `E_NOTIMPL`.
4. **Compute route**: if `has_cs`:
   - Assemble `D3D12_COMPUTE_PIPELINE_STATE_DESC` with:
     - `root_signature: root_signature.unwrap_or(null_mut())`
     - `cs`
     - `node_mask: node_mask.unwrap_or(0)`
     - `cached_pso: null()` / `cached_pso_size: 0`
     - `flags: flags.unwrap_or(0)`
   - Delegate to existing `validate_compute_pipeline_state(&desc)` and
     `create_compute_pipeline_state_object(dev, &desc, root_sig, &rs_meta)`.
5. **Graphics route**: else if `vs.is_some() || ps.is_some()`:
   - Require both `vs` and `ps` present (else `E_INVALIDARG`).
   - Assemble `D3D12_GRAPHICS_PIPELINE_STATE_DESC` using D3D12 defaults for omitted optional
     subobjects:
     - `root_signature: root_signature.unwrap_or(null_mut())`
     - `vs`, `ps`
     - `blend_state: blend.unwrap_or_default()`
     - `sample_mask: sample_mask.unwrap_or(u32::MAX)`
     - `rasterizer_state: rasterizer.unwrap_or_default()`
     - `depth_stencil_state: depth_stencil.unwrap_or_default()`
     - `input_layout: input_layout.unwrap_or_default()`
     - `primitive_topology_type: primitive_topology.unwrap_or(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)`
     - `num_render_targets: rt_formats.num_render_targets` (default `0`)
     - `rtv_formats: rt_formats.rt_formats` (default all `DXGI_FORMAT_UNKNOWN`)
     - `dsv_format: dsv_format.unwrap_or(DXGI_FORMAT_UNKNOWN)`
     - `sample_desc: sample_desc.unwrap_or_default()` (`count: 1, quality: 0`)
     - `node_mask: node_mask.unwrap_or(0)`
     - `flags: flags.unwrap_or(0)`
   - Delegate to the extracted shared helper `create_graphics_pipeline_state_object(dev, &desc)`.
6. **Neither compute nor graphics shaders present** -> return `E_INVALIDARG`.

#### Phase 3: Interface return and tracing

Read `riid` via `ptr::read_unaligned(riid)` only after validation, compilation, and host pipeline
creation succeed (passing `None` when `riid.is_null()`), call
`return_com_interface(pso, riid_ptr, pp_pipeline_state)`, and emit the bounded slot-47 trace line.

---

## 4. Shared helper refactor & vtable wiring (`crates/nyxia-d3d12/src/device.rs`, `device_stubs.rs`)

1. Extract lines inside `dev_create_graphics_pipeline_state` (after `pp_pipeline_state`/`dev`/`desc`
   checks and before `return_com_interface`) into:
   ```rust
   unsafe fn create_graphics_pipeline_state_object(
       dev: &ID3D12Device,
       d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
   ) -> Result<ComPtr<ID3D12PipelineState>, HRESULT>
   ```
   Preserves exact error ordering (`VS`/`PS` null/empty -> `E_INVALIDARG`, invalid root signature
   -> `E_INVALIDARG`, shader compile failure -> `E_FAIL`, vertex/RTV/DSV validation failure ->
   `E_INVALIDARG` with paired Vertex/Pixel `trace_pso_diag` events, host pipeline error -> `E_FAIL`,
   success -> `record_successful_graphics_pso()` + paired Vertex/Pixel `Ok` diag events).
2. Update `ID3D12DeviceVtbl::create_pipeline_state` (slot 47) signature to:
   ```rust
   /// `ID3D12Device2::CreatePipelineState` (slot 47).
   pub create_pipeline_state: unsafe extern "win64" fn(
       *mut c_void,
       *const D3D12_PIPELINE_STATE_STREAM_DESC,
       *const GUID,
       *mut *mut c_void,
   ) -> HRESULT,
   ```
3. Remove `dev_create_pipeline_state` from `crates/nyxia-d3d12/src/device_stubs.rs` and remove its
   import from `crates/nyxia-d3d12/src/device.rs`.
4. Implement `pub(crate) unsafe extern "win64" fn dev_create_pipeline_state(...)` in `device.rs`
   calling `create_pipeline_state_inner` and `trace_create_pipeline_state`.

Because both compute and graphics branches delegate to the shared PSO object builders, opt-in
`NYXIA_TRACE_D3D12` PSO diagnostics (`[nyxia-d3d12] pso ...`) and the global milestone counters
(`successful_compute_psos`, `successful_graphics_psos`) work identically for slots 10, 11, 47,
and Xbox slot 62.

---

## 5. Privacy-safe slot-47 trace helper (`crates/nyxia-d3d12/src/trace.rs`)

Add `format_create_pipeline_state_trace` and `trace_create_pipeline_state` following the existing
`trace_xbox_create_compute_pipeline_state_x` / `take_trace_budget` pattern (capped at 64 lines per
process, zero work when `d3d12_trace_enabled()` is `false`):

```rust
pub fn format_create_pipeline_state_trace(
    this: *mut c_void,
    stream_present: bool,
    kind: &'static str, // "compute" | "graphics" | "mixed" | "unsupported" | "none"
    subobject_count: u32,
    subobject_mask: u32,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
) -> String
```

Privacy invariants: never prints stream buffer pointers, bytecode pointers, bytecode lengths,
cached PSO pointers/sizes, or host filesystem paths. Emits only `this` (opaque pointer), presence
booleans, pipeline kind token, subobject count/bitmask, `riid`, and `HRESULT`.

---

## 6. Clean-room synthetic test matrix (`crates/nyxia-d3d12/tests/pipeline_stream_tests.rs`)

Use a clean-room `#[repr(C, align(8))] struct StreamSubobject<T> { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, inner: T }`
helper in tests, `MockHost` (or a small recording `HostGpu`), and existing synthetic fixtures
(`fill_cs_6_0.dxil`, `tri_vs_6_0.dxil`, `tri_ps_6_0.dxil`).

1. **ABI layout assertions**:
   - `size_of` / `align_of` for `D3D12_PIPELINE_STATE_STREAM_DESC` (16/8),
     `D3D12_RT_FORMAT_ARRAY` (36/4), `D3D12_CACHED_PIPELINE_STATE` (16/8),
     `D3D12_DEPTH_STENCIL_DESC` (52/4), `D3D12_DEPTH_STENCIL_DESC1` (56/4),
     `D3D12_BLEND_DESC` (328/4), `D3D12_RENDER_TARGET_BLEND_DESC` (40/4),
     `D3D12_RASTERIZER_DESC` (44/4), `D3D12_SHADER_BYTECODE` (16/8),
     `D3D12_INPUT_LAYOUT_DESC` (16/8), `DXGI_SAMPLE_DESC` (8/4).
   - `StreamSubobject<T>` inner offsets (`+4` for align-4 payloads including `DXGI_SAMPLE_DESC`,
     `D3D12_RT_FORMAT_ARRAY`, `D3D12_BLEND_DESC`; `+8` for align-8 payloads) and padded sizes
     (`BLEND` = 336, `SAMPLE_DESC` = 16, `DEPTH_STENCIL1` = 64, `RT_FORMATS` = 40, `CS`/`VS`/`PS` =
     24, `ROOT_SIGNATURE` = 16, scalar `u32` = 8).
2. **Valid compute streams**:
   - Minimal `ROOT_SIGNATURE` + `CS` -> `S_OK`, valid `ID3D12PipelineState` (`PipelineKind::Compute`),
     `successful_compute_psos` delta == 1.
   - Full compute stream with `NODE_MASK`, `CACHED_PSO` (null/0), and `FLAGS` in non-canonical
     order (`FLAGS` -> `CS` -> `ROOT_SIGNATURE`) -> `S_OK`.
3. **Valid graphics streams**:
   - Minimal `ROOT_SIGNATURE` + `VS` + `PS` + `RENDER_TARGET_FORMATS` with all optional subobjects
     omitted -> `S_OK`, `PipelineKind::Graphics`, `successful_graphics_psos` delta == 1, verifies
     defaults (`sample_count == 1`, default blend/raster/depth-stencil, triangle topology).
   - Explicit optional subobjects in one stream: `BLEND` (exercises 328 -> 332 + 4 tail pad to
     336!), `SAMPLE_MASK`, `RASTERIZER`, `DEPTH_STENCIL`, `INPUT_LAYOUT`, `IB_STRIP_CUT_VALUE = 0`,
     `PRIMITIVE_TOPOLOGY = TRIANGLE`, `RENDER_TARGET_FORMATS` (exercises exact 4+36=40 boundary),
     `DEPTH_STENCIL_FORMAT`, `SAMPLE_DESC` (exercises align-4 payload at +4 and 4-byte tail pad to
     +16!), `NODE_MASK`, `CACHED_PSO`, `FLAGS` -> `S_OK`, recording host sees expected blend,
     raster, depth, sample count, vertex elements, and RT/DS formats.
   - `DEPTH_STENCIL1` with `depth_bounds_test_enable = 0` -> `S_OK` (lowered prefix matches
     `DEPTH_STENCIL`).
   - Tightly packed final subobject without trailing 4-byte pad (stream ending in `SAMPLE_DESC`
     at `payload_end == size_in_bytes`) -> `S_OK`.
4. **Validation and error matrix**:
   - Null `pp_pipeline_state` -> `E_POINTER`.
   - Misaligned `pp_pipeline_state` -> `E_INVALIDARG`.
   - Inactive/bogus `this` -> `E_INVALIDARG`.
   - Null `desc`, null stream pointer, zero `size_in_bytes` -> `E_INVALIDARG`.
   - Misaligned stream pointer (`+4`, `+1`) -> `E_INVALIDARG`.
   - Truncated discriminant (1..3 bytes), truncated payload (e.g. `CS` 20/24 bytes, `RT_FORMATS`
     32/40 bytes), dangling tail (1..3 bytes past `payload_end`) -> `E_INVALIDARG`.
   - Duplicate exact subobject (`CS`+`CS`, `VS`+`VS`, `ROOT_SIGNATURE`+`ROOT_SIGNATURE`,
     `FLAGS`+`FLAGS`) -> `E_INVALIDARG`.
   - Conflicting alias families (`DEPTH_STENCIL`+`DEPTH_STENCIL1`,
     `DEPTH_STENCIL`+`DEPTH_STENCIL2`, `RASTERIZER`+`RASTERIZER1`) -> `E_INVALIDARG`.
   - Mixed `CS`+`VS`, `CS`+`PS`, `CS`+`GS` (asserts `E_INVALIDARG` beats `E_NOTIMPL`), and
     `CS`+`RENDER_TARGET_FORMATS` -> `E_INVALIDARG`.
   - Missing required subobjects (`ROOT_SIGNATURE` only, `VS` without `PS`, `PS` without `VS`,
     compute without `ROOT_SIGNATURE`, graphics without `ROOT_SIGNATURE`) -> `E_INVALIDARG`.
   - Invalid payload invariants (`INPUT_LAYOUT` with `num_elements > 0 && ptr == null`,
     `CACHED_PSO` with `ptr == null && size > 0`, `num_render_targets > 8`, `sample_desc.count == 0`,
     explicit `PRIMITIVE_TOPOLOGY = 0` or `5`) -> `E_INVALIDARG`.
   - Unknown/reserved discriminants (`23`, `30`, `u32::MAX`) -> `E_INVALIDARG`.
   - Unsupported subobjects (`DS`, `HS`, `GS`, `STREAM_OUTPUT`, `VIEW_INSTANCING`, `AS`, `MS`,
     `DEPTH_STENCIL2`, `RASTERIZER1`, `RASTERIZER2`, `SERIALIZED_ROOT_SIGNATURE`,
     `DEPTH_STENCIL1` with `depth_bounds_test_enable != 0`, `IB_STRIP_CUT_VALUE` = `1`/`2`,
     `PRIMITIVE_TOPOLOGY` = `4` patch) -> `E_NOTIMPL`.
   - Bogus `riid` -> `E_NOINTERFACE` with null out pointer and clean drop; null `riid` -> `S_OK`.
   - Both Windows-origin and Xbox-origin devices route slot 47 successfully.
   - Shader compile failure and host pipeline creation failure -> `E_FAIL` with milestone deltas
     remaining `0`.
5. **Trace diagnostics and privacy**:
   - Unit tests for `format_create_pipeline_state_trace` verifying exact output and absence of raw
     stream addresses, bytecode lengths, or path separators.
   - Subprocess test with `NYXIA_TRACE_D3D12=1` (matching `device_62_tests.rs`) verifying slot-47
     lines plus `[nyxia-d3d12] pso ... stage=compute|vertex|pixel ... category=ok` appear on
     stderr for valid compute and graphics streams.

---

## 7. Implementation handoff checklist for Author

1. Add types/constants and `const` layout assertions in `crates/nyxia-d3d12/src/types.rs`.
2. Add `format_create_pipeline_state_trace` and `trace_create_pipeline_state` (plus formatter unit
   tests) in `crates/nyxia-d3d12/src/trace.rs`.
3. Remove `dev_create_pipeline_state` stub from `crates/nyxia-d3d12/src/device_stubs.rs`.
4. In `crates/nyxia-d3d12/src/device.rs`: extract `create_graphics_pipeline_state_object`, update
   vtable slot 47 field type, remove the stub import, implement `parse_pipeline_state_stream` +
   `create_pipeline_state_inner` + `dev_create_pipeline_state`.
5. Add `crates/nyxia-d3d12/tests/pipeline_stream_tests.rs` covering Section 6.
6. Run `cargo test -p nyxia-d3d12 --test pipeline_stream_tests --test xbox_device_tests --test device_62_tests`
   and `cargo test -p nyxia-d3d12 --lib trace` (plus workspace checks required by CI).
