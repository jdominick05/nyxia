# M8S Plan - Command-List Scalar Pointer and Clear Rect-Array Validation (issue #171)

## 1. Context and verified findings

Scope: hardening only for the remaining command-list scalar-pointer and clear rect-array sites
deferred by M8R (`designs/m8r-commandlist-validation-plan.md`, PR #170 / issue #166) and tracked
by issue #171. This slice does not claim live guest boundary advancement, does not add
title-specific behavior, and does not change host error paths for valid-shaped calls.

Base verified: branch `fix/n171-cmdlist-pointer-validation`, clean worktree at `ce08e45`. Since
#171 was filed, `crates/nyxia-d3d12/src/cmdlist.rs` was split into `crates/nyxia-d3d12/src/cmdlist/`
(`mod.rs`, `draws.rs`, `copy.rs`, `barriers.rs`, `roots.rs`, `queries.rs`, `indirect.rs`,
`vtable.rs`, `xbox_slots.rs`, `tests/`). Live code verification at `ce08e45`:

| Site | Live source at `ce08e45` | Finding |
|---|---|---|
| `OMSetBlendFactor` | `cmdlist/draws.rs` (`cmd_om_set_blend_factor`) | Null-checks `factor` (returning early instead of storing `{ 1, 1, 1, 1 }` per D3D12 public contract), then dereferences `*factor` with no alignment validation. A misaligned non-null pointer causes Rust UB before lock/mutation. |
| `IASetIndexBuffer` | `cmdlist/draws.rs` (`cmd_ia_set_index_buffer`) | Handles `view == NULL` (unbinds index buffer) and already enforces `rem >= size_in_bytes` in `resolve_cmdlist_buffer` (returning a local no-op on `span_exceeds_buffer`), but dereferences `*view` with no alignment validation. |
| `ClearRenderTargetView` | `cmdlist/copy.rs` (`cmd_clear_render_target_view`) | Validates `color_rgba` non-null and uses single `read_unaligned` after RTV handle validation (from M8R), but completely ignores `_num_rects` / `_rects`. An invalid positive rect array (`NULL`, misaligned, or overflowing count) still clears the full target and ends an active render pass. |
| `ClearDepthStencilView` | `cmdlist/copy.rs` (`cmd_clear_depth_stencil_view`) | Completely ignores `_num_rects` / `_rects`. An invalid positive rect array still resolves the DSV, ends an active render pass, syncs dual depth/UAV state, and clears the full target. |
| `CopyTextureRegion` (+ Xbox `CopyTextureRegionX` slot 85) | `cmdlist/copy.rs` (`cmd_copy_texture_region`), `cmdlist/xbox_slots.rs` (`xbox_cmdlist_ext_slot_85`) | Null-checks `dst_loc`/`src_loc` only (no alignment check, takes `&*` references instead of owned copies), does not check alignment of `dst.resource`/`src.resource` before `ID3D12Resource::from_raw`, and reads `src_box` twice with `&*src_box` **after** locking `recording` and calling `rec.end_pass_if_active` (TOCTOU + alignment UB + pass mutation before rejection). `CopyTextureRegionX` delegates directly to `cmd_copy_texture_region`. |

## 2. Clean-room sources

Only public Microsoft Learn D3D12 documentation, public Windows SDK `um/d3d12.h`, the pinned MIT
Gantry crates (`gantry-host-api`), and this repository are used:

- `ID3D12GraphicsCommandList::OMSetBlendFactor(_In_reads_opt_(4) const FLOAT BlendFactor[4])`:
  passing `NULL` is valid and stores `{ 1.0, 1.0, 1.0, 1.0 }`; non-null points to 4 `FLOAT` values
  (`align_of::<[f32; 4]>() == 4`). Returns `void`.
- `ID3D12GraphicsCommandList::IASetIndexBuffer(_In_opt_ const D3D12_INDEX_BUFFER_VIEW *pView)`:
  passing `NULL` is valid and unbinds the index buffer; non-null points to a naturally aligned
  `D3D12_INDEX_BUFFER_VIEW` (`align_of == 8`, `size_of == 16`). Returns `void`.
- `ID3D12GraphicsCommandList::ClearRenderTargetView(RenderTargetView, _In_ const FLOAT ColorRGBA[4], UINT NumRects, _In_reads_(NumRects) const D3D12_RECT *pRects)`:
  `ColorRGBA` is required non-null; `NumRects == 0` with `pRects == NULL` (or ignored `pRects`)
  clears the entire view; `NumRects > 0` requires a non-null, naturally aligned `D3D12_RECT` array
  (`align_of == 4`, `size_of == 16`). Returns `void`.
- `ID3D12GraphicsCommandList::ClearDepthStencilView(DepthStencilView, ClearFlags, Depth, Stencil, UINT NumRects, _In_reads_(NumRects) const D3D12_RECT *pRects)`:
  same `NumRects` / `pRects` contract as `ClearRenderTargetView`. Returns `void`.
- `ID3D12GraphicsCommandList::CopyTextureRegion(_In_ const D3D12_TEXTURE_COPY_LOCATION *pDst, UINT DstX, UINT DstY, UINT DstZ, _In_ const D3D12_TEXTURE_COPY_LOCATION *pSrc, _In_opt_ const D3D12_BOX *pSrcBox)`:
  `pDst` and `pSrc` are required non-null naturally aligned `D3D12_TEXTURE_COPY_LOCATION` pointers
  (`align_of == 8`); `pSrcBox == NULL` is valid and copies the entire source subresource;
  non-null `pSrcBox` must be naturally aligned (`align_of == 4`, `size_of == 24`). Returns `void`.
- Pinned `gantry_host_api::HostGpu`: `clear_render_target`, `clear_depth_stencil`, and
  `clear_depth_stencil_planes` accept no sub-rectangle list.

## 3. Public-contract anchors, nullability, and bridge semantics

All five sites return `void`. Consistent with M8Q/M8R, invalid pointer/alignment/count inputs are
**whole-call no-ops**: no UB dereference, no recording mutation, no `end_pass_if_active`, no host
call, and no `last_error` latch.

### 3.1 `OMSetBlendFactor`
- `this` null: whole-call no-op.
- `factor == NULL`: **valid per D3D12 public contract** — resolves to `[1.0, 1.0, 1.0, 1.0]`,
  updates `rec.blend_factor = Some([1.0; 4])`, and forwards `set_blend_factor` on an active
  `Graphics` segment when `features().blend_factor` is enabled.
- `factor` non-null and misaligned (`!(factor as usize).is_multiple_of(align_of::<[f32; 4]>())`):
  whole-call no-op before dereference, lock, mutation, or host call.
- `factor` non-null and aligned: copied once into an owned `[f32; 4]` via `ffi_read_aligned`
  before taking the recording lock.

### 3.2 `IASetIndexBuffer`
- `this` null: whole-call no-op.
- `view == NULL`: **valid per D3D12 public contract** — clears `rec.index_buffer` and
  `rec.guest_index_buffer` without calling the host (preserved unchanged).
- `view` non-null and misaligned (`!(view as usize).is_multiple_of(align_of::<D3D12_INDEX_BUFFER_VIEW>())`):
  whole-call no-op before dereference, format/buffer resolution, lock, mutation, or host call.
- `view` non-null and aligned: copied once into an owned `D3D12_INDEX_BUFFER_VIEW` via
  `ffi_read_aligned`.
- `size_in_bytes` vs registered buffer remaining size: `resolve_cmdlist_buffer` already checks
  `rem >= u64::from(size_in_bytes)` and rejects out-of-range views locally as a whole-call no-op
  (`span_exceeds_buffer`), preserving prior bindings and active render pass. That established
  contract stays unchanged and is covered by unit tests.

### 3.3 `ClearRenderTargetView` and `ClearDepthStencilView`
- `NumRects == 0`: **valid full-view clear**; `pRects` is ignored (both `NULL` and non-null /
  misaligned pointers are never dereferenced).
- `NumRects > 0`: validated via `validate_clear_rects(num_rects, rects)` checking non-null,
  natural `D3D12_RECT` alignment, and `super::roots::checked_ffi_slice_len::<D3D12_RECT>` directly
  without forming a `&[D3D12_RECT]` reference over unread guest memory, **before** descriptor
  handle resolution, `color_rgba` read (for RTV), dual-depth trace/sync (for DSV), recording lock,
  `end_pass_if_active`, and host clear call. Failure logs trace reason `"invalid_rects"` and
  returns as a whole-call no-op.
- `ClearRenderTargetView` preserves M8R's `color_rgba` contract: null `color_rgba` is a whole-call
  no-op; non-null `color_rgba` is read once with `std::ptr::read_unaligned` after both rect and
  handle validation pass (preserving existing misaligned-readable color test coverage).
- **Documented divergence:** when `NumRects > 0` with a valid, aligned rect array, Nyxia performs
  a full-view clear because `HostGpu::clear_render_target`, `HostGpu::clear_depth_stencil`, and
  `HostGpu::clear_depth_stencil_planes` do not accept rect lists. This plan records that divergence
  explicitly rather than claiming sub-rect clipping.

### 3.4 `CopyTextureRegion` (and Xbox `CopyTextureRegionX` slot 85)
- `this` null: whole-call no-op.
- `dst_loc` and `src_loc` must both be non-null and naturally aligned for
  `D3D12_TEXTURE_COPY_LOCATION` (`align_of == 8`).
- `src_box == NULL`: **valid whole-subresource copy** (`None`).
- `src_box != NULL`: must be naturally aligned for `D3D12_BOX` (`align_of == 4`).
- **Validation ordering:** all three pointers (`dst_loc`, `src_loc`, optional `src_box`) are
  checked for nullability and alignment **before reading any of them**, then copied once each into
  owned values (`dst`, `src`, `src_box_val`) via `ffi_read_aligned` / `ffi_read_opt_aligned`
  **before** resolving `dst.resource` / `src.resource` (which also check non-null and
  `align_of::<ID3D12Resource>()` before `ID3D12Resource::from_raw`), **before** taking the
  recording lock, and **before** calling `rec.end_pass_if_active`.
- `box_extent` and `src_offset` are derived from the owned `src_box_val`, eliminating the previous
  double read of `src_box`.
- `CopyTextureRegionX` (Xbox slot 85) validates `is_active_cmdlist(this)` and delegates directly
  to `cmd_copy_texture_region`, inheriting identical validation automatically.

## 4. Inventory sweep of other command-list pointer slots (verified at `ce08e45`)

| Slot(s) | Status at `ce08e45` | Decision for M8S |
|---|---|---|
| `RSSetViewports` (21), `RSSetScissorRects` (22), `ResourceBarrier` (26), `IASetVertexBuffers` (44/48) | Hardened in M8R via `ffi_array` | Complete; untouched |
| `SetDescriptorHeaps` (28/32), `OMSetRenderTargets` (46/50), `Set*Root32BitConstants` (35–36/39–40) | Hardened in M8Q (`roots.rs` untouched) | Complete; untouched |
| `ClearUnorderedAccessViewUint` (49/53), `ClearUnorderedAccessViewFloat` (50/54) | Implemented in `copy.rs` (`record_clear_uav`); already validates `p_resource` alignment, non-null `values` + `read_unaligned`, and `ffi_array(p_rects, num_rects, u32::MAX)` before locking | Already hardened; untouched |
| `ResolveSubresource` (19) | Implemented in `copy.rs`; already checks `is_active_cmdlist` and `p_dst_resource`/`p_src_resource` non-null + alignment | Already hardened; untouched |
| `BeginQuery` / `EndQuery` / `ResolveQueryData` (52–54/56–58), `ExecuteIndirect` (59/61) | Validate live registries (`is_active_cmdlist`, `query_heap_desc`, `is_live_command_signature`, `is_active_resource`) | Already hardened; untouched |
| Xbox Enhanced `Barrier` (slot 146) | Uses `ffi_array` on barrier groups and sub-arrays (`barriers.rs`) | Already hardened; untouched |
| `CopyTiles` (18), `ExecuteBundle` (27), `SOSetTargets` (45/49), `DiscardResource` (51/55), `SetPredication` (55/59), `SetMarker` (56), `BeginEvent` (57), `ID3D12Object` private-data/name stubs (3–6) | Non-dereferencing stubs | Explicitly deferred to future implementation slices |
| `CopyBufferRegion` (15), `CopyResource` (17), `CopyResourceX` (Xbox 86), `SetPipelineState` (25), `Reset` (10), `ClearState` (11), `stub_get_device` (7) | COM interface pointers only (no guest struct/array pointers) | Explicitly deferred |

## 5. Explicit out-of-scope items

Per issue #171 review guidance:
- **Root-descriptor GPU-VA fallback policy (`cmdlist/roots.rs`):** not modified (`roots.rs` is
  untouched). Zero/unregistered VA tightening requires a separate contract-grounded decision.
- **`ResourceBarrier` content/aliasing semantics (`cmdlist/barriers.rs`):** not modified.
- **Clear sub-rect clipping:** host clear APIs accept no rect list; full clear on valid rects is
  preserved and documented.

## 6. File-touch matrix

| File | Change |
|---|---|
| `designs/m8s-cmdlist-pointer-validation-plan.md` | This plan |
| `crates/nyxia-d3d12/src/cmdlist/mod.rs` | Add `ffi_read_aligned` and `ffi_read_opt_aligned` helpers |
| `crates/nyxia-d3d12/src/cmdlist/draws.rs` | Harden `cmd_om_set_blend_factor` and `cmd_ia_set_index_buffer` |
| `crates/nyxia-d3d12/src/cmdlist/copy.rs` | Add `validate_clear_rects`; harden `cmd_clear_depth_stencil_view`, `cmd_clear_render_target_view`, and `cmd_copy_texture_region` |
| `crates/nyxia-d3d12/src/cmdlist/tests/mod.rs` | Wire `mod pointer_validation_tests;` |
| `crates/nyxia-d3d12/src/cmdlist/tests/pointer_validation_tests.rs` | Synthetic misaligned-sentinel, null-preserved, state/pass-preservation, checked-arithmetic, and valid-regression unit tests |

Disjointness guarantee: zero edits to `Cargo.toml`, `Cargo.lock`, `nobc_fssm/`, `dxil/`, or
`crates/nyxia-d3d12/src/cmdlist/roots.rs`.

## 7. Soundness checklist

- Every raw pointer dereference in the five target methods is preceded by nullability and natural
  alignment checks (or `read_unaligned` for `ClearRenderTargetView`'s scalar color after null +
  rect + handle checks).
- Counted `D3D12_RECT` validation reuses `checked_ffi_slice_len` with checked multiplication and
  `<= isize::MAX` bounds without forming a slice over unread guest memory.
- `CopyTextureRegion` validates all three guest struct pointers before reading any of them, copies
  each once into an owned value, and completes all pointer/resource validation before locking
  `recording` or calling `rec.end_pass_if_active`.
- Synthetic misaligned sentinels (`0x1`, `0xDEAD_BEEF`) and readable misaligned stack buffers are
  tested to prove zero UB, zero dereference, unchanged recording state, unchanged host call log,
  and preserved active render pass.
