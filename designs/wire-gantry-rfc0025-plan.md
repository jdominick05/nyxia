# Plan: Wire Gantry RFC 0025 (`resolve_texture`, `fill_buffer`, `clear_color_texture`) for Issue #192

## Goal

Bump the pinned Gantry git revision from `d5e25580b0890fc720be26cd176360cddfbd6ab0` to
`f71c6b7ba33006b1210723447fe4e9f6054c37ca` (which implements RFC 0025:
`Features::transfer_clears_and_resolve`, `HostGpu::resolve_texture`, `HostGpu::fill_buffer`, and
`HostGpu::clear_color_texture`) and wire:

1. True hardware MSAA `ResolveSubresource` (`src_samples > 1 && dst_samples == 1`) in
   `crates/nyxia-d3d12/src/cmdlist.rs`.
2. Zero-staging `ClearUnorderedAccessViewUint`/`Float` fast paths for 4-byte-repeating buffer UAV
   spans (`fill_buffer`) and full-view `Texture2D` UAV clears (`clear_color_texture`) in
   `crates/nyxia-d3d12/src/cmdlist.rs`.
3. Comprehensive synthetic unit/mock coverage in
   `crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs`.

All three fast paths are gated by `obj.state.host.features().transfer_clears_and_resolve` and
preserve existing fallback behavior when the flag is `false`.

---

## Verified RFC 0025 Contract (`gantry-host-api`)

Verified directly against the pinned Gantry commit (`f71c6b7ba33006b1210723447fe4e9f6054c37ca`):

- **Feature flag:** `Features::transfer_clears_and_resolve: bool` (defaults `false` in
  `Features::default()`, `Features::minimal()`, and `MockHost::new()`; `true` on `VkHost`).
- **POD types** (`gantry_host_api::command`, also re-exported at crate root):
  - `TextureResolve { pub src: TextureSubresource, pub dst: TextureSubresource, pub extent: Extent3 }`
    with `pub const fn new(src: TextureSubresource, dst: TextureSubresource, extent: Extent3) -> Self`.
  - `BufferFill { pub buffer: BufferId, pub offset: u64, pub size: u64, pub data: u32 }`
    with `pub const fn new(buffer: BufferId, offset: u64, size: u64, data: u32) -> Self` and
    `whole(buffer, size, data)`.
  - `ClearColor`: `Float([f32; 4]) | Uint([u32; 4]) | Int([i32; 4])`.
- **`HostGpu` default methods** (all return `Err(GpuError::Unsupported("transfer clears and resolve"))`
  by default):
  - `fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()>`
  - `fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()>`
  - `fn clear_color_texture(&self, list: CommandListId, texture: TextureId, subresource: SubresourceRange, color: ClearColor) -> GpuResult<()>`
- **Key `VkHost` validation rules:**
  - `resolve_texture`:
    - `list.kind == CommandListKind::Graphics` (`WRONG_KIND` on `Compute` or `Copy`)
    - Outside render pass (`TRANSFER_IN_PASS`)
    - Both aspects `TextureAspect::Color`; neither depth/stencil nor block-compressed
    - `mip_count == 1`, `layer_count >= 1`, matching `layer_count`, non-zero `extent`, in-bounds
    - `src.sample_count > 1`, `dst.sample_count == 1`, `src.texture != dst.texture`
    - `src.dimension == dst.dimension`, **exact `src.format == dst.format`** (no sRGB/linear mismatch)
    - `src.usage.copy_source && dst.usage.copy_dest`
    - States: `src` in `ResourceState::CopySource`, `dst` in `ResourceState::CopyDest`
  - `fill_buffer`:
    - Allowed on `Graphics`, `Compute`, and `Copy`; outside render pass (`TRANSFER_IN_PASS`)
    - `dst.usage.copy_dest`, state `ResourceState::CopyDest`
    - `offset % 4 == 0`, `size > 0 && size % 4 == 0`, `offset + size <= dst.size` (checked add)
  - `clear_color_texture`:
    - `list.kind != CommandListKind::Copy` (`WRONG_KIND` on `Copy`); outside render pass
    - `tex.usage.copy_dest`, state `ResourceState::CopyDest`
    - Uncompressed color format, `subresource.aspect == TextureAspect::Color`, non-empty in-bounds range
    - `ClearColor` variant must match format class:
      - `Float` -> `!format.is_integer()`
      - `Uint` -> `format.is_unsigned_integer()`
      - `Int` -> `format.is_signed_integer()`
    - `A8Unorm` fallback clear remap and multisampled color clears are handled by `VkHost`.
- **Format classification helpers** (`gantry_host_api::resource::Format`):
  - `is_unsigned_integer(self) -> bool`
  - `is_signed_integer(self) -> bool`
  - `is_integer(self) -> bool`
  - `is_depth(self) -> bool`
  - `is_block_compressed(self) -> bool`
  - `aspect(self) -> TextureAspect`

---

## File-Touch Matrix

Strict isolation applies while sibling PR work finishes on `dxil.rs` and `vk_bridge_e2e.rs`.

| File | Planned Change |
|---|---|
| `Cargo.toml` | Update the three workspace git dependency pins (`gfx10-spv`, `gantry-host-api`, `gantry-host`) from `rev = "d5e25580b0890fc720be26cd176360cddfbd6ab0"` to `rev = "f71c6b7ba33006b1210723447fe4e9f6054c37ca"`. |
| `Cargo.lock` | Refresh only the Gantry crates via `cargo update -p gantry-host -p gantry-host-api -p gfx10-spv` so `--locked` remains valid. |
| `crates/nyxia-d3d12/src/cmdlist.rs` | Import `BufferFill`, `ClearColor`, `TextureResolve` and `TextureAspect`. Wire the MSAA `resolve_texture` path in `cmd_resolve_subresource`, the zero-staging `fill_buffer` path in `record_clear_uav` (buffer arm), and the zero-staging `clear_color_texture` path in `record_clear_uav` (texture arm). |
| `crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs` | Extend `RecordingHost` with `transfer_clears_and_resolve` opt-in plus recording vectors for `resolve_texture`, `fill_buffer`, and `clear_color_texture`, preserving default `false` for existing tests. Add tests covering all enabled, disabled, and fallback paths. |
| `designs/wire-gantry-rfc0025-plan.md` | This plan document. |

### Files Explicitly Not Touched

- Do **not** modify `dxil.rs`, `vk_bridge_e2e.rs`, `device.rs`, `dxgi.rs`, or `queue.rs`.
- `nyxia-d3d12/Cargo.toml`, `nyxia-app/Cargo.toml`, and `nyxia-hle/Cargo.toml` already consume
  Gantry via `.workspace = true` (or do not depend on Gantry) and require no edits.
- **Follow-up outside this slice's file scope:**
  - `THIRD_PARTY.md` currently lists Gantry revision `d5e2558`; update in a docs follow-up (or if
    scope is explicitly widened).
  - `crates/nyxia-d3d12/src/types.rs` `d3d12_state_to_gantry` does not currently map
    `D3D12_RESOURCE_STATE_RESOLVE_SOURCE` / `D3D12_RESOURCE_STATE_RESOLVE_DEST` to
    `ResourceState::CopySource` / `ResourceState::CopyDest`. Leaving `types.rs` untouched keeps
    strict isolation; track that mapping separately if callers emit `RESOLVE_*` barriers directly.

---

## Detailed Design

### 1. Gantry Pin Bump (`Cargo.toml` & `Cargo.lock`)

In workspace `Cargo.toml` `[workspace.dependencies]`:

```toml
gfx10-spv = { git = "https://github.com/jdominick05/gantry", rev = "f71c6b7ba33006b1210723447fe4e9f6054c37ca" }
gantry-host-api = { git = "https://github.com/jdominick05/gantry", rev = "f71c6b7ba33006b1210723447fe4e9f6054c37ca" }
gantry-host = { git = "https://github.com/jdominick05/gantry", rev = "f71c6b7ba33006b1210723447fe4e9f6054c37ca" }
```

Refresh the lockfile with:

```bash
cargo update -p gantry-host -p gantry-host-api -p gfx10-spv
```

Confirm subsequent workspace checks work with `--locked`.

### 2. True Hardware MSAA `ResolveSubresource` (`crates/nyxia-d3d12/src/cmdlist.rs`)

Update imports:
- `gantry_host_api::command`: add `BufferFill`, `ClearColor`, `TextureResolve`.
- `gantry_host_api::resource`: add `TextureAspect`.

In `cmd_resolve_subresource`:
- Keep the existing validation prefix (`is_active_cmdlist`, null/alignment checks, texture handles,
  `format` check, `copy_compatible`, matching dimension, subresource decode, non-self-resolve,
  matching `mip_extent`, `!rec.closed && rec.list_type != D3D12_COMMAND_LIST_TYPE_COPY`).
- Keep the `src_samples == 1 && dst_samples == 1` branch unchanged (lowers to `copy_texture`).
- Update the `else if src_samples > 1 && dst_samples == 1` branch:
  1. If `obj.state.host.features().transfer_clears_and_resolve`:
     - Guard `default_kind_for_type(rec.list_type) == CommandListKind::Graphics` (do not emit
       `resolve_texture` or switch segments on a `COMPUTE` command list).
     - Tighten format checks to match RFC 0025 section 3.1 (so mismatched sRGB/linear, depth, or
       block-compressed pairs skip cleanly instead of poisoning `rec.last_error`):
       - `src_fmt == dst_fmt`
       - `src_fmt.aspect() == TextureAspect::Color`
       - `!src_fmt.is_block_compressed()`
       - `format == DXGI_FORMAT_UNKNOWN || dxgi_to_format(format) == Some(src_fmt)`
     - Call `rec.end_pass_if_active(&*obj.state.host)`.
     - Call `rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)`:
       - **Important:** A `DIRECT` list may currently be on a `CommandListKind::Compute` segment
         after a `Dispatch`. Switching to a `Graphics` segment prevents `VkHost` from returning
         `WRONG_KIND`.
     - Build `TextureResolve::new(src_sub, dst_sub, src_ext)` with:
       - `src_sub`: `texture: src_tex`, `subresource: SubresourceRange { aspect: TextureAspect::Color, base_mip: src_mip, mip_count: 1, base_layer: src_layer, layer_count: 1 }`, `offset: Offset3::ZERO`.
       - `dst_sub`: same shape with `dst_tex`, `dst_mip`, `dst_layer`.
     - Call `let r = obj.state.host.resolve_texture(cmd, &resolve); rec.record_err(r);`.
     - Do **not** synthesize barriers (matches the existing `1 -> 1` path).
  2. Else (`transfer_clears_and_resolve == false`):
     - Keep the existing one-shot `NYXIA_TRACE_D3D12`-gated diagnostic message and return without
       calling `copy_texture` or poisoning `rec.last_error`.
- Update the doc comment on `cmd_resolve_subresource` to describe the RFC 0025 MSAA path.

### 3. Zero-Staging Buffer UAV Clear (`record_clear_uav`, `Buffer` arm)

After computing `spans` and validating non-empty `max_span_len > 0` (existing lines):

- Compute eligibility:
  ```rust
  let can_fill_buffer = obj.state.host.features().transfer_clears_and_resolve
      && elem_size == 4
      && spans.iter().all(|&(off, len)| {
          off.is_multiple_of(4)
              && len > 0
              && len.is_multiple_of(4)
              && off.checked_add(len).is_some_and(|end| end <= buf_size)
      });
  ```
- When `can_fill_buffer` is `true`:
  - Decode `let word = u32::from_le_bytes([fill_bytes[0], fill_bytes[1], fill_bytes[2], fill_bytes[3]]);`.
    - For raw (`DXGI_FORMAT_UNKNOWN`, `stride <= 4`) and full-view structured (`stride > 4`,
      `rects.is_empty()`), this is exactly `v[0]` (for `Uint`) or `v[0].to_bits()` (for `Float`).
    - For 4-byte typed formats (`R32*`, `R8G8B8A8*`, `R16G16*`, `R10G10B10A2*`, `R11G11B10Float`),
      this is the exact packed 4-byte repeating texel.
  - Sequence:
    1. `rec.end_pass_if_active(&*obj.state.host);`
    2. `let Some(seg) = rec.active_segment() else { return; }; let cmd = seg.id;`
    3. `rec.record_err(obj.state.host.barriers(cmd, &[Barrier::buffer(dst_buf, ResourceState::UnorderedAccess, ResourceState::CopyDest)]));`
    4. For `(off, len)` in `spans`:
       `rec.record_err(obj.state.host.fill_buffer(cmd, &BufferFill::new(dst_buf, off, len, word)));`
    5. `rec.record_err(obj.state.host.barriers(cmd, &[Barrier::buffer(dst_buf, ResourceState::CopyDest, ResourceState::UnorderedAccess)]));`
    6. `return;`
  - Properties:
    - **Zero staging buffers created** (`create_buffer` / `map_buffer` never called).
    - **Nothing pushed to `rec.scratch_buffers`**, so `Reset` and `Drop` do not need `wait_idle()`.
    - **No 256 KiB chunking** needed (Vulkan `vkCmdFillBuffer` accepts any non-zero multiple of 4
      within the buffer).
    - `fill_buffer` is legal on `Graphics`, `Compute`, and `Copy` (note `Copy` is already rejected
      at the top of `record_clear_uav`).
- When `can_fill_buffer` is `false`:
  - Fall straight through to the existing chunked staging `copy_buffer` path (covers
    `R32G32B32A32_UINT`, `R32G32B32_FLOAT`, `R32G32*`, `R16*`, `R8*`, unaligned spans, and hosts
    without `transfer_clears_and_resolve`).

### 4. Zero-Staging Texture2D UAV Clear (`record_clear_uav`, `StorageTexture` arm)

Immediately after constructing `range` (before the existing `ALLOW_RENDER_TARGET` fast path):

- Check `rects.is_empty() && obj.state.host.features().transfer_clears_and_resolve && format.aspect() == TextureAspect::Color && !format.is_depth() && !format.is_block_compressed()`:
  - Map `(format, value)` to `Option<ClearColor>`:
    ```rust
    let clear_color = match value {
        UavClearValue::Uint(v) if format.is_unsigned_integer() => Some(ClearColor::Uint(v)),
        UavClearValue::Uint(v) if format.is_signed_integer() => {
            Some(ClearColor::Int([v[0] as i32, v[1] as i32, v[2] as i32, v[3] as i32]))
        }
        UavClearValue::Float(v) if !format.is_integer() => Some(ClearColor::Float(v)),
        _ => None,
    };
    ```
  - If `let Some(color) = clear_color`:
    1. `rec.end_pass_if_active(&*obj.state.host);`
    2. `let Some(seg) = rec.active_segment() else { return; }; let cmd = seg.id;`
    3. `rec.record_err(obj.state.host.barriers(cmd, &[Barrier::texture(tex_id, range, ResourceState::UnorderedAccess, ResourceState::CopyDest)]));`
    4. `rec.record_err(obj.state.host.clear_color_texture(cmd, tex_id, range, color));`
    5. `rec.record_err(obj.state.host.barriers(cmd, &[Barrier::texture(tex_id, range, ResourceState::CopyDest, ResourceState::UnorderedAccess)]));`
    6. `return;`
- Rationale for ordering ahead of `clear_render_target`:
  - `clear_color_texture` works on **any** uncompressed color UAV texture (with or without
    `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`), avoids render-pass clear overhead, targets exact
    `SubresourceRange` `(base_mip, 1, base_layer, 1)`, and preserves all 32 bits for `Uint`/`Sint`
    formats (including values above `2^24`).
- Fallback semantics when `clear_color_texture` is not taken:
  - `transfer_clears_and_resolve == false`: preserves the existing `clear_render_target` fast path
    (RT-capable + `Float`) and staging `copy_buffer_to_texture` path.
  - `rects.is_empty() == false`: falls through to the existing clipped-rect staging path.
  - `UavClearValue::Uint` on non-integer formats (e.g., `R8G8B8A8_UNORM`, `R32_FLOAT`): returns
    `None`, falling through to the exact byte-packing staging path (`pack_uav_clear_texel_uint`).
  - `UavClearValue::Float` on integer formats: returns `None`, avoiding a mismatched `ClearColor`
    error; `pack_uav_clear_texel_float` also returns `None` (no-op).
  - `CommandListKind::Copy`: already rejected at the top of `record_clear_uav`.

---

## Invariants & Failure Modes

| Invariant / Failure Mode | Mitigation |
|---|---|
| Existing tests expect staging / RT-clear / MSAA-skip behavior when flag is `false` | `RecordingHost::new(placed_resources)` leaves `features.transfer_clears_and_resolve = false`; new tests explicitly opt in via a builder/helper. |
| `DIRECT` command list is currently on a `Compute` segment when `ResolveSubresource` runs | Call `rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)` before `resolve_texture`; skip on `COMPUTE` lists. |
| `resolve_texture` called inside an open render pass | Call `rec.end_pass_if_active(&*obj.state.host)` before recording. |
| `src_fmt != dst_fmt` (e.g., `R8G8B8A8_UNORM` vs `R8G8B8A8_UNORM_SRGB`) on MSAA resolve | Tighten MSAA branch to require `src_fmt == dst_fmt`, `Color` aspect, uncompressed, and matching explicit `format` (or `DXGI_FORMAT_UNKNOWN`). |
| `BufferFill` misaligned offset/size or overflow | Check `elem_size == 4`, `off.is_multiple_of(4)`, `len > 0`, `len.is_multiple_of(4)`, and `off.checked_add(len) <= Some(buf_size)` for every span. |
| `ClearColor` endianness on `fill_buffer` | Convert `fill_bytes[0..4]` via `u32::from_le_bytes`, matching `u32::to_le_bytes()` in the staging path. |
| `ClearColor` variant mismatch on `clear_color_texture` | Gate `Uint` -> `is_unsigned_integer()`, `Int` -> `is_signed_integer()` (bit-preserving `as i32`), `Float` -> `!is_integer() && Color aspect && !is_block_compressed()`. |
| `Uint` clear on `Sint` texture loses sign bit or precision | Cast each lane via `v[i] as i32` into `ClearColor::Int` (exact bit preservation, no `f32` round-trip). |
| `UavClearValue::Uint` on non-integer texture (e.g., `R8G8B8A8_UNORM`) | Returns `None` from `clear_color` match and falls back to byte-packing staging path. |
| Host returns an error from any new method | Propagated via `rec.record_err(r)` so `Close()` reports failure without dropping errors. |

---

## Test Matrix (`crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs`)

### `RecordingHost` Additions

- Keep `RecordingHost::new(placed_resources: bool)` with `features.transfer_clears_and_resolve = false`
  so all existing tests remain unmodified and green.
- Add `fn with_transfer_clears_and_resolve(mut self, enabled: bool) -> Self` (sets
  `self.features.transfer_clears_and_resolve = enabled`).
- Add recording fields (cleared in `clear_logs()`):
  - `resolves: Mutex<Vec<TextureResolve>>`
  - `buffer_fills: Mutex<Vec<BufferFill>>`
  - `color_texture_clears: Mutex<Vec<(TextureId, SubresourceRange, ClearColor)>>`
- Implement `HostGpu::resolve_texture`, `HostGpu::fill_buffer`, and `HostGpu::clear_color_texture`:
  - Return `Err(GpuError::Unsupported("transfer clears and resolve"))` when flag is `false`.
  - Record arguments and return `Ok(())` when flag is `true`.

### New Test Cases

1. **`resolve_subresource_uses_hardware_resolve_when_enabled`**
   - Enabled host:
     - `4 -> 1` MSAA resolve on `R8G8B8A8_UNORM` emits 1 `resolve_texture` (0 `copy_texture`) with
       exact `Color` aspect, `base_mip`, `base_layer`, `mip_count: 1`, `layer_count: 1`,
       `Offset3::ZERO`, and mip-scaled `extent`.
     - Format mismatch (`R8G8B8A8_UNORM` vs `R8G8B8A8_UNORM_SRGB`) and explicit mismatched `format`
       skip `resolve_texture` without poisoning `Close()`.
     - `Compute` command list skips `resolve_texture`.
     - `DIRECT` command list after a `Dispatch` (if a minimal compute dispatch or segment switch is
       available in the test helper) records `resolve_texture` on a `Graphics` segment without
       `WRONG_KIND` error.
     - Single-sample (`1 -> 1`) still uses `copy_texture` (0 `resolve_texture`).
   - Disabled host:
     - `4 -> 1` MSAA resolve emits 0 `resolve_texture`, 0 `copy_texture`, and `Close()` returns `S_OK`.

2. **`clear_uav_buffer_uses_zero_staging_fill_buffer_when_enabled`**
   - Enabled host:
     - Raw buffer (`DXGI_FORMAT_UNKNOWN`, `stride == 0`), including a large clear (`> 256 KiB`),
       emits a single `fill_buffer` with exact `(offset, size, word)`, `UnorderedAccess -> CopyDest -> UnorderedAccess`
       barriers, **0 staging buffers created**, **0 `buffer_copies`**, and **0 `wait_idle` calls** on
       `Reset` and `Drop`.
     - `R32_UINT` buffer UAV with rect subrange `[2, 6)` emits `fill_buffer` at `offset: 8`,
       `size: 16`, exact `data: val[0]`, and 0 staging buffers.
     - Full-view structured buffer UAV (`stride: 16`, `num_rects: 0`) emits `fill_buffer` with
       `data: val[0]` and 0 staging buffers; structured buffer with `num_rects > 0` still fails closed.
     - Typed `R32G32B32A32_UINT` (16-byte pattern) falls back to staging `copy_buffer` (0 `fill_buffer`).
     - `Copy` command list still remains a no-op (0 `fill_buffer`, 0 staging buffers).
   - Disabled host:
     - Raw / `R32_UINT` buffer UAV clear falls back to staging `copy_buffer` (0 `fill_buffer`).

3. **`clear_uav_texture_uses_zero_staging_clear_color_texture_when_enabled`**
   - Enabled host:
     - Full-view float clear on non-RT `R16G16B16A16_FLOAT` emits `clear_color_texture` with
       `ClearColor::Float(color)`, 0 staging buffers, 0 `buffer_to_texture_copies`, 0 `rt_clears`,
       and `UnorderedAccess -> CopyDest -> UnorderedAccess` barriers.
     - Full-view float clear on RT-capable `R32G32B32A32_FLOAT` takes `clear_color_texture` ahead of
       `clear_render_target` (0 `rt_clears`, 0 staging buffers).
     - Full-view `R32_UINT` clear with value `> 2^24` emits `ClearColor::Uint(v)` bit-accurately
       (0 staging buffers).
     - Full-view `R32_SINT` (`DXGI_FORMAT_R32_SINT`) clear via `ClearUnorderedAccessViewUint` with
       high-bit pattern (e.g., `0x8123_4567`) emits `ClearColor::Int([v[0] as i32, ...])`
       bit-accurately (0 staging buffers).
     - Mip 1 / layer 1 2D array texture UAV emits `clear_color_texture` targeting exact
       `SubresourceRange { aspect: Color, base_mip: 1, mip_count: 1, base_layer: 1, layer_count: 1 }`
       and matching barrier subresource ranges.
     - Partial clear (`num_rects > 0`) on `R32G32B32A32_UINT` falls back to staging
       `copy_buffer_to_texture` (0 `clear_color_texture`).
     - `UavClearValue::Uint` on non-integer `R8G8B8A8_UNORM` falls back to staging
       `copy_buffer_to_texture` (0 `clear_color_texture`).
     - `UavClearValue::Float` on integer `R32_UINT` emits neither `clear_color_texture` nor staging.
   - Disabled host:
     - RT-capable float uses `clear_render_target`; non-RT float and `Uint` use staging (0 `clear_color_texture`).

---

## Formal-Soundness & Verification Checklist

- [ ] No title names, raw logs, addresses/RVAs, module names, machine paths, or session IDs.
- [ ] File edits strictly confined to `Cargo.toml`, `Cargo.lock`, `crates/nyxia-d3d12/src/cmdlist.rs`,
      `crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs`, and `designs/wire-gantry-rfc0025-plan.md`.
- [ ] Zero `unsafe` preconditions weakened; all handle/pointer/alignment/bounds checks remain
      ahead of command recording.
- [ ] Acquire `cpu-heavy.lock` before local Cargo commands and `heavy.lock` before local GPU runs.
- [ ] Verification commands (Author PR gate):
  - `cargo update -p gantry-host -p gantry-host-api -p gfx10-spv`
  - `cargo fmt --all -- --check`
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
  - `cargo check --workspace --all-targets --locked`
  - `cargo test --workspace --locked`
  - `cargo run --release -p nyxia-app -- --smoke --device 0 --validation`
  - `python3 -I tools/privacy_scan.py --self-test`
  - `python3 -I tools/privacy_scan.py .`
- [ ] Confirm all existing tests pass without weakening assertions.
- [ ] Include `Demo:` / `Visual:` / `Reuses:` / `Removes:` evidence lines in the PR body and
      confirm all four CI jobs (`linux-check`, `windows-check`, `linux-lavapipe`, `privacy`) pass.

## Post-Implementation Addendum

- Test fixture adjustments in `crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs`:
  - MSAA test source and sRGB textures use `mip_levels = 1` (single-sample `dst_1x` uses `32x32`,
    `mip_levels = 2`, resolving `src_msaa` subresource `1` to `dst_1x` subresource `3` to cover
    mip-scaled extent and array-layer targeting).
  - `RecordingHost` tracks `command_list_kinds` (and records `resolve_cmd_kinds`) so the
    `DIRECT` post-`Dispatch` segment-switch test verifies a `Compute` segment is created before
    `resolve_texture` switches back to a `Graphics` segment.
  - The post-`Dispatch` segment-switch test runs on its own `DIRECT` command list because
    `MockHost::dispatch` rejects dispatches without a bound compute pipeline, keeping the primary
    `Close() == S_OK` assertion clean.
- Local verification (`cargo fmt`, `cargo doc -D warnings`, `cargo check --all-targets --locked`,
  `cargo test --workspace --locked`, release build, `--smoke --device 0 --validation`, and
  `tools/privacy_scan.py`) completed with zero errors and zero validation errors.
