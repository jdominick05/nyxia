# M8V Plan - Accept observed Xbox console-only resource flags for Xbox slot 127 (issue #177)

## 1. Context and privacy-safe observed contract

Base: `fix/177-console-resource-flags` at `55d98bd` (`main` after #174/#175; #176 descriptor-tail
follow-up and #171 old hardening are open and unrelated). This 0-CPU Planner has read repository
source, public Microsoft documentation/SDK headers, public MIT Gantry source at the workspace-pinned
revision, and the privacy-safe issue #177 summary only. No builds, tests, GPU runs, locks, writes
outside this plan, commits, pushes, or PR work were performed.

The privacy-safe observation in issue #177 records that the post-merge clean live scratch probe on
`main` (`55d98bd`) reached the Xbox-origin discovery slot 127 handler (enhanced-barrier
committed-resource creation, `CreateCommittedResource3`-style) with this trace, and the handler
returned `E_INVALIDARG` with zero guest `ACCESS_VIOLATION` and zero host/external faults:

- `heap={type=1 (DEFAULT), cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}`
- `heapFlags=0x8` (`D3D12_HEAP_FLAG_ALLOW_DISPLAY`, accepted by #174)
- `desc={dim=3 (TEXTURE2D), width=3840, height=2160, depthOrArray=1, mips=1, format=28
  (R8G8B8A8_UNORM), layout=0 (UNKNOWN), flags=0x300005, align=0}`
- `layout=3` (`InitialLayout`), clear present, protected null, castable count 0

`0x300005` = public bits `0x5` (`D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET` |
`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`) plus high console-only bits `0x300000`
(`0x100000 | 0x200000`). Nyxia's `validate_committed_resource_shape` rejects every resource-flag
bit outside `PUBLIC_RESOURCE_FLAGS_MASK` (`0x1ff`), so slot 127 returns `E_INVALIDARG` before host
creation even though every other observed field passes validation. The privacy-safe reference
summary in #177 says the reference preserves/ignores high console resource flags and maps only
public bits into host translation.

**Numeric layout clarification (privacy-safe).** The issue #177 prose labels `layout=3` as
`RENDER_TARGET`; the public Windows SDK 10.0.26100.0 `um/d3d12.h` enum (`D3D12_BARRIER_LAYOUT`,
lines 22120-22156) and existing `types.rs:951-1015` define `D3D12_BARRIER_LAYOUT_RENDER_TARGET = 2`
and `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS = 3`. This plan treats the observed numeric `layout=3`
per the public enum and existing mapping: `ResourceState::UnorderedAccess`. Both numeric layout 2
(`RenderTarget`) and layout 3 (`UnorderedAccess`) are already mapped and supported, and both are
consistent with the observed public flags `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS`; no
mapping change or new semantics is needed. Tests cover numeric layout 3 as the observed value and
layout 2 as the alternate supported mapping, and pin the public enum values so this label ambiguity
does not recur.

### 1.1 Current source gaps verified at `55d98bd`

- `crates/nyxia-d3d12/src/device.rs:3007-3016`: `PUBLIC_RESOURCE_FLAGS_MASK` is the union of public
  resource flags (`NONE=0`, `ALLOW_RENDER_TARGET=0x1`, `ALLOW_DEPTH_STENCIL=0x2`,
  `ALLOW_UNORDERED_ACCESS=0x4`, `DENY_SHADER_RESOURCE=0x8`, `ALLOW_CROSS_ADAPTER=0x10`,
  `ALLOW_SIMULTANEOUS_ACCESS=0x20`, `VIDEO_DECODE_REFERENCE_ONLY=0x40`,
  `VIDEO_ENCODE_REFERENCE_ONLY=0x80`, `RAYTRACING_ACCELERATION_STRUCTURE=0x100`) = `0x1ff`.
- `crates/nyxia-d3d12/src/device.rs:3018-3023`: `UNSUPPORTED_RESOURCE_FLAGS_MASK` covers
  cross-adapter, simultaneous-access, both video reference-only flags, and raytracing acceleration
  structure (`0x1f0`). There is no console-only flag mask.
- `crates/nyxia-d3d12/src/device.rs:3142-3241`: `validate_committed_resource_shape(rd, heap_flags,
  memory_class)` first executes `if rd.flags & !PUBLIC_RESOURCE_FLAGS_MASK != 0 { return
  Err(E_INVALIDARG); }` at lines 3147-3149, before `ALLOW_DISPLAY` incompatibility (3150-3157),
  unsupported public flags (`E_NOTIMPL`, 3158-3160), alignment, shape/format/layout, `DENY_*`, and
  displayable-heap restrictions (3226-3239). It is called only once, from
  `xbox_create_committed_resource3_inner` at `device.rs:4495-4497` (verified by repository grep).
- `crates/nyxia-d3d12/src/device.rs:3243-3291`: `validate_reserved_resource_shape` (public
  `CreateReservedResource2` slot 78 path) has its own `PUBLIC_RESOURCE_FLAGS_MASK` check at
  3244-3246 and must remain unchanged.
- `crates/nyxia-d3d12/src/device.rs:3469-3534`: public `CreateCommittedResource` (slot 27) does
  not validate resource flags or heap flags at all (`_heap_flags` is ignored) and passes the
  descriptor to `d3d12_resource_desc_to_gantry` (3500-3504), which reads only public flag bits.
  This existing Windows-origin/public behavior must not change.
- `crates/nyxia-d3d12/src/device.rs:2920-2994`: `d3d12_resource_desc_to_gantry_with_state` maps
  only public resource-flag bits into host usage (`ALLOW_UNORDERED_ACCESS` at 2947/2967,
  `ALLOW_DEPTH_STENCIL`/`DENY_SHADER_RESOURCE`/`ALLOW_RENDER_TARGET` at 2962-2970). High bits are
  naturally ignored; `TextureDesc` is constructed at 2971-2990.
- `crates/nyxia-d3d12/src/device.rs:4448-4575`: `xbox_create_committed_resource3_inner` requires
  `DeviceOrigin::Xbox` at 4476-4478, calls `validate_committed_resource_shape` at 4495-4497, maps
  layout at 4498-4501, checks clear/protected/castable at 4502-4513, converts via
  `d3d12_resource_desc_to_gantry_with_state` at 4514-4518, handles capability probe at 4519-4522,
  copies `riid` at 4524-4534, calls host `create_buffer`/`create_texture` at 4535-4557, constructs
  `new_resource(..., rd, hp, heap_flags, ...)` at 4558-4567, returns via `return_com_interface` at
  4568, and registers buffers only on `S_OK` at 4569-4573. Host errors map through
  `map_resource_host_error` (`device.rs:3025-3032`).
- `crates/nyxia-d3d12/src/resource.rs:40-60,264-340,367-406`: `new_resource` stores the descriptor
  verbatim in `ResourceInner.desc` (including `flags`), `GetDesc` returns that stored descriptor
  (367-373), and `GetHeapProperties` returns stored `heap_props`/`heap_flags` verbatim (385-406).
  No change is needed to preserve `0x300005` in `GetDesc`.
- `crates/nyxia-d3d12/src/types.rs:677-698`: public resource-flag constants end at
  `RAYTRACING_ACCELERATION_STRUCTURE = 0x100`; there is no console-only constant.
  `types.rs:950-1015` pins public barrier layouts (`RENDER_TARGET=2`, `UNORDERED_ACCESS=3`;
  `UNDEFINED=0xffffffff`, `COMMON/PRESENT=0`, etc.) and `d3d12_barrier_layout_to_gantry` maps
  layout 3 to `ResourceState::UnorderedAccess`.
- `crates/nyxia-d3d12/src/xbox_device.rs:150-164`: `discovery_vtbl_xbox()` binds slot 127
  (index 47, offset `0x3f8`) to `dev_xbox_create_committed_resource3` and slot 133 to
  `dev_xbox_create_placed_resource_x`; generic `discovery_vtbl()` (used for Windows-origin devices)
  keeps all 64 discovery slots as distinct `E_NOTIMPL` stubs (lines 166+).
- `crates/nyxia-d3d12/src/device_stubs.rs:298-302`: public slot 76
  `ID3D12Device10::CreateCommittedResource3` is an `E_NOTIMPL` stub and stays that way.
- `crates/nyxia-d3d12/src/trace.rs:816-915`: the slot-127 formatter/emitter already prints the
  public scalar snapshot fields `desc={..., flags={:#x}, ...}` and `layout={layout}` (InitialLayout
  numeric), with no guest dereference and a 64-line cap; no production formatter change is needed
  to observe `flags=0x300005` and `layout=3`.

### 1.2 Scope and non-goals

In scope (minimal observed-contract fix):

1. Define the observed console-only resource-flag allowance mask
   `XBOX_CONSOLE_RESOURCE_FLAGS_MASK = 0x0030_0000` (bits `0x0010_0000 | 0x0020_0000`) with
   documentation that these bits are an observed Xbox console extension, not part of the public
   Win32 `D3D12_RESOURCE_FLAGS` bits modeled by Nyxia, and have no assumed semantics beyond
   accept/store/ignore for Xbox-origin slot 127.
2. Allow that mask only in the Xbox-origin slot-127 validation path, keeping unknown-bit
   `E_INVALIDARG`, unsupported-public-bit `E_NOTIMPL`, displayable-heap/resource-restriction
   `E_INVALIDARG`, and all validation ordering unchanged.
3. Preserve the original `rd.flags` (`0x300005`) in resource storage and `GetDesc`; continue
   mapping only public resource bits into host `BufferDesc`/`TextureDesc` usage, using the existing
   host translation and creation path.
4. Prove the observed slot-127 shape (`3840x2160`, `TEXTURE2D`, `R8G8B8A8_UNORM`, layout `UNKNOWN`,
   `ALLOW_DISPLAY` heap flag, flags `0x300005`, present clear, null protected session, castable 0,
   `InitialLayout=3`) is accepted end-to-end by the synthetic recording host, and document the
   Gantry host-side acceptance/error boundary for the public `ALLOW_UNORDERED_ACCESS` bit.
5. Add synthetic all-target tests for acceptance, preservation, host usage, rejection cases,
   origin/Windows preservation, lifecycle/QI/cleanup, and trace/privacy. Update only tests/docs
   needed; no new dependencies.
6. Verify gate/privacy locally and plan the post-merge clean privacy-safe live probe.

Explicitly out of scope / deferred:

- No interpretation or emulation of the individual console bits `0x100000` / `0x200000`; no
  guessing that they mean UAV/RT/display/compression/tiling or any host behavior. They are opaque
  descriptor flags accepted on Xbox slot 127, stored verbatim, ignored by host mapping. New
  console bits beyond the observed `0x300000` mask require new observed-contract evidence in a
  follow-up issue (unknown bits stay `E_INVALIDARG`).
- No change to Windows-origin/public slots: public slot 27 `CreateCommittedResource` behavior
  (including its existing no-shape-flag-validation / ignore-high-bits behavior), public slot 76
  `E_NOTIMPL`, Windows slot 78 `CreateReservedResource2` validation, generic Windows slot 127
  stub, or advertised feature reporting (`enhanced_barriers_supported = 0`,
  `relaxed_format_casting_supported = 0`, `sampler_feedback_tier = 0`).
- No change to Xbox slot 133 (`CreatePlacedResourceX`) binding, behavior, or tests beyond keeping
  them green.
- No change to heap-flag classification/acceptance from #174 (`0x8 ALLOW_DISPLAY` remains
  accepted with its public displayable-heap restrictions; no new heap-flag allowance).
- No change to descriptor-tail handling (#176): still read only the 52-byte common prefix through
  `Flags`; never read/interpret offsets 52..64.
- No host/Gantry changes, no new crate or Cargo dependency, no host capability or feature-table
  changes, no command-list/view/resource consumer changes, no enhanced-barrier feature expansion.
- No title-specific detection, hashes, assets, names, or heuristics; no raw logs/addresses/module
  names/paths/session IDs in tracked files, issues, or PR text.
- No advancement claim beyond this slot-127 boundary before the post-merge probe.

## 2. Clean-room sources and provenance

Only public Microsoft documentation, public Windows SDK/Win32 headers, public MIT Gantry source at
the workspace-pinned revision, this repository, and the privacy-safe issue #177 contract summary
are used. No external emulator source, private runtime implementation, title data, raw logs, live
addresses, module names/RVAs, machine paths, session IDs, or local image data are copied or
recorded. All test values are synthetic (the observed privacy-safe shape values from #177 are used
as synthetic test constants).

Public contract sources:

- Microsoft Learn:
  - `D3D12_RESOURCE_FLAGS`:
    `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_flags`
    - Public Win32 documented values are `NONE=0`, `ALLOW_RENDER_TARGET=0x1`,
      `ALLOW_DEPTH_STENCIL=0x2`, `ALLOW_UNORDERED_ACCESS=0x4`, `DENY_SHADER_RESOURCE=0x8`,
      `ALLOW_CROSS_ADAPTER=0x10`, `ALLOW_SIMULTANEOUS_ACCESS=0x20`,
      `VIDEO_DECODE_REFERENCE_ONLY=0x40`, `VIDEO_ENCODE_REFERENCE_ONLY=0x80`,
      `RAYTRACING_ACCELERATION_STRUCTURE=0x100` (plus newer `USE_TIGHT_ALIGNMENT` in the current
      Learn page, outside SDK 10.0.26100.0 and outside Nyxia's existing public mask; unchanged).
      No `0x100000` / `0x200000` public values are documented. `ALLOW_UNORDERED_ACCESS` docs
      forbid MSAA textures; observed `sample_desc.count == 1` satisfies this.
  - `D3D12_HEAP_FLAGS`:
    `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags`
    - `D3D12_HEAP_FLAG_ALLOW_DISPLAY` (`0x8`) displayable-heap restrictions: DEFAULT heap,
      TEXTURE2D, alignment 0, array size 1 or 2, mip levels 1, sample count 1/quality 0, layout
      UNKNOWN, format supports `D3D12_FORMAT_SUPPORT1_DISPLAY`, and `ALLOW_DEPTH_STENCIL` /
      `ALLOW_CROSS_ADAPTER` invalid; it does not forbid `ALLOW_UNORDERED_ACCESS` (observed shape
      satisfies every restriction).
  - `D3D12_BARRIER_LAYOUT`:
    `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_barrier_layout`
    and public SDK `um/d3d12.h` lines 22120-22156: `UNDEFINED=0xffffffff`, `COMMON/PRESENT=0`,
    `GENERIC_READ=1`, `RENDER_TARGET=2`, `UNORDERED_ACCESS=3`, etc.
  - `ID3D12Device10::CreateCommittedResource3`, `ID3D12Resource::GetDesc`,
    `D3D12_RESOURCE_DESC`/`D3D12_RESOURCE_DESC1` (public 56-byte prefix layout with `Flags` at
    offset 48, 64-byte DESC1 with tail at 52), and `D3D12_HEAP_PROPERTIES` were already verified
    in `designs/m8u-xbox-slot127-committed-plan.md` Section 2; layout/values are unchanged here.
- Public Windows SDK 10.0.26100.0 `um/d3d12.h` (value verification only):
  - `D3D12_RESOURCE_FLAGS`: lines 3069-3079 end at `RAYTRACING_ACCELERATION_STRUCTURE = 0x100`;
    no console bits `0x100000`/`0x200000` exist in the public Win32 header.
  - `D3D12_BARRIER_LAYOUT`: lines 22120-22156 (`RENDER_TARGET` then `UNORDERED_ACCESS`).
- Public MIT Gantry source at workspace-pinned revision `d5e2558` (`Cargo.lock` /
  workspace `Cargo.toml` pins `gantry-*` at the `d5e25580...` rev):
  - `crates/gantry-host-api/src/resource.rs`: `Format::R8G8B8A8Unorm` (around line 99),
    `TextureUsage` fields (sampled/render_target/depth_stencil/unordered_access/copy_source/
    copy_dest, 843-858), `TextureDesc` (909-933), `ResourceState` (762-792).
  - `crates/gantry-host/src/vkhost/textures.rs`: `vk_format` maps `R8G8B8A8Unorm` to
    `vk::Format::R8G8B8A8_UNORM` (line 72); `image_usage` maps `unordered_access` to
    `VK_IMAGE_USAGE_STORAGE_BIT` and `render_target` to color attachment (304-317);
    `check_texture_desc_with_portability` (412-497) accepts single-sample non-depth-colored
    `R8G8B8A8Unorm` with RT+UAV usage, rejects MSAA UAV (490-493), and validates initial state via
    `texture_state` (495); `texture_state` allows `UnorderedAccess` only when
    `usage.unordered_access` (537) and `RenderTarget` only when `usage.render_target` (548);
    `check_format_usage` (967-988) / `check_format_usage_via_partner` (1009-1020) require the
    device's format features for `SAMPLED_IMAGE`, `COLOR_ATTACHMENT`, `STORAGE_IMAGE`,
    `TRANSFER_SRC`, `TRANSFER_DST`; `VkHost::prepare_image_spec` (`vkhost/mod.rs:1474-1557`) and
    `create_texture` (`vkhost/mod.rs:3532-3587`) call these checks, and `initial_transition`
    (`vkhost/mod.rs:1870-1911`) transitions from `UNDEFINED` to the initial state.
  - `crates/gantry-host-api/src/mock.rs`: `MockHost::new` features (max_texture_2d 8192, max mips
    14, array layers 16, supported sample counts include 1; lines 78-146); `validate_texture`
    (2498-2568) accepts the observed shape and usage flags, enforcing dimensions/mips/samples/
    limits; `create_texture` (819-822).
- Existing repository sources: `designs/m8u-xbox-slot127-committed-plan.md`,
  `designs/m8t-heap-placement-plan.md`, `AGENTS.md`, `crates/nyxia-d3d12/src/{device,types,
  resource,trace,xbox_device,device_stubs}.rs`, `crates/nyxia-d3d12/tests/{device_127_tests,
  device_78_79_tests,device_133_tests,xbox_device_tests}.rs`.

## 3. Public and observed contract anchors

### 3.1 Mask design

Add one named public constant in `types.rs` next to the `D3D12_RESOURCE_FLAGS` constants:

```rust
/// Observed Xbox-origin console-only resource flag bits accepted by the Xbox slot-127
/// committed-resource handler.
///
/// `0x0030_0000 == 0x0010_0000 | 0x0020_0000`. These bits are not part of the public Win32
/// `D3D12_RESOURCE_FLAGS` bits modeled by Nyxia and have no assumed individual semantics: Xbox
/// slot 127 accepts, stores, and preserves them verbatim in `GetDesc` while mapping only public
/// resource bits into host usage. Unknown bits outside this mask remain `E_INVALIDARG`.
pub const XBOX_CONSOLE_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = 0x0030_0000;
```

Rules:

- Minimal observed mask: only `0x0030_0000` (`0x100000 | 0x200000`) is added. No other high bit
  is inferred or guessed.
- Any combination of bits within the console mask is accepted as opaque bits (the mask is
  standard bitmask semantics; the observed value `0x300005` is the primary case, and subsets such
  as `0x300000`, `0x100000|public`, `0x200000|public` are within the observed mask). Bits outside
  `PUBLIC_RESOURCE_FLAGS_MASK | XBOX_CONSOLE_RESOURCE_FLAGS_MASK` remain `E_INVALIDARG`
  (e.g. `0x400000`, `0x80000`, `0x2000`, `0x4000`).
- The mask is disjoint from public flags and from `UNSUPPORTED_RESOURCE_FLAGS_MASK` (`0x1ff` and
  `0x1f0` respectively); assert this in tests. Console bits never count as public RT/DS bits
  (`has_rt_or_ds`), never satisfy/trigger the display incompatible-flags check, and never trigger
  `E_NOTIMPL` through `UNSUPPORTED_RESOURCE_FLAGS_MASK`.
- Public unsupported bits (cross-adapter `0x10`, simultaneous-access `0x20`, video decode `0x40`,
  video encode `0x80`, raytracing `0x100`) still return `E_NOTIMPL` even when combined with
  console bits, except that the existing `ALLOW_DISPLAY` precedence (`ALLOW_DEPTH_STENCIL` or
  `ALLOW_CROSS_ADAPTER` with display -> `E_INVALIDARG`) remains earlier and unchanged.
- Do not name or document the individual bits as any particular feature; only the combined opaque
  observed mask exists.

### 3.2 Exact validation site, signature, and order

`validate_committed_resource_shape` is called only from Xbox-origin slot 127
(`device.rs:4495`). Give it an explicit allowance parameter rather than letting the mask leak into
shared/public validators:

```rust
fn validate_committed_resource_shape(
    rd: &D3D12_RESOURCE_DESC,
    heap_flags: D3D12_HEAP_FLAGS,
    memory_class: MemoryClass,
    allowed_console_resource_flags: D3D12_RESOURCE_FLAGS,
) -> Result<(), HRESULT> {
    let known_resource_flags = PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags;
    if rd.flags & !known_resource_flags != 0 {
        return Err(E_INVALIDARG);
    }
    // Remaining checks unchanged, with public masks:
    //   ALLOW_DISPLAY + (ALLOW_DEPTH_STENCIL | ALLOW_CROSS_ADAPTER) -> E_INVALIDARG
    //   rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK -> E_NOTIMPL
    //   alignment / shape / format / layout / DENY_* / ALLOW_DISPLAY restrictions -> unchanged
}
```

At the single call site in `xbox_create_committed_resource3_inner` (`device.rs:4495-4497`), pass
the mask only after the existing origin check; make origin gating explicit in the argument so the
rule is locally auditable even if code moves:

```rust
let allowed_console_resource_flags = if dev.state.device_origin == DeviceOrigin::Xbox {
    XBOX_CONSOLE_RESOURCE_FLAGS_MASK
} else {
    D3D12_RESOURCE_FLAG_NONE
};
if let Err(hr) = validate_committed_resource_shape(
    &rd,
    heap_flags,
    memory_class,
    allowed_console_resource_flags,
) {
    return hr;
}
```

Preserved validation order (earlier checks win; all before host calls/resource construction/
registry mutation/output beyond initial zeroing):

1. Output pointer alignment/zeroing; active device + `DeviceOrigin::Xbox` (`E_INVALIDARG` for
   Windows-origin direct calls, already at `device.rs:4462-4478`).
2. Null `pHeapProperties`/`pDesc`; unaligned prefix copies (`read_unaligned`, through `Flags` only).
3. Heap properties validation (`E_INVALIDARG`).
4. Heap flags classification (`E_INVALIDARG` unknown outside documented `0x3fed`; `E_NOTIMPL`
   refused documented `0x2f21`; `0x8 ALLOW_DISPLAY` accepted).
5. `validate_committed_resource_shape`:
   - Resource flags outside `PUBLIC_RESOURCE_FLAGS_MASK | XBOX_CONSOLE_RESOURCE_FLAGS_MASK` ->
     `E_INVALIDARG`.
   - `ALLOW_DISPLAY` with public `ALLOW_DEPTH_STENCIL` or `ALLOW_CROSS_ADAPTER` -> `E_INVALIDARG`
     (display check remains before unsupported check).
   - Public `UNSUPPORTED_RESOURCE_FLAGS_MASK` -> `E_NOTIMPL`; console-only bits do not trigger
     this.
   - Alignment, dimension/shape, DXGI format, texture layout, `DENY_*` restrictions, and
     `ALLOW_DISPLAY` displayable-heap restrictions unchanged (`E_INVALIDARG`/`E_NOTIMPL` per
     existing table).
6. Initial layout validation/mapping (`device.rs:4498-4501` / `types.rs:951-1040`), buffer
   non-null clear rule, protected session refusal, castable-format rules, descriptor conversion via
   existing host translation, capability probe (`S_FALSE` after validation), `riid` read, host
   creation, `new_resource`, `return_com_interface`, post-`S_OK` buffer registration.

No new validation check is added before the unknown-bit check, and no existing check is relaxed or
reordered. The observed call's public fields all pass the existing checks once `0x300000` is
recognized as known-for-slot-127: `ALLOW_DISPLAY` display restrictions pass (`Device` heap, 2D
texture, alignment 0, array 1, mips 1, sample 1/quality 0, descriptor layout `UNKNOWN`, format 28
has `DISPLAY`, no DS/cross-adapter), and `0x300005` has no unsupported public bit.

### 3.3 Origin and Windows/public behavior preservation

- `discovery_vtbl()` (Windows-origin devices) is untouched: slot 127 remains its generic
  `E_NOTIMPL` stub that does not dereference arguments. Windows-origin devices never reach the
  Xbox handler through the vtable.
- `discovery_vtbl_xbox()` keeps binding slot 127 (and slot 133); a direct call to
  `dev_xbox_create_committed_resource3` with a Windows-origin/forged/null `this` still returns
  `E_INVALIDARG` at the early active-device/origin check (before any guest dereference).
- Public slot 76 (`CreateCommittedResource3`) remains the `E_NOTIMPL` stub in
  `device_stubs.rs:298-302` on both origins; no feature reporting changes.
- `validate_reserved_resource_shape` (slot 78 public Windows path) and its `PUBLIC`-only mask
  remain untouched, so reserved resource flags `0x300000` still return `E_INVALIDARG`.
- Slot 27 `CreateCommittedResource` (`device.rs:3469-3534`) is untouched: it historically performs
  no resource-flag shape validation and ignores heap flags, mapping only public bits via
  `d3d12_resource_desc_to_gantry`. Do not add console-flag acceptance or new rejection rules to
  slot 27; preserve its existing Windows-origin/public behavior exactly. Tests should confirm the
  existing slot 27 suite remains green, not define a new contract there.
- Xbox slot 133 (`xbox_create_placed_resource_x_inner`, `device.rs:4261-4360`) is untouched; its
  handler does not use `validate_committed_resource_shape`, and its existing tests remain green.
- The console mask is passed only from slot 127's Xbox-origin path; no other validator gains the
  mask.

### 3.4 Storage, `GetDesc`, host translation, and observed-shape host acceptance

- Storage/`GetDesc`: `xbox_create_committed_resource3_inner` already passes the full prefix `rd`
  (with `flags=0x300005`) into `new_resource` (`device.rs:4558-4567`); `ResourceInner.desc` stores
  it (`resource.rs:46,327-337`), and `resource_get_desc` returns it verbatim (`resource.rs:367-373`).
  `GetHeapProperties` returns the validated `hp` and accepted `heap_flags` (`0x8` for the observed
  call) verbatim (`resource.rs:385-406`). No `resource.rs` change is needed; synthetic tests must
  assert `GetDesc().flags == 0x300005` (and full descriptor equality) and
  `GetHeapProperties` returns `0x8`.
- Host usage mapping: `d3d12_resource_desc_to_gantry_with_state` (`device.rs:2920-2994`) already
  tests individual public bits (`& D3D12_RESOURCE_FLAG_*`), so `0x300005` maps identically to
  `0x5`:
  - dimension TEXTURE2D, width 3840, height 2160, depth/array 1, mips 1, format
    `R8G8B8A8_UNORM` -> `Format::R8G8B8A8Unorm`;
  - `is_ds = false`; `sampled = true` (no `DENY_SHADER_RESOURCE`); `render_target = true`;
    `depth_stencil = false`; `unordered_access = true`; `copy_source = true`; `copy_dest = true`;
  - `TextureDesc::texture_2d(3840, 2160, Format::R8G8B8A8Unorm, usage).with_layers(1)
    .with_mips(1).in_memory(MemoryClass::Device).starting_in(<mapped state>)`, `sample_count = 1`;
  - `InitialLayout` numeric 3 maps via `d3d12_barrier_layout_to_gantry` to
    `ResourceState::UnorderedAccess` (numeric 2 maps to `ResourceState::RenderTarget`). Both are
    valid because the public flags include both `ALLOW_RENDER_TARGET` and
    `ALLOW_UNORDERED_ACCESS`.
- Host validation/creation evidence at pinned Gantry revision:
  - `MockHost::validate_texture` accepts this shape (`R8G8B8A8Unorm`, non-BC, nonzero extents,
    `max_texture_2d = 8192 >= 3840`, mips 1 <= 14, layers 1 <= 16, sample count 1 supported, usage
    any) and `create_texture` returns a texture ID; the recording host in `device_127_tests.rs`
    records the resulting `TextureDesc` and destroys it once on drop.
  - `VkHost` maps `R8G8B8A8Unorm` to `R8G8B8A8_UNORM`; `check_texture_desc_with_portability`
    accepts the shape/usage/initial state; `check_format_usage_via_partner` queries the Vulkan
    physical device's format features for `SAMPLED_IMAGE`, `COLOR_ATTACHMENT`, `STORAGE_IMAGE`,
    `TRANSFER_SRC`, `TRANSFER_DST`. If the device reports those features (normal desktop Vulkan
    supporting storage images on R8G8B8A8_UNORM), `create_texture` succeeds. If the device lacks
    `STORAGE_IMAGE` for `R8G8B8A8_UNORM`, Gantry returns `GpuError::Unsupported("texture format
    usage: R8G8B8A8Unorm storage")` (or an equivalent named usage refusal), which Nyxia's existing
    `map_resource_host_error` maps to `E_NOTIMPL`. Per the stop/escalation rule, do not drop
    `ALLOW_UNORDERED_ACCESS` from host mapping to force success; record the host error category
    and escalate as a host/Gantry capability issue outside this slice.
  - Host error mapping remains `map_resource_host_error` (`device.rs:3025-3032`): `OutOfMemory` ->
    `E_OUTOFMEMORY`, `Unsupported` -> `E_NOTIMPL`, `InvalidArgument`/`OutOfRange` -> `E_INVALIDARG`,
    other -> `E_FAIL`. No resource COM object or registry insert on host failure.
- No changes to `trace.rs` production code: the existing slot-127 formatter prints the scalar
  `desc.flags` (`{:#x}`) and `layout` (InitialLayout numeric), so the post-merge probe's trace
  already distinguishes `desc.flags=0x300005` / `desc.layout=0` from `layout=3`, plus
  `backing=texture` and `hr=0x00000000 (S_OK)`. Add formatter tests only (in
  `device_127_tests.rs`, and optionally an existing `trace.rs` unit test) pinning the observed
  console-flags line and privacy-safe scalar formatting; keep gating/caps unchanged.

### 3.5 Error/result precedence summary for console flags (`0x300000` bits)

| Input case (Xbox-origin slot 127 unless stated) | Result | Host / state |
|---|---|---|
| Observed `0x300005`, `ALLOW_DISPLAY` (`0x8`), observed 3840x2160 `R8G8B8A8_UNORM` 2D shape, layout 3 (or 2), clear present, castable 0, valid `riid`/out | `S_OK` | One host `create_texture` with public-bit-derived `TextureDesc`; `GetDesc` flags `0x300005`; `GetHeapProperties` heapFlags `0x8` |
| Same valid observed args with `ppvResource == null` (capability probe) | `S_FALSE` after full validation | No `riid` read, no host call, no registry change |
| `0x300000` console-only bits or `0x300005` with otherwise valid public shape | `S_OK` | Accepted/stored/ignored as opaque bits; host usage reflects only public bits |
| Unknown bit outside `PUBLIC | XBOX_CONSOLE` (e.g. `0x300005 | 0x400000`, `0x400000`, `0x80000`, `0x2000`, `0x4000`) | `E_INVALIDARG` | Out zeroed, no host call, no registry change |
| Public unsupported bit (e.g. `0x300005 | 0x20`, or any of `0x10/0x20/0x40/0x80/0x100`) without display incompatibility | `E_NOTIMPL` | Out zeroed, no host call |
| `ALLOW_DISPLAY` + console bits + `ALLOW_DEPTH_STENCIL` or `ALLOW_CROSS_ADAPTER` | `E_INVALIDARG` (existing display precedence wins over `E_NOTIMPL`) | No host call |
| Console bits + invalid dimensions/format/alignment/layout/display restrictions/`DENY_*` incompatibility | `E_INVALIDARG` (display non-UNKNOWN layout also `E_INVALIDARG`) | No host call |
| Console bits + documented unsupported descriptor layout (`E_NOTIMPL`) / supported shape rules | Unchanged per existing table | No host call on failure |
| Valid observed args but host creation fails | `E_OUTOFMEMORY` / `E_NOTIMPL` / `E_INVALIDARG` / `E_FAIL` per `map_resource_host_error` | No resource COM, no destroy call, no registry insert |
| QI unsupported IID after host creation | `E_NOINTERFACE`, out null | Host handle created then destroyed exactly once; no buffer registry insert |
| Windows-origin device vtable slot 127 | `E_NOTIMPL` generic stub | Args not dereferenced; out unchanged |
| Direct Xbox slot-127 handler call with Windows-origin/null/forged `this` | `E_INVALIDARG` | Out zeroed (if aligned non-null), no guest deref/host call |
| Windows/public slot 76 `CreateCommittedResource3` | `E_NOTIMPL` stub | Unchanged |
| Windows/public slot 78 `CreateReservedResource2` with `0x300000` flag | `E_INVALIDARG` | `validate_reserved_resource_shape` public mask unchanged |
| Windows/public slot 27 `CreateCommittedResource` | Existing behavior unchanged | No new flag validation/acceptance added |

## 4. Concrete design and file-touch matrix

Implementation changes are intentionally tiny:

- `types.rs`: add public `XBOX_CONSOLE_RESOURCE_FLAGS_MASK = 0x0030_0000` with documentation
  (observed Xbox console extension, opaque bits, accepted only by Xbox slot 127, preserved in
  `GetDesc`, ignored by host mapping, unknown bits rejected). Do not add individual bit names or
  change existing public flag constants/masks.
- `device.rs`: import `XBOX_CONSOLE_RESOURCE_FLAGS_MASK`; add
  `allowed_console_resource_flags: D3D12_RESOURCE_FLAGS` parameter to
  `validate_committed_resource_shape` and change only the unknown-bit check to
  `rd.flags & !(PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags) != 0`; keep display and
  unsupported-public checks and all remaining logic identical; in
  `xbox_create_committed_resource3_inner` compute the mask via the explicit
  `DeviceOrigin::Xbox` conditional and pass it at the single call site. Leave
  `validate_reserved_resource_shape`, slot 27, slot 133, slot 76, host translation, and trace
  emission untouched. Update nearby comments/doc comments to mention observed console flags for
  Xbox slot 127 only. Add internal `#[cfg(test)]` unit coverage in `device.rs` (mask
  disjointness/helper contract) if useful alongside the integration tests.
- Tests only: extend `crates/nyxia-d3d12/tests/device_127_tests.rs` with the matrix in Section 7;
  add a reserved-resource regression assertion in `crates/nyxia-d3d12/tests/device_78_79_tests.rs`
  that `0x300000` remains `E_INVALIDARG` on the Windows slot-78 path. No production changes to
  `resource.rs`, `trace.rs`, `xbox_device.rs`, `device_stubs.rs`, `cmdlist.rs`, `heap.rs`,
  `com.rs`, `exports.rs`, `dxgi.rs`, `queue.rs`, `Cargo.toml`, `Cargo.lock`, `nyxia-hle`,
  `nyxia-app`, Gantry, `AGENTS.md`, or `README.md`.
- Optionally add a formatter regression case in `trace.rs` unit tests (no formatter behavior
  change).

| File | Change |
|---|---|
| `designs/m8v-console-resource-flags-plan.md` | This plan; Author appends a privacy-safe post-implementation addendum (gate/probe categories only, no raw logs/addresses/title names/pinned test counts). |
| `crates/nyxia-d3d12/src/types.rs` | Add documented public `XBOX_CONSOLE_RESOURCE_FLAGS_MASK = 0x0030_0000`; no other constant/type/layout change. |
| `crates/nyxia-d3d12/src/device.rs` | Import constant; add `allowed_console_resource_flags` parameter to `validate_committed_resource_shape`; unknown-bit check uses `PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags`; slot-127 inner passes origin-gated `XBOX_CONSOLE_RESOURCE_FLAGS_MASK`; comments; optional internal unit tests. No behavior change to slot 27/76/78/133 or other validators. |
| `crates/nyxia-d3d12/tests/device_127_tests.rs` | Add observed-console-flags creation/GetDesc/host-usage/lifecycle/QI/probe tests, public/none equivalence, console mask variants, unknown/unsupported/display-invalid rejection tests, Windows-origin/direct-handler/slot-76 preservation assertions, observed trace formatter case, and import updates. Existing observed/allow-display tests stay green. |
| `crates/nyxia-d3d12/tests/device_78_79_tests.rs` | Add one regression assertion/case that Windows slot 78 reserved validation still rejects `0x300000` with `E_INVALIDARG` and no host work. |
| `crates/nyxia-d3d12/src/trace.rs` | No production change expected; optional formatter unit test for `flags=0x300005`, `layout=3`, `heapFlags=0x8` (existing gating/cap tests unchanged). |
| `crates/nyxia-d3d12/src/resource.rs` | Untouched (already stores/returns full `rd` and `heap_flags` verbatim; verified). |
| `crates/nyxia-d3d12/src/xbox_device.rs`, `device_stubs.rs` | Untouched (slot 127/133 bindings and slot 76 stub already correct). |

## 5. Invariants and failure modes

- **I1 - Minimal mask / no guessed bits:** Only `0x0030_0000` (`0x100000 | 0x200000`) is added to
  the known resource-flag mask for Xbox slot 127; unknown bits outside public+console remain
  `E_INVALIDARG`; individual console bits have no assumed semantics.
- **I2 - Origin scoping:** The console mask reaches `validate_committed_resource_shape` only from
  the Xbox-origin slot-127 inner handler; the handler already rejects non-Xbox origins before
  validation and the argument is origin-gated explicitly. Windows-origin slot 127 is the generic
  `E_NOTIMPL` stub; direct handler Windows-origin call is `E_INVALIDARG`; public slot 76 stays
  `E_NOTIMPL`; reserved validator and slot 27/133 behavior are unchanged.
- **I3 - Validation order and error classes:** Unknown bits (`E_INVALIDARG`) are checked first;
  `ALLOW_DISPLAY` incompatible flags (`E_INVALIDARG`) before unsupported public flags
  (`E_NOTIMPL`); alignment/shape/format/layout/`DENY_*`/displayable-heap restrictions remain
  `E_INVALIDARG`/`E_NOTIMPL` as before; console bits do not alter `has_rt_or_ds` or display checks
  and do not trigger unsupported-public `E_NOTIMPL`.
- **I4 - Storage and `GetDesc` fidelity:** The full original descriptor prefix (including
  `flags=0x300005`) is stored in `ResourceInner.desc` and returned verbatim by `GetDesc`;
  `GetHeapProperties` returns validated heap properties and accepted `heap_flags` (`0x8`) verbatim;
  no consumer interprets high flags.
- **I5 - Host mapping public bits only:** `d3d12_resource_desc_to_gantry_with_state` maps only
  public bits into `TextureUsage`/`BufferUsage`; observed `0x300005` and public-only `0x5` produce
  identical host descriptors; layout 3 maps to `ResourceState::UnorderedAccess`, layout 2 to
  `ResourceState::RenderTarget`; no host-side console semantics, no Gantry changes.
- **I6 - Observed-shape end-to-end acceptance:** Valid observed args (heap DEFAULT with masks 1/1,
  `ALLOW_DISPLAY` heap flag, 3840x2160 TEXTURE2D `R8G8B8A8_UNORM`, descriptor layout UNKNOWN,
  flags `0x300005`, alignment 0, mips 1, array 1, sample 1/quality 0, InitialLayout 3, clear
  present, protected null, castable 0, `IID_ID3D12RESOURCE`) return `S_OK` on Xbox slot 127,
  create one host texture with the expected public-bit `TextureDesc`, and preserve
  `GetDesc().flags=0x300005`. Probe mode returns `S_FALSE` after validation with no host work.
  If the live Vulkan host lacks `STORAGE_IMAGE` for R8G8B8A8_UNORM, the host `Unsupported` is
  mapped to `E_NOTIMPL` and escalated; public `ALLOW_UNORDERED_ACCESS` is never silently dropped.
- **I7 - Lifecycle/cleanup:** Host handle is created at most once per successful call and owned by
  `ResourceInner`; host error creates no COM resource/registry entry and calls no destroy; QI
  failure drops/destroys once; release destroys once; textures insert no buffer address entry;
  buffers register only after `S_OK`; invalid inputs leave recording-host create/destroy/address
  counts and registry state unchanged and out null/guarded.
- **I8 - Trace/privacy:** Existing slot-127 trace formatter/emitter already prints only copied
  scalar fields (including `flags=0x300005`, `layout=3`) with gating/64-line cap; no new
  dereference or raw memory/tail output; tests use synthetic values only; committed files/PR text
  contain no title/module names, raw logs, live addresses, machine paths, session IDs, or pinned
  test counts.

Failure-mode summary:

| Failure mode | Behavior |
|---|---|
| Unknown resource flag outside public+console (e.g. `0x300005 | 0x400000`) on Xbox slot 127 | `E_INVALIDARG`, out null, no host/registry change |
| Public unsupported flag + console bits (no display conflict) | `E_NOTIMPL`, no host |
| Console bits + `ALLOW_DISPLAY` + DS/cross-adapter | `E_INVALIDARG` (existing display precedence) |
| Console bits + invalid shape/format/alignment/display restriction/`DENY_*` | `E_INVALIDARG` per existing checks, no host |
| Windows-origin slot 127 call | Generic `E_NOTIMPL` stub; args untouched |
| Direct Xbox handler on Windows-origin/null/forged `this` | `E_INVALIDARG`; aligned out zeroed; no deref |
| Public slot 78 reserved flags `0x300000` | `E_INVALIDARG` via unchanged public mask |
| Valid observed args, host unsupported storage usage | `E_NOTIMPL` mapped from `GpuError::Unsupported`; out null; escalate if live host hits this |
| Host OOM/invalid/other error | `E_OUTOFMEMORY`/`E_INVALIDARG`/`E_FAIL` mapped; no resource/registry/destroy |
| QI unsupported IID | `E_NOINTERFACE`; host handle destroyed once; no registry insert |
| Valid observed args, probe (`ppvResource == null`) | `S_FALSE`; no riid read/host/registry; trace `probe=true` |

## 6. Formal-soundness checklist (Author verifies after implementation)

- [x] Mask proof: `XBOX_CONSOLE_RESOURCE_FLAGS_MASK == 0x0030_0000` (`0x100000 | 0x200000`),
  disjoint from `PUBLIC_RESOURCE_FLAGS_MASK` (`0x1ff`) and `UNSUPPORTED_RESOURCE_FLAGS_MASK`
  (`0x1f0`); no other bits added; unknown bits outside union rejected `E_INVALIDARG`. Verified by
  the constants/disjointness and unknown-bit tests in `device_127_tests.rs`.
- [x] Validation-site proof: only `validate_committed_resource_shape`'s first unknown-bit check
  changed; its sole caller is Xbox slot 127; parameter is origin-gated; display/unsupported/
  shape/display-restriction checks and precedence unchanged. Verified by inspection and targeted
  validation/rejection tests.
- [x] Origin proof: Windows-origin slot 127 vtable stub, slot 76 stub, direct-handler
  Windows-origin refusal, slot 78 reserved validation, slot 27 behavior, and Xbox slot 133
  behavior are unchanged; feature reporting unchanged. Verified by new origin/boundary tests and
  the existing binding/feature, slot 78/79 and slot 133 suites (plus the new slot-78 console-mask
  regression).
- [x] Observed contract proof: synthetic observed call (`heapFlags=0x8`, flags `0x300005`, dim
  TEXTURE2D, 3840x2160, format 28, desc layout 0, InitialLayout 3, clear present, protected null,
  castable 0) returns `S_OK`, creates exactly one host texture with expected public-bit
  `TextureDesc`/`ResourceState::UnorderedAccess`, and `GetDesc` returns `flags=0x300005` (full desc
  equality) with `GetHeapProperties` `0x8`. Alternate layout 2 (`RenderTarget`) acceptance and
  public-only `0x5` descriptor/usage equivalence are also covered by recording-host tests.
- [x] Host translation proof: `0x300005` and public-only `0x5` map to identical host usage;
  console-only bits do not alter host `TextureDesc`/`BufferDesc` (including `0x300004` buffer
  mapping); layout 2/3 map to RenderTarget/UnorderedAccess per public enum; RecordingHost/MockHost
  accepts the observed shape; VkHost requirements (format features incl. `STORAGE_IMAGE`,
  `COLOR_ATTACHMENT`, `SAMPLED_IMAGE`) remain as documented in Sections 2/3.4 from the pinned
  sources; host errors map as documented. No Gantry edits.
- [x] Rejection/state proof: unknown bits, unsupported public bits, display incompatibilities,
  invalid dimensions/formats/layouts/`DENY_*`/display restrictions all return documented errors
  with out null/zeroed and no host/registry/address mutation. Verified by validation tests with
  console bits combined.
- [x] Storage/lifecycle proof: resource storage/`GetDesc`/`GetHeapProperties` verbatim; QI/refcount/
  release destroys host handle once; QI failure cleans up once with no registry entry; buffers
  register only after `S_OK`; probe creates no object. Verified by lifecycle/QI/host-error tests
  using the observed console-flags shape.
- [x] Trace/privacy proof: formatter deterministic for observed line with `flags=0x300005`,
  `layout=3`, `heapFlags=0x8`; disabled path silent/capped behavior unchanged; no raw memory/tail
  or private data in committed files/PR/plan. Verified by the new formatter test, existing
  formatter/cap tests, and the privacy scans on the final tree.
- [x] Gate/probe proof (Author local portion; post-merge probe deferred): full PowerShell 5.1 gate
  passed under atomic locks with MSVC/shared target; workspace tests passed in serial test-thread
  mode to avoid documented pre-existing parallel-test races; release smoke reports
  `validation_errors=0`; privacy self-test passes and repository scan is clean. The post-merge
  clean live scratch probe (Section 9) was not run by the Author and remains for the coordinator
  after merge; no slot-127 breakpoint clearance or boundary advancement is claimed here. No pinned
  test counts in tracked docs/plan.

## 7. Synthetic test matrix (synthetic values only)

1. **Constants/ABI (`device_127_tests.rs`):**
   - Pin `XBOX_CONSOLE_RESOURCE_FLAGS_MASK == 0x0030_0000`; disjointness against public supported
     and unsupported mask unions; `D3D12_BARRIER_LAYOUT_RENDER_TARGET == 2`,
     `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS == 3`; existing layout/offset/mask assertions stay
     green. Update imports for `ALLOW_UNORDERED_ACCESS` and the new constant.
2. **Observed console-flags acceptance, `GetDesc`, host usage, lifecycle/QI/probe:**
   - Add helper for observed desc: `texture_2d(R8G8B8A8_UNORM, 3840, 2160,
     ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS | XBOX_CONSOLE_RESOURCE_FLAGS_MASK)`.
   - Call Xbox slot 127 with default heap properties (DEFAULT, node masks 1/1), heapFlags
     `ALLOW_DISPLAY` (`0x8`), observed desc, InitialLayout `UNORDERED_ACCESS` (`3`), non-null
     synthetic clear pointer (presence only; never dereferenced), null protected, castable count 0,
     `IID_ID3D12RESOURCE`, aligned out -> `S_OK`; recording host observes one `create_texture`
     with exact expected `TextureDesc` (dimension 2D, format `R8G8B8A8Unorm`, 3840x2160, depth 1,
     layers 1, mips 1, sample count 1, usage `{sampled:true, render_target:true,
     depth_stencil:false, unordered_access:true, copy_source:true, copy_dest:true}`, memory
     `Device`, initial state `UnorderedAccess`); no buffer creation; `address_calls == 0`;
     `GetDesc` equals full input desc including `flags=0x300005`; `GetGPUVirtualAddress == 0`;
     `GetHeapProperties` returns input heap properties and `0x8`; QI to resource/pageable/device
     child/object/unknown increments refcount, bogus/`ID3D12_HEAP` IID returns `E_NOINTERFACE`
     with null out, release drops to 0 and destroys texture once.
   - Same shape/layout with probe (`ppvResource == null`, invalid sentinel riid pointer) ->
     `S_FALSE`, no host create/address calls, no registry change, no riid read.
   - Same shape with `InitialLayout = RENDER_TARGET (2)` and `ALLOW_DISPLAY` -> `S_OK`, host
     initial state `RenderTarget` (alternate mapping check).
   - Public-only flags `0x5` (RT|UAV) with same shape/layout 3 -> `S_OK`, host `TextureDesc`
     identical to the `0x300005` case, `GetDesc().flags == 0x5` (proves high bits do not affect
     host translation).
   - Console-mask variants: `0x300000` (console-only, plain texture + `HEAP_FLAG_NONE` + layout
     COMMON -> host usage sampled true, RT/UAV false; `GetDesc` flags preserved); `0x100000` /
     `0x200000` subsets with public bits (e.g. `0x300001`, `0x300004`) -> `S_OK`, host usage reflects
     only public bits, `GetDesc` preserved; `0x300004` buffer with layout `UNDEFINED` + `HEAP_FLAG_NONE`
     -> `S_OK`, host `BufferDesc` usage `unordered_access: true`, `GetDesc` preserved (optional but
     useful for buffer public-bit mapping).
   - Existing `NONE` / `ALLOW_RENDER_TARGET` / `ALLOW_DISPLAY` tests remain green.
3. **Validation errors and state preservation (`device_127_tests.rs`):**
   - Unknown bits outside public+console with observed shape/display call and with plain
     texture/buffer + `HEAP_FLAG_NONE`: `0x300005 | 0x400000`, `0x400000`, `0x100000 | 0x400000`,
     `0x80000`, `0x2000`, `0x4000` -> `E_INVALIDARG`, out null, no host calls/registry changes.
   - Each public unsupported flag (`0x10`, `0x20`, `0x40`, `0x80`, `0x100`) OR `0x300005` with
     `HEAP_FLAG_NONE` -> `E_NOTIMPL` (buffer and texture where applicable), out null, no host.
   - Display precedence: `ALLOW_DISPLAY` + `0x300005` + `ALLOW_CROSS_ADAPTER` -> `E_INVALIDARG`;
     `ALLOW_DISPLAY` + `0x300005` + `ALLOW_DEPTH_STENCIL` -> `E_INVALIDARG` (even though
     cross-adapter/depth-stencil would otherwise be unsupported/valid).
   - Console bits (`0x300005`) with `ALLOW_DISPLAY` plus each incompatible shape/field ->
     `E_INVALIDARG`, no host: non-DEFAULT (`UPLOAD`), `TEXTURE1D`/`TEXTURE3D`/buffer, alignment
     64 KiB, alignment 4096, array size 3, mips 2, sample count 2, sample quality 1, descriptor
     layout ROW_MAJOR/64KB_*, format `DXGI_FORMAT_R32_UINT` (lacks DISPLAY), width 0/height 0, depth/array 0,
     unknown dimension, unknown numeric format; `DENY_RT_DS_TEXTURES` (`0x40`)/`DENY_NON_RT_DS_TEXTURES`
     (`0x80`) incompatibilities with console bits -> `E_INVALIDARG`.
   - Existing buffer/texture shape, unsupported-layout, clear/protected/castable, and output
     alignment tests remain green.
4. **Origin/Windows preservation (`device_127_tests.rs`, `device_78_79_tests.rs`):**
   - Windows-origin device vtable slot 127 remains generic `E_NOTIMPL` stub with observed args
     (`heapFlags=0x8`, desc flags `0x300005`, layout 3, valid out) -> `E_NOTIMPL`, out unchanged,
     no host work (stub never dereferences).
   - Direct call to Xbox slot-127 handler with Windows-origin device and valid observed args ->
     `E_INVALIDARG`, out zeroed, no host.
   - Public slot 76 remains `E_NOTIMPL` on both origins.
   - Windows slot 78 `CreateReservedResource2` with valid reserved shape flags `0x300000` ->
     `E_INVALIDARG` (public mask not widened), no host create.
   - Existing slot 27, slot 78/79, slot 133, Xbox binding, and feature-reporting tests remain
     green without behavior changes.
5. **Host failure/cleanup (`device_127_tests.rs`):**
   - RecordingHost `create_texture` failure injection with observed console-flags args:
     `OutOfMemory` -> `E_OUTOFMEMORY`, `Unsupported` -> `E_NOTIMPL`, `InvalidArgument` ->
     `E_INVALIDARG`, `OutOfRange` -> `E_INVALIDARG`, `DeviceLost`/other -> `E_FAIL`; out null, no
     resource creation/registry insert/destroy mismatch.
   - QI failure after successful observed texture create destroys host handle once and inserts no
     registry entry (covered in item 2 and existing QI test).
6. **Trace/privacy (`device_127_tests.rs`, optional `trace.rs`):**
   - Formatter case with heapFlags `0x8`, observed desc `flags=0x300005`, desc layout 0,
     InitialLayout 3, clear present, protected null, castable 0, riid `IID_ID3D12RESOURCE`,
     backing `texture`, `S_OK`: deterministic exact line contains `heapFlags=0x8`,
     `flags=0x300005`, `layout=3`, `backing=texture`, `hr=0x00000000 (S_OK)`; no tail fields/raw
     bytes. Existing formatter matrix and child-process enabled/disabled cap tests remain green.

## 8. Local verification gate and machine-lock protocol (Windows PowerShell 5.1)

The 0-CPU Planner runs no builds/tests/GPU probes and acquires no locks. The Author runs the full
gate on the final implementation head under the repository's atomic lock protocol:

- Acquire `cpu-heavy.lock` atomically (`mkdir`/exclusive creation or repository lock primitive)
  before any local `cargo fmt`, `cargo doc`, `cargo check`, `cargo test`, or `cargo build`;
  release in `finally`. Acquire `heavy.lock` atomically before the GPU release smoke run or any
  live probe (one GPU process at a time), releasing in `finally`; hold both if a cargo command
  launches the GPU process.
- Use the MSVC Rust toolchain only, shared `CARGO_TARGET_DIR` cache (no new per-worktree
  multi-GiB `target/`), and `VK_LOADER_LAYERS_DISABLE=~implicit~` for validation/smoke if implicit
  Vulkan layers interfere with `VK_LAYER_KHRONOS_validation`. Do not run `cargo fmt --all` to
  rewrite untouched files; `cargo fmt --all -- --check` is the gate; only changed Rust files may
  be formatted if needed. PowerShell 5.1 has no `&&`/`||`: one command per line inside
  `try { ... } finally { release }`, check `$LASTEXITCODE`/`$?` and fail on nonzero. If
  pre-existing parallel-test races appear, use the documented `RUST_TEST_THREADS=2` run mode
  without changing test code.
- Commands (under `cpu-heavy.lock`; smoke under `heavy.lock`):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock if invoking cargo), with
# VK_LOADER_LAYERS_DISABLE=~implicit~ as needed:
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: every command exits 0; fmt/doc/check/tests green; release smoke with `--device 0
--validation` reports `validation_errors=0`; privacy self-test passes and repository scan reports
`RESULT PASS`/`0 hit(s)`. Ensure the plan and all changed files are present for the scanner before
the final scan while leaving no scratch files/logs/artifacts in the repo. Never pin exact test
counts in tracked docs/plan/comments; record live test counts only in the PR description or
release notes. No title names, raw logs, addresses, module names/RVAs, machine paths, or session
IDs in tracked files, commits, issues, or PR text.

## 9. Post-merge clean live scratch probe plan (privacy-safe)

After merge of this slice:

1. Check out merged `main` cleanly and build `nyxia-app` (debug as needed) under
   `cpu-heavy.lock` with the MSVC toolchain and shared `CARGO_TARGET_DIR`; no scratch
   instrumentation or modified source in the committed tree.
2. Acquire `heavy.lock` atomically (one GPU process at a time; set
   `VK_LOADER_LAYERS_DISABLE=~implicit~` if implicit layers interfere). Launch the built executable
   through the existing scratch-probe CLI using only the local user-supplied scratch image and no
   console window (for example .NET `ProcessStartInfo` with redirected stdout/stderr and
   `CreateNoWindow=True`):
   `--boot-probe <local-scratch-image> --stage entry --timeout-ms 15000 --trace-hle --trace-d3d12
   --verbose`.
3. Raw stdout/stderr stay only in fresh OS temp files with a `nyxia-` scratch prefix and never
   enter the repository, issue, commit message, or PR body. Release `heavy.lock` in `finally`.
4. Read and report only privacy-safe facts from raw logs:
   - process exit code/status and whether the 15 s timeout elapsed;
   - whether slot 127 was reached and its bounded trace result category (`S_OK`, `S_FALSE`,
     `E_NOTIMPL`, `E_INVALIDARG`, `E_NOINTERFACE`, `E_FAIL`, `E_OUTOFMEMORY`) with public
     scalar fields only (`heapFlags`, `desc.flags`, descriptor dim/format/layout, InitialLayout
     numeric, clear/protected/castable presence, `backing=buffer|texture|none`);
   - whether the guest breakpoint previously hit immediately after slot 127 cleared or still
     occurs;
   - if cleared, the next public API/slot boundary category or timeout, and whether the next stop
     is a guest breakpoint/exception or timeout;
   - guest breakpoint/AV categories and host/external VEH fault counts (expected zero
     host/external faults and zero guest AV if no regression);
   - no raw addresses/pointers, module names/RVAs, raw log lines, title/archive names, machine
     paths, session IDs, or guest memory/descriptor dumps.
5. Report the resulting boundary honestly in the plan addendum/PR or follow-up issue:
   - **Branch A (expected):** slot 127 returns `S_OK` with `heapFlags=0x8`, `desc.flags=0x300005`,
     `backing=texture`, and the guest advances past the prior breakpoint to a further public
     API/HLE call; record only the next boundary category for a follow-up slice without expanding
     this PR.
   - **Branch B:** slot 127 succeeds but guest immediately hits a new unsupported public API/slot/
     guest breakpoint; record the public method/slot/result category and leave it as the next
     slice.
   - **Branch C:** slot 127 still returns `E_NOTIMPL` or `E_INVALIDARG`; inspect only
     privacy-safe categories (flags/heapFlags/descriptor/InitialLayout/backing/HRESULT). If the
     trace shows host `Unsupported` (e.g. host texture creation could not carry the public
     `ALLOW_UNORDERED_ACCESS` storage usage for `R8G8B8A8_UNORM`) or another validation failure,
     do not weaken validation, drop public bits, or guess console semantics; determine whether a
     documented field was misclassified and escalate per Section 10 if host/console semantics
     beyond the observed contract are required.
   - **Branch D:** host/external VEH fault, guest AV, or timeout with new regression; stop,
     investigate/fix the regression, and do not claim advancement.

Advancement beyond the immediate slot-127 boundary is not assumed.

## 10. Stop/escalation branch

Stop and escalate to the orchestrator (with only privacy-safe categories/evidence) if any of the
following occurs:

- Observed console-flag semantics beyond accept/store/ignore are required (e.g. guest depends on
  driver/host behavior tied to `0x100000`/`0x200000`, or new console bits beyond `0x300000`
  appear); record the observed public flag category and request an owner contract decision rather
  than guessing bit semantics.
- The real host reports `Unsupported`/an error for the observed valid back-buffer shape because of
  the public `ALLOW_UNORDERED_ACCESS` (e.g. no `STORAGE_IMAGE` feature for `R8G8B8A8_UNORM` in
  VkHost), or any other host error on the observed shape. Do not silently strip
  `ALLOW_UNORDERED_ACCESS` or alter public feature reporting; record the host error category and
  stop, as a host/Gantry capability change or contract decision is outside this slice.
- A Windows-origin/public slot behavior change appears necessary, or slot 27/76/78/133 tests would
  need changed expectations; this slice must preserve them.
- Implementing the fix would require Gantry/other-crate changes, a new dependency, title-specific
  behavior/workarounds, raw logs/disassembly/title data, or undoing #174 heap-flag/display or #176
  descriptor-tail decisions.
- The live probe reaches a new unrelated public API boundary, guest breakpoint, or fault: record
  only the privacy-safe category and keep the PR scoped to slot 127; do not expand scope or claim
  progress beyond the observed outcome.

## 11. Privacy-safe PR evidence lines

The PR body includes `Closes #177`, `Demo:`, `Visual: N/A`, `Reuses:`, `Removes:`, live gate
results (record live test counts only there), `validation_errors=0`, privacy scan
`RESULT PASS`/`0 hit(s)`, and privacy-safe live probe categories (whether slot 127 cleared, the
accepted `0x300005`/`ALLOW_DISPLAY` shape category, and the next public boundary). It contains no
title names/identifiers, archive names, raw logs, pointers/addresses, module names/RVAs, machine
paths, session IDs, or guest memory dumps. The Author appends a privacy-safe post-implementation
addendum to this plan with gate/probe outcomes and no pinned test counts.

## 12. Open questions and recorded design decisions

- **Observed console mask scope (decided):** accept exactly `XBOX_CONSOLE_RESOURCE_FLAGS_MASK =
  0x0030_0000` (`0x100000 | 0x200000`) as opaque bits only for Xbox-origin slot 127;
  preserve/store original `rd.flags` in `GetDesc`; map only public bits to host usage; unknown
  extra bits remain `E_INVALIDARG`; unsupported public bits remain `E_NOTIMPL`; no individual
  bit meanings are inferred. Public Win32 SDK 10.0.26100.0 and Learn docs confirm these bits are
  not public Win32 resource flags, so they are documented strictly as an observed Xbox-origin
  console extension.
- **`layout=3` label correction (decided):** public `D3D12_BARRIER_LAYOUT` and existing
  `types.rs` define `RENDER_TARGET=2`, `UNORDERED_ACCESS=3`; observed numeric layout 3 is treated
  as `UNORDERED_ACCESS` per public enum, and tests cover layout 3 (observed) and layout 2
  (alternate) without changing mapping code. The issue #177 prose label is not relied on.
- **Host `ALLOW_UNORDERED_ACCESS` handling (decided, escalate if host lacks feature):** existing
  `d3d12_resource_desc_to_gantry_with_state` maps the public UAV bit to host
  `unordered_access: true`, and Gantry VkHost accepts the observed shape when the Vulkan device
  reports the standard R8G8B8A8_UNORM sampled/color-attachment/storage/transfer features (mock
  host accepts unconditionally). If the live host lacks storage-image support for this format,
  `Unsupported` maps to `E_NOTIMPL`; escalate rather than weakening public bits.
- **Slot 27 / Windows behavior (decided):** do not add validation or console acceptance to public
  `CreateCommittedResource`; preserve its existing no-shape-flag-validation/ignore-high-bits
  behavior; Windows slot 127 remains generic `E_NOTIMPL`; direct handler Windows-origin call
  remains `E_INVALIDARG`; slot 78 reserved validation remains strict `PUBLIC`-only.
- **Unrelated open items (deferred, untouched):** #176 strict `D3D12_RESOURCE_DESC1` nonzero-tail
  handling remains open/unrelated; #171 old hardening remains open/unrelated; descriptor-tail
  handling stays prefix-only as decided in #174/#175; heap-flag semantics stay as decided in #174.
- **Next boundary after slot 127 (deferred):** if the post-merge probe advances past slot 127 to
  another public API/slot, record it as the next slice without expanding this PR; if slot 127
  still fails, follow the Section 9 Branch C/D escalation.

## 13. Post-implementation addendum (Author, privacy-safe)

Implemented on branch `fix/177-console-resource-flags` per this plan:

- `crates/nyxia-d3d12/src/types.rs`: added documented public
  `XBOX_CONSOLE_RESOURCE_FLAGS_MASK: D3D12_RESOURCE_FLAGS = 0x0030_0000` as an opaque observed
  Xbox-origin console extension with no inferred per-bit semantics.
- `crates/nyxia-d3d12/src/device.rs`: added origin-gated `allowed_console_resource_flags` to
  `validate_committed_resource_shape`; only the first unknown-bit check now uses
  `PUBLIC_RESOURCE_FLAGS_MASK | allowed_console_resource_flags`. Xbox-origin slot 127 passes
  `XBOX_CONSOLE_RESOURCE_FLAGS_MASK` only when `DeviceOrigin::Xbox`; other callers/validators,
  slot 27/76/78/133 behavior, host translation, and `resource.rs`/`trace.rs`/Gantry production code
  are unchanged.
- `crates/nyxia-d3d12/tests/device_127_tests.rs`: added synthetic coverage for mask constants/
  disjointness and public barrier layout enum values; observed `0x300005` acceptance with
  `ALLOW_DISPLAY` (`heapFlags=0x8`), layout 3 and layout 2, host public-bit `TextureDesc`, verbatim
  `GetDesc`/`GetHeapProperties`, QI/lifecycle, and capability probe; console mask subsets
  (`0x300000`, individual `0x100000`/`0x200000`, `0x300001`, `0x300004`, `0x300005` textures and a
  `0x300004` buffer) mapping only public bits; unknown-bit, unsupported-public-bit, display
  precedence, shape/format/layout/alignment/display-restriction and `DENY_*` rejections with no
  host/registry mutation; Windows-origin vtable/direct-handler/slot 76 preservation; host error
  mapping and QI-failure cleanup; and deterministic privacy-safe observed trace-line formatting.
- `crates/nyxia-d3d12/tests/device_78_79_tests.rs`: added Windows slot-78 reserved-resource
  regression assertions that `0x300000` and `0x300005` remain `E_INVALIDARG` with no host creation.

Accepted/rejected flag categories (synthetic):
- Accepted on Xbox-origin slot 127 only: public bits within `0x1ff` plus any subset of
  `XBOX_CONSOLE_RESOURCE_FLAGS_MASK` (`0x300000`; observed `0x300005` = public
  `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` plus console bits). Original `rd.flags` is
  preserved verbatim in `GetDesc`; only public bits drive host usage/TextureDesc/BufferDesc.
- Rejected `E_INVALIDARG`: bits outside `PUBLIC_RESOURCE_FLAGS_MASK | XBOX_CONSOLE_RESOURCE_FLAGS_MASK`
  (for example `0x400000`, `0x80000`, `0x2000`, `0x4000` and combinations); `ALLOW_DISPLAY`
  with `ALLOW_DEPTH_STENCIL` or `ALLOW_CROSS_ADAPTER` (display precedence preserved); all existing
  shape/format/layout/alignment/sample/display/`DENY_*` violations even with console bits;
  direct Windows-origin slot-127 handler call; Windows-origin generic slot-127 stub; and Windows
  slot-78 reserved validation with console bits.
- Rejected `E_NOTIMPL`: unsupported public flags (`0x10`, `0x20`, `0x40`, `0x80`, `0x100`)
  combined with console bits on non-display validation paths, unchanged.

Observed-shape host boundary: the synthetic recording host accepted the observed
`TEXTURE2D 3840x2160 R8G8B8A8_UNORM`, layout UNKNOWN, flags `0x300005`, heapFlags `0x8` shape for
both InitialLayout 3 (`UnorderedAccess`) and 2 (`RenderTarget`), returning `S_OK` and producing the
expected public-bit `TextureDesc` (sampled, render target, unordered access, copy source/dest,
Device memory, sample count 1). No host/Gantry change was made. The live VkHost path still depends
on the device exposing the public format features for the public `ALLOW_UNORDERED_ACCESS` usage as
documented in Sections 2/3.4; the Author did not run a live title probe, so no live host capability
mismatch was observed and no stop/escalation branch was triggered locally.

Local gate results on the final implementation head (atomic machine locks, MSVC toolchain, shared
target cache; no pinned test counts here):
- `cargo fmt --all -- --check`: passed (only changed Rust files formatted).
- `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked`: passed.
- `cargo check --workspace --all-targets --locked`: passed.
- `cargo test --workspace --locked`: passed in serial test-thread mode to avoid the documented
  pre-existing local parallel-test races (the default-thread run hit the unrelated `nyxia-app`
  parallel heap issue and the 2-thread run hit the known unrelated `nyxia-hle` `live_boot_tests`
  race; no test code was changed); all non-ignored tests green and the ignored set unchanged
  (Vulkan-ICD-gated `vk_bridge_e2e` tests). Live counts are recorded only in the PR body.
- `cargo build --release -p nyxia-app --locked`: passed.
- Release `nyxia-app.exe --smoke --device 0 --validation` under `heavy.lock` with
  `VK_LOADER_LAYERS_DISABLE=~implicit~`, redirected stdout/stderr and no console window: exit `0`,
  `validation_errors=0`.
- `python -I tools/privacy_scan.py --self-test`: passed.
- `python -I tools/privacy_scan.py .`: `RESULT PASS`, `0 hit(s)`.

Post-merge clean privacy-safe live scratch probe: not performed by this Author; deferred to the
coordinator/orchestrator after merge. No slot-127 breakpoint clearance, next public boundary, or
#158 boundary advancement is claimed in this addendum.
