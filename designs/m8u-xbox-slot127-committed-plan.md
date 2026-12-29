# M8U Plan - Xbox device slot 127 enhanced-barrier committed-resource creation (issue #174)

## 1. Context and privacy-safe observed contract

Base: `fix/174-slot127-committed3` at `f02db55` (`main` after #172/#173, #164/#169 and
#166/#170; #171 is unrelated M8S hardening). This 0-CPU Planner has read source, public
Microsoft documentation/SDK headers, and the privacy-safe issue #174 summary only. No
builds, tests, GPU runs, locks, writes outside this plan, commits, pushes, or PR work were
performed.

The privacy-safe observation in #174 records:

- The clean live scratch probe advanced through descriptor-heap creation, CPU/GPU heap
  handles, descriptor view creation, placed-resource creation, and
  `GetResourceAllocationInfo` (6 descriptor-heap creates, 7 CPU-handle queries and other
  public successes).
- The guest then called the Xbox-origin discovery region slot 127
  (`ID3D12DeviceX.ext_slot[127]`), which currently dispatches to a generic traced
  `E_NOTIMPL` stub, and immediately reached a guest `BREAKPOINT` (`0x80000003`), with
  zero guest `ACCESS_VIOLATION` faults and zero host/external faults.
- The privacy-safe reference mapping identifies slot 127 (vtable offset `0x3f8`) as
  enhanced-barrier committed-resource creation used by the guest for back buffers, with
  the public `CreateCommittedResource3`-style 11-argument Win64 shape:
  `(this, pHeapProperties, HeapFlags, pDesc, InitialLayout, pOptimizedClearValue,
  pProtectedSession, NumCastableFormats, pCastableFormats, riidResource, ppvResource)`.
- A follow-up privacy-safe live trace of the slot-127 hit shows register arguments
  `a1 = <heap-properties pointer>`, `a2 = 0x8` (`D3D12_HEAP_FLAG_ALLOW_DISPLAY`), and
  `a3 = <descriptor pointer>`. This matches the privacy-safe back-buffer creation
  observation and means `D3D12_HEAP_FLAG_ALLOW_DISPLAY` (`0x8`) must be accepted by slot
  127 per the public `D3D12_HEAP_FLAGS` and displayable-heap contract; refusing all
  nonzero heap flags would leave the observed back-buffer path failing at slot 127.
- Nyxia already implements public committed/placed resource creation and shared resource,
  heap, address-registry, COM QI, and cleanup plumbing; public `CreateCommittedResource`
  is slot 27, public `CreateCommittedResource3` is slot 76 (a bound `E_NOTIMPL` stub for
  Windows-origin devices), and the Xbox discovery region has 64 trailing slots `80..=143`,
  of which only observed slot 133 is currently bound.

### 1.1 Current source gaps verified at `f02db55`

- `crates/nyxia-d3d12/src/xbox_device.rs:33-34`: `XboxDeviceExtensionFn` carries only
  `this` + six words (`arg1..arg3` registers and three stack words), while slot 127's
  public shape needs `this` + ten words (three register arguments plus seven stack words).
- `crates/nyxia-d3d12/src/xbox_device.rs:47-63`: generic discovery stub macro accepts
  only the narrow signature and traces the first three arguments.
- `crates/nyxia-d3d12/src/xbox_device.rs:135-140`: `discovery_vtbl_xbox()` binds only
  slot 133 (region index 53). Slot 127 (region index 47; vtable byte offset
  `640 + 47 * 8 = 1016 = 0x3f8`) remains a generic `E_NOTIMPL` stub.
- `crates/nyxia-d3d12/src/device.rs:573-575` and
  `crates/nyxia-d3d12/src/device_stubs.rs:298-302`: public `ID3D12Device10::CreateCommittedResource3`
  (slot 76) is an `E_NOTIMPL` stub and must remain unchanged for Windows-origin devices.
- `crates/nyxia-d3d12/src/types.rs:666-735`: only `D3D12_RESOURCE_DESC` (56 bytes) exists;
  there is no `D3D12_RESOURCE_DESC1`/`D3D12_MIP_REGION`, and heap-flag constants cover
  only a subset of the public `D3D12_HEAP_FLAGS` values (`types.rs:586-593`).
  `D3D12_BARRIER_LAYOUT` values and the supported mapping already exist
  (`types.rs:801-889`), as do resource flags (`types.rs:643-664`), states
  (`types.rs:737-799`), heap properties (`types.rs:547-584`), and layouts
  (`types.rs:632-641`).
- `crates/nyxia-d3d12/src/device.rs:3004-3273`: existing `CreateReservedResource2`
  validation/backing implements resource-flag masks, documented-vs-unknown layout
  classification, protected-session refusal, castable-format refusal, host error mapping,
  and sparse backing. It is the closest existing validation precedent.
- `crates/nyxia-d3d12/src/device.rs:3275-3340`: slot 27 `CreateCommittedResource` creates
  committed buffer/texture backing through `dev.state.host.create_buffer`/
  `create_texture`, registers buffer addresses, constructs `new_resource`, and returns via
  `return_com_interface`.
- `crates/nyxia-d3d12/src/device.rs:4019-4160`: observed slot 133
  (`CreatePlacedResourceX`) shows the widened Xbox handler pattern, output-pointer
  zeroing, Xbox-origin defense check, descriptor conversion, capability probe, host
  backing, and COM return.
- `crates/nyxia-d3d12/src/device.rs:4407-4426`: `return_com_interface` handles `riid` QI
  and drops the created COM pointer on QI failure; `resource.rs:145-152` destroys the
  underlying host handle on `ResourceInner` drop; `resource.rs:264-340` constructs the
  COM resource and registers Upload resources; `resource.rs:367-406` implements
  `GetDesc`, `GetGPUVirtualAddress`, and `GetHeapProperties`.
- `crates/nyxia-d3d12/src/cmdlist.rs:47-76`: `BufferAddressRegistry` stores
  `(gpu_address, size, BufferId)` entries and resolves addresses; it has no remove-on-drop
  operation in this slice.
- `crates/nyxia-d3d12/src/device.rs:1252-1262` and `1292-1304`: public feature reporting
  advertises sampler-feedback tier 0, enhanced barriers unsupported (`0`), and relaxed
  format casting unsupported (`0`). Those advertised capabilities must remain unchanged.
- `crates/nyxia-d3d12/src/trace.rs:43-46, 463-542, 743-840`: trace helpers gate on
  `NYXIA_TRACE_D3D12`, cap emitted lines per family, and do not dereference opaque guest
  arguments in formatters. Slot 78 and slot 133 traces are the formatting precedents.

### 1.2 Scope and non-goals

In scope:

1. Widen the shared Xbox discovery function-pointer ABI to the 11-argument (this + ten)
   Win64 shape and bind `XBOX_DEVICE_VTBL` discovery slot 127 (region index 47) to a new
   Xbox-origin committed-resource handler, matching the slot 133 binding pattern.
2. Implement the public `ID3D12Device10::CreateCommittedResource3` documented contract for
   that observed slot: argument validation/order, `D3D12_RESOURCE_DESC1` common-prefix
   descriptor handling, `D3D12_BARRIER_LAYOUT` mapping, heap properties/flags, clear value
   rules, protected-session refusal, castable-format refusal, capability-probe/output
   semantics, and COM QI/lifecycle behavior.
3. Reuse existing committed-resource host backing, `new_resource`, upload registration,
   buffer-address registry, resource COM methods, and COM output helpers with no host or
   registry leak on validation/creation/QI failures.
4. Add a bounded, privacy-safe slot-127 trace formatter/emitter and all-target synthetic
   tests, plus minimal signature updates to existing Xbox/133 tests.
5. Leave Windows-origin behavior entirely bounded and unchanged, including public slot 76
   `E_NOTIMPL`; preserve existing feature reporting and all public slot semantics.

Explicitly out of scope / deferred:

- No implementation of public Windows slot 76 `CreateCommittedResource3`; no change to
  `enhanced_barriers_supported` or `relaxed_format_casting_supported` feature reporting.
- No enhanced-barrier command-list API, no public `D3D12_BARRIER_LAYOUT` support expansion
  beyond the existing shared mapping, and no change to existing `CreateReservedResource2`
  behavior.
- No sampler-feedback map implementation; Nyxia continues to report sampler-feedback tier
  0 and does not accept feedback-specific formats.
- No new protected-resource-session support (`CreateProtectedResourceSession*` remain
  stubs); non-null protected sessions are refused with `E_NOTIMPL`.
- No relaxed format-casting model; nonzero castable format counts are refused without
  reading the array.
- No host heap-flag feature expansion beyond the accepted committed-resource flag
  semantics in Section 3.4: observed `D3D12_HEAP_FLAG_ALLOW_DISPLAY` (`0x8`) and
  compatible resource-restriction/permissive heap flags are accepted with their public
  descriptor restrictions enforced; documented flags requiring unsupported heap
  semantics return `E_NOTIMPL`; unknown bits return `E_INVALIDARG`.
- No `D3D12_CLEAR_VALUE` contents/format validation or clear-value storage; the pointer is
  presence-only and is never dereferenced (except the documented buffer-null rule, which
  only tests pointer nullness). This mirrors existing committed/placed/reserved handlers.
- No change to `ResourceInner`, `BufferAddressRegistry`, command-list consumers, Gantry,
  `nyxia-hle`, `nyxia-app`, `AGENTS.md`, or `README.md`; no new Cargo dependencies.

## 2. Clean-room sources and provenance

Only public Microsoft documentation, public Windows SDK/Win32 headers, public DirectX
specifications, this repository, and the privacy-safe #174 summary are used. No external
emulator source, private runtime implementation, title data, disassembly, raw logs, live
addresses, machine paths, module names/RVAs, session IDs, or local image data are copied or
recorded. All test inputs are synthetic.

Public contract sources:

- Microsoft Learn:
  - `ID3D12Device10::CreateCommittedResource3`:
    `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device10-createcommittedresource3`
    - 10 explicit parameters plus `this` (11 Win64 words), `pDesc: const D3D12_RESOURCE_DESC1*`,
      `InitialLayout: D3D12_BARRIER_LAYOUT` (undefined for buffers), optional
      `pOptimizedClearValue`, optional `pProtectedSession`, `NumCastableFormats`,
      `pCastableFormats`, `REFIID riidResource`, optional `ppvResource`; capability probe
      with `ppvResource == nullptr` creates no object and returns `S_FALSE` when `pDesc` is
      valid; `E_OUTOFMEMORY` is documented for allocation failure.
  - `ID3D12Device::CreateCommittedResource`:
    `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createcommittedresource`
    - `pOptimizedClearValue` must be `nullptr` for `D3D12_RESOURCE_DIMENSION_BUFFER`;
      `riidResource` may request any interface and unsupported interfaces fail with
      `E_NOINTERFACE`; capability-probe and optional-out rules.
  - `D3D12_RESOURCE_DESC1` / `D3D12_RESOURCE_DESC` / `D3D12_MIP_REGION`:
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_resource_desc1`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_resource_desc`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_mip_region`
    - Common descriptor field order, buffer rules (width > 0, height=1,
      depth/array=1, mips=1, format UNKNOWN, sample count 1/quality 0, layout ROW_MAJOR),
      texture rules (dimensions > 0, 1D height 1, valid format, alignment 0/64 KiB
      (textures also document 4 KiB/4 MiB cases not modeled)), `MipLevels` may be 0 or
      positive, and the sampler-feedback mip region tail.
  - `D3D12_HEAP_PROPERTIES` / `D3D12_HEAP_FLAGS` / `D3D12_HEAP_TYPE`:
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_heap_properties`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_flags`
    - Non-custom heap types require `CPUPageProperty == UNKNOWN` and
      `MemoryPoolPreference == UNKNOWN`; creation/visible node masks use single-node
      semantics where zero is equivalent to one.
    - `D3D12_HEAP_FLAG_ALLOW_DISPLAY` (`0x8`) marks a displayable heap: public docs allow
      it only with `CreateCommittedResource`/`CreateCommittedResource3` on
      `D3D12_HEAP_TYPE_DEFAULT`, and require the resource description to be TEXTURE2D,
      alignment 0, array size 1 or 2, mip levels 1, sample count 1/quality 0, layout
      `UNKNOWN`, a format supporting `D3D12_FORMAT_SUPPORT1_DISPLAY`, and neither
      `ALLOW_DEPTH_STENCIL` nor `ALLOW_CROSS_ADAPTER`. Displayable heaps may be created
      outside a swapchain; they cannot actually be presented with the flag alone.
    - `DENY_BUFFERS`, `DENY_RT_DS_TEXTURES`, `DENY_NON_RT_DS_TEXTURES`, and the
      `ALLOW_ONLY_BUFFERS`/`ALLOW_ONLY_NON_RT_DS_TEXTURES`/`ALLOW_ONLY_RT_DS_TEXTURES`
      aliases restrict which resource kinds an implicit heap may contain;
      `CREATE_NOT_ZEROED` only permits skipping OS zeroing (not a promise of nonzero
      memory). `SHARED`, `SHARED_CROSS_ADAPTER`, `HARDWARE_PROTECTED`,
      `ALLOW_WRITE_WATCH`, `ALLOW_SHADER_ATOMICS`, `CREATE_NOT_RESIDENT`, and
      `TOOLS_USE_MANUAL_WRITE_TRACKING` request runtime/shared/write-watch/residency/
      tooling semantics that Nyxia's single-resource host backing does not implement.
  - `D3D12_BARRIER_LAYOUT`, `D3D12_RESOURCE_FLAGS`, `D3D12_CLEAR_VALUE`,
    `D3D12_TEXTURE_LAYOUT`:
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_barrier_layout`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_flags`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_clear_value`
    - `https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_texture_layout`
  - Direct3D 12 return codes:
    `https://learn.microsoft.com/en-us/windows/win32/direct3d12/d3d12-graphics-reference-returnvalues`
  - Public DirectX specifications:
    - Enhanced Barriers (`https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html`)
    - Sampler Feedback (`https://microsoft.github.io/DirectX-Specs/d3d/SamplerFeedback.html`)
- Local public Windows SDK 10.0.26100.0 `um/d3d12.h` (layout/value verification only):
  - `D3D12_HEAP_FLAGS`: lines 3009-3028 (includes
    `D3D12_HEAP_FLAG_TOOLS_USE_MANUAL_WRITE_TRACKING = 0x2000`).
  - `D3D12_RESOURCE_DESC`/`D3D12_MIP_REGION`/`D3D12_RESOURCE_DESC1`/`D3D12_CLEAR_VALUE`:
    lines 3081-3132.
  - `D3D12_BARRIER_LAYOUT`: lines 22120-22156.
  - `ID3D12Device10::CreateCommittedResource3`: lines 23487-23497.
- Public Win64 x64 calling convention: first four arguments in `rcx`, `rdx`, `r8`, `r9`
  (with `r8`/`r9` 32-bit values in their low halves for enums/counts), remaining arguments
  in 8-byte stack slots after the 32-byte shadow space at entry `[rsp+0x28]` onward;
  `REFIID` is a pointer argument; pointers are 8 bytes.
- Existing repository sources listed in Section 1.1 and `AGENTS.md` (clean-room rules,
  gate, and lock protocol).

No undocumented console layout or private data is used. The slot-127 index and call shape
come only from the privacy-safe #174 contract; the 11-argument public ABI is the
authoritative public `CreateCommittedResource3` contract.

## 3. Public and observed contract anchors

### 3.1 Exact slot 127 ABI and widened discovery function type

The observed Xbox discovery slot 127 is region index `127 - 80 = 47` in
`ID3D12DeviceVtbl.xbox_discovery`, at vtable byte offset `640 + 47 * 8 = 1016 = 0x3f8`.
It is inside the existing 64-slot `ID3D12DeviceXboxDiscoveryVtbl` (512 bytes); vtable
layout, size, and offset do not change.

`XboxDeviceExtensionFn` must be widened from 7 words (`this` + 3 registers + 3 stack)
to 11 words (`this` + 3 register arguments + 7 stack arguments):

```rust
pub type XboxDeviceExtensionFn = unsafe extern "win64" fn(
    *mut c_void, // rcx: this
    usize,       // rdx: arg1
    usize,       // r8:  arg2 (low 32 used by 32-bit enums/flags)
    usize,       // r9:  arg3
    usize,       // [rsp+0x28]: stack arg4
    usize,       // [rsp+0x30]: stack arg5
    usize,       // [rsp+0x38]: stack arg6
    usize,       // [rsp+0x40]: stack arg7
    usize,       // [rsp+0x48]: stack arg8
    usize,       // [rsp+0x50]: stack arg9
    usize,       // [rsp+0x58]: stack arg10
) -> i32;
```

Slot-127 parameter map (matches public `ID3D12Device10::CreateCommittedResource3`):

| # | Public parameter | Win64 location | Public type / width | Handler interpretation |
|---|---|---|---|---|
| 0 | `this` | `rcx` | `ID3D12Device*` | Active registered device, `DeviceOrigin::Xbox` required |
| 1 | `pHeapProperties` | `rdx` | `const D3D12_HEAP_PROPERTIES*` (8 bytes) | Null-checked, copied once (20 bytes) with `read_unaligned` |
| 2 | `HeapFlags` | `r8d` (low 32 of `r8`) | `D3D12_HEAP_FLAGS` (`u32`) | Low 32 bits used; unknown bits -> `E_INVALIDARG`, refused documented mask -> `E_NOTIMPL`, accepted mask (including observed `ALLOW_DISPLAY` `0x8`) proceeds to compatibility checks |
| 3 | `pDesc` | `r9` | `const D3D12_RESOURCE_DESC1*` (8 bytes) | Null-checked; common prefix fields through `Flags` read once; tail never read |
| 4 | `InitialLayout` | `[rsp+0x28]` | `D3D12_BARRIER_LAYOUT` (`u32`) | Low 32 bits used; buffer/texture layout rule |
| 5 | `pOptimizedClearValue` | `[rsp+0x30]` | `const D3D12_CLEAR_VALUE*` (8 bytes) | Non-null presence only; buffer-null rule; never dereferenced |
| 6 | `pProtectedSession` | `[rsp+0x38]` | `ID3D12ProtectedResourceSession*` (8 bytes) | Non-null presence only; never dereferenced; refused |
| 7 | `NumCastableFormats` | `[rsp+0x40]` | `UINT32` (low 32) | Low 32 bits used; nonzero refused |
| 8 | `pCastableFormats` | `[rsp+0x48]` | `const DXGI_FORMAT*` (8 bytes) | Null-check only when count > 0; never dereferenced |
| 9 | `riidResource` | `[rsp+0x50]` | `REFIID` = `const GUID*` (8 bytes) | Copied once with `read_unaligned` after validation/probe gate |
| 10 | `ppvResource` | `[rsp+0x58]` | `void**` (8 bytes) | Null = capability probe; non-null alignment/zero/output |

Stack offsets are relative to entry `rsp` (after return address), with the standard
32-byte shadow space `[rsp+8 .. rsp+0x28)`. 32-bit parameters occupy the low 32 bits of
their 8-byte register/stack slot; upper bits are ignored by truncating to `u32`.

ABI consequences:

- `xbox_discovery_stub!` stubs accept 11 parameters and ignore stack args 4..10 while
  still tracing only `this` and the first three argument registers, matching existing
  bounded trace behavior.
- `dev_xbox_create_placed_resource_x` (slot 133) is updated to the 11-parameter type with
  four additional ignored trailing words; its public 7-argument behavior is unchanged.
- Slot 127 wrapper decodes all ten parameter words and forwards typed copies to an inner
  helper; the wrapper never dereferences guest pointers for tracing.
- `ID3D12DeviceXboxDiscoveryVtbl` remains 512 bytes, and `ID3D12DeviceVtbl` remains 1152
  bytes with `xbox_discovery` at offset 640; function-pointer width is unchanged.

### 3.2 Public structure layouts and constants

Verified public layouts (synthetic `#[repr(C)]` representations in `types.rs`):

- `D3D12_HEAP_PROPERTIES` (20 bytes, align 4): `ty: u32` at 0,
  `cpu_page_property: u32` at 4, `memory_pool_preference: u32` at 8,
  `creation_node_mask: u32` at 12, `visible_node_mask: u32` at 16.
- `D3D12_RESOURCE_DESC` (56 bytes, align 8):
  - `dimension: u32` at 0,
  - 4-byte alignment padding at 4..8,
  - `alignment: u64` at 8,
  - `width: u64` at 16,
  - `height: u32` at 24,
  - `depth_or_array_size: u16` at 28,
  - `mip_levels: u16` at 30,
  - `format: u32` at 32,
  - `sample_desc.count: u32` at 36, `sample_desc.quality: u32` at 40,
  - `layout: u32` at 44,
  - `flags: u32` at 48,
  - trailing padding at 52..56.
- `D3D12_MIP_REGION` (12 bytes, align 4): `width: u32` at 0, `height: u32` at 4,
  `depth: u32` at 8.
- `D3D12_RESOURCE_DESC1` (64 bytes, align 8): the ten common fields above at identical
  offsets `0..52`; `sampler_feedback_mip_region: D3D12_MIP_REGION` at offset `52..64`.
  In a DESC1 value, the tail begins at byte 52 (the same bytes that are trailing padding
  in a 56-byte `D3D12_RESOURCE_DESC`).
- `D3D12_BARRIER_LAYOUT` (`u32`): `UNDEFINED = 0xffff_ffff`, `COMMON = 0`,
  `PRESENT = 0`, `GENERIC_READ = 1`, `RENDER_TARGET = 2`, `UNORDERED_ACCESS = 3`,
  `DEPTH_STENCIL_WRITE = 4`, `DEPTH_STENCIL_READ = 5`, `SHADER_RESOURCE = 6`,
  `COPY_SOURCE = 7`, `COPY_DEST = 8`, `RESOLVE_SOURCE = 9`, `RESOLVE_DEST = 10`,
  `SHADING_RATE_SOURCE = 11`, video/queue layouts through `VIDEO_QUEUE_COMMON = 30`
  (SDK 10.0.26100.0 values already represented in `types.rs:801-889`).
- `D3D12_HEAP_FLAGS` documented bits in SDK 10.0.26100.0:
  `NONE = 0`, `SHARED = 0x1`, `DENY_BUFFERS = 0x4`, `ALLOW_DISPLAY = 0x8`,
  `SHARED_CROSS_ADAPTER = 0x20`, `DENY_RT_DS_TEXTURES = 0x40`,
  `DENY_NON_RT_DS_TEXTURES = 0x80`, `HARDWARE_PROTECTED = 0x100`,
  `ALLOW_WRITE_WATCH = 0x200`, `ALLOW_SHADER_ATOMICS = 0x400`,
  `CREATE_NOT_RESIDENT = 0x800`, `CREATE_NOT_ZEROED = 0x1000`,
  `TOOLS_USE_MANUAL_WRITE_TRACKING = 0x2000` (plus aliases using the same bits:
  `ALLOW_ALL_BUFFERS_AND_TEXTURES = 0`, `ALLOW_ONLY_BUFFERS = 0xc0`,
  `ALLOW_ONLY_NON_RT_DS_TEXTURES = 0x44`, `ALLOW_ONLY_RT_DS_TEXTURES = 0x84`).
  Documented-bits union is `0x3fed`. Unknown bits beyond this mask are invalid.
  - Accepted/ignored mask `0x10cc`: `ALLOW_DISPLAY` (`0x8`, observed), `DENY_BUFFERS`
    (`0x4`), `DENY_RT_DS_TEXTURES` (`0x40`), `DENY_NON_RT_DS_TEXTURES` (`0x80`), and
    `CREATE_NOT_ZEROED` (`0x1000`). The `ALLOW_ONLY_*` aliases use only bits in this mask.
    Accepted flags are stored verbatim for `GetHeapProperties`; host creation is
    flag-agnostic. `ALLOW_DISPLAY` and `DENY_*` public resource restrictions are enforced
    against the descriptor/heap in Section 3.4; `CREATE_NOT_ZEROED` is a permissive hint
    that may be ignored (normal zeroed/default host memory is allowed).
  - Refused documented mask `0x2f21`: `SHARED` (`0x1`), `SHARED_CROSS_ADAPTER` (`0x20`),
    `HARDWARE_PROTECTED` (`0x100`), `ALLOW_WRITE_WATCH` (`0x200`),
    `ALLOW_SHADER_ATOMICS` (`0x400`), `CREATE_NOT_RESIDENT` (`0x800`), and
    `TOOLS_USE_MANUAL_WRITE_TRACKING` (`0x2000`) return `E_NOTIMPL` without dereferencing
    guest memory or calling the host. Unknown bits outside `0x3fed` return
    `E_INVALIDARG`. Refused documented flags take precedence over descriptor shape
    compatibility checks because they are checked during heap-flag classification.
- `D3D12_CLEAR_VALUE`: optional `Format` + color/depth-stencil union; pointer remains
  opaque in this slice (same convention as existing slot 27/78/133 handlers).
- `D3D12_RESOURCE_FLAGS`: reuse existing `PUBLIC_RESOURCE_FLAGS_MASK` and
  `UNSUPPORTED_RESOURCE_FLAGS_MASK` at `device.rs:3004-3020` (all public bits known;
  unsupported known flags are cross-adapter, simultaneous-access, video reference-only,
  and raytracing acceleration-structure flags).

### 3.3 Origin binding and Windows-origin preservation

- `discovery_vtbl()` (used by `DEVICE_VTBL` for every `DeviceOrigin::Windows` device)
  remains unchanged: every slot `80..=143` is a distinct generic traced `E_NOTIMPL` stub.
- `discovery_vtbl_xbox()` (used by `XBOX_DEVICE_VTBL` for `DeviceOrigin::Xbox` devices)
  binds region index 47 (slot 127) to `dev_xbox_create_committed_resource3` and keeps
  region index 53 (slot 133) bound to `dev_xbox_create_placed_resource_x`; the other 62
  discovery slots remain distinct generic `E_NOTIMPL` stubs.
- `win64_d3d12_xbox_create_device` selects `DeviceOrigin::Xbox` (`exports.rs:268`);
  `win64_d3d12_create_device` selects `DeviceOrigin::Windows` (`exports.rs:204`);
  `create_device_with_callbacks_and_origin` chooses `XBOX_DEVICE_VTBL` vs `DEVICE_VTBL`
  (`device.rs:797-828`).
- The slot-127 handler re-checks `is_active_device(this)`, resolves the COM device, and
  requires `dev.state.device_origin == DeviceOrigin::Xbox`; a direct handler call with a
  Windows-origin device or forged/null `this` returns `E_INVALIDARG`. Windows-origin
  devices continue to dispatch slot 127 to the generic stub returning `E_NOTIMPL`.
- Public slot 76 remains `dev_create_committed_resource3` in `device_stubs.rs`, returning
  `E_NOTIMPL` for both origins. No Windows-origin/public behavior changes.
- `CheckFeatureSupport` continues to report `enhanced_barriers_supported = 0`,
  `relaxed_format_casting_supported = 0`, and `sampler_feedback_tier = 0`; binding the
  observed Xbox slot does not advertise broader public feature support.

### 3.4 Initial layout mapping and validation order

Shared layout validation (`validate_resource_barrier_layout`, generalized from
`validate_reserved_barrier_layout` at `device.rs:3031-3047` without changing slot 78
behavior):

| Descriptor dimension | `InitialLayout` | Nyxia `ResourceState` / result |
|---|---|---|
| Buffer | `UNDEFINED` (`0xffff_ffff`) | `ResourceState::Common` |
| Buffer | any other value | `E_INVALIDARG` |
| Texture | `UNDEFINED` | `ResourceState::Undefined` |
| Texture | `COMMON` / `PRESENT` (`0`) | `ResourceState::Common` |
| Texture | `GENERIC_READ` (`1`) | `ResourceState::ShaderResource` |
| Texture | `RENDER_TARGET` (`2`) | `ResourceState::RenderTarget` |
| Texture | `UNORDERED_ACCESS` (`3`) | `ResourceState::UnorderedAccess` |
| Texture | `DEPTH_STENCIL_WRITE` (`4`) | `ResourceState::DepthStencilWrite` |
| Texture | `DEPTH_STENCIL_READ` (`5`) | `ResourceState::DepthStencilRead` |
| Texture | `SHADER_RESOURCE` (`6`) | `ResourceState::ShaderResource` |
| Texture | `COPY_SOURCE` (`7`) | `ResourceState::CopySource` |
| Texture | `COPY_DEST` (`8`) | `ResourceState::CopyDest` |
| Texture | documented unsupported values `9..=30` (`RESOLVE_SOURCE` through `VIDEO_QUEUE_COMMON`) | `E_NOTIMPL` |
| Texture | any other numeric value (`31`, `0x1234`, etc.) | `E_INVALIDARG` |

The mapped `ResourceState` is passed to
`d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state)` so the host
`BufferDesc`/`TextureDesc` starts in the corresponding state. Buffer mapping uses
`InitialLayout = UNDEFINED` as required by public docs; non-buffer dimensions are validated
as 1D/2D/3D textures before layout classification.

Fixed validation order in the inner handler (chosen so all invalid-input paths precede
host calls, allocation, registry mutation, and output writes beyond initial zeroing):

1. `ppvResource`: if non-null, require `align_of::<*mut c_void>()` alignment; misaligned ->
   `E_INVALIDARG` with no write. If non-null and aligned, write null exactly once before
   any other validation. If null, remember capability-probe mode; do not read `riidResource`
   or `pCastableFormats`.
2. Active device / origin: `is_active_device(this)`, `ID3D12Device::from_raw(this)`, and
   `DeviceOrigin::Xbox`; failure -> `E_INVALIDARG`.
3. Null pointer gate and copies: require both `pHeapProperties` and `pDesc` non-null
   (`E_INVALIDARG` if either is null, before reading either). Copy
   `D3D12_HEAP_PROPERTIES` once with `read_unaligned` (20 bytes). Read the common
   `D3D12_RESOURCE_DESC` fields through `Flags` (offsets 0..52) into a local descriptor
   using field-wise `read_unaligned` loads so no tail/padding bytes at offsets 52..63 are
   read. Trace copies are scalar snapshots.
4. Heap properties validation (`E_INVALIDARG`): `to_memory_class()` must accept
   `DEFAULT`/`UPLOAD`/`READBACK` (reject `CUSTOM`/unknown); `cpu_page_property` and
   `memory_pool_preference` must be `UNKNOWN` (0) for those non-custom types;
   `creation_node_mask` and `visible_node_mask` must each pass single-node validation
   (`0` or `1`; zero is equivalent to one). Store the validated copy for `GetHeapProperties`.
5. Heap flags classification (low 32 bits):
   - Any bit outside documented mask `0x3fed` -> `E_INVALIDARG`.
   - Any bit in refused documented mask `0x2f21` (`SHARED`, `SHARED_CROSS_ADAPTER`,
     `HARDWARE_PROTECTED`, `ALLOW_WRITE_WATCH`, `ALLOW_SHADER_ATOMICS`,
     `CREATE_NOT_RESIDENT`, `TOOLS_USE_MANUAL_WRITE_TRACKING`) -> `E_NOTIMPL` (documented
     heap features not represented by Nyxia's single-resource host backing).
   - Accepted/ignored mask `0x10cc` remains: `NONE`/`ALLOW_ALL_BUFFERS_AND_TEXTURES` (0),
     observed `ALLOW_DISPLAY` (0x8), `DENY_BUFFERS` (0x4), `DENY_RT_DS_TEXTURES` (0x40),
     `DENY_NON_RT_DS_TEXTURES` (0x80), their `ALLOW_ONLY_*` aliases (0xc0/0x44/0x84), and
     `CREATE_NOT_ZEROED` (0x1000). Accepted flags are stored verbatim for
     `GetHeapProperties` and are not passed to the host as heap features; their resource
     restrictions are enforced in step 6.
6. Descriptor shape and heap-flag/resource compatibility
   (`validate_committed_resource_shape(rd, heap_flags, memory_class)`):
   - Unknown resource-flag bits (outside `PUBLIC_RESOURCE_FLAGS_MASK`) -> `E_INVALIDARG`.
   - If `ALLOW_DISPLAY` (`0x8`) is set and resource flags contain `ALLOW_DEPTH_STENCIL` or
     `ALLOW_CROSS_ADAPTER`, return `E_INVALIDARG` (public displayable-heap invalid flags).
   - Documented unsupported resource flags (`UNSUPPORTED_RESOURCE_FLAGS_MASK`) ->
     `E_NOTIMPL`.
   - `alignment` must be `0` or `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT` (64 KiB);
     otherwise `E_INVALIDARG` (4 KiB/4 MiB texture alignment variants are documented in
     the SDK but not modeled by this handler and are refused; `ALLOW_DISPLAY` further
     requires alignment 0 below).
   - Buffer: require `width != 0`, `height == 1`, `depth_or_array_size == 1`,
     `mip_levels == 1`, `format == DXGI_FORMAT_UNKNOWN`, `sample_desc.count == 1`,
     `sample_desc.quality == 0`, `layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR`; otherwise
     `E_INVALIDARG`.
   - Texture1D/2D/3D: require `width != 0`, `width <= u32::MAX as u64` (no truncation
     overflow), `height != 0`, `depth_or_array_size != 0`; TEXTURE1D requires
     `height == 1`; `dxgi_to_format(format)` must succeed (UNKNOWN/unsupported/feedback
     formats -> `E_INVALIDARG`). `layout == D3D12_TEXTURE_LAYOUT_UNKNOWN` is accepted;
     documented non-unknown layouts `ROW_MAJOR`, `64KB_UNDEFINED_SWIZZLE`,
     `64KB_STANDARD_SWIZZLE` -> `E_NOTIMPL` (Nyxia does not model row-major/swizzled
     committed texture layouts); unknown numeric layout -> `E_INVALIDARG`.
   - Unknown dimension (including 0/5) -> `E_INVALIDARG`.
   - Resource-restriction heap flags (`DENY_*`/aliases; all incompatibilities
     `E_INVALIDARG`):
     - `DENY_BUFFERS` (`0x4`) with a buffer -> invalid.
     - `DENY_RT_DS_TEXTURES` (`0x40`) with a texture that has `ALLOW_RENDER_TARGET` or
       `ALLOW_DEPTH_STENCIL` -> invalid.
     - `DENY_NON_RT_DS_TEXTURES` (`0x80`) with a texture that has neither
       `ALLOW_RENDER_TARGET` nor `ALLOW_DEPTH_STENCIL` -> invalid.
     - Alias combinations follow from these bits: `ALLOW_ONLY_BUFFERS` (`0xc0`) allows
       only buffers; `ALLOW_ONLY_NON_RT_DS_TEXTURES` (`0x44`) allows only non-RT/DS
       textures; `ALLOW_ONLY_RT_DS_TEXTURES` (`0x84`) allows only RT/DS textures.
   - Observed `ALLOW_DISPLAY` (`0x8`) displayable-heap restrictions (all failures
     `E_INVALIDARG`): `memory_class == MemoryClass::Device` (`D3D12_HEAP_TYPE_DEFAULT`
     heap), dimension `TEXTURE2D`, `alignment == 0`, `depth_or_array_size` in `1..=2`,
     `mip_levels == 1`, `sample_desc.count == 1`, `sample_desc.quality == 0`,
     `layout == D3D12_TEXTURE_LAYOUT_UNKNOWN`, and `format_support_for_dxgi(rd.format)`
     contains `D3D12_FORMAT_SUPPORT1_DISPLAY` (the existing format-support table reports
     DISPLAY for `R8G8B8A8_UNORM`/`B8G8R8A8_UNORM` and sRGB variants, covering observed
     back-buffer formats). `ALLOW_DISPLAY` does not require scan-out/present support; it
     validates and creates the committed resource as public docs permit displayable heaps
     outside a swapchain that cannot be presented.
   - Texture `mip_levels`/`sample_desc` are forwarded through the existing
     `d3d12_resource_desc_to_gantry_with_state` normalization (0 mips/count become 1);
     MSAA quality/count feature validation is deferred with existing slot-27 semantics.
7. Initial layout validation/mapping per Section 3.4; invalid/unsupported categories as
   tabulated.
8. Optimized clear value: buffer + non-null pointer -> `E_INVALIDARG` (public mandatory
   null rule); texture accepts null or non-null as opaque presence. The pointer is never
   dereferenced for any resource.
9. Protected session: non-null pointer -> `E_NOTIMPL` (not dereferenced; protected
   sessions are not supported).
10. Castable formats: `NumCastableFormats != 0` requires `pCastableFormats` non-null
    (null -> `E_INVALIDARG`), then returns `E_NOTIMPL` without dereferencing the array
    (relaxed format casting is unsupported). Count 0 ignores `pCastableFormats` even if
    non-null. Trace records only count, never format contents.
11. Convert descriptor via `d3d12_resource_desc_to_gantry_with_state` with the mapped
    initial state; any residual conversion error is returned (`E_INVALIDARG`) with no
    host call.
12. Capability probe: if `ppvResource` is null, set trace probe flag and return `S_FALSE`;
    no `riid` read, no host call, no resource construction, no registry insertion.
13. Non-probe output path: read `riidResource` once with `read_unaligned` after all
    validation (null stays `None`, matching existing Nyxia handler convention). Create
    host backing, construct the resource COM object, call `return_com_interface`, and, only
    if it returns `S_OK` and the resource is a buffer, insert the buffer address entry.

Error/result precedence when multiple arguments are invalid follows this numbered order
(earlier checks win). Invalid-output-pointer alignment is checked before all other
validation; for a null `ppvResource` (probe), validation still runs and invalid
heap/descriptor/layout/clear/protected/castable inputs return their error rather than
`S_FALSE`.

### 3.5 Host backing, COM lifecycle, and resource semantics

- Reuse `d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state)`
  (`device.rs:2917-2991`) to build `GantryResourceDesc::Buffer(BufferDesc)` or
  `GantryResourceDesc::Texture(TextureDesc, Format)` with the `MemoryClass` and mapped
  initial state. Reuse existing usage mapping (device/unordered access/RT/DS flags,
  sampling/copy usage, layers/mips/sample count normalization).
- Buffer backing: `dev.state.host.create_buffer(&buf_desc)` -> on success obtain
  `dev.state.host.buffer_address(buf_id).unwrap_or(0)`, set `ResourceHandle::Buffer(buf_id)`
  and `gpu_address = addr`. Do not call `create_buffer`/`create_texture` before all
  validation passes.
- Texture backing: `dev.state.host.create_texture(&tex_desc)` -> on success set
  `ResourceHandle::Texture { id: tex_id, format }` and `gpu_address = 0`.
- Host error mapping (shared helper generalized from `map_reserved_host_error` at
  `device.rs:3022-3029`, unchanged for slot 78):
  - `GpuError::OutOfMemory` -> `E_OUTOFMEMORY`
  - `GpuError::Unsupported(_)` -> `E_NOTIMPL`
  - `GpuError::InvalidArgument(_) | GpuError::OutOfRange` -> `E_INVALIDARG`
  - all other errors (including `DeviceLost`) -> `E_FAIL`
  On error, no resource COM object is constructed, no buffer-address entry is inserted,
  and no host destroy is called for a failed create.
- Resource construction: `new_resource(Arc::clone(&dev.state.host), handle, rd, hp,
  heap_flags, memory_class, gpu_address, &dev.state.upload_tracker)`. This stores the
  verified descriptor prefix, validated heap properties, accepted heap flags (including
  observed `ALLOW_DISPLAY` `0x8` or `NONE`), and memory class; registers Upload resources
  in the upload tracker; and owns the host handle with drop-based destruction
  (`resource.rs:145-152,264-340`). Host creation remains heap-flag-agnostic (public
  restriction/display checks happen before creation). Buffer resources report
  `gpu_address`; textures report 0.
- Output/QI: `return_com_interface(res, riid_ptr, ppv_resource)` handles supported
  interfaces (`IUnknown`, `ID3D12Object`, `ID3D12DeviceChild`, `ID3D12Pageable`,
  `ID3D12Resource`), unsupported IIDs (`E_NOINTERFACE` with output null), null `riid`
  (existing raw-pointer `S_OK` convention), and drops the temporary COM reference after
  QI. On QI failure, the resource drop destroys the host handle exactly once.
- Buffer-address registration: perform
  `dev.state.buffer_addrs.insert(gpu_address, rd.width, buf_id)` only after
  `return_com_interface` returns `S_OK`. This preserves the existing registry format and
  lookup behavior for live resources while preventing a stale entry if QI fails (the
  resource is already destroyed in that case). Successful resources retain the existing
  append-only registry behavior (no remove-on-drop in this slice).
- Resource COM behavior preserved: `GetDesc` returns the stored 56-byte `D3D12_RESOURCE_DESC`
  prefix (the `GetDesc` ABI is the public 56-byte structure; no `D3D12_RESOURCE_DESC1`
  interface is advertised); `GetGPUVirtualAddress` returns the stored address (0 for
  textures); `GetHeapProperties` returns the validated heap properties and accepted heap
  flags verbatim (e.g. `0x8` when `ALLOW_DISPLAY` was passed, `0` for `NONE`);
  `Map`/`Unmap` and UploadTracker flushing use existing `ResourceInner` logic; refcount
  starts at 1 and release destroys once.
- Consumers: no command-list, view, descriptor, or queue code changes are needed. Views
  resolve the returned `ID3D12Resource` COM object and its stored descriptor/flags; buffer
  VA consumers resolve through `BufferAddressRegistry`; command-list barrier conversion
  continues to use `d3d12_state_to_gantry` and the existing host resource state model.

### 3.6 Descriptor1 tail decision (`SamplerFeedbackMipRegion`)

Public `D3D12_RESOURCE_DESC1` is the 64-byte extension of the 56-byte descriptor with
`D3D12_MIP_REGION SamplerFeedbackMipRegion` at offset 52..64. Public DirectX-Specs
Sampler Feedback defines this field for sampler-feedback map resources (which use
sampler-feedback formats and sampler feedback tier >= 1). Nyxia reports sampler-feedback
tier 0 (`device.rs:1252-1262`), does not implement feedback maps, and its `dxgi_to_format`
table accepts only the existing standard formats.

Decision for this slice:

- Pin `D3D12_MIP_REGION` and `D3D12_RESOURCE_DESC1` in `types.rs` with exact size/offset
  documentation and synthetic layout tests (`D3D12_RESOURCE_DESC` = 56 bytes,
  `D3D12_MIP_REGION` = 12 bytes, `D3D12_RESOURCE_DESC1` = 64 bytes, tail offset 52).
- Read **only** the common fields through `Flags` (offsets 0..52) from `pDesc`; never
  read bytes at offsets 52..63. This accepts both a legacy 56-byte `D3D12_RESOURCE_DESC`
  caller and a full 64-byte `D3D12_RESOURCE_DESC1` caller without overreading a prefix
  shape or reading unsupported tail memory.
- The `SamplerFeedbackMipRegion` tail is ignored/not consumed: it has no meaning for the
  supported non-feedback formats and Nyxia does not advertise sampler-feedback support.
  Supported feedback formats return `E_INVALIDARG` through `dxgi_to_format`. No tail
  field is stored in `ResourceInner` or returned by `GetDesc`.
- This addresses the #174 review note about not silently truncating nonzero tail fields:
  because the privacy-safe observed contract explicitly allows a `DESC1`/prefix shape and
  no bounded readability/ownership proof distinguishes a 56-byte descriptor from a
  64-byte descriptor, reading offsets 52..63 could overread invalid memory or read
  unrelated adjacent storage. The safe, public-contract-grounded choice is prefix-only
  handling; if the owner later confirms that slot 127 always passes a full 64-byte
  `D3D12_RESOURCE_DESC1` and requires `E_NOTIMPL` for nonzero tails, that is a bounded
  follow-up (and still cannot validate feedback maps without sampler-feedback support).
- **Owner decision (recorded during implementation):** keep the 52-byte common-prefix read
  in #174; do not read or interpret offsets 52..64 in code. Nonzero
  `SamplerFeedbackMipRegion` tail fields are intentionally ignored for now to avoid
  overreading a possible 56-byte `D3D12_RESOURCE_DESC` caller. Strict full-64-byte
  `D3D12_RESOURCE_DESC1` tail refusal is deferred to a follow-up issue after merge.

### 3.7 Trace design

Add to `crates/nyxia-d3d12/src/trace.rs`:

- `format_xbox_create_committed_resource3_trace(...) -> String`: pure deterministic
  formatter taking copied scalar snapshots (`this`, optional validated heap properties,
  heap flags, optional descriptor prefix, initial layout, clear-present bool,
  protected-present bool, castable count, optional riid, probe bool, backing category,
  `HRESULT`).
- `trace_xbox_create_committed_resource3(...)`: checks `d3d12_trace_enabled()` first
  (returns before formatting/atomics/allocation when disabled), then caps process-wide
  emission at 64 lines with an `AtomicU32` in the existing pattern.

Format (public fields only; no guest dereference; no raw descriptor tail/bytes):

```text
[nyxia-d3d12] CreateCommittedResource3(slot=127, this=0x..., heap={type=1, cpuPage=0, pool=0, creationMask=0x1, visibleMask=0x1}, heapFlags=0x8, desc={dim=3, width=..., height=..., depthOrArray=1, mips=1, format=28, layout=0, flags=0x1, align=0x0}, layout=0, clear=null|present, protected=null|present, castableFormats=0, riid=..., probe=true|false, backing=none|buffer|texture) -> hr=0x... (...)
```

`backing` is `"buffer"` or `"texture"` once host creation succeeds (including the QI
failure path where the resource is subsequently destroyed; `hr` records `E_NOINTERFACE`),
`"none"` on validation/probe/host-create failure. The emitter is called from the slot-127
wrapper for every return path, including invalid `this`/arguments and Windows-origin
direct-handler refusal. Existing `trace_xbox_ext_slot` remains for generic discovery
stubs and Windows-origin slot 127 `E_NOTIMPL` hits.

## 4. File-touch matrix

| File | Change |
|---|---|
| `crates/nyxia-d3d12/src/xbox_device.rs` | Widen `XboxDeviceExtensionFn` from 7 to 11 parameters with updated Win64 doc; widen `xbox_discovery_stub!` parameters (ignore stack args 4..10, trace first three arg registers); update module/vtable docs; in `discovery_vtbl_xbox()` bind region index 47 (slot 127) to `device::dev_xbox_create_committed_resource3` alongside existing index 53 (slot 133); leave `discovery_vtbl()` all-generic `E_NOTIMPL`. |
| `crates/nyxia-d3d12/src/types.rs` | Add public `D3D12_MIP_REGION` and `D3D12_RESOURCE_DESC1` (`#[repr(C)]`, exact fields/offsets, comments, optional `prefix()` helper for tests/docs); add remaining documented `D3D12_HEAP_FLAG_*` constants (including `ALLOW_DISPLAY` `0x8` and `TOOLS_USE_MANUAL_WRITE_TRACKING`) and documented/accepted/refused heap-flag mask constants; keep existing types/constants/mapping semantics unchanged. |
| `crates/nyxia-d3d12/src/device.rs` | Add `dev_xbox_create_committed_resource3` 11-word wrapper and `xbox_create_committed_resource3_inner`; update `dev_xbox_create_placed_resource_x` signature with four ignored trailing words; add field-prefix descriptor reader, committed heap-properties/heap-flags classifier (accept observed `ALLOW_DISPLAY` `0x8`/`NONE`/compatible `DENY_*`/`CREATE_NOT_ZEROED`, refuse documented unsupported flags `E_NOTIMPL`, unknown bits `E_INVALIDARG`), displayable/resource-restriction validators, and shared layout/error helpers without changing slot 78/27/133 results; reuse `d3d12_resource_desc_to_gantry_with_state`, `new_resource`, `return_com_interface`; insert buffer addresses only after `S_OK`; emit bounded trace. Update imports/docs. |
| `crates/nyxia-d3d12/src/trace.rs` | Add pure slot-127 trace formatter/emitter with disabled early return and 64-line cap; add unit tests for deterministic formatting, null/unknown cases, disabled no-op, and keep existing formatters unchanged. |
| `crates/nyxia-d3d12/tests/device_127_tests.rs` (new) | All-target synthetic tests for ABI/binding, Xbox vs Windows origin, exact slot/argument dispatch (including observed `ALLOW_DISPLAY` `0x8` in `r8`), capability probe, output/riid/QI, heap properties/flags accepted vs refused vs unknown, displayable-heap and `DENY_*` restrictions, descriptor/DESC1 prefix/tail behavior, layout mapping/refusals, clear/protected/castable cases, validation state preservation/no host calls, host error mapping, cleanup/lifecycle/refcount/registry, trace formatting/gating/caps. |
| `crates/nyxia-d3d12/tests/device_133_tests.rs` | Update `Slot133Fn` to the widened 11-parameter signature and add four ignored trailing words to existing invocations; keep all slot-133 assertions/behavior. |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Update `XboxSlotFn` and the two discovery invocations in `xbox_discovery_region_is_safe_e_notimpl` to the widened 11-parameter signature; keep Windows discovery tail all-`E_NOTIMPL` and public slot 76 stub assertions intact. |
| `designs/m8u-xbox-slot127-committed-plan.md` | This plan plus privacy-safe post-implementation addendum appended by the Author after implementation/gates/probe. |

Not touched: `crates/nyxia-d3d12/src/device_stubs.rs` (slot 76 stays stub),
`resource.rs`, `com.rs`, `heap.rs`, `cmdlist.rs`, `queue.rs`, `exports.rs`,
`device_registry.rs`, `lib.rs`, `Cargo.toml`, `Cargo.lock`, `nyxia-hle`, `nyxia-app`,
Gantry crates, `AGENTS.md`, `README.md`.

## 5. Invariants and failure modes

- **I1 - Pointer and read safety:** Every guest pointer is null/alignment checked where
  required before use. `pHeapProperties` is copied once (20 bytes) with `read_unaligned`;
  `pDesc` is read field-wise through `Flags` with `read_unaligned` and never touches bytes
  52..63; `riidResource` is copied once with `read_unaligned` only after validation and
  only when `ppvResource` is non-null; `pOptimizedClearValue`, `pProtectedSession`, and
  `pCastableFormats` are never dereferenced; `ppvResource` is written only when non-null
  and aligned. No lock is held across guest pointers/host calls; poisoned locks recover.
- **I2 - ABI widening soundness:** All Xbox discovery slots use the 11-parameter Win64
  function type; generic stubs ignore trailing stack words; slot 133 ignores its four new
  trailing words; slot 127 reads registers `rcx/rdx/r8/r9` and stack slots
  `[rsp+0x28..+0x58]` in the public `CreateCommittedResource3` order, truncating 32-bit
  fields to low 32 bits. Struct sizes/offsets and slot-127 offset `0x3f8` remain asserted.
- **I3 - Origin and Windows-origin preservation:** Only `DeviceOrigin::Xbox` can reach
  the new handler via `XBOX_DEVICE_VTBL`; `DEVICE_VTBL`/`discovery_vtbl()` stays
  all-generic `E_NOTIMPL`; direct invocation on a Windows-origin device returns
  `E_INVALIDARG`; public Windows slot 76 stub remains `E_NOTIMPL`; no feature capability
  reporting changes.
- **I4 - Validation ordering and state preservation:** All validation in Section 3.4
  completes before any host create call, resource construction, buffer-address insertion,
  or descriptor-tail read. Invalid arguments leave host-created/destroyed counts,
  device state, and registry state unchanged; aligned non-null `ppvResource` is zeroed
  once before validation, misaligned `ppvResource` and guard bytes are never written.
  Accepted heap flags (`NONE`, observed `ALLOW_DISPLAY` `0x8`, compatible
  `DENY_*`/aliases, `CREATE_NOT_ZEROED`) pass public resource/displayable restrictions
  before host work; refused documented flags return `E_NOTIMPL`; unknown bits return
  `E_INVALIDARG`.
- **I5 - Host ownership and leak-free cleanup:** A host handle is created at most once per
  successful call and is immediately owned by `ResourceInner`; drop destroys exactly once;
  host create failure creates nothing and requires no destroy; QI failure drops/destroys
  exactly once; no buffer address entry is inserted on any failure; Upload resources keep
  existing UploadTracker weak-reference cleanup.
- **I6 - Probe, output, and QI semantics:** `ppvResource == null` returns `S_FALSE` after
  full validation for valid input without reading `riidResource`, calling the host, or
  mutating the registry; invalid input returns its validation error. Null `riidResource`
  preserves existing raw-pointer `S_OK` device behavior; unsupported IID returns
  `E_NOINTERFACE` with null output and no leak; supported resource interfaces retain COM
  refcount semantics.
- **I7 - Descriptor/layout semantics:** `D3D12_BARRIER_LAYOUT` maps exactly as tabulated;
  buffers require `UNDEFINED`; textures map supported layouts to host states; documented
  unsupported layouts return `E_NOTIMPL`; unknown layouts/dimensions/fields return
  `E_INVALIDARG`; `D3D12_RESOURCE_DESC1` tail is never read/interpreted; sampler-feedback
  and enhanced-barrier public capabilities remain disabled.
- **I8 - Address registry and consumers:** Buffer entries use
  `(host buffer address, rd.width, buf_id)` and are inserted only after `S_OK`; textures
  report address 0 and insert nothing; existing retrieval/resolution consumers and
  append-only retention behavior are unchanged. Buffer address failure from host falls
  back to 0/absent entry exactly as slot 27/133.
- **I9 - Error mapping and trace/privacy:** Host errors map as Section 3.5; trace emits at
  most one capped line per call, contains only public fields/status categories, never
  dereferences opaque guest pointers or prints tail/guest bytes, and is a no-op with
  disabled tracing. No title data, raw logs, machine paths, module names, addresses, or
  session IDs appear in committed files/PR text.
- **I10 - Scope/dependency discipline:** No Cargo/Gantry/other-crate changes, no new
  dependencies, no title-specific branches or heuristics, and all existing tests/features
  continue to build and pass on all targets.

Failure-mode summary:

| Failure mode | Behavior |
|---|---|
| Misaligned non-null `ppvResource` | `E_INVALIDARG`; no write (guard bytes preserved) |
| Null/forged/Windows-origin `this` to slot-127 handler | `E_INVALIDARG`; aligned out zeroed; no guest deref |
| Windows-origin device vtable slot 127 | Generic `E_NOTIMPL` stub; args not dereferenced |
| Null heap/desc pointer or invalid heap fields/flags | `E_INVALIDARG` or `E_NOTIMPL` per Section 3.4; out null; no host |
| Observed `ALLOW_DISPLAY` (`0x8`) with valid displayable DEFAULT-heap texture | Accepted -> `S_OK`/`S_FALSE` probe; host creates texture; `GetHeapProperties` returns `0x8` |
| `ALLOW_DISPLAY` with incompatible heap/descriptor (non-DEFAULT, non-2D, alignment != 0, array >2, mips !=1, sample !=1/quality !=0, non-UNKNOWN layout, non-DISPLAY format, `ALLOW_DEPTH_STENCIL`/`ALLOW_CROSS_ADAPTER`) | `E_INVALIDARG`; out null; no host |
| `DENY_BUFFERS`/`DENY_RT_DS_TEXTURES`/`DENY_NON_RT_DS_TEXTURES`/aliases with incompatible resource | `E_INVALIDARG`; out null; no host |
| Refused documented heap flags (`SHARED`, `SHARED_CROSS_ADAPTER`, `HARDWARE_PROTECTED`, `ALLOW_WRITE_WATCH`, `ALLOW_SHADER_ATOMICS`, `CREATE_NOT_RESIDENT`, `TOOLS_USE_MANUAL_WRITE_TRACKING`) | `E_NOTIMPL`; out null; no host; unknown heap-flag bits -> `E_INVALIDARG` |
| Invalid/unsupported descriptor shape/flags/layout | `E_INVALIDARG`/`E_NOTIMPL` per table; out null; no host |
| Buffer with non-null clear value | `E_INVALIDARG`; clear pointer not dereferenced |
| Protected session non-null or castable count nonzero | `E_NOTIMPL`; pointers not dereferenced |
| Host create error | Mapped HRESULT; no COM resource, no registry insert, no destroy call |
| QI unsupported IID | `E_NOINTERFACE`; out null; host handle created then destroyed once; no registry insert |
| Capability probe | Valid args -> `S_FALSE`; no riid read/host/registry; invalid args -> their error |
| Successful create | `S_OK`; one resource owning host handle; buffer VA entry registered; release drops to 0/destroys once |

## 6. Formal-soundness checklist (Author verifies after implementation)

- [x] Public ABI proof: `XboxDeviceExtensionFn` has 11 words (`this` + 10); stack slots
      `+0x28` layout, `+0x30` clear, `+0x38` protected session, `+0x40` castable count,
      `+0x48` castable formats, `+0x50` riid, `+0x58` output; 32-bit fields truncated to
      low 32 bits; generic stubs/slot 133 ignore trailing words; slot-127 offset is
      `0x3f8` and vtable/region sizes unchanged. Verified in `xbox_device.rs`,
      `device.rs`, and synthetic ABI/argument-position/scalar-truncation tests.
- [x] Struct layout proof: `D3D12_HEAP_PROPERTIES` 20 bytes, `D3D12_RESOURCE_DESC` 56
      bytes with offsets through Flags, `D3D12_MIP_REGION` 12 bytes,
      `D3D12_RESOURCE_DESC1` 64 bytes with tail at 52; field-prefix reader never reads
      bytes 52..63 (verified by inspection/tests). Pinned in `types.rs` and asserted with
      compile-time offsets and guarded prefix/nonzero-tail synthetic tests.
- [x] Origin proof: `discovery_vtbl()` Windows tail remains all distinct generic
      `E_NOTIMPL`; `discovery_vtbl_xbox()` differs only at region indices 47 and 53;
      public slot 76 remains `E_NOTIMPL`; feature reporting remains disabled. Verified by
      binding/origin/feature tests in `device_127_tests.rs` and existing `xbox_device_tests`.
- [x] Validation proof: Section 3.4 order and error classes implemented; heap flags
      classify unknown (`E_INVALIDARG`), refused documented (`E_NOTIMPL`), and accepted
      (`NONE`, observed `ALLOW_DISPLAY` `0x8`, `DENY_*`/aliases, `CREATE_NOT_ZEROED`), with
      displayable/resource restrictions enforced (`E_INVALIDARG`); all invalid paths
      zero/leave output per contract, call no host, insert no registry entry, and preserve
      device state; opaque pointers are never dereferenced; descriptor prefix reading is
      unaligned-safe. Verified by validation/order/state-preservation synthetic tests.
- [x] Layout proof: all mapped layout values produce the documented host initial state;
      buffer non-`UNDEFINED`, documented unsupported `9..=30`, and unknown layouts return
      the specified errors. Verified by texture mapping loop and layout-error tests.
- [x] Backing/lifecycle proof: valid buffer/texture creation records expected
      `BufferDesc`/`TextureDesc` initial state/format/usage/memory class; `GetDesc`,
      `GetGPUVirtualAddress`, `GetHeapProperties`, QI/refcount/Map behavior preserved;
      buffer registry inserted only after `S_OK`; QI/host failure cleanup destroys every
      created host handle exactly once and leaks nothing. Verified by creation/lifecycle/QI,
      host-error mapping, address-fallback, and cleanup tests.
- [x] Trace/privacy proof: formatter deterministic; disabled path no allocation/atomics;
      cap holds; no guest tail bytes or opaque dereferences; no title/module/path/session
      data in committed files or PR. Verified by formatter matrix, disabled no-op, and
      child-process 64-line cap/silence tests; privacy scanner clean.
- [x] Test proof: all synthetic matrix items in Section 7 implemented and passing on all
      targets; existing `device_133_tests`, `device_78_79_tests`, `xbox_device_tests`,
      descriptor-heap/mock/VK tests remain green with only documented signature updates.
      Verified by full workspace test gate; live counts recorded only in the PR body.
- [x] Gate proof: full PowerShell 5.1 gate under atomic locks passes; fmt/doc/check/test/
      release build/smoke `validation_errors=0`; privacy self-test passes and repository
      scan reports `0 hit(s)` with exit status 0; no pinned test counts in repo docs.
      Recorded in the post-implementation addendum and PR body.
- [x] Live-probe proof: post-merge clean privacy-safe scratch probe planned/executed per
      Section 9; result summary records only allowed fields and honestly reports whether
      the slot-127 breakpoint cleared and the next public boundary, or escalates per
      Section 10. Author appends only privacy-safe observations to this plan. Author slice
      ran no live title scratch probe; the post-merge probe remains for the
      orchestrator/coordinator. No #158 boundary advancement is claimed.

## 7. Synthetic test matrix (synthetic values only)

1. **ABI/layout and slot binding (`device_127_tests.rs`):**
   - Compile/layout assertions for `D3D12_HEAP_PROPERTIES` (20), `D3D12_RESOURCE_DESC`
     (56), `D3D12_MIP_REGION` (12), `D3D12_RESOURCE_DESC1` (64, tail offset 52),
     heap-flag values (`ALLOW_DISPLAY = 0x8`, `DENY_BUFFERS = 0x4`, etc.) and masks
     (documented `0x3fed`, accepted `0x10cc`, refused `0x2f21`), existing
     `ID3D12DeviceXboxDiscoveryVtbl` (512), `ID3D12DeviceVtbl` (1152, `xbox_discovery`
     offset 640), and slot-127 pointer at `vtbl + 127`.
   - Windows-origin device: slot 127 pointer equals generic `discovery_vtbl().slots[47]`
     and differs from Xbox handler; call returns `E_NOTIMPL` with arbitrary/sentinel args
     without dereference; public slot 76 returns `E_NOTIMPL`.
   - Xbox-origin device: slot 127 pointer equals `discovery_vtbl_xbox().slots[47]` and
     differs from generic; slot 133 still equals Xbox handler; all other 62 Xbox discovery
     slots equal generic stubs; Windows and Xbox VTBL pointers are selected by origin.
   - Handler defense: direct call to Xbox handler with null/fake/Windows-origin device ->
     `E_INVALIDARG`, aligned out zeroed, no guest dereference.
   - Exact argument-position coverage: calls vary heap type/flags, descriptor pointer,
     initial layout, clear presence, protected presence, castable count/formats, riid, and
     output independently to demonstrate each occupies the documented register/stack slot
     (e.g. observed `ALLOW_DISPLAY` `0x8` accepted at `r8`, unknown/refused heap flags
     rejected at `r8`, layout mapping at stack `+0x28`, clear at `+0x30`, protected at
     `+0x38`, castable count at `+0x40`, castable formats at `+0x48`, riid at `+0x50`,
     output at `+0x58`).

2. **Valid back-buffer-style texture and buffer creation/lifecycle:**
   - Xbox slot 127 with DEFAULT heap properties (node masks 1/1 and zero/one variants),
     both observed `HEAP_FLAG_ALLOW_DISPLAY` (`0x8`) and `HEAP_FLAG_NONE`, back-buffer-style
     2D `D3D12_RESOURCE_DESC1` (`TEXTURE2D`, alignment 0, width/height nonzero,
     depth/array 1, mips 1, `DXGI_FORMAT_R8G8B8A8_UNORM`, sample 1/0, layout `UNKNOWN`,
     `ALLOW_RENDER_TARGET`, zero tail), supported initial layout (`COMMON`/
     `RENDER_TARGET`), null clear, null protected, castable 0, `IID_ID3D12RESOURCE`,
     non-null out -> `S_OK`; recording host observes one `create_texture` with matching
     `TextureDesc` (dimensions/format/layers/mips/sample count/memory class/initial state)
     in both flag cases; `GetDesc` equals input prefix; `GetGPUVirtualAddress == 0`;
     `GetHeapProperties` returns validated heap properties and the passed accepted flag
     (`0x8` or `0`); buffer registry unchanged; QI to
     `ID3D12Resource`/`ID3D12Pageable`/`ID3D12DeviceChild`/`ID3D12Object`/`IUnknown`
     increments refcount, bogus/`ID3D12Heap` returns `E_NOINTERFACE` with null out and no
     leak; releasing returned pointer drops refcount to 0 and destroys texture once.
   - Accepted/ignored heap flags: `NONE`, observed `ALLOW_DISPLAY` (`0x8`),
     `CREATE_NOT_ZEROED` (`0x1000`), and compatible `DENY_*`/`ALLOW_ONLY_*` combinations
     (e.g. `ALLOW_ONLY_NON_RT_DS_TEXTURES`/`0x44` with a non-RT/DS texture,
     `ALLOW_DISPLAY | DENY_BUFFERS`/`0x0c` with a displayable 2D texture) succeed and do
     not alter host `BufferDesc`/`TextureDesc` beyond resource validation; `GetHeapProperties`
     reports the passed accepted flags verbatim.
   - Valid default/upload buffer (`D3D12_RESOURCE_DESC::buffer`, layout `UNDEFINED`) with
     `NONE` and accepted compatible flags (e.g. `CREATE_NOT_ZEROED`, `DENY_RT_DS_TEXTURES`)
     -> `S_OK`; host observes one `create_buffer` with `MemoryClass`/usage/initial state;
     `GetDesc` equals input; `GetGPUVirtualAddress` equals host address; while live,
     `buffer_addrs.resolve(addr)` and interior address resolve with expected size/offset;
     texture path does not insert a buffer-address entry; release destroys buffer once.
   - Layout mapping loop for textures: `UNDEFINED`, `COMMON`, `PRESENT`, `GENERIC_READ`,
     `RENDER_TARGET`, `UNORDERED_ACCESS`, `DEPTH_STENCIL_WRITE`, `DEPTH_STENCIL_READ`,
     `SHADER_RESOURCE`, `COPY_SOURCE`, `COPY_DEST` each produce the expected host initial
     `ResourceState`; buffer `UNDEFINED` maps to Common; verify no cross-call state bleed.

3. **Descriptor1 common prefix and tail behavior:**
   - 64-byte `D3D12_RESOURCE_DESC1` with nonzero `SamplerFeedbackMipRegion` (synthetic
     `{8, 8, 1}`) and valid standard texture prefix -> accepted (tail ignored), `GetDesc`
     returns prefix, trace has no tail field.
   - Exact 56-byte `D3D12_RESOURCE_DESC` placed at the end of a tightly sized synthetic
     allocation with following guard bytes -> accepted; descriptor read accesses only
     common fields through `Flags` (layout tests/offset assertions plus behavior).
   - Descriptor with feedback-style/unknown format -> `E_INVALIDARG`; no host call.

4. **Validation errors, ordering, and state preservation:**
   - Misaligned non-null `ppvResource` -> `E_INVALIDARG`, surrounding guard bytes
     unchanged; aligned sentinel output is zeroed before any other validation error.
   - Null/forged `this` or Windows-origin direct call -> `E_INVALIDARG`, output zeroed,
     sentinel pointers (`0x1`/unmapped values) never dereferenced; Windows vtable slot 127
     -> `E_NOTIMPL`.
   - Null `pHeapProperties`/null `pDesc` (including one non-null and the other null with
     invalid sentinel pointer) -> `E_INVALIDARG`, no host call.
   - Heap properties invalid: `D3D12_HEAP_TYPE_CUSTOM`, unknown type, nonzero
     `cpu_page_property`, nonzero `memory_pool_preference`, invalid node masks
     (e.g. `2`, `3`, `0xffff_ffff`) -> `E_INVALIDARG`; valid masks `0`/`1` accepted.
   - Heap flags classification:
     - Accepted observed `ALLOW_DISPLAY` (`0x8`), `NONE`, `CREATE_NOT_ZEROED`, and
       compatible `DENY_*`/aliases succeed (with display restrictions enforced).
     - Incompatible `ALLOW_DISPLAY` (`0x8`) cases -> `E_INVALIDARG` with no host call:
       non-DEFAULT heap (`UPLOAD`/`READBACK`), `TEXTURE1D`/`TEXTURE3D`/buffer dimension,
       alignment `64 KiB`, array size `3` (only 1 or 2 allowed), mips `2`, sample count
       `2`, sample quality `1`, non-UNKNOWN descriptor layout
       (`ROW_MAJOR`/`64KB_*`), format lacking `D3D12_FORMAT_SUPPORT1_DISPLAY` (e.g.
       `DXGI_FORMAT_R32_UINT`), `ALLOW_DEPTH_STENCIL`, and `ALLOW_CROSS_ADAPTER`.
     - `DENY_*`/alias incompatibilities -> `E_INVALIDARG` with no host call:
       `DENY_BUFFERS` (`0x4`) + buffer; `DENY_RT_DS_TEXTURES` (`0x40`) + RT/DS texture;
       `DENY_NON_RT_DS_TEXTURES` (`0x80`) + plain texture without RT/DS flag;
       `ALLOW_ONLY_BUFFERS` (`0xc0`) + texture; `ALLOW_ONLY_RT_DS_TEXTURES` (`0x84`) +
       plain non-RT/DS texture; `ALLOW_ONLY_NON_RT_DS_TEXTURES` (`0x44`) + buffer or
       RT/DS texture.
     - Refused documented flags (`SHARED` `0x1`, `SHARED_CROSS_ADAPTER` `0x20`,
       `HARDWARE_PROTECTED` `0x100`, `ALLOW_WRITE_WATCH` `0x200`,
       `ALLOW_SHADER_ATOMICS` `0x400`, `CREATE_NOT_RESIDENT` `0x800`,
       `TOOLS_USE_MANUAL_WRITE_TRACKING` `0x2000`, alone and combined with accepted bits)
       -> `E_NOTIMPL`; unknown bits outside `0x3fed` (e.g. `0x2`, `0x10`, `0x4000`) ->
       `E_INVALIDARG`; no host/out/registry mutation on failures.
   - Buffer shape errors: width 0, height !=1, depth/array !=1, mips !=1, non-UNKNOWN
     format, sample count !=1, quality !=0, layout !=ROW_MAJOR, invalid alignment,
     unknown dimension -> `E_INVALIDARG`; documented unsupported resource flags ->
     `E_NOTIMPL`; unknown resource flag bit -> `E_INVALIDARG`; `ALLOW_DISPLAY` +
     `ALLOW_DEPTH_STENCIL`/`ALLOW_CROSS_ADAPTER` -> `E_INVALIDARG` for both buffer and
     texture shapes.
   - Texture shape errors: width 0/`> u32::MAX`, height 0, depth/array 0, 1D height !=1,
     UNKNOWN/invalid format, invalid alignment, unknown dimension -> `E_INVALIDARG`;
     documented non-UNKNOWN layouts (`ROW_MAJOR`, `64KB_UNDEFINED_SWIZZLE`,
     `64KB_STANDARD_SWIZZLE`) -> `E_NOTIMPL`; unknown numeric layout -> `E_INVALIDARG`;
     documented unsupported resource flags -> `E_NOTIMPL`; unknown flag -> `E_INVALIDARG`.
   - Layout errors: buffer with `COMMON`/`RENDER_TARGET`/unknown layout ->
     `E_INVALIDARG`; texture with documented unsupported `RESOLVE_SOURCE`,
     `RESOLVE_DEST`, `SHADING_RATE_SOURCE`, `VIDEO_QUEUE_COMMON` -> `E_NOTIMPL`;
     unknown `0x1234`/`31` -> `E_INVALIDARG`; precedence follows Section 3.4.
   - Clear/protected/castable: buffer + non-null clear sentinel -> `E_INVALIDARG` (not
     dereferenced, even with null out); texture + non-null clear sentinel -> accepted
     without dereference; non-null protected sentinel -> `E_NOTIMPL` (null/non-null out,
     no deref); castable count >0 with null array -> `E_INVALIDARG`; count >0 with
     non-null sentinel (including `u32::MAX`) -> `E_NOTIMPL` without deref; count 0 with
     non-null sentinel/null array -> accepted.
   - Every validation error asserts recording-host create/address/destroy counts and
     device registry unchanged; guard/output sentinel checks where applicable.

5. **Capability probe and output semantics:**
   - `ppvResource == null` with fully valid texture/buffer args using both observed
     `ALLOW_DISPLAY` (`0x8`) and `NONE` -> `S_FALSE`; host create count 0, address calls 0,
     buffer registry unchanged, no riid read (pass invalid sentinel riid pointer), trace
     `probe=true` and heap flag category visible.
   - Same probe with invalid descriptor/layout/heap/clear/protected/castable or
     display/DENY incompatibility -> returns the validation error, not `S_FALSE`, no host
     call.
   - Non-probe output: sentinel out zeroed before host/validation; QI supported returns
     requested interface; null riid returns raw pointer with `S_OK` and release destroys
     once; bogus/unsupported IID returns `E_NOINTERFACE`, out null, host resource created
     and destroyed once, no buffer-address entry inserted; misaligned out write guard
     preserved.

6. **Host failure and local failure cleanup:**
   - Recording host failure injection for `create_buffer` and `create_texture`:
     `OutOfMemory` -> `E_OUTOFMEMORY`; `Unsupported` -> `E_NOTIMPL`;
     `InvalidArgument`/`OutOfRange` -> `E_INVALIDARG`; `DeviceLost`/other -> `E_FAIL`.
     Each returns error with out null, no resource creation/destroy accounting mismatch,
     no registry insert.
   - QI failure after successful host create is the local cleanup path: buffer and texture
     each see one create and one destroy, no leaked COM reference/output, and buffer
     registry remains unchanged (insertion skipped). Supported-interface success leaves
     resource alive until release, then exactly one destroy.

7. **Trace gating/caps and formatter tests:**
   - Pure formatter tests for buffer success, texture/probe, null heap/desc/riid,
     unknown GUID, error HRESULTs, clear/protected/castable presence, backing/status
     categories; exact deterministic strings with synthetic values; no tail fields.
   - Disabled emitter no-op with synthetic values (including early invalid device path);
     enabled child-process test (same subprocess pattern as existing trace cap tests) calls
     slot 127/emitter repeatedly and asserts a bounded cap of 64 lines, while disabled
     child emits no `[nyxia-d3d12]` lines. Verify `NYXIA_TRACE_D3D12` gating does not
     depend on guest dereferences.
   - Existing trace formatter tests (`device_78_79_tests.rs`, `trace.rs`, descriptor-heap
     tests, `xbox_device_tests.rs`) remain green.

8. **Existing regressions:**
   - Public Windows slot 76 remains `E_NOTIMPL` on both origins; Windows discovery slots
     `80..=143` remain pairwise distinct generic `E_NOTIMPL`; Xbox discovery slots other
     than 127/133 remain generic; slot 133 tests updated only for widened signature and
     still pass all valid/probe/QI/validation/cleanup assertions.
   - Slot 27 `CreateCommittedResource` behavior (including its existing acceptance/ignore
     of heap flags), slot 78 `CreateReservedResource2`, slot 79 `CreateSampler2`,
     descriptor heaps, command lists, queue submit, shader caches, mock bridge, and Vulkan
     bridge tests compile and pass on all targets.

## 8. Local verification gate and machine-lock protocol (Windows PowerShell 5.1)

The 0-CPU Planner runs no builds/tests/GPU probes and acquires no locks. The Author runs
the full gate locally on the final implementation head under the repository's atomic lock
protocol:

- Acquire `cpu-heavy.lock` atomically (`mkdir`/exclusive creation or the repository's
  atomic lock primitive) before any local `cargo fmt`, `cargo doc`, `cargo check`,
  `cargo test`, or `cargo build`; release it in a `finally` block.
- Acquire `heavy.lock` atomically before the GPU release smoke run or any live probe (one
  GPU process at a time), releasing in `finally`; hold both when a cargo command launches
  the GPU process, or run the built executable under `heavy.lock`.
- Use the MSVC Rust toolchain only; prepend the MSVC toolchain `bin` and required Vulkan
  SDK `bin` directories to `PATH`; point `CARGO_TARGET_DIR` at the shared Nyxia Cargo
  target cache (not a new per-worktree multi-GiB `target/`). If stale shared artifacts
  hide changes, refresh only touched-package artifacts under the lock.
- Do not run `cargo fmt --all` to rewrite imported/untouched files; `cargo fmt --all --
  --check` is the gate, and only changed Rust files may be formatted if needed.
- PowerShell 5.1 has no `&&`/`||`: run one command per line inside `try { ... } finally
  { release }`, check `$LASTEXITCODE`/`$?`, and fail explicitly on nonzero status.
- Set `VK_LOADER_LAYERS_DISABLE=~implicit~` for validation/smoke runs if implicit Vulkan
  layers interfere with `VK_LAYER_KHRONOS_validation`.

Commands (under `cpu-heavy.lock`; smoke additionally under `heavy.lock`):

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

Expected outcomes: every command exits 0; fmt/doc/check/tests green; release smoke with
`--device 0 --validation` reports `validation_errors=0`; privacy self-test passes and the
repository scan reports `RESULT PASS` / `0 hit(s)`. Ensure this plan and all new/modified
files are present for the privacy scanner (staged/tracked as required by the scanner)
before the final scan, while leaving no scratch files/logs/temporary artifacts in the
repository. Never pin exact test counts in `AGENTS.md`, `README.md`, code comments, this
plan, or other tracked docs; record live test counts only in the PR description/release
notes. No title names, raw logs, addresses, module names/RVAs, machine paths, or session
IDs in tracked files, commits, issues, or PR text.

## 9. Post-merge clean live scratch probe plan (privacy-safe)

After merge of this slice:

1. Check out merged `main` cleanly and build `nyxia-app` (debug as needed for the probe)
   under `cpu-heavy.lock` with the MSVC toolchain and shared `CARGO_TARGET_DIR`; no scratch
   instrumentation or modified source in the committed tree.
2. Acquire `heavy.lock` atomically (one GPU process at a time; set
   `VK_LOADER_LAYERS_DISABLE=~implicit~` if implicit layers interfere). Launch the built
   executable through the existing scratch-probe CLI using only the local user-supplied
   scratch image and no console window (for example .NET `ProcessStartInfo` with
   redirected stdout/stderr and `CreateNoWindow=True`):
   `--boot-probe <local-scratch-image> --stage entry --timeout-ms 15000 --trace-hle
   --trace-d3d12 --verbose`.
3. Raw stdout/stderr stay only in fresh OS temp files with a `nyxia-` scratch prefix and
   never enter the repository, issue, commit message, or PR body. Release `heavy.lock` in
   `finally`.
4. Read and report only privacy-safe facts from the raw logs:
   - process exit code/status and whether the 15 s timeout elapsed;
   - whether slot 127 was reached and, from the bounded trace, the `CreateCommittedResource3`
     result category (`S_OK`, `S_FALSE`, `E_NOTIMPL`, `E_INVALIDARG`, `E_NOINTERFACE`,
     `E_FAIL`, `E_OUTOFMEMORY`) with public descriptor/layout/backing category
     (`buffer`/`texture`/`none`, dimension/format/layout/heap-flag values only as
     needed);
   - whether the guest breakpoint previously hit immediately after slot 127 cleared or
     still occurs;
   - if cleared, the next public API/slot boundary category or timeout, and whether the
     next stop is a guest breakpoint/exception or timeout;
   - guest breakpoint/access-violation categories and host/external VEH fault counts
     (expected zero host/external faults and zero guest AV if no regression);
   - no raw addresses/pointers, module names/RVAs, raw log lines, title/archive names,
     machine paths, session IDs, or guest memory/descriptor dumps.
5. Report the resulting boundary honestly in the plan addendum/PR or follow-up issue:
   - **Branch A (expected):** slot 127 returns `S_OK` (observed `ALLOW_DISPLAY` `0x8`
     accepted; texture/buffer backing as traced) and the guest advances past the
     breakpoint to a further public API/HLE call; record the next boundary category for a
     follow-up slice without expanding this PR.
   - **Branch B:** slot 127 succeeds but the guest immediately hits a new unsupported
     public API/slot/guest breakpoint; record the exact public method/slot/result category
     and leave it as the next slice.
   - **Branch C:** slot 127 returns `E_NOTIMPL` or `E_INVALIDARG`; inspect only the
     privacy-safe trace categories (dimension/layout/heap flags/protected/castable/clear/
     backing/HRESULT). Do not weaken validation or guess undocumented semantics; determine
     whether a documented feature was misclassified (for example a displayable-heap
     restriction or accepted `DENY_*` flag) and fix within the public contract, or
     escalate per Section 10 if the guest requires an unsupported layout/flag/tail
     contract.
   - **Branch D:** host/external VEH fault, guest AV, or timeout with a new regression;
     stop, investigate/fix the regression, and do not claim advancement.
   Advancement beyond the immediate slot-127 boundary is not assumed.

## 10. Stop/escalation branch

Public documentation and the privacy-safe #174 contract are sufficient to define the
slot-127 ABI, validation, layout mapping, and backing semantics; no undocumented layout
guess is required for the observed back-buffer call. Stop and escalate to the orchestrator
(with only privacy-safe categories/evidence) if any of the following occurs:

- Observed slot-127 arguments do not match the documented 11-word public
  `CreateCommittedResource3` ABI/register-stack positions, or descriptor/layout fields do
  not fit the public structures/layout values (do not infer a different console ABI or
  private layout).
- The guest requires success for a documented-but-unsupported feature that this plan
  refuses (`E_NOTIMPL`): refused documented heap flags (`SHARED`, `SHARED_CROSS_ADAPTER`,
  `HARDWARE_PROTECTED`, `ALLOW_WRITE_WATCH`, `ALLOW_SHADER_ATOMICS`, `CREATE_NOT_RESIDENT`,
  `TOOLS_USE_MANUAL_WRITE_TRACKING`), non-UNKNOWN texture layout, RESOLVE/shading-rate/
  video/queue barrier layouts, protected resource sessions, nonzero castable formats, or
  sampler-feedback/feedback-format resources. Record the public flag/layout/count category
  and request an owner scope decision rather than accepting silently.
- The guest requires `ALLOW_DISPLAY` (`0x8`) success on a resource/heap combination that
  public displayable-heap docs make invalid (non-DEFAULT heap, non-TEXTURE2D, alignment
  != 0, array size > 2, mips != 1, sample count/quality unsupported, non-UNKNOWN layout,
  format without `D3D12_FORMAT_SUPPORT1_DISPLAY`, or `ALLOW_DEPTH_STENCIL`/
  `ALLOW_CROSS_ADAPTER`), or requires an incompatible `DENY_*` flag combination. Record
  the privacy-safe descriptor/heap flag category and do not relax public validation
  without a contract decision; if a format should report DISPLAY support, treat it as a
  separate feature-table scope question.
- Evidence shows nonzero `SamplerFeedbackMipRegion` tail semantics are required, or the
  owner requires rejecting nonzero tails under a guaranteed full 64-byte `DESC1` ABI;
  resolving this needs an explicit contract decision (and still must avoid overreading a
  56-byte prefix shape). **Resolved for #174:** the owner decided to keep prefix-only
  reads, intentionally ignore nonzero tails for now, and defer strict full-64-byte tail
  refusal to a follow-up issue after merge.
- The host reports `Unsupported`/an error for a valid back-buffer descriptor under the
  documented contract, requiring a host/Gantry capability change or a contract reduction
  outside this crate; record the host error category and stop.
- Implementing the change would require a new dependency, Gantry/other-crate changes,
  title-specific behavior/workarounds, raw logs/disassembly/title data, or altering
  Windows-origin/public slot behavior or advertised feature flags.
- The live probe reaches a new unrelated public API boundary or a host/guest fault: record
  the category and keep the PR scoped to slot 127; do not expand scope or claim progress
  beyond the observed outcome.

## 11. Privacy-safe PR evidence lines

The PR body includes `Closes #174`, `Demo:`, `Visual: N/A`, `Reuses:`, `Removes:`, live
gate results (record live test counts only there), `validation_errors=0`, privacy scan
`RESULT PASS`/`0 hit(s)`, and privacy-safe live probe categories (whether slot 127 cleared
and the next public boundary, including acceptance of observed `ALLOW_DISPLAY` `0x8` /
`NONE`). It contains no title names/identifiers, archive names, raw logs, pointers/
addresses, module names/RVAs, machine paths, session IDs, or guest memory dumps. The
Author appends a privacy-safe post-implementation addendum to this plan with gate/probe
outcomes, accepted/refused heap-flag categories, and no pinned test counts.

## 12. Open questions and recorded design decisions

- **Descriptor1 tail (owner decision):** Public SDK defines the 64-byte
  `D3D12_RESOURCE_DESC1` with `SamplerFeedbackMipRegion` at offset 52, and the #174 review
  suggested refusing nonzero tail fields with `E_NOTIMPL`. The privacy-safe observed shape
  allows a `DESC1`/prefix descriptor, and reading offsets 52..63 could overread a 56-byte
  prefix or unrelated adjacent storage; Nyxia also reports sampler-feedback tier 0. The
  owner decided to keep the 52-byte common-prefix read in #174: code never reads or
  interprets offsets 52..64, nonzero `SamplerFeedbackMipRegion` tail fields are
  intentionally ignored for now, and strict full-64-byte `D3D12_RESOURCE_DESC1` tail
  refusal is deferred to a follow-up issue after merge. A synthetic 64-byte `DESC1` with a
  nonzero synthetic tail asserts prefix-only creation and no tail output in trace.
- **Heap flags (updated for follow-up live trace):** the observed slot-127 call passes
  `a2 = 0x8` (`D3D12_HEAP_FLAG_ALLOW_DISPLAY`) for a back buffer, so `NONE`/`0` and
  `ALLOW_DISPLAY`/`0x8` are accepted (plus compatible `DENY_*`/`ALLOW_ONLY_*` restrictions
  and permissive `CREATE_NOT_ZEROED`, with public resource/displayable-heap restrictions
  enforced -> `E_INVALIDARG` on incompatibility). Documented flags requiring unsupported
  shared/protected/write-watch/shader-atomics/not-resident/tooling semantics return
  `E_NOTIMPL`; unknown bits return `E_INVALIDARG`. This mirrors existing slot-27
  committed-resource acceptance/ignore of heap flags while adding public validation for
  slot 127; no host heap-feature expansion or presentation guarantee is introduced.
- **Descriptor1 tail / heap-flag amendment trace:** the follow-up privacy-safe live trace
  recorded only argument categories and public heap flag `0x8`; no raw logs, addresses,
  module names, title data, or private runtime layouts enter the plan or implementation.
- **Clear value and MSAA/sample descriptors:** clear-pointer contents are not validated or
  stored (public buffer-null rule enforced; texture pointer opaque), matching existing
  committed/reserved handlers; texture MSAA/sample count/quality rules and 4 KiB/4 MiB
  alignments are deferred as documented above.
- **Buffer address retention:** existing `BufferAddressRegistry` has no remove-on-drop;
  successful slot-127 resources preserve that existing behavior, while QI-failure paths
  intentionally skip insertion so no never-valid entry is added. A future registry
  lifecycle cleanup is out of scope.

## 13. Post-implementation addendum (Author, privacy-safe)

### 13.1 Implemented changes

- `xbox_device.rs`: widened `XboxDeviceExtensionFn` to the 11-word Win64 shape (`this` +
  `rcx`/`rdx`/`r8`/`r9` registers plus seven stack words `[rsp+0x28]` through
  `[rsp+0x58]`), widened generic discovery stubs to ignore trailing words, and bound slot
  127 (index 47, vtable offset `0x3f8`) only in `discovery_vtbl_xbox()` alongside slot
  133. `discovery_vtbl()` used by Windows-origin devices remains all-generic `E_NOTIMPL`.
- `device.rs`: added the widened slot-127 wrapper/inner handler with exact stack mapping
  (`InitialLayout`, clear value, protected session, castable count/formats, `riid`,
  `ppvResource`), output alignment/zeroing, active-device and Xbox-origin defense, heap
  properties validation, heap-flag classification, descriptor shape/resource-flag/layout
  validation, barrier layout mapping, clear/protected/castable rules, 52-byte descriptor
  prefix reader, capability probe, host backing reuse, COM QI return, and post-`S_OK`
  buffer-address registration. Slot 133 signature was widened with four ignored trailing
  words; its behavior is unchanged. Public slot 76 remains `E_NOTIMPL` and feature
  reporting remains disabled (`enhanced_barriers_supported = 0`,
  `relaxed_format_casting_supported = 0`, `sampler_feedback_tier = 0`).
- `types.rs`: added `D3D12_MIP_REGION` (12 bytes) and `D3D12_RESOURCE_DESC1` (64 bytes,
  tail offset 52, `prefix()` helper), and documented heap-flag constants/masks
  (documented `0x3fed`, accepted `0x10cc`, refused `0x2f21`).
- `trace.rs`: added deterministic pure slot-127 formatter and gated 64-line capped
  emitter (`NYXIA_TRACE_D3D12` checked before formatting/atomics/allocation), with unit
  tests for deterministic output, null/unknown fields, and disabled no-op.
- `tests/device_127_tests.rs` (new): synthetic all-target matrix for ABI/layout constants,
  origin/binding/slot-133/slot-76/feature reporting, observed `ALLOW_DISPLAY` (`0x8`)
  back-buffer texture and buffer creation/lifecycle/QI, accepted/refused/unknown heap
  flags, displayable/resource-restriction validation, descriptor shape/layout errors,
  `DESC1` prefix/nonzero-tail/guarded 56-byte and misaligned cases, clear/protected/
  castable rules, capability probe, QI/output/refcount/registry behavior, host error
  mapping/fallback/cleanup, scalar-word truncation, and formatter/child-process trace cap
  and disabled silence. `device_133_tests.rs` and `xbox_device_tests.rs` received only
  the widened-signature updates required by the shared function type.

### 13.2 Heap-flag and descriptor-tail decisions as implemented

- Accepted/ignored heap flags (`0x10cc`): `NONE`/`ALLOW_ALL_BUFFERS_AND_TEXTURES` (`0`),
  observed `ALLOW_DISPLAY` (`0x8`), `DENY_BUFFERS` (`0x4`), `DENY_RT_DS_TEXTURES`
  (`0x40`), `DENY_NON_RT_DS_TEXTURES` (`0x80`), their `ALLOW_ONLY_*` aliases, and
  `CREATE_NOT_ZEROED` (`0x1000`). `ALLOW_DISPLAY` and `DENY_*` compatibility restrictions
  are enforced against heap properties/descriptor shape/resource flags before host work;
  accepted flags are stored verbatim for `GetHeapProperties`; host creation stays
  flag-agnostic.
- Refused documented heap flags (`0x2f21`: `SHARED`, `SHARED_CROSS_ADAPTER`,
  `HARDWARE_PROTECTED`, `ALLOW_WRITE_WATCH`, `ALLOW_SHADER_ATOMICS`,
  `CREATE_NOT_RESIDENT`, `TOOLS_USE_MANUAL_WRITE_TRACKING`) return `E_NOTIMPL`; unknown
  bits outside `0x3fed` return `E_INVALIDARG`.
- **Descriptor tail (owner decision):** the handler reads only the 52-byte common prefix
  through `Flags` and never reads or interprets offsets `52..64`. Nonzero
  `SamplerFeedbackMipRegion` tail fields are intentionally ignored for now to avoid
  overreading a possible 56-byte `D3D12_RESOURCE_DESC` caller; strict full-64-byte
  `D3D12_RESOURCE_DESC1` tail refusal is deferred to a follow-up issue after merge. The
  synthetic 64-byte `DESC1` test with nonzero tail passes prefix-only and confirms trace
  output contains no tail field; the 56-byte guarded-prefix test confirms bytes `52..55`
  and following guard bytes are untouched.

### 13.3 Test-matrix and local gate results

Synthetic test matrix outcome: all Section 7 items are covered and passing on all
targets, including existing `device_133_tests`, `device_78_79_tests`, `xbox_device_tests`,
descriptor-heap, mock-bridge, queue, command-list, and library tests; no title data, raw
logs, live addresses, module names, machine paths, or session IDs appear in committed
files. Live test counts are recorded only in the PR body, not in this plan.

Local gate results on the final implementation head (under the atomic machine-lock
protocol, MSVC toolchain, shared Nyxia target cache):

- `cargo fmt --all -- --check`: passed after formatting only the changed Rust files.
- `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked`: passed.
- `cargo check --workspace --all-targets --locked`: passed.
- `cargo test --workspace --locked` with `RUST_TEST_THREADS=2` to avoid the documented
  pre-existing parallel-test races: passed; all non-ignored tests green, ignored set
  unchanged (Vulkan-ICD-gated `vk_bridge_e2e` tests only). Live counts are in the PR
  body.
- `cargo build --release -p nyxia-app --locked`: passed.
- Release `nyxia-app.exe --smoke --device 0 --validation` under `heavy.lock` with
  `VK_LOADER_LAYERS_DISABLE=~implicit~`, redirected stdout/stderr and no console window:
  exit code `0`, `validation_errors=0`.
- `python -I tools/privacy_scan.py --self-test`: passed.
- `python -I tools/privacy_scan.py .` after staging plan/code/tests: exit status `0`,
  `0 hit(s)` across all tracked files.

No stop/escalation branch was triggered. This Author slice did not run a live title
scratch probe; the post-merge clean privacy-safe live scratch probe remains for the
orchestrator/coordinator after merge. No #158 boundary advancement is claimed.

### 13.4 PR evidence lines (privacy-safe, filled live in the PR body)

- `Closes #174`
- `Demo:` synthetic slot-127 Xbox-origin creation/probe/QI/lifecycle/error/trace-cap
  evidence plus release smoke `validation_errors=0`; no live boundary advancement
  claimed.
- `Visual: N/A (no rendering/GUI changes; smoke validation_errors=0)`
- `Reuses:` existing committed-resource host backing (`HostGpu::create_buffer`/
  `create_texture`), resource COM/upload tracking/`return_com_interface`, buffer address
  registry, and public D3D12 layout/state/error contracts.
- `Removes:` no requirements.
- Deferred/out-of-scope: public Windows slot 76 `CreateCommittedResource3`, strict
  full-64-byte `D3D12_RESOURCE_DESC1` nonzero-tail refusal (follow-up issue after merge,
  per owner decision), protected resource sessions, relaxed format casting, enhanced
  barrier command-list APIs/support reporting expansion, sampler feedback maps,
  host heap-flag feature expansion, and post-merge live scratch probe.

## 14. Issue #176 confirmation addendum (full 64-byte `D3D12_RESOURCE_DESC1` contract)

This addendum supersedes the temporary 52-byte prefix-only guard recorded in §3.6, §12,
and §13.2 above.

### 14.1 Caller-shape confirmation (privacy-safe)

Bounded live Xbox-origin verification confirmed that observed slot-127
`CreateCommittedResource3` callers supply the full 64-byte public
`ID3D12Device10::CreateCommittedResource3` `D3D12_RESOURCE_DESC1` shape across both
displayable 2D render targets and committed upload/readback buffers:

- Every observed slot-127 call passed the bounded 64-byte readability probe covering
  offsets `0..64` (including the 12-byte `SamplerFeedbackMipRegion` tail at `52..64`)
  and all-zero tail validation, returning `S_OK` with zero faults and zero refusals
  (`0` `E_INVALIDARG`, `0` `E_NOTIMPL`).
- Because the 64-byte `D3D12_RESOURCE_DESC1` caller shape is confirmed directly by
  bounded live verification rather than inferred from memory probing, readability of
  bytes `52..64` is never used as a heuristic discriminator between 56-byte and 64-byte
  callers.

### 14.2 Superseding validation order and error split

With the 64-byte `D3D12_RESOURCE_DESC1` contract confirmed for Xbox slot 127:

1. **Output zeroing, active-device/origin check, and null-pointer gate** remain unchanged
   (steps 1–3 of §3.4).
2. **Bounded 64-byte descriptor read (`placement::read_guest_bytes::<64>`):** copy all 64
   bytes of `pDesc` without a raw unguarded dereference (`VirtualQuery` +
   `ReadProcessMemory` on Windows x86-64; close-on-exec kernel `pipe` copy on Unix;
   fail-closed elsewhere). If any byte in `[pDesc, pDesc + 64)` is unreadable, return
   `E_INVALIDARG` (privacy-safe failure stage `"unreadable_desc1"`) before any host
   creation or registry mutation.
3. **Prefix, heap, layout, and buffer clear-value validation** proceed in the existing
   §3.4 order (`validate_committed_heap_properties`, `classify_committed_heap_flags`,
   `validate_committed_resource_shape`, `validate_resource_barrier_layout`, and buffer
   clear-value null check) so malformed prefix fields continue to return `E_INVALIDARG`.
4. **Sampler-feedback tail refusal (`classify_desc1_sampler_feedback_tail`):** before
   protected-session, castable-format, capability-probe (`ppvResource == NULL`), host
   creation, and buffer-address registry mutation checks, refuse any nonzero
   `SamplerFeedbackMipRegion` field (`width != 0 || height != 0 || depth != 0`) with
   `E_NOTIMPL` (privacy-safe failure stage `"unsupported_sampler_feedback_tail"`, matching
   `sampler_feedback_tier: 0`). A capability probe with a nonzero tail therefore returns
   `E_NOTIMPL` rather than `S_FALSE`; an all-zero tail proceeds identically to §3.4/§3.5.
5. **Privacy and tracing:** raw tail bytes and guest pointer addresses are never printed
   in trace output or failure diagnostics; `format_xbox_create_committed_resource3_trace`
   retains its existing prefix-only public format.
6. **Cleanup:** the superseded prefix-only helper `read_resource_desc_prefix` is removed,
   and synthetic slot-127 tests pass full 64-byte `D3D12_RESOURCE_DESC1` descriptors.
