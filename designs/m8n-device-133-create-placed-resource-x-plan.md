# M8N Plan - Xbox device slot 133 `CreatePlacedResourceX` (issue #154)

## 1. Context and live boundary

After #153 (`e404319`), the clean `main` local scratch probe advances past the
previous post-`XMemVirtualAlloc` `BREAKPOINT`:

- 5-arg `XMemVirtualAlloc`, four placeholder splits, five placeholder replacements,
  physical-page allocation, and five physical-page mappings succeed.
- The next blocking call is `ID3D12DeviceX.ext_slot[133]`, currently returning
  `E_NOTIMPL` (`0x80004001`) from the discovery stub.
- Observed call words: first word is a mapped GPU virtual address inside one of the
  replaced XMem pieces; second word is a non-null struct pointer; third word is a
  non-zero state/flags word. The generic trace also shows 0 host/external VEH faults
  and 0 guest `ACCESS_VIOLATION`; after the refusal the guest tears down and exits
  through its own `BREAKPOINT`.

## 2. Clean-room sources

Only public Microsoft documentation, public samples, public Windows SDK headers, and
this repository:

- Microsoft public samples (official Microsoft repositories):
  - `DirectXTK12/Src/XboxDDSTextureLoader.cpp` calls:
    `device->CreatePlacedResourceX(VA, &desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    nullptr, IID_GRAPHICS_PPV_ARGS(texture))`.
  - `DirectXTex/Auxiliary/DirectXTexXboxD3D12X.cpp` uses the same call shape.
  - `Xbox-ATG-Samples/SimpleESRAM12/SimpleESRAM12.cpp` documents
    `ID3D12Device::CreatePlacedResourceX(...)` taking a virtual address + descriptor.
- Public console call shape:
  ```cpp
  HRESULT CreatePlacedResourceX(
      D3D12_GPU_VIRTUAL_ADDRESS ResourceLocation,
      const D3D12_RESOURCE_DESC* pDesc,
      D3D12_RESOURCE_STATES InitialState,
      const D3D12_CLEAR_VALUE* pOptimizedClearValue,
      REFIID riid,
      void** ppvResource);
  ```
- Microsoft Learn `ID3D12Device::CreatePlacedResource` docs for descriptor
  validation, `riid`/`ppvResource` COM output behavior, and capability probe
  (`ppvResource == nullptr` -> `S_FALSE` for a valid descriptor).
- Public `D3D12_RESOURCE_DESC`, `D3D12_RESOURCE_STATES`, `D3D12_HEAP_PROPERTIES`,
  and `ID3D12Resource` contracts from Windows SDK headers/docs already represented in
  `crates/nyxia-d3d12/src/types.rs`.
- Existing repository Xbox device discovery region (`xbox_device.rs`, slots 80..=143),
  device origin gating, resource conversion/creation helpers, `BufferAddressRegistry`,
  and trace/test patterns.

No implementation details or data are taken from external emulators, private
runtimes, or title data. The observed third word is treated as an opaque Xbox state
word (accepted without inventing undocumented bit semantics).

## 3. Design

### 3.1 Discovery slot 133 binding

- `xbox_device.rs` widens `XboxDeviceExtensionFn` to the raw Win64 word shape needed
  by real handlers (`this` plus up to six word parameters) and updates the 64
  `xbox_discovery_stub!` stubs to accept and ignore trailing parameters while tracing
  only the first three (same behavior as today).
- Keep `discovery_vtbl()` (Windows origin) as the all-`E_NOTIMPL` bounded tail so the
  existing Windows discovery tests/behavior remain unchanged.
- Add `discovery_vtbl_xbox()` (or equivalent const builder) that replaces discovery
  index `133 - 80 = 53` with `dev_xbox_create_placed_resource_x`; all other Xbox
  discovery slots stay `E_NOTIMPL` stubs.
- `device.rs` `device_vtbl!` takes the discovery tail as an extra parameter:
  `DEVICE_VTBL` uses `discovery_vtbl()`; `XBOX_DEVICE_VTBL` uses
  `discovery_vtbl_xbox()`.

### 3.2 Slot 133 handler (`CreatePlacedResourceX`)

Signature (raw Win64 words matching `XboxDeviceExtensionFn`; internal casts typed):

```rust
pub(crate) unsafe extern "win64" fn dev_xbox_create_placed_resource_x(
    this: *mut c_void,
    resource_location: usize,     // rdx = D3D12_GPU_VIRTUAL_ADDRESS
    p_desc: usize,                // r8  = const D3D12_RESOURCE_DESC*
    initial_state: usize,         // r9  = D3D12_RESOURCE_STATES (low 32 bits used/traced)
    p_optimized_clear_value: usize, // stack +0x28
    riid: usize,                  // stack +0x30
    ppv_resource: usize,          // stack +0x38
) -> i32
```

Validation and behavior:

1. Trace one bounded, privacy-safe result line per call (capped) with public slot
   name, descriptor summary fields (dimension/width/height/format/flags/layout/
   alignment), state word, clear-value presence, destination/riid presence, backing
   (`buffer`/`texture`/`none`), capability-probe flag, and result `HRESULT`; never
   dereference pointers for trace.
2. If `ppv_resource` is non-null:
   - validate pointer alignment (`% align_of::<*mut c_void>() == 0`) and zero
     `*ppv_resource` once before other validation; unaligned -> `E_INVALIDARG`.
3. Resolve `this` through `ID3D12Device::from_raw` / active registry; require
   `DeviceOrigin::Xbox` (forged/invalid device -> `E_INVALIDARG`).
4. Require `p_desc` non-null; copy the public `D3D12_RESOURCE_DESC` once with
   `read_unaligned` into a local value. Reject `resource_location == 0` with
   `E_INVALIDARG` for placed resources.
5. Convert descriptor with the existing shared
   `d3d12_resource_desc_to_gantry(&rd, MemoryClass::Device, state)` path; state is
   passed through as the low 32 bits (`D3D12_RESOURCE_STATES`); unknown high bits in
   the observed state word are not rejected (existing state-to-Gantry mapping remains
   authoritative). Invalid dimension/width/format/descriptor shape returns its
   `E_INVALIDARG` result without allocating.
6. Capability probe: if `ppv_resource` is null, perform descriptor/device validation
   only (no host resource creation), trace reason `capability_probe`, and return
   `S_FALSE` (`0x00000001`) for a valid descriptor; invalid descriptor keeps its error
   HRESULT. Never write through a null out pointer.
7. Read `riid` once into a local `Option<GUID>` only after validation; use
   `return_com_interface` with the local pointer (or null if the guest passed null,
   preserving existing device behavior).
8. Host backing:
   - **Buffer:** `GantryResourceDesc::Buffer(buf_desc)` -> `host.create_buffer(&buf_desc)`.
     On success create `ResourceInner` with `gpu_address = resource_location` and
     register `(resource_location, rd.width, buf_id)` in `dev.state.buffer_addrs` so
     guest VA references resolve to the host buffer id. `GetGPUVirtualAddress` returns
     the placement VA.
   - **Texture:** `GantryResourceDesc::Texture(tex_desc, format)` ->
     `host.create_texture(&tex_desc)`; `gpu_address = 0` (D3D12 textures report 0 GPU
     VA), no buffer-address entry.
   - `GpuError::Unsupported(_)` maps to `E_NOTIMPL`; other host errors map to `E_FAIL`.
     No host object is leaked on failure; `new_resource` owns and destroys the handle
     on `Drop`.
   - `ResourceInner` uses `D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT)`,
     `D3D12_HEAP_FLAG_NONE`, `MemoryClass::Device`, `reserved = false`,
     `UploadTracker` registration via `new_resource`.
9. `p_optimized_clear_value` is observed only for presence (not dereferenced), matching
   existing placed/committed resource handlers.
10. Return `return_com_interface(res, riid_ptr, ppv_resource)` (supports
    `ID3D12Resource`, `ID3D12Pageable`, `ID3D12DeviceChild`, `ID3D12Object`,
    `IUnknown`, and returns `E_NOINTERFACE` without leaking for unsupported IIDs).

### 3.3 Trace formatting

Add in `trace.rs`:

- `format_xbox_create_placed_resource_x_trace(...) -> String` pure formatter, and
- `trace_xbox_create_placed_resource_x(...)` gated by `d3d12_trace_enabled()` with a
  bounded per-process cap (e.g. 64 lines) and no allocation/atomics when disabled.

Format contains only public API/slot/descriptor/status summary:

```
[nyxia-d3d12] CreatePlacedResourceX(slot=133, this=0x..., va=0x..., desc=<summary-or-null>, state=0x..., clear=<present|null>, riid=<iid-or-null>, probe=<bool>, backing=<buffer|texture|none>) -> hr=0x... (NAME)
```

Use existing `format_hr`, descriptor display helpers or add a small descriptor summary
formatter; no guest pointer dereference in formatting.

## 4. File-touch matrix

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/xbox_device.rs` | Widen `XboxDeviceExtensionFn` to 7 words; update discovery stub macro to ignore extra args; add `discovery_vtbl_xbox()` binding slot 133 (index 53) to `dev_xbox_create_placed_resource_x`; keep `discovery_vtbl()` all-stub for Windows. |
| `crates/nyxia-d3d12/src/device.rs` | Extend `device_vtbl!` with discovery tail parameter; wire Windows/Xbox statics; implement `dev_xbox_create_placed_resource_x` with validation, capability probe, buffer/texture host creation, guest VA preservation/buffer registry insertion, local riid copy + `return_com_interface`, and bounded trace call. |
| `crates/nyxia-d3d12/src/trace.rs` | Add slot-133 trace formatter/emitter and formatter tests; keep existing generic discovery trace unchanged for other slots. |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Update generic discovery invocation helper/calls for widened function pointer shape; keep Windows-origin all-slots-E_NOTIMPL assertions. |
| `crates/nyxia-d3d12/tests/device_133_tests.rs` (new) | Synthetic tests for Xbox slot 133 handler: valid buffer creation, placement VA preservation + buffer address registry resolve, valid texture creation, QI/`riid`, capability probe `S_FALSE`, invalid descriptor/VA/device/unusable out pointer, Windows-origin slot 133 still `E_NOTIMPL`, and trace formatting/gating. |
| `designs/m8n-device-133-create-placed-resource-x-plan.md` | This plan + privacy-safe live probe/gate addendum. |

No changes to `nyxia-hle`, `nyxia-app`, Gantry checkouts, or the local title-image
directory.

## 5. Invariants and failure modes

- **I1 Pointer safety:** all guest pointers (`p_desc`, `riid`, `ppv_resource`) are
  null/alignment checked before use; `p_desc` and `riid` are copied once with
  `read_unaligned`; `p_optimized_clear_value` is never dereferenced; no guest pointer
  arithmetic. No panic/unwrap/slice indexing across the Win64 boundary; lock poisoning
  recovered.
- **I2 Device validity/origin:** handler only acts on a registered live Xbox-origin
  device; invalid `this` returns `E_INVALIDARG` without touching host state.
- **I3 Resource ownership:** every successful host buffer/texture creation produces one
  `ID3D12Resource` owning its `ResourceHandle`; `new_resource` registers it in the
  upload tracker and `ResourceInner::drop` destroys exactly once. Validation failure
  creates nothing; QI failure drops the temporary COM pointer and destroys the handle
  exactly once (no leak).
- **I4 Placement VA semantics:** buffer resource reports `resource_location` from
  `GetGPUVirtualAddress` and registers exactly one `(resource_location, width, id)` in
  `buffer_addrs`; texture resource reports GPU VA `0` and does not register in buffer
  addresses.
- **I5 Host error mapping:** `GpuError::Unsupported` -> `E_NOTIMPL`; other host errors
  -> `E_FAIL`; capability probe returns `S_FALSE` without host calls; invalid desc ->
  `E_INVALIDARG`.
- **I6 Windows tail preservation:** `create_device` (Windows) discovery slots 80..=143
  remain pairwise-distinct `E_NOTIMPL` stubs with generic first-hit trace; only
  Xbox-origin slot 133 is bound to the real handler.
- **I7 Trace discipline:** disabled trace returns before formatting/atomics; enabled
  trace is one capped line per call, numeric public fields/status only, no raw title
  data/paths.

## 6. Formal soundness checklist

- [ ] Public `CreatePlacedResourceX` argument order/widths match the official sample
      call shape: `rcx=this`, `rdx=VA`, `r8=pDesc`, `r9d=state`, stack `+0x28=clear`,
      `+0x30=riid`, `+0x38=ppvResource`; widened vtable function pointer shape is
      ABI-compatible for all discovery stubs.
- [ ] Windows discovery tail unchanged (`discovery_vtbl()` all stubs distinct and
      `E_NOTIMPL`); Xbox tail differs only at slot 133 index 53.
- [ ] Invalid device/descriptor/VA/out-pointer paths return documented HRESULTs and
      leave `*ppv_resource = null` with no host allocation (tested).
- [ ] Valid buffer/texture paths create one host resource, return the requested COM
      interface, release exactly once on COM release, and preserve VA/registry
      invariants (tested).
- [ ] Capability probe (null `ppvResource`) returns `S_FALSE` for valid desc and does not
      create a host resource (tested via host counters/observations).
- [ ] Trace formatter/gating/cap tests with synthetic values; disabled trace emits
      nothing.
- [ ] All gates below pass; live scratch probe summary privacy-safe.

## 7. Test matrix (synthetic only)

1. **Slot binding:** Windows-origin device slot 133 remains generic `E_NOTIMPL` and
   distinct; Xbox-origin device discovery vtable slot 133 pointer differs from generic
   stub and equals the dedicated handler pointer; other Xbox discovery slots stay
   `E_NOTIMPL`.
2. **Valid buffer:** Xbox device call with synthetic nonzero VA, synthetic buffer
   `D3D12_RESOURCE_DESC` (e.g. 256 bytes), valid state, null clear, `IID_ID3D12RESOURCE`,
   non-null out -> `S_OK`; non-null resource; `GetDesc` equals input; `GetGPUVirtualAddress`
   equals synthetic VA; `GetHeapProperties` returns default heap/none; QI to
   `ID3D12DeviceChild`/`ID3D12Pageable`/`IUnknown` succeeds; release drops refcount to 0.
3. **Buffer address registry:** construct/inspect device's `buffer_addrs` (or a synthetic
   command-list/device internal test) to verify `(synthetic VA, width, buf_id)` resolves
   at VA and interior VA; no entry at conflicting address. Keep test inside crate if
   registry helper not public; alternatively expose test helper or use registry type
   directly.
4. **Valid texture:** synthetic 2D texture `D3D12_RESOURCE_DESC` with supported DXGI
   format (e.g. `DXGI_FORMAT_R8G8B8A8_UNORM`), flags/render-target etc; handler returns
   `S_OK`, resource desc equal, `GetGPUVirtualAddress == 0`, release drops to 0.
5. **QI / riid behavior:** pass `IID_ID3D12RESOURCE` -> `S_OK`; pass `IID_ID3D12OBJECT` ->
   `S_OK`; pass bogus IID -> `E_NOINTERFACE` and out remains null, no resource leak;
   null `riid` follows existing null-riid device behavior (raw pointer, `S_OK`) or
   documented chosen behavior asserted.
6. **Capability probe:** null `ppvResource` + valid desc -> `S_FALSE`, no host creation;
   invalid desc + null out -> `E_INVALIDARG`.
7. **Failure paths:** null `p_desc` -> `E_INVALIDARG`; zero `D3D12_RESOURCE_DESC` buffer
   width -> `E_INVALIDARG`; unsupported dimension -> `E_INVALIDARG`; zero VA ->
   `E_INVALIDARG`; unaligned `ppvResource` -> `E_INVALIDARG` and no write; null/fake
   `this` -> `E_INVALIDARG`; Windows-origin device calling slot 133 -> `E_NOTIMPL`;
   host unsupported simulation if feasible -> `E_NOTIMPL`.
8. **Trace:** formatter snapshots for valid buffer/texture/probe/failure with synthetic
   values; disabled trace no output; cap/bounded behavior (follow existing trace tests
   or child-process pattern where needed).

## 8. Verification gate and live probe

Run under `cpu-heavy.lock` with MSVC toolchain and shared Nyxia `CARGO_TARGET_DIR`;
release smoke and live probe under `heavy.lock` with `VK_LOADER_LAYERS_DISABLE=~implicit~`,
locks released in `finally`:

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'; cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p nyxia-app --locked
# under heavy.lock:
nyxia-app.exe --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Live scratch probe: launch debug `nyxia-app.exe` via .NET `ProcessStartInfo` with
redirected stdout/stderr and `CreateNoWindow=True`, using the local user-supplied title
image only for scratch `--boot-probe --stage entry --timeout-ms 15000 --trace-hle
--trace-d3d12 --verbose`; raw output stays in the OS temp directory with a `nyxia-`
scratch prefix and never enters the repo/PR/issue. Summarize privacy-safe only: slot 133
descriptor/result summary, whether guest advances beyond slot 133, next traced API/slot
boundary, VEH guest fault/breakpoint counts, and zero host/external faults.

Decision branches:

- **Branch A (expected):** slot 133 succeeds, guest creates a buffer/texture resource
  and proceeds to further D3D12 calls (root signature/PSO/descriptor/resource methods).
  Record the next boundary for the next slice.
- **Branch B:** slot 133 succeeds but guest immediately hits the next unsupported
  API/slot/boundary; record exactly which public method/return appears without
  expanding this PR.
- **Branch C:** slot 133 returns failure because descriptor shape/host backing is
  unsupported; use the privacy-safe trace (descriptor dimension/format/flags result) to
  adjust within this slice or report the exact contract gap for follow-up.

## 9. Privacy-safe PR evidence lines

PR body includes `Closes #154`, `Demo:`, `Visual: N/A`, `Reuses:`, `Removes:`, live
test counts, gate results, and privacy scan result. No title names, archive names, raw
logs, addresses, machine paths, or session IDs appear in the repo, issue, or PR.

## 10. Post-implementation addendum (privacy-safe)

**Local verification gate (branch `feat/154-slot133-create-placed-resource-x`):**

- `cargo fmt --all -- --check`: PASS
- `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps`: PASS
- `cargo check --workspace --all-targets`: PASS
- `cargo test --workspace`: PASS (400 passed, 0 failed, 15 ignored across 43 test suites)
- `nyxia-app --smoke --device 0 --validation` (release build under `heavy.lock` with
  `VK_LOADER_LAYERS_DISABLE=~implicit~`): PASS, `validation_errors=0`
- `python -I tools/privacy_scan.py --self-test`: PASS
- `python -I tools/privacy_scan.py .`: RESULT PASS, 0 hits

**Post-change local scratch probe (debug build under `heavy.lock`, raw logs only under
`%TEMP%\nyxia-*`):**

- Slot 133 (`CreatePlacedResourceX`) returns `S_OK` and the trace shows a standard
  buffer descriptor, opaque nonzero Xbox state word, and buffer backing with
  `ID3D12Resource` output.
- The guest proceeds to `ID3D12Device.slot[14] CreateDescriptorHeap` (returns `S_OK`)
  and retrieves the descriptor heap CPU handle, then hits its own guest `BREAKPOINT`
  (`0x80000003`).
- Zero host/external VEH faults and zero guest `ACCESS_VIOLATION` were observed.
- Descriptor-heap CPU-handle/backing semantics or the next API after heap setup are
  the follow-up boundary for a separate slice; this PR stays limited to slot 133.
