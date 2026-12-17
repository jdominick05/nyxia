# M8L (#135) plan: device slots 78 `CreateReservedResource2` + 79 `CreateSampler2` + slot 15 increments

- Issue: #135 — `feat(d3d12): implement device slots 78 CreateReservedResource2 + 79 CreateSampler2 with live ABI/runtime behavior (M8L)`
- Branch/base: `feat/135-m8l-device-78-79`, based on `main` at `27ec613`.
- Role: 0-CPU, read-only Planner (decision 0035). This file is the planner's only artifact. No build, test, GPU, probe, staging, or commit command was run by the Planner.
- Clean-room provenance: public Microsoft Learn Direct3D 12 documentation; local public Windows SDK 10.0.26100.0 `um/d3d12.h`; public Xbox API reference metadata on `docs.xbox.com` (public pages/search only; no NDA-gated content accessed); the Nyxia repository's own sources/tests; and the pinned public MIT Gantry crates (`gantry-host-api`, `gantry-host` at `v0.1.0-alpha.1`, commit `067f3d9`). No third-party emulator/runtime source, captures, layouts, title names, archive names, machine paths, or raw live logs are used or reproduced.

## 1. Context verified at base

- `crates/nyxia-d3d12/src/device.rs` defines `ID3D12DeviceVtbl` as the canonical 80-slot public `ID3D12Device11` prefix (slots `0..=79`, byte offsets `slot * 8`) followed by the 64-slot nyxia Xbox discovery region (`slots 80..=143`, offset 640). `size_of::<ID3D12DeviceVtbl>() == 1152`.
  - Slot 78 (`create_reserved_resource2`) is currently `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT`, wired to `hresult_notimpl_stub!(dev_create_reserved_resource2, 78, "CreateReservedResource2")` in `device_stubs.rs`.
  - Slot 79 (`create_sampler2`) is currently `unsafe extern "win64" fn(*mut c_void, *const c_void, D3D12_CPU_DESCRIPTOR_HANDLE)` returning `()`, wired to the no-op `dev_create_sampler2` in `device_stubs.rs` (traces slot 79 first hit only).
  - Slot 15 (`get_descriptor_handle_increment_size`) returns `DESCRIPTOR_HANDLE_INCREMENT as u32` (`32`) for every `D3D12_DESCRIPTOR_HEAP_TYPE`.
- `crates/nyxia-d3d12/src/heap.rs` encodes CPU/GPU handles as `(heap_id << 32) | slot * 32` and decodes offsets by dividing by the same fixed `DESCRIPTOR_HANDLE_INCREMENT = 32`. `heap.rs` itself is not part of this slice.
- `device_vtbl!($slot48, $slot73)` builds both `DEVICE_VTBL` and `XBOX_DEVICE_VTBL`. Slot 48 and slot 73 already demonstrate origin-dependent handlers (`DEVICE_VTBL`: `OpenExistingHeapFromAddress` / `CreateShaderCacheSession`; `XBOX_DEVICE_VTBL`: observed console `CreateCommandQueueX` / `CreateCommandListX`). Slots 78/79 are currently shared generic stubs on both statics.
- `DeviceState` carries `DeviceOrigin::{Windows, Xbox}`, a private `com_this` registration, and `Drop` unregisters the device. `is_active_device(this)` and `ID3D12Device::from_raw(this)` gate pointer handling. `return_com_interface` implements the crate convention: non-null `riid` calls `QueryInterface` on the created COM object (zeroing output first; unsupported IID -> `E_NOINTERFACE` and drops the local object), null `riid` writes the raw object pointer with `S_OK`.
- `crates/nyxia-d3d12/src/resource.rs` currently stores `heap_props`/`heap_flags` for every `ResourceInner` and returns them from `ID3D12Resource::GetHeapProperties` with `S_OK`. Public docs require `E_INVALIDARG` for a reserved resource. `new_resource` is called from `device.rs` and `dxgi.rs`; its signature must not be broken.
- Pinned Gantry (`067f3d9`) has public sparse/reserved API **types and default trait methods**:
  - `gantry-host-api/src/sparse.rs`: `TILE_BYTES = 64 KiB`, `TilePoolDesc`, `TileRegion`, `TileMapping`, `TiledResource`, and module docs: no host in the repository implements sparse resources yet.
  - `gantry-host-api/src/host.rs`: default `create_reserved_buffer`, `create_reserved_texture`, `create_tile_pool`, `update_tile_mappings` return `Unsupported("sparse resources")`; `Features::sparse_resources` defaults `false`.
  - `MockHost` reports `sparse_resources: false`, `extended_samplers: false`, `sampler_reduction: false`, `sampler_custom_border_colors: false`; it accepts `Descriptor::Sampler` and rejects `Descriptor::SamplerEx` with `Unsupported("extended samplers")`.
  - `VkHost` reports `placed_resources: true`; `extended_samplers` follows whether its texture set exists; `sampler_reduction`/`sampler_custom_border_colors` follow device/trait capabilities; `sparse_resources` stays `false` (no sparse methods overridden). `VkHost::write_descriptors` validates sampler fields through `check_slot_sampler`/`check_sampler` and writes through `Descriptor::Sampler` or `Descriptor::SamplerEx`.
  - Therefore this slice must use Gantry's existing APIs as-is; no Gantry edits, no invented `HostGpu` methods, and no false claim that VkHost/MockHost supports reserved/tiled resources.
- Live boundary facts from issue #135 (no raw values reproduced): on an Xbox-origin device created via `D3D12XboxCreateDevice`, after slot 73 `CreateCommandListX` succeeds repeatedly, the guest calls device slot 78, slot 79, slot 15, one `XMemVirtualAlloc`, then hits its guest `BREAKPOINT`. Zero host/guest faults were observed. Slots 78/79 on the Xbox-origin device could be the public `ID3D12Device10`/`ID3D12Device11` methods or console extension methods occupying those slots; instrumentation must establish this from live evidence before finalizing the Xbox handlers.

## 2. Public SDK ABI and observed-origin decision

### 2.1 Declared public Windows-origin ABI (local SDK 10.0.26100.0 `um/d3d12.h`)

#### Slot 78 — `ID3D12Device10::CreateReservedResource2` (9 Win64 arguments, `HRESULT` return)

```c
virtual HRESULT STDMETHODCALLTYPE CreateReservedResource2(
    const D3D12_RESOURCE_DESC *pDesc,                  // rdx
    D3D12_BARRIER_LAYOUT InitialLayout,                 // r8d (32-bit enum)
    const D3D12_CLEAR_VALUE *pOptimizedClearValue,      // r9
    ID3D12ProtectedResourceSession *pProtectedSession,  // [rsp+0x28]
    UINT32 NumCastableFormats,                          // [rsp+0x30] low dword
    const DXGI_FORMAT *pCastableFormats,                // [rsp+0x38]
    REFIID riid,                                        // [rsp+0x40]
    void **ppvResource                                  // [rsp+0x48]
) = 0;
```

Win64 mapping (entry `rsp` after return address; 32-byte shadow space): `rcx = this`, `rdx = pDesc`, `r8d = InitialLayout`, `r9 = pOptimizedClearValue`, stack arg 5 `[rsp+0x28] = pProtectedSession`, arg 6 `[rsp+0x30] = NumCastableFormats`, arg 7 `[rsp+0x38] = pCastableFormats`, arg 8 `[rsp+0x40] = riid`, arg 9 `[rsp+0x48] = ppvResource`; return `eax = HRESULT`.

#### Slot 79 — `ID3D12Device11::CreateSampler2` (3 Win64 arguments, `void` return)

```c
virtual void STDMETHODCALLTYPE CreateSampler2(
    const D3D12_SAMPLER_DESC2 *pDesc,      // rdx
    D3D12_CPU_DESCRIPTOR_HANDLE DestDescriptor // r8 (8-byte struct)
) = 0;
```

Win64 mapping: `rcx = this`, `rdx = pDesc`, `r8 = DestDescriptor` (an 8-byte `D3D12_CPU_DESCRIPTOR_HANDLE { SIZE_T ptr; }` passed by value in the integer register; not a pointer), return `void`.

#### `D3D12_SAMPLER_DESC2` exact layout (SDK lines 3684-3701; **no `ExtraLODBias` field in this SDK**)

| Offset | Size | Field | C type |
|---:|---:|---|---|
| 0 | 4 | `Filter` | `D3D12_FILTER` (`u32`) |
| 4 | 4 | `AddressU` | `D3D12_TEXTURE_ADDRESS_MODE` (`u32`) |
| 8 | 4 | `AddressV` | `D3D12_TEXTURE_ADDRESS_MODE` (`u32`) |
| 12 | 4 | `AddressW` | `D3D12_TEXTURE_ADDRESS_MODE` (`u32`) |
| 16 | 4 | `MipLODBias` | `FLOAT` |
| 20 | 4 | `MaxAnisotropy` | `UINT` |
| 24 | 4 | `ComparisonFunc` | `D3D12_COMPARISON_FUNC` (`u32`) |
| 28 | 16 | anonymous union: `FloatBorderColor[4]` / `UintBorderColor[4]` | `f32[4]` / `u32[4]` (same 16 bytes) |
| 44 | 4 | `MinLOD` | `FLOAT` |
| 48 | 4 | `MaxLOD` | `FLOAT` |
| 52 | 4 | `Flags` | `D3D12_SAMPLER_FLAGS` (`u32`) |
| **56** | | **total size**, alignment 4 | `#[repr(C)]` |

There is no extra padding or extra LOD-bias field after `Flags`; `size_of::<D3D12_SAMPLER_DESC2>() == 56`, `align_of == 4`. `D3D12_SAMPLER_FLAGS`: `NONE = 0`, `UINT_BORDER_COLOR = 0x1`, `NON_NORMALIZED_COORDINATES = 0x2` (SDK lines 3675-3681).

#### Other public layout facts used below

- `D3D12_RESOURCE_DESC` (SDK lines 3089-3101): `Dimension` u32 at 0, `Alignment` u64 at 8, `Width` u64 at 16, `Height` u32 at 24, `DepthOrArraySize` u16 at 28, `MipLevels` u16 at 30, `Format` u32 at 32, `SampleDesc` (count/quality) at 36/40, `Layout` u32 at 44, `Flags` u32 at 48; 56 bytes including tail padding.
- `D3D12_BARRIER_LAYOUT` (SDK lines 22120-22156): `UNDEFINED = 0xffffffff`, `COMMON = 0`, `PRESENT = 0` (alias), `GENERIC_READ = 1`, `RENDER_TARGET = 2`, `UNORDERED_ACCESS = 3`, `DEPTH_STENCIL_WRITE = 4`, `DEPTH_STENCIL_READ = 5`, `SHADER_RESOURCE = 6`, `COPY_SOURCE = 7`, `COPY_DEST = 8`, then resolve/shading/video/queue-specific values through `VIDEO_QUEUE_COMMON = 30`.
- `D3D12_RESOURCE_FLAGS` (SDK lines 3067-3079): `NONE=0`, `ALLOW_RENDER_TARGET=0x1`, `ALLOW_DEPTH_STENCIL=0x2`, `ALLOW_UNORDERED_ACCESS=0x4`, `DENY_SHADER_RESOURCE=0x8`, `ALLOW_CROSS_ADAPTER=0x10`, `ALLOW_SIMULTANEOUS_ACCESS=0x20`, `VIDEO_DECODE_REFERENCE_ONLY=0x40`, `VIDEO_ENCODE_REFERENCE_ONLY=0x80`, `RAYTRACING_ACCELERATION_STRUCTURE=0x100` (no `USE_TIGHT_ALIGNMENT` in this SDK enum).
- `D3D12_TEXTURE_LAYOUT` (SDK lines 3058-3064): `UNKNOWN=0`, `ROW_MAJOR=1`, `64KB_UNDEFINED_SWIZZLE=2`, `64KB_STANDARD_SWIZZLE=3`.
- `D3D12_DESCRIPTOR_HEAP_TYPE` (SDK lines 3967-3974): `CBV_SRV_UAV=0`, `SAMPLER=1`, `RTV=2`, `DSV=3`, `NUM_TYPES=4`.
- `D3D12_CLEAR_VALUE` (SDK lines 3124-3132) is an opaque optional pointer in this plan's handler signature (as in existing slot 27); the handler never dereferences it.

### 2.2 Xbox-origin observation protocol (mandatory before finalizing Xbox handlers)

**No console layout is guessed in this plan.** The author must run a scratch-only probe before committing handlers, then append a privacy-safe observed-ABI table (section 11) and choose Branch A or B from evidence.

**Scratch instrumentation constraints**

- Temporarily edit only allowed files (`device.rs`, optionally `device_stubs.rs`), run the probe, record only privacy-safe classifications in notes/plan/PR, and revert all diagnostic code before any commit. Do not add scratch files to the repository, stage logs, or commit raw register/stack/struct dumps.
- Redirect stderr to a scratch log **outside** the repository; keep raw logs private. Never copy raw addresses, register words, GUID bytes from live objects, title/archive names, machine paths, or session IDs into the repository or PR.
- Gate the scratch dump on the existing `NYXIA_TRACE_D3D12` (or a temporary probe-only env flag) and cap each slot to the first 8 calls with per-slot `AtomicU32` counters. Log only when `this` is an active device (`is_active_device(this)`, pointer-value registry check) and `DeviceOrigin::Xbox`; Windows-origin behavior is unchanged during observation. Compile temporary Win32 FFI under `#[cfg(windows)]` (the crate also builds on Linux CI; final code must remain platform-neutral).
- Temporarily widen slot 78 and slot 79 handlers to capture register arguments and stack words (`this`, plus 8 raw parameter slots for slot 78 and enough trailing stack words for slot 79 to observe extras) as `usize` values. Slot 15 temporarily logs its type word once. These widened signatures exist only during the scratch probe; final vtable signatures are governed by section 2.3 and section 4.
- **Safe pointer/struct reads:** do not directly dereference arbitrary guest pointers. For non-null candidates (`pDesc`, `pOptimizedClearValue`, `pCastableFormats`, `riid`, `ppvResource`/out handle), use a temporary Windows-only `ReadProcessMemory(GetCurrentProcess(), ptr, &mut small_buffer, len, &mut read)` helper (declared via temporary FFI, no persistent dependency) with fixed small lengths (e.g., <= 64 bytes), checking complete reads. On failure log `unreadable`. Never write through a guest pointer during the observation phase. Read structs with unaligned-safe byte copies; never read past the documented candidate size.
- Record privately, per first call (and any differing call shape):
  1. slot number, origin, call index, prior stub HRESULT (if any), and whether the guest's next API/HLE step or breakpoint changed.
  2. For slot 78: raw role of `rdx`, `r8d`, `r9`, stack slots 5..9; null/present and readability categories; whether `rdx` bytes parse as `D3D12_RESOURCE_DESC` with plausible documented fields (dimension 1..4, nonzero width, format/layout/alignment/sample values); `r8d` barrier-layout classification; clear/protected presence; `NumCastableFormats` plausibility and `pCastableFormats` readability; whether the `riid` candidate is a readable 16-byte GUID and its `iid_name` classification; whether the candidate `ppvResource` is null/aligned/points to writable committed memory (via read-only `ReadProcessMemory` classification, no write).
  3. For slot 79: whether `rdx` bytes parse as `D3D12_SAMPLER_DESC2` (plausible filter bits, address modes 1..5, max anisotropy 1..16, comparison 0..8, flags 0..3, 56-byte fields); whether `r8` decodes through `decode_cpu_handle` to a **live sampler heap** in the current device registry (heap id high word nonzero, low offset a multiple of 32, slot in range, heap type `SAMPLER`) — this is strong evidence for the public handle ABI; inspect trailing raw stack words only for candidate alternative signatures.
  4. For slot 15: type word value; whether it matches one of the four public heap types.
  5. Call cadence: number of slot 78/79 calls, whether repeated calls carry the same shape, and the observed guest boundary immediately after the call sequence.
- **Decision criteria (public vs Xbox console extension):**
  - **Branch A — public ABI confirmed on Xbox:** slot 78 arguments occupy the exact public register/stack positions and `pDesc` parses as a valid `D3D12_RESOURCE_DESC` with recognized `D3D12_BARRIER_LAYOUT`, optional pointers/out roles matching public semantics; slot 79 `pDesc` parses as valid `D3D12_SAMPLER_DESC2` and `r8` decodes to an existing sampler-heap CPU handle (or is an invalid/empty handle in an error-path probe). Confirm with a scratch-only public-contract trial: if the guest checks the HRESULT/out object or sampler write, implementing the documented public contract in scratch advances past the previous breakpoint or yields the expected next boundary without host/guest faults. `ID3D12Device11` QI alone is not proof (our synthetic device supports that IID on both origins); register/struct/handle evidence plus guest progression is the proof.
  - **Branch B — console extension signature differs:** the raw args do not fit the public layout (e.g., `rdx` is not a valid resource/sampler desc while other arguments form a different readable struct/shape, slot 78 return/out behavior contradicts public semantics even after a correct public scratch trial, or slot 79 `r8` is not a valid sampler-heap handle while another register/stack word is). Then do **not** reinterpret public structs or fake public behavior. Record the observed argument roles, pointed-to struct fields (classified), return behavior, and guest effect; implement dedicated Xbox-origin handlers with parameter lists matching the observed contract, plus matching safe validation/lifecycle and tests. If the observation is insufficient to establish a complete safe contract, fail closed with the existing safe refusal (`E_NOTIMPL` on slot 78; void no-op on slot 79) with trace and report the unresolved blocker rather than inventing a layout.

### 2.3 Origin-aware dispatch mechanism

Extend the existing `device_vtbl!` macro in `crates/nyxia-d3d12/src/device.rs` from two parameters to four:

```rust
device_vtbl!($slot48, $slot73, $slot78, $slot79)
```

- The field order and slot offsets remain unchanged: slot 78 at offset `78 * 8 = 624`, slot 79 at `79 * 8 = 632`; total vtable size remains 1152, alignment 8; no changes to the 64-slot discovery region.
- `DEVICE_VTBL` (Windows) always receives the exact public `dev_create_reserved_resource2` and `dev_create_sampler2` handlers.
- `XBOX_DEVICE_VTBL` receives `dev_create_reserved_resource2`/`dev_create_sampler2` when Branch A proves the public ABI, or dedicated observed `dev_xbox_create_reserved_resource2`/`dev_xbox_create_sampler2` handlers when Branch B applies.
- If Branch B's observed ABI differs in parameter count/width beyond the public typed signature, define a documented ABI-widened function-pointer type for that vtable field (raw Win64 word parameters covering the observed maximum, matching `extern "win64"`) and have thin per-origin wrappers of that common type: the Windows wrapper reinterprets the public layout and calls the public typed core; the Xbox wrapper implements the observed contract. Never cast between incompatible Rust function-pointer types. If Branch A applies, keep the exact public typed field signatures (`create_reserved_resource2` 9 args returning `HRESULT`; `create_sampler2` 3 args with `*const D3D12_SAMPLER_DESC2` and `D3D12_CPU_DESCRIPTOR_HANDLE` returning `()`).
- Dedicated Xbox handlers must also check the live-device registry and `dev.state.device_origin == DeviceOrigin::Xbox` after `from_raw`, returning the safe refusal if forged on a Windows-origin device (mirroring slot 48's handler).

## 3. Decision 1 — public slot 78 `CreateReservedResource2`

### 3.1 Vtable field/signature

In `device.rs`, change `ID3D12DeviceVtbl::create_reserved_resource2` to:

```rust
pub create_reserved_resource2: unsafe extern "win64" fn(
    *mut c_void,                  // this
    *const D3D12_RESOURCE_DESC,   // pDesc
    D3D12_BARRIER_LAYOUT,         // InitialLayout (u32)
    *const c_void,                // pOptimizedClearValue (opaque D3D12_CLEAR_VALUE*)
    *mut c_void,                  // pProtectedSession
    u32,                          // NumCastableFormats
    *const DXGI_FORMAT,           // pCastableFormats
    *const GUID,                  // riid
    *mut *mut c_void,             // ppvResource
) -> HRESULT,
```

Remove `dev_create_reserved_resource2` from the `device_stubs.rs` import list and delete its `hresult_notimpl_stub!` line in `device_stubs.rs`. Keep `D3D12_CLEAR_VALUE` as an opaque pointer (same convention as `dev_create_committed_resource` slot 27); never dereference it in the handler.

### 3.2 Validation order and exact behavior (`reserved_resource2_inner`)

Track a local trace record (all `Copy` scalars) and emit one bounded trace line from the outer wrapper after the inner returns. Exact order:

1. `trace_device_slot(78, "CreateReservedResource2", this)` (first-hit only; env-gated).
2. If `ppv_resource` is non-null and not `align_of::<*mut c_void>()`-aligned -> `E_INVALIDARG`; do not write.
3. If `ppv_resource` is non-null -> write `*ppv_resource = null` once. (Null is the public optional capability-probe path, see step 12.)
4. If `!is_active_device(this)` -> `E_INVALIDARG` (never dereference `this`). Then `let Some(dev) = ID3D12Device::from_raw(this) else { return E_INVALIDARG; }`. If a dedicated Xbox handler is selected, also require `dev.state.device_origin == DeviceOrigin::Xbox` -> else `E_INVALIDARG`.
5. If `p_desc.is_null()` -> `E_INVALIDARG`.
6. Copy the descriptor **once** with `std::ptr::read_unaligned(p_desc)` (56 bytes, tolerates misalignment; never re-read) and store it in trace.
7. Validate `InitialLayout` (step 3.3). Public buffer rule: only `D3D12_BARRIER_LAYOUT_UNDEFINED` is valid; texture rules map supported layouts. Store layout/trace; fail `E_INVALIDARG` for unknown values, `E_NOTIMPL` for documented-but-unsupported layouts.
8. `p_optimized_clear_value`: if the descriptor is a buffer and this pointer is non-null -> `E_INVALIDARG` (public docs). For textures, accept null or non-null without dereferencing (no storage/clear use in this slice). Record presence only.
9. `p_protected_session`: if non-null -> `E_NOTIMPL` without dereferencing (Gantry `HostGpu` has no protected-session capability; slot 52 currently returns `E_NOTIMPL`). Store presence only.
10. `NumCastableFormats` / `pCastableFormats`: if `num_castable_formats != 0`: if `p_castable_formats.is_null()` -> `E_INVALIDARG`; otherwise -> `E_NOTIMPL` without dereferencing the array (Gantry cannot express relaxed format casting; `D3D12_FEATURE_DATA_D3D12_OPTIONS12.relaxed_format_casting_supported` stays 0). If `num_castable_formats == 0`, ignore `p_castable_formats` even when non-null. Store count only.
11. Validate the descriptor shape and build Gantry descriptors via a refactored `d3d12_resource_desc_to_gantry_with_state(&rd, MemoryClass::Device, initial_state)` (existing `d3d12_resource_desc_to_gantry` remains a thin wrapper using `d3d12_state_to_gantry` so all existing callers are unchanged). Error from conversion/validation -> `E_INVALIDARG` (unsupported documented flags/layouts may return `E_NOTIMPL` as listed below).
12. If `ppv_resource.is_null()`: this is the documented capability probe. If all validation above passed and the selected backing path is available on this host (see step 14), return `S_FALSE` without creating an object or calling a host allocator. If the host cannot support the chosen backing path, return that path's error (`E_NOTIMPL`) instead of falsely returning `S_FALSE`. Record `probe=true`.
13. Read `riid` exactly once when non-null using `std::ptr::read_unaligned(riid)` into a local `Option<GUID>`; null `riid` follows the crate convention (raw resource pointer, `S_OK`). Store copied IID in trace.
14. Choose backing (section 3.4), create the Gantry handle, wrap with `new_reserved_resource`, then `return_com_interface(resource, riid_ptr, ppv_resource)`. `return_com_interface` zeroes/overwrites output through `QueryInterface`; on unsupported IID it drops the local resource (destroying the newly created host handle exactly once).

### 3.3 Descriptor/layout validation details

Add `D3D12_BARRIER_LAYOUT` constants (full public enum values from SDK lines 22120-22156) and a pure mapping helper in `types.rs`:

- `UNDEFINED` -> `ResourceState::Undefined`
- `COMMON` / `PRESENT` (both numeric 0) -> `ResourceState::Common`
- `GENERIC_READ` -> `ResourceState::ShaderResource` (nearest Gantry state; Gantry has no separate generic-read state)
- `RENDER_TARGET` -> `ResourceState::RenderTarget`
- `UNORDERED_ACCESS` -> `ResourceState::UnorderedAccess`
- `DEPTH_STENCIL_WRITE` -> `ResourceState::DepthStencilWrite`
- `DEPTH_STENCIL_READ` -> `ResourceState::DepthStencilRead`
- `SHADER_RESOURCE` -> `ResourceState::ShaderResource`
- `COPY_SOURCE` -> `ResourceState::CopySource`
- `COPY_DEST` -> `ResourceState::CopyDest`
- All other documented enum values (`RESOLVE_SOURCE`, `RESOLVE_DEST`, `SHADING_RATE_SOURCE`, video/queue-specific values 9..=30) -> recognized but unsupported (`E_NOTIMPL`); any other numeric value -> unknown (`E_INVALIDARG`).

Buffer path: require `rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER`, `rd.width > 0`, `rd.height == 1`, `rd.depth_or_array_size == 1`, `rd.mip_levels == 1`, `rd.format == DXGI_FORMAT_UNKNOWN`, `rd.sample_desc.count == 1`, `rd.sample_desc.quality == 0`, `rd.layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR`, `rd.alignment == 0 || rd.alignment == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`, and `InitialLayout == D3D12_BARRIER_LAYOUT_UNDEFINED`. Pass `ResourceState::Common` to Gantry for the buffer (Gantry buffers have no texture layout; `Common` is accepted by hosts).

Texture path (Textures 1D/2D/3D): require `rd.width > 0 && rd.width <= u32::MAX as u64`, `rd.height > 0`, `rd.depth_or_array_size > 0`; TEXTURE1D requires `rd.height == 1`; `dxgi_to_format(rd.format).is_some()` (Gantry format table; publishable formats only); `rd.layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE` (public reserved-resource requirement; documented in `D3D12_TEXTURE_LAYOUT`/tiled-resource docs); `rd.alignment == 0 || rd.alignment == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`; and the mapped `InitialLayout` state from the table above. `MipLevels == 0` is accepted by the existing conversion as `max(1)` (same as the committed-resource path; document that no automatic full-mip calculation is performed); sample count/quality and format/usage compatibility are left to the host create call as in the existing resource path.

Flags: recognize all public `D3D12_RESOURCE_FLAGS` bits. Accept `NONE`, `ALLOW_RENDER_TARGET`, `ALLOW_DEPTH_STENCIL`, `ALLOW_UNORDERED_ACCESS`, `DENY_SHADER_RESOURCE` through the existing conversion; documented flags outside Gantry's model (`ALLOW_CROSS_ADAPTER`, `ALLOW_SIMULTANEOUS_ACCESS`, video reference-only, ray-tracing acceleration structure) return `E_NOTIMPL` (do not silently drop); unknown bits outside the public mask return `E_INVALIDARG`.

If live observation shows the guest uses a documented-valid descriptor field combination not covered above, adjust only from recorded evidence and document it in the observed ABI table; never weaken pointer/out/leak checks.

### 3.4 Backing: real sparse when available, honest refusal otherwise, optional observed dense fallback

- **If `dev.state.host.features().sparse_resources` is true:** use the existing public Gantry reserved methods:
  - Buffer: `host.create_reserved_buffer(&buf_desc)`; on success read `host.buffer_address(id).unwrap_or(0)` and call `dev.state.buffer_addrs.insert(addr, rd.width, id)` exactly like committed/placed buffers; handle is `ResourceHandle::Buffer(id)`.
  - Texture: `host.create_reserved_texture(&tex_desc)`; handle is `ResourceHandle::Texture { id, format }`.
  - Map host errors with `map_host_error`: `OutOfMemory -> E_OUTOFMEMORY`, `Unsupported(_) -> E_NOTIMPL`, `InvalidArgument(_) | OutOfRange -> E_INVALIDARG`, others -> `E_FAIL`. No object is created on error.
- **If `sparse_resources` is false (pinned MockHost and VkHost today):** the default honest public behavior is `E_NOTIMPL` (reserved/tiled resources cannot be provided; `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS).tiled_resources_tier` remains `0`). Do not call `create_reserved_*` when the host reports false.
- **Live-evidence exception (dense compatibility fallback):** only if the live scratch probe proves the guest requires `CreateReservedResource2` to return a real object/HRESULT rather than tolerating `E_NOTIMPL`, implement a **documented, explicitly non-sparse** dense fallback for Gantry-compatible descriptors: call ordinary `host.create_buffer(&buf_desc)` / `host.create_texture(&tex_desc)` with `MemoryClass::Device`, register the buffer address as above, and create the COM object with `new_reserved_resource`. The trace's `backing` field must say `dense-fallback`; code/docs must state it allocates dense device memory, does not reserve virtual pages, does not support tile mapping (`UpdateTileMappings`/`GetResourceTiling` remain unimplemented), and does not make `sparse_resources`/tiled tier advertise true. Never use dense fallback when the guest expects actual sparse mapping/tiling semantics; in that case return `E_NOTIMPL` and report the blocker. Record the selected policy in the plan addendum after the live observation.
- **Feature reporting:** in `dev_check_feature_support`’s `D3D12_FEATURE_D3D12_OPTIONS` arm, change `tiled_resources_tier` from literal `0` to `u32::from(dev.state.host.features().sparse_resources)` (tier 1 only when the host actually advertises sparse resources; dense fallback and MockHost/VkHost still report 0). All other feature fields/arms stay unchanged.
- **Lifecycle/resource semantics:** create via `new_reserved_resource` (section 6.1), which sets `reserved=true`; `ID3D12Resource::GetDesc` returns the exact copied descriptor; `GetGPUVirtualAddress` returns the buffer address (0 for texture); `GetHeapProperties` returns `E_INVALIDARG` without writing outputs (public docs for reserved resources); QI supports `ID3D12Resource`, `ID3D12Object`, `ID3D12DeviceChild`, `ID3D12Pageable`, `IID_IUnknown`; final `Release` destroys the host buffer/texture once; unsupported `riid`/host errors leak nothing.

## 4. Decision 2 — public slot 79 `CreateSampler2`

### 4.1 Vtable field/signature

In `device.rs`:

```rust
pub create_sampler2: unsafe extern "win64" fn(
    *mut c_void,
    *const D3D12_SAMPLER_DESC2,
    D3D12_CPU_DESCRIPTOR_HANDLE,
),
```

Remove the old `dev_create_sampler2` definition from `device_stubs.rs`; keep the macro wiring via extended `device_vtbl!`.

### 4.2 `D3D12_SAMPLER_DESC2` type and conversion additions (`types.rs`)

Add documented public types:
- `D3D12_SAMPLER_FLAGS = u32` with `NONE = 0`, `UINT_BORDER_COLOR = 0x1`, `NON_NORMALIZED_COORDINATES = 0x2`.
- `D3D12_SAMPLER_BORDER_COLOR` (`#[repr(C)]` union: `float_border_color: [f32; 4]`, `uint_border_color: [u32; 4]`; same bytes; add bit-preserving accessors, `Clone, Copy`).
- `D3D12_SAMPLER_DESC2` (`#[repr(C)]`, fields in exact table order, `Clone, Copy`; manual `Default` using the same linear/wrap/aniso=1/always/border zero/min=0/max=`f32::MAX`/flags=0 defaults as `D3D12_SAMPLER_DESC::default()`). Do **not** add an `ExtraLODBias` field; it does not exist in SDK 10.0.26100.0. `size_of == 56`, `align_of == 4`.
- `pub fn d3d12_sampler_desc2_to_gantry(desc: &D3D12_SAMPLER_DESC2) -> Option<SamplerDescEx>` (documented; `None` for unrepresentable/invalid inputs):
  - Require `flags == D3D12_SAMPLER_FLAG_NONE` (both `UINT_BORDER_COLOR` and `NON_NORMALIZED_COORDINATES`, and unknown bits, are unrepresentable in Gantry `SamplerDesc`/`SamplerDescEx`; return `None` rather than silently misinterpreting integer/unnormalized samplers).
  - Parse `D3D12_FILTER`: reject bits outside `0x1FF`; decode reduction bits `(filter >> 7) & 3` (`0` weighted average/standard, `1` comparison, `2` min, `3` max), min/mag/mip type bits `(filter >> 4) & 3`, `(filter >> 2) & 3`, `filter & 3` (only `0` point / `1` linear valid). If anisotropic bit `0x40` is set, require all three type bits linear (anisotropic encodings); map to `Filter::{Nearest, Linear}`. For reduction `1`, require `ComparisonFunc` in `1..=8` and map with `d3d12_compare_op`; for `0/2/3`, ignore `ComparisonFunc`. Map reduction `0/1` -> `SamplerReduction::WeightedAverage`, `2` -> `Min`, `3` -> `Max`.
  - Address modes: require each of U/V/W in `1..=5` and map explicitly (2 Mirror, 3 Clamp, 4 Border, 5 MirrorOnce, 1/default invalid rejected—do not use the permissive legacy `d3d12_address_mode` fallback for validation).
  - Require `MaxAnisotropy` in `1..=16`; require finite `MipLODBias`, `MinLOD`, `MaxLOD` with `MinLOD <= MaxLOD`.
  - Border color: require finite components; map built-ins via `SamplerBorder::custom_float(floats).canonical()` (so exact transparent black/opaque black/opaque white become built-in variants; other finite floats become `SamplerBorder::CustomFloat` preserving bits; `-0.0` canonicalizes as Gantry does).
  - Return the constructed `SamplerDescEx` with all fields (separate min/mag/mip filters, reduction, address modes, bias, anisotropy, compare, min/max LOD, border). Existing `d3d12_sampler_to_gantry` remains unchanged for slot 22.

### 4.3 Validation order and behavior (`sampler2_inner`)

1. `trace_device_slot(79, "CreateSampler2", this)` (first-hit only).
2. If `!is_active_device(this)` -> trace status `skipped-invalid-device`, return (void; no dereference). If a dedicated Xbox handler is selected, require `DeviceOrigin::Xbox` after `from_raw`; else skip.
3. Validate `dest_descriptor` **before** reading `p_desc` (this also keeps the existing invalid-sentinel test safe):
   - decode raw handle via `decode_cpu_handle(dest)` (no memory dereference);
   - require the low offset `(dest.ptr as u32) % DESCRIPTOR_HANDLE_INCREMENT as u32 == 0` (reject misaligned/truncating handles rather than silently flooring to a slot);
   - require `heap_id` resolves in `dev.state.descriptors.get(heap_id)`;
   - require `heap.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER`;
   - require `slot < heap.desc.num_descriptors` and `heap.slots` currently has that index;
   - require `heap.host_heap.is_some()`.
   Any failure -> trace `skipped-invalid-handle`, return without touching heap slots or host.
4. If `p_desc.is_null()` -> trace `skipped-null-desc`, return.
5. Copy `*p_desc` once with `std::ptr::read_unaligned` into a local `D3D12_SAMPLER_DESC2` (56 bytes; misaligned guest pointer tolerated; never re-read). Store in trace.
6. Convert via `d3d12_sampler_desc2_to_gantry(&d)`; if `None`, trace `skipped-unsupported-desc` (with copied descriptor summary) and return without touching heap.
7. Select Gantry descriptor:
   - if `ex.to_legacy()` is `Some(legacy)` -> `Descriptor::Sampler(legacy)` (works on both MockHost and VkHost, and preserves `Descriptor::Sampler` compatibility for ordinary samplers);
   - else require `host.features().extended_samplers`; if `ex.reduction != SamplerReduction::WeightedAverage` require `host.features().sampler_reduction`; if `ex.border.canonical()` is `SamplerBorder::CustomFloat(_)` require `host.features().sampler_custom_border_colors`; otherwise trace `skipped-unsupported-feature` and return; if allowed -> `Descriptor::SamplerEx(ex)`.
8. Call `host.write_descriptors(host_heap, slot, &[descriptor])` on the host handle. On `Ok`: call `host.descriptors_written(DescriptorRange::new(host_heap, slot, 1))`, then lock `heap.slots` poison-tolerantly and set `*slots[slot] = CpuDescriptorSlot::Shader(descriptor)`. On `Err(error)`: trace `skipped-invalid` (`InvalidArgument`), `skipped-unsupported` (`Unsupported`), `skipped-out-of-range`, or `skipped-host-error`; **do not** call `descriptors_written` and **do not** update the local slot (so a rejected descriptor does not overwrite the previous descriptor in either mirror or host set). Never panic across the boundary; use poison recovery and no unchecked indexing.
9. Trace one line with `this`, descriptor summary, destination handle value, and status (`written` or the skip status). This is a void API: invalid arguments/host rejection are safe no-ops, not panics; no output to zero.

Do not alter existing slot 22 `CreateSampler` behavior or existing `write_shader_descriptor` call sites; add a dedicated checked sampler write path in `device.rs`.

## 5. Decision 3 — slot 15 `GetDescriptorHandleIncrementSize`

- Public Learn/SDK docs only specify that the method returns the increment size (including padding) for the requested `D3D12_DESCRIPTOR_HEAP_TYPE`; the numeric value is implementation/device specific. Our CPU/GPU handles are synthesized by `heap.rs` with a single uniform stride `DESCRIPTOR_HANDLE_INCREMENT = 32` (`encode_cpu_handle`, `encode_gpu_handle`, `decode_cpu_handle`, `decode_gpu_handle`). Returning any different per-type value would break guest handle arithmetic and decoding.
- **Decision:** keep `dev_get_descriptor_handle_increment_size` returning `DESCRIPTOR_HANDLE_INCREMENT as u32` (`32`) for every `D3D12_DESCRIPTOR_HEAP_TYPE`, including the four valid types (`0..=3`); preserve existing first-hit trace and invalid-type behavior (no new branch). `TILED`/vendor variation is not modeled because handles are self-encoded, not native pointers. Document this in code/test comments.
- Add `D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES = 4` in `types.rs` only for test/reference documentation; no `heap.rs` edit.
- New tests assert all four valid types return 32 on both origins, and that the returned value makes CPU/GPU handle offsets/decode land on the intended slots for sampler/CBV/SRV/UAV/RTV heaps.

## 6. Resource, types, trace, and stub edits

### 6.1 `crates/nyxia-d3d12/src/resource.rs` (minimal mandatory fields only)

- Add `pub reserved: bool` to `ResourceInner` (documented).
- Refactor construction through a private `new_resource_inner(..., reserved: bool)`; keep `pub fn new_resource(...)` signature and all existing callers unchanged (false). Add `pub fn new_reserved_resource(...)` with the same parameter list setting `reserved: true` (documented; used by slot 78).
- In `resource_get_heap_properties`: if `obj.state.inner.reserved` -> return `E_INVALIDARG` before writing either output pointer (public docs: `GetHeapProperties` only works on placed/committed resources; reserved returns `E_INVALIDARG`). Existing placed/committed behavior and tests unchanged.

### 6.2 `crates/nyxia-d3d12/src/types.rs` additions (all documented)

- `D3D12_BARRIER_LAYOUT` type + full public enum constants from SDK lines 22120-22156, with `UNDEFINED = 0xffff_ffff`, `COMMON = 0`, `PRESENT = 0`, sequential values through `VIDEO_QUEUE_COMMON = 30`.
- `D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE = 2`, `D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE = 3`.
- `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER = 0x10`, `D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS = 0x20`, `D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY = 0x40`, `D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY = 0x80`, `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE = 0x100`.
- `D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES = 4`.
- `D3D12_SAMPLER_FLAGS`, `D3D12_SAMPLER_BORDER_COLOR`, `D3D12_SAMPLER_DESC2`, and `d3d12_sampler_desc2_to_gantry` as in section 4.2 (no `ExtraLODBias`).
- `pub const fn d3d12_barrier_layout_to_gantry(layout: D3D12_BARRIER_LAYOUT) -> Option<ResourceState>` (section 3.3 mapping; unsupported documented/unknown return `None`; handler separately classifies documented-unsupported vs unknown for `E_NOTIMPL`/`E_INVALIDARG`).
- No changes to existing `D3D12_RESOURCE_DESC`, `D3D12_SAMPLER_DESC`, `D3D12_RESOURCE_STATES`, or existing conversion behavior.

### 6.3 `crates/nyxia-d3d12/src/trace.rs`

Add env-gated, capped (`static EMITTED: AtomicU32`, cap 64 lines per slot per process) trace functions and pure formatters:
- `format_create_reserved_resource2_trace(this, desc: Option<D3D12_RESOURCE_DESC>, layout: D3D12_BARRIER_LAYOUT, clear_present: bool, protected_present: bool, num_castable_formats: u32, riid: Option<GUID>, capability_probe: bool, backing: &'static str, hr: HRESULT) -> String`
  - one line starting `[nyxia-d3d12] CreateReservedResource2(this=..., desc=..., layout=..., clear=..., protected=..., castableFormats=..., riid=..., probe=..., backing=...) -> hr=...`
  - `desc`: `none` or summary of dimension/width/height/depthOrArray/mips/format/layout/flags; `clear`/`protected`: `present`/`null`; `riid`: existing `format_iid` + little-endian bytes or `null`; `backing`: `sparse` / `dense-fallback` / `none`; HR via `format_hr` (covers `S_OK`, `S_FALSE`, `E_NOTIMPL`, `E_INVALIDARG`, `E_OUTOFMEMORY`, `E_NOINTERFACE`, `E_FAIL`).
  - `trace_create_reserved_resource2(...)`: first check `if !d3d12_trace_enabled() { return; }`; then cap; format only when enabled. `this` and pointers are opaque; accept only copied values.
- `format_create_sampler2_trace(this, desc: Option<D3D12_SAMPLER_DESC2>, dest: D3D12_CPU_DESCRIPTOR_HANDLE, status: &'static str) -> String`
  - one line `[nyxia-d3d12] CreateSampler2(this=..., desc=..., dest=..., status=...)`
  - `desc`: `none` or summary `{filter=..., u=..., v=..., w=..., biasBits=..., maxAniso=..., compare=..., borderBits=[...], minLodBits=..., maxLodBits=..., flags=...}` (format float fields as bit patterns for deterministic synthetic tests); `dest`: `{:#x}`; `status`: bounded static strings (`written`, `skipped-invalid-device`, `skipped-invalid-handle`, `skipped-null-desc`, `skipped-unsupported-desc`, `skipped-unsupported-feature`, `skipped-invalid`, `skipped-unsupported`, `skipped-out-of-range`, `skipped-host-error`).
  - `trace_create_sampler2(...)`: disabled check before formatting/atomics; 64 cap; emits formatted line.
- Add unit tests in `trace.rs` `mod tests` with fully synthetic values (synthetic pointer constants like existing tests; no live values): exact formatter strings for populated/missing desc, null/known/unknown riid, probe true/false, backing values, all status categories, `format_hr` cases; test disabled path calls are safe/no panic.
- Keep existing slot-15 trace and all existing trace APIs unchanged. `iid_name` already covers all needed IIDs; no `com.rs` change.

### 6.4 `crates/nyxia-d3d12/src/device_stubs.rs`

Delete only `hresult_notimpl_stub!(dev_create_reserved_resource2, 78, "CreateReservedResource2");` and the no-op `dev_create_sampler2` function. Leave every other stub (including slots 74-77, 80..143) untouched; optionally update the module header from "stubs" wording only if needed.

## 7. Synthetic clean-room tests (`crates/nyxia-d3d12/tests/device_78_79_tests.rs`)

All tests use synthetic descriptors/GUIDs/handles, `MockHost`, and test-only wrappers mirroring `open_existing_heap_tests.rs`'s forwarding pattern; no live data, no raw addresses. No pairwise-distinct function-pointer assertions (ICF-safe).

### 7.1 Test hosts

- `ResourceTestHost` wrapping `MockHost`: configurable `Features` copy (`sparse_resources`, `max_buffer_bytes`, etc.); records every `create_buffer`, `create_reserved_buffer`, `create_texture`, `create_reserved_texture`, `destroy_buffer`, `destroy_texture` call (ids, descriptors, memory class) and `buffer_address`; configurable injected `GpuError` per create method to prove mapping; forwards all other `HostGpu` methods one-line to `MockHost`. Mints synthetic ids/addresses for reserved/fallback calls without GPU activity.
- `SamplerTestHost` wrapping `MockHost`: configurable sampler feature flags (`extended_samplers`, `sampler_reduction`, `sampler_custom_border_colors`), records `write_descriptors` calls (heap/first/descriptor values) and `descriptors_written` ranges, and rejects `SamplerEx` per capability flags like VkHost's named unsupported rules; forwards other methods to `MockHost` (so descriptor heap creation/CPU handles still work).
- Device creation helpers:
  - Windows: `create_device(host)` or `win64_d3d12_create_device` with entered `D3D12RuntimeContext`.
  - Xbox: `win64_d3d12_xbox_create_device` with GUID bytes for `IID_ID3D12DEVICE11`.
  - Release all COM objects with `Release` and assert final refcounts/host destroy balance.

### 7.2 Planned test cases

1. **`sampler_desc2_layout_flags_and_conversion`**:
   - `size_of::<D3D12_SAMPLER_DESC2>() == 56`, `align_of == 4`; `offset_of!` for every field: `filter 0`, `address_u 4`, `address_v 8`, `address_w 12`, `mip_lod_bias 16`, `max_anisotropy 20`, `comparison_func 24`, `border_color 28`, `min_lod 44`, `max_lod 48`, `flags 52`; border union 16 bytes. No `ExtraLODBias` field exists.
   - Numeric parity for all new constants (`D3D12_SAMPLER_FLAG_*`, `D3D12_BARRIER_LAYOUT_*` key/alias values, texture layout values, resource flags, `D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES`).
   - `d3d12_sampler_desc2_to_gantry`: standard linear 0x15 / wrap 1 / bias -0.5 / aniso 4 / comparison always / transparent border / min 0 / max 8 / flags 0 -> fields match legacy conversion (`to_legacy()` equals `d3d12_sampler_to_gantry` of equivalent `D3D12_SAMPLER_DESC`); comparison filter 0x80 + comparison func 4 -> `compare == Some(LessEqual)`; min/max reduction filters 0x100/0x1d5 -> `SamplerReduction::Min/Max`; separate min/mag filter 0x05 -> min Nearest/mag Linear/mip Linear; address modes 1..5 map accurately; built-in opaque white/black colors canonicalize; custom finite float preserves bits and `to_legacy()` returns None; flags UINT_BORDER_COLOR / NON_NORMALIZED_COORDINATES / unknown -> None; invalid address mode 0/6, invalid filter type bits, anisotropic with non-linear bits, max anisotropy 0/17, NaN/Inf components, `min_lod > max_lod`, comparison func 0 with comparison filter -> None.
   - `d3d12_barrier_layout_to_gantry`: exact mappings for supported layouts; RESOLVE/queue/video layouts and unknown return None; `D3D12_BARRIER_LAYOUT_PRESENT == COMMON == 0` behavior.

2. **`create_reserved_resource2_public_sparse_success_and_lifecycle`** (both origins in Branch A; Windows always public):
   - Sparse-capable `ResourceTestHost`; buffer desc (nonzero width, `D3D12_RESOURCE_DESC::buffer`, align 0, row-major), layout `UNDEFINED`, null clear/protected, castable 0, null pCastable, `IID_ID3D12RESOURCE`, prefilled output sentinel.
   - Call slot via typed `(*dvt).create_reserved_resource2` and one raw `*vtbl.add(78)` transmuted 9-arg typed call. Assert `S_OK`, real non-null pointer, `host` recorded `create_reserved_buffer` (not ordinary `create_buffer`) with expected `BufferDesc` (size, Device memory, usage/state), `GetDesc` exact, nonzero GPU VA, `GetHeapProperties` returns `E_INVALIDARG` with guarded outputs unchanged, QI `ID3D12Resource`/`IUnknown`/`ID3D12Object`/`ID3D12DeviceChild`/`ID3D12Pageable` -> same pointer/refcount +1 then release, unsupported IID -> `E_NOINTERFACE`/null/refcount unchanged, final release -> 0 and `destroy_buffer` recorded exactly once.
   - Texture desc (`texture_2d`, `D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE`, `ALLOW_RENDER_TARGET`, layout `COMMON`/`RENDER_TARGET` mapped): `create_reserved_texture` recorded with expected `TextureDesc`/initial state; `GetDesc` exact; QI; release destroys once.
   - Check `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS)` with sparse host reports `tiled_resources_tier == 1`; MockHost/sparse-false still reports 0.

3. **`create_reserved_resource2_validation_errors_and_output_contract`** (Windows + Xbox/public branch):
   - non-null misaligned `ppv_resource` -> `E_INVALIDARG`, guard bytes unchanged; null this with sentinel pDesc/pSession -> `E_INVALIDARG` no deref; null pDesc with valid out -> `E_INVALIDARG` output zeroed; null pDesc with null ppv -> `E_INVALIDARG` (not S_FALSE).
   - null `ppv_resource` capability probe with valid desc/args on sparse-capable host -> `S_FALSE`, no host create called; invalid desc -> `E_INVALIDARG`; on non-sparse host without dense fallback accepted -> `E_NOTIMPL` (or dense path if chosen).
   - buffer with non-null clear pointer -> `E_INVALIDARG`; buffer with non-UNDEFINED layout -> `E_INVALIDARG`; texture wrong layout, zero width/height, oversized width, unsupported format, invalid dimension, unsupported documented flags -> `E_INVALIDARG`/`E_NOTIMPL` as specified; unknown flags bits -> `E_INVALIDARG`; unknown barrier layout -> `E_INVALIDARG`; unsupported documented layout -> `E_NOTIMPL`.
   - non-null protected session -> `E_NOTIMPL` without deref; `NumCastableFormats > 0` + null ptr -> `E_INVALIDARG`; `> 0` + sentinel non-null ptr -> `E_NOTIMPL` without deref; huge count + sentinel pointer safe; count 0 ignores non-null pointer.
   - misaligned `pDesc` pointer (guarded byte buffer +1) and misaligned `riid` pointer -> safe `read_unaligned`, success and round-trip; unaligned/guarded `ppv` rejected.
   - null `riid` -> `S_OK` raw resource pointer, usable/released; unsupported `riid` (bogus GUID, `IID_ID3D12HEAP`) -> `E_NOINTERFACE`, output null, created host resource destroyed once (no leak); QI/Release counts.
   - non-sparse host (`MockHost` / `ResourceTestHost` with sparse false) default -> `E_NOTIMPL`, output null, no create/destroy calls; if dense fallback selected by live evidence, separate test asserts `create_buffer`/`create_texture` called, `backing` trace `dense-fallback`, `GetHeapProperties` E_INVALIDARG, release destroys once, and feature tier stays 0.
   - host create error mapping: `OutOfMemory -> E_OUTOFMEMORY`, `Unsupported -> E_NOTIMPL`, `InvalidArgument -> E_INVALIDARG`, `DeviceLost -> E_FAIL`; output null and no object/destroy imbalance.

4. **`create_sampler2_public_success_descriptor_write_and_origins`** (Windows + Xbox/public branch):
   - Create sampler descriptor heap (e.g., 4 descriptors, `D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE`); get CPU start handle; slot 1 handle = `start.ptr + 32`; prefill slot 0/1 via CreateSampler or inspect empty, then call slot 79 on both origins (typed and raw slot 79) with valid synthetic `D3D12_SAMPLER_DESC2` (linear/wrap/etc., flags NONE).
   - Assert local `HeapEntry.slots[1] == CpuDescriptorSlot::Shader(Descriptor::Sampler(expected))`, slot 0 unchanged/empty, host recorded `write_descriptors(host_heap, 1, [Descriptor::Sampler(expected)])`, `descriptors_written(DescriptorRange(new(host_heap, 1, 1)))` called once, `MockHost::descriptor_flushes` increments; compare/invalid comparison/border/mip fields verified.
   - Extended path with `SamplerTestHost`: separate min/mag filter, Min/Max reduction, and custom finite border color write `Descriptor::SamplerEx(expected)` when host advertises corresponding features, and skip (no write/no flush/slot unchanged) when host lacks `extended_samplers`/`sampler_reduction`/`sampler_custom_border_colors`.

5. **`create_sampler2_validation_void_safety`** (both origins):
   - null this, fabricated inactive this (never dereferenced) -> no write/no panic; wrong-origin forged call if dedicated console handler exists.
   - null dest or invalid heap id/out-of-range slot/misaligned offset in dest -> no write/no host call/slot unchanged; wrong heap type (CBV_SRV_UAV/RTV/DSV heap handle) -> no write/no flush; heap destroyed / stale handle? optional: release heap then call with old handle -> registry missing, no write/no crash.
   - null `pDesc` with valid handle -> no-op; sentinel unreadable/opaque pDesc pointer with invalid handle -> handle rejected before deref, no crash; misaligned pDesc pointer (guarded bytes +1) -> `read_unaligned` succeeds and writes.
   - flags UINT_BORDER_COLOR (1), NON_NORMALIZED_COORDINATES (2), unknown (4) -> no write/no flush/slot unchanged regardless host features; invalid filter/address/aniso/LOD/border -> no write/no panic; host `write_descriptors` injected error -> no descriptors_written/local update; subsequent valid call succeeds.
   - Trace disabled path does not panic; trace status strings observable via pure formatter tests.

6. **`slot15_returns_uniform_32_for_handle_encoding`**:
   - Windows and Xbox devices; all four `D3D12_DESCRIPTOR_HEAP_TYPE_*` plus `NUM_TYPES`/`u32::MAX` return 32 (preserved behavior); create descriptor heap, compute CPU/GPU handle slot offsets using returned increment and assert `decode_cpu_handle`/`decode_gpu_handle` land on intended `(heap_id, slot)` and view/sampler writes via those handles behave correctly.

7. **`trace_formatters_new_slots_synthetic`**:
   - Integration-level assertions (plus `trace.rs` unit tests) for `format_create_reserved_resource2_trace` populated/missing/probe/error/backing cases and `format_create_sampler2_trace` populated/none/status cases using only synthetic constants; assert no panic with tracing disabled.

8. **Existing tests**:
   - Minimal documented edit in `crates/nyxia-d3d12/tests/xbox_device_tests.rs`: remove `78` from `notimpl_slots` in `device_vtable_raw_slot_dispatch` and assert `!notimpl_slots.contains(&78)`/`!notimpl_slots.contains(&79)`; update the slot-79 sentinel comment from “void no-op” to “invalid-argument safe void call” if helpful (the invalid handle is rejected before descriptor read, so the existing sentinel calls remain safe). Do not change layout/offset assertions or other tests.
   - Existing `mock_bridge_tests.rs` (slot-15 == 32, tiled tier 0 on MockHost), `open_existing_heap_tests.rs` (placed resource `GetHeapProperties` S_OK/flags), `shader_cache_tests.rs`, `queue_vtable_tests.rs`, and #136 tests remain untouched/pass.

## 8. Observed ABI table (to be completed privately then summarized privacy-safely in the plan addendum)

The Planner has not observed live arguments and does not guess a console layout. The author must append the completed privacy-safe table to this file after instrumentation, replacing `PENDING` with classifications only (no raw addresses/register dumps/log contents).

| Slot | Windows-origin declared ABI (`um/d3d12.h`) | Xbox-origin observed ABI (privacy-safe classifications) | Evidence / selected handler |
|---|---|---|---|
| 78 | `rcx=this`, `rdx=pDesc (D3D12_RESOURCE_DESC*)`, `r8d=InitialLayout`, `r9=pOptimizedClearValue`, stack `[+0x28]=pProtectedSession`, `[+0x30]=NumCastableFormats`, `[+0x38]=pCastableFormats`, `[+0x40]=riid`, `[+0x48]=ppvResource`; returns `HRESULT` | Not public `CreateReservedResource2`: `rdx` null (no readable `D3D12_RESOURCE_DESC`), `r8d` not a documented barrier layout (plausible nonzero frame period), `r9d` small frame-latency count, stack flags word zero with opaque output pointer null. Fits public GDK sample `SetFrameIntervalX(pOutput, PeriodMicroseconds, MaxFrameLatency, Flags) -> HRESULT` | **Branch B** (register/struct/out evidence contradicts public contract; scratch public-contract trial not applicable because guest passes no descriptor/output). Selected handler: dedicated Xbox `dev_xbox_set_frame_interval_x` (origin-checked; records interval/latency; never dereferences opaque output pointer; returns `HRESULT`). Public Windows handler: `dev_create_reserved_resource2` (widened wrapper -> typed core per §3) |
| 79 | `rcx=this`, `rdx=pDesc (D3D12_SAMPLER_DESC2*, 56 bytes)`, `r8=DestDescriptor (8-byte handle value)`; returns `void` | Not public `CreateSampler2`: `rdx` is a small event/enum word (not a readable 56-byte `D3D12_SAMPLER_DESC2`), `r8` is not a decoded live sampler-heap CPU handle (zero/delay word), `r9` null opaque handle, stack flags zero; two calls observed when slot 78 scratch trial returned `S_OK`. Fits public GDK sample `ScheduleFrameEventX(Event, DelayMicroseconds, hEvent, Flags) -> HRESULT` | **Branch B** (descriptor/handle evidence contradicts public contract). Selected handler: dedicated Xbox `dev_xbox_schedule_frame_event_x` (origin-checked; counts accepted schedule calls; opaque handle never dereferenced; returns `HRESULT`). Public Windows handler: `dev_create_sampler2` (widened wrapper -> typed core per §4) |
| 15 | `rcx=this`, `edx=D3D12_DESCRIPTOR_HEAP_TYPE`; returns `u32` (`32` per crate handle encoding) | Observed type word classified as a valid public heap type (`0..=3`), returned `32` | Keep uniform `32` for all heap types; trace/behavior unchanged |

Also append: chosen `CreateReservedResource2` backing policy (`sparse` when host reports it; `E_NOTIMPL` when false; `dense-fallback` only if live evidence requires and policy documented), and observed guest progression (previous breakpoint or next boundary).

Author addendum (completed privacy-safely from scratch-only live observation; raw logs stayed outside the repository and temporary probe code was fully removed before commit):

- **Selected branch:** **Branch B** for Xbox-origin slots 78 and 79. Live register/struct/handle observation showed the Xbox-origin guest does not call public `ID3D12Device10::CreateReservedResource2` or `ID3D12Device11::CreateSampler2` at these slots: slot 78 has a null descriptor pointer and no readable `D3D12_RESOURCE_DESC`/barrier-layout shape, while its argument roles align with the public GDK frame-pacing methods `SetFrameIntervalX(pOutput, PeriodMicroseconds, MaxFrameLatency, Flags) -> HRESULT` (documented in public Microsoft Learn Xbox GDK samples); slot 79 has no readable `D3D12_SAMPLER_DESC2` and its destination register is not a decodable live sampler-heap handle, while its argument roles align with `ScheduleFrameEventX(Event, DelayMicroseconds, hEvent, Flags) -> HRESULT`. The Xbox handlers implement those observed console contracts with live-device and `DeviceOrigin::Xbox` checks (forged Windows-origin calls return `E_INVALIDARG`); Windows-origin devices keep the complete public slot 78/79 handlers per §3/§4.
- **ABI-widening deviation (§2.3 Branch B):** `ID3D12DeviceVtbl` slot 78 uses `ID3D12DeviceSlot78Fn` (9 raw Win64 word parameters including `this`, returning `HRESULT`) and slot 79 uses `ID3D12DeviceSlot79Fn` (5 raw Win64 word parameters including `this`, returning `HRESULT` so the console `HRESULT` is carried while the public Windows `void` core ignores it). Windows wrappers reinterpret the public register/stack positions and call the typed public cores; Xbox handlers implement the observed console contracts and never cast between incompatible function-pointer types. The `device_vtbl!` macro takes four explicit handler parameters; `DEVICE_VTBL` wires `dev_create_reserved_resource2` / `dev_create_sampler2`, `XBOX_DEVICE_VTBL` wires `dev_xbox_set_frame_interval_x` / `dev_xbox_schedule_frame_event_x` (accurate observed names instead of the placeholder console names in §2.3). Public typed validation order, backing, and lifecycle in §3/§4 are otherwise unchanged.
- **Backing policy:** public `CreateReservedResource2` uses Gantry `create_reserved_buffer` / `create_reserved_texture` only when `host.features().sparse_resources` is true; otherwise it returns honest `E_NOTIMPL` with no allocation. The §3.4 dense compatibility fallback was **not** adopted because live evidence shows the Xbox guest routes slots 78/79 to console frame-pacing methods rather than public `CreateReservedResource2`; no host is told `sparse_resources` or tiled tier when it lacks sparse support (`tiled_resources_tier` now mirrors `sparse_resources`). Opaque `pOutput`/`hEvent` pointers and all optional pointer args are never dereferenced; replaying/recording frame-pacing state remains host-independent (no presenter/vblank exists in this slice).
- **Observed guest progression (privacy-safe):** with the baseline slot 78 `E_NOTIMPL` stub and slot 79 no-op, the Xbox-origin guest called slot 78 once, slot 79 once, slot 15 once (type word valid public heap type, returned `32`), one `XMemVirtualAlloc`, then hit its guest `BREAKPOINT` (`0x80000003`) with zero host/external VEH faults and zero guest `ACCESS_VIOLATION`. In the scratch public-contract trial returning `S_OK` from Xbox slots 78/79, the guest called slot 78 once, slot 79 twice (one extra schedule event), slot 15 once, one `XMemVirtualAlloc`, and hit the same guest `BREAKPOINT` with zero faults. Command-list discovery slots 131/132 are also called once each earlier in the same trace and remain `E_NOTIMPL` on this branch (parallel slice #136 owns them and is not merged into this slice's base); the guest has not yet passed the breakpoint on this branch, and the remaining device boundary is expected to be those parallel command-list discovery slots.
- **Additional trace/state additions:** `DeviceState` records accepted Xbox slot 78/79 pacing state/counts; `trace.rs` adds capped/env-gated console formatters/entry points (`SetFrameIntervalX`, `ScheduleFrameEventX`) plus the §6.3 public slot formatters, all tested with synthetic values only. Slot 15 keeps uniform `32` matching `heap.rs` handle encoding.
- **Review follow-up (P1):** both `d3d12_sampler_to_gantry` (slot 22) and `d3d12_sampler_desc2_to_gantry` (slot 79) now normalize `MaxAnisotropy` to `1` for non-anisotropic filters (`0x40` clear) regardless of the guest field, per public D3D12 semantics and to prevent Gantry/Vulkan enabling unsolicited anisotropy; anisotropic filters preserve the guest value in `1..=16` (validated for DESC2, clamped to at least `1` by the legacy helper), so slot 22 and slot 79 agree for the same logical sampler. Synthetic tests updated to assert non-anisotropic normalization (including out-of-range ignored fields) and anisotropic preservation/parity.

## 9. Exact file-touch matrix

| Path | Action | Purpose / constraints |
|---|---|---|
| `designs/m8l-device-78-79-plan.md` | **Create** (Planner); author appends observed ABI/policy addendum | This plan; no raw live values/machine paths |
| `crates/nyxia-d3d12/src/types.rs` | Modify | New documented barrier/resource/sampler constants/types; `D3D12_SAMPLER_DESC2` (56 bytes, no `ExtraLODBias`), flags/border union; layout and sampler conversions |
| `crates/nyxia-d3d12/src/device.rs` | Modify | Slot 78/79 vtable signatures; 4-parameter `device_vtbl!` macro + statics; public/Xbox handlers; descriptor validation/backing logic; checked sampler write; slot 15 unchanged; feature tiled tier from sparse flag |
| `crates/nyxia-d3d12/src/device_stubs.rs` | Modify | Delete only slot 78 and slot 79 generic stubs/import lines; leave all other stubs |
| `crates/nyxia-d3d12/src/trace.rs` | Modify | Two gated/capped trace functions + pure formatters + synthetic unit tests; preserve existing APIs/tests |
| `crates/nyxia-d3d12/src/resource.rs` | Modify | Minimal `reserved` field + `new_reserved_resource` constructor; `GetHeapProperties` E_INVALIDARG for reserved; existing `new_resource` callers untouched |
| `crates/nyxia-d3d12/tests/device_78_79_tests.rs` | **Create** | Synthetic integration tests/host wrappers (section 7); ICF-safe |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Modify (minimal documented) | Remove slot 78 from `notimpl_slots`; assert 78/79 not generic stubs; optional slot-79 sentinel comment update; layout/other assertions unchanged |
| `crates/nyxia-d3d12/src/lib.rs` | **Untouched** | Modules already public; no new top-level export needed |
| `crates/nyxia-d3d12/src/com.rs` | **Untouched** | Existing IIDs (`ID3D12Device10/11`, `ID3D12Resource`, `IUnknown`, `ID3D12Object`, `ID3D12DeviceChild`, `ID3D12Pageable`) suffice; no new COM vtable type/IID |
| `crates/nyxia-d3d12/src/heap.rs` | **Untouched** | Uniform 32-byte handle encoding/decoding and descriptor heap entries serve slot 79/slot 15 |
| `crates/nyxia-d3d12/src/queue.rs`, `cmdlist.rs`, `shader_cache.rs`, `exports.rs`, `device_registry.rs`, `allocator.rs`, `fence.rs`, `pipeline.rs`, `root_sig.rs`, `shader.rs`, `dxgi.rs`, `blob.rs`, `dxbc.rs`, `dxil.rs`, `xbox_device.rs` | **Untouched** | Out of scope; no ABI/layout changes |
| `crates/nyxia-d3d12/tests/cmdlist_ext_slots_tests.rs`, `tests/cmdlist_vtable_tests.rs`, `designs/m8l-cmdlist-ext-131-132-plan.md` | **Untouched** | Parallel slice #136 ownership; absolutely disjoint |
| `crates/nyxia-d3d12/tests/{mock_bridge_tests,open_existing_heap_tests,shader_cache_tests,queue_vtable_tests,dxgi_tests,dxbc_tests,dxil_tests,vk_bridge_e2e}.rs`, `tests/fixtures/**` | **Untouched** | Existing behavior/tests remain valid |
| `Cargo.toml`, `Cargo.lock`, crate manifests, `nyxia-app`, `nyxia-hle`, other crates, `tools/`, `.github/`, `THIRD_PARTY.md` | **Untouched** | No new dependencies/wiring/Gantry edits |

## 10. Invariants, failure/refusal table, formal-soundness checklist

### 10.1 Invariants

- **I1 Pointer safety:** every COM handler is `unsafe extern "win64"`; `is_active_device(this)` (pointer-value registry membership) is checked before any `ID3D12Device::from_raw(this)`; `this`/sentinel arguments are never dereferenced on invalid paths. Guest struct pointers are copied once with `read_unaligned` after null/other validation; no pointer arithmetic beyond checked bounds; no `unwrap`/slice indexing/unchecked arithmetic can panic across the boundary; lock poisoning is recovered with `unwrap_or_else(|p| p.into_inner())`.
- **I2 Output contract:** slot 78 non-null `ppvResource` is alignment-checked and zeroed before validation; every error leaves `*ppvResource` null, success writes through `return_com_interface`/QI; null `ppvResource` is only the documented capability probe. Slot 79 is void: every invalid input leaves heap slots and descriptor flush counts untouched.
- **I3 Descriptor/ABI accuracy:** Windows slot 78 field is the exact 9-arg Win64 signature; slot 79 is the exact 3-arg void signature with `D3D12_SAMPLER_DESC2`; `D3D12_SAMPLER_DESC2` is 56 bytes/align 4 with no invented fields; vtable offsets/sizes are unchanged (`624`/`632`, total `1152`). Slot 15 returns `32` matching `heap.rs` handle arithmetic.
- **I4 Origin integrity:** `device_vtbl!` explicitly receives slot 78/79 handlers for each static; Windows-origin devices keep public handlers; Xbox-origin devices use either proven-public or observed-console handlers; if console differs, no mismatched typed casts; dedicated console handlers verify `DeviceOrigin::Xbox`.
- **I5 Backing honesty:** `CreateReservedResource2` only uses Gantry `create_reserved_*` when `host.features().sparse_resources` is true; otherwise honest `E_NOTIMPL` unless live evidence explicitly selects the documented dense compatibility fallback, which is tagged in trace as `dense-fallback`, never advertises sparse/tiled capability, and never claims tile mapping. `CheckFeatureSupport` tiled tier reflects only `host.features().sparse_resources`; Gantry APIs are never invented or modified.
- **I6 Resource lifecycle:** every successful creation yields exactly one host handle and one COM object refcount 1; QI adds/releases one reference; final Release destroys the host handle once; unsupported `riid`/host create failure/validation failure drops or never creates the handle (balanced create/destroy); reserved `GetHeapProperties` returns `E_INVALIDARG` without writing outputs; `GetDesc` returns the exact requested descriptor; already-created non-reserved resources are unchanged.
- **I7 Sampler fidelity:** `CreateSampler2` converts every representable `D3D12_SAMPLER_DESC2` field (filter/reduction, address modes, bias, anisotropy, comparison, border color, LOD range, flags) to legacy `SamplerDesc` when exact or `SamplerDescEx` when host capabilities allow; unsupported flags/capabilities/fields are safe void no-ops with trace; local slot mirror and host descriptor/write flush stay consistent because `descriptors_written` and local update happen only after host write success.
- **I8 Trace/privacy:** trace helpers check `d3d12_trace_enabled()` before formatting/atomics/allocating, cap at 64 lines per slot, accept only copied values, and never read guest memory; tests use synthetic constants only; no live addresses/logs/title/archive/machine paths/session IDs enter the repository.
- **I9 Non-overlap:** only the allowed files in section 9 change; #136 files and unrelated crates remain untouched; no Gantry changes/dependencies.

### 10.2 Failure/refusal table

| Path/condition | Result | Output/state | Host call / notes |
|---|---|---|---|
| Slot 78 `ppvResource` non-null misaligned | `E_INVALIDARG` | untouched | no write, no host |
| Slot 78 `this` null/inactive/forged wrong-origin console handler | `E_INVALIDARG` | `*ppvResource` zeroed if valid non-null | `is_active_device` gate; no deref |
| Slot 78 `pDesc` null | `E_INVALIDARG` | output zeroed/null | no host |
| Slot 78 invalid dimension/width/height/format/layout/alignment/sample or unknown layout/flags | `E_INVALIDARG` | output null | no host |
| Slot 78 documented-but-unsupported layout/resource flags | `E_NOTIMPL` | output null | no host |
| Slot 78 buffer non-null `pOptimizedClearValue` or non-UNDEFINED layout | `E_INVALIDARG` | output null | pointer not dereferenced |
| Slot 78 non-null `pProtectedSession` | `E_NOTIMPL` | output null | pointer not dereferenced; protection unsupported |
| Slot 78 `NumCastableFormats > 0` with null array | `E_INVALIDARG` | output null | no deref |
| Slot 78 `NumCastableFormats > 0` with non-null array | `E_NOTIMPL` | output null | array not read; relaxed casting unsupported |
| Slot 78 valid args with `ppvResource == null` (capability probe) | `S_FALSE` if backing path available; otherwise path error (`E_NOTIMPL`) | no output | no object/host allocation |
| Slot 78 sparse host create error | `E_OUTOFMEMORY` / `E_NOTIMPL` / `E_INVALIDARG` / `E_FAIL` mapped | output null | no object/leak |
| Slot 78 non-sparse host (default policy) | `E_NOTIMPL` | output null | no create; tier stays 0 |
| Slot 78 dense-fallback policy (only if live evidence requires) | `S_OK` with real object | output object/QI | ordinary `create_buffer`/`create_texture(Device)`, trace `dense-fallback`, documented non-sparse, no tile mapping |
| Slot 78 unsupported `riid` | `E_NOINTERFACE` | output null | created host handle destroyed once, no leak |
| Slot 78 null `riid` | `S_OK` | raw pointer | crate convention |
| Slot 79 invalid `this`/forged console origin | void no-op | slots/flush unchanged | no deref/no host |
| Slot 79 invalid/misaligned/out-of-range/wrong-type/stale dest handle | void no-op | slots/flush unchanged | handle rejected before reading `pDesc` |
| Slot 79 null `pDesc` | void no-op | unchanged | no host |
| Slot 79 invalid/unsupported `D3D12_SAMPLER_DESC2`/flags/features | void no-op | unchanged | trace skip reason; no host write |
| Slot 79 host `write_descriptors` error | void no-op | unchanged | no `descriptors_written`, no local slot overwrite |
| Slot 15 any heap type | `32` | n/a | preserved; matches `heap.rs` encoding |
| Trace disabled | no format/atomic/eprintln | n/a | env-gated |

### 10.3 Formal-soundness checklist

- [ ] Windows slot 78 typed field matches `d3d12.h` 9-arg Win64 ABI; slot 79 typed field matches 3-arg void ABI; offsets 624/632 and vtable size 1152/layout assertions unchanged; `ComVtable` compiles without `com.rs` edits.
- [ ] `device_vtbl!` extended to explicit slot 78/79 handlers; `DEVICE_VTBL` Windows public handlers; `XBOX_DEVICE_VTBL` Branch A public or Branch B observed handlers; no incompatible function-pointer casts; origin check in dedicated Xbox handlers.
- [ ] Slot 78 validates `ppvResource` alignment/zeroing, live-device gate, `pDesc` copy-once, layout mapping, buffer/texture checks, clear/protected/castable rules, flag classification, capability probe, `riid` copy-once/QI/null convention, and every failure path; no pointer is dereferenced on invalid/sentinel paths.
- [ ] Slot 78 backing uses `create_reserved_buffer/texture` only when `features().sparse_resources` is true; non-sparse defaults to honest `E_NOTIMPL`; any live-evidence dense fallback is explicitly non-sparse, documented, traced, feature-honest, and covers host errors/lifecycle.
- [ ] `new_reserved_resource` marks reserved; `GetHeapProperties` returns `E_INVALIDARG` without output writes for reserved and preserves existing placed/committed behavior; QI/final Release destroy host buffer/texture exactly once; no leak on unsupported IID/create error.
- [ ] `D3D12_SAMPLER_DESC2` exact 56-byte/align-4 layout (no `ExtraLODBias`) verified by size/offset tests; flags/union/constants documented; conversion validates all fields and maps exact legacy or extended sampler.
- [ ] Slot 79 validates live device/origin and destination handle (alignment, heap lookup, SAMPLER type, slot bounds, host heap) before reading `pDesc`; copies desc once unaligned; validates flags/features/fields; checked host write gates `descriptors_written` and local slot update; invalid/host-error calls are no-ops; no panic.
- [ ] Slot 15 remains uniform 32 for all heap types and is proven to make `heap.rs` CPU/GPU handle encoding/decode arithmetic consistent; existing trace/behavior preserved.
- [ ] Trace functions are env-gated before formatting/atomics, capped at 64/slot, format only copied values, have synthetic unit tests and no raw live data; new test file has synthetic-only fixtures and no ICF-unsafe distinct-function-pointer assertions.
- [ ] Existing `xbox_device_tests` sentinel list removes only 78/updates 79 comment; all other existing tests pass unchanged; #136 files and unrelated files untouched.
- [ ] Fresh gates under atomic `cpu-heavy.lock` (released in `finally`; shared target refreshed/cleaned for affected package) pass: fmt, `-D warnings` doc, locked check, locked workspace tests, locked release-scoped `device_78_79_tests`, locked `nyxia-app` build, privacy self-test and scan `0 hit(s)`.
- [ ] Fresh live scratch probe under `heavy.lock` confirms slot 78/79/15 behavior per chosen branch, zero host/external faults and guest `ACCESS_VIOLATION`, and reports whether guest passes the breakpoint or reaches the next D3D12/HLE boundary (including possible parallel #136 cmdlist slots 131/132 still `E_NOTIMPL`); privacy-safe summary only in PR/plan addendum.

## 11. Fresh verification gates and live probe procedure (author)

All cargo/build commands acquire `cpu-heavy.lock` atomically and release it in a `finally` block; GPU/probe runs additionally acquire `heavy.lock`. No logs are written into the repository. Because shared target directories can hide stale artifacts, refresh source mtimes or clean the affected package (`nyxia-d3d12` and dependents) before the final gate run on the final head.

Required commands (use the repository's documented Python invocation; `python -I tools/privacy_scan.py .` must report `0 hit(s)`):

```text
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo test --release -p nyxia-d3d12 --test device_78_79_tests --locked
cargo build -p nyxia-app --locked
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Live scratch probe (under `heavy.lock`, stderr log outside the repository, `NYXIA_TRACE_D3D12=1`):

```text
nyxia-app --boot-probe <local.szvd> --stage entry --timeout-ms 15000 --trace-hle
```

Expected/observed reporting (privacy-safe only):

- Slots 78 and 79 no longer emit the generic `E_NOTIMPL`/no-op stub signature; traces show the implemented ABI branch, descriptor/riid summary, and slot 78 HRESULT / slot 79 status (`written` or explicit skip reason); slot 15 remains 32.
- The prior slot-48/73/26/8/36/9 sequence and one `XMemVirtualAlloc` remain visible; compare whether the guest passes the previous breakpoint or reaches the next D3D12/HLE boundary. If blocked by parallel slice #136 command-list slots 131/132, report that precisely rather than expanding scope.
- Zero `[nyxia-veh]` host/external fault lines, zero guest `ACCESS_VIOLATION`; summarize only slot names/status counts/next boundary in PR (no raw logs, addresses, machine paths, title/archive names, or session IDs).

## 12. Public documentation / provenance references used by this plan

- Local public Windows SDK 10.0.26100.0 `um/d3d12.h`: `D3D12_SAMPLER_DESC2` (lines 3684-3701), `D3D12_SAMPLER_FLAGS` (3675-3681), `D3D12_RESOURCE_DESC` (3089-3101), `D3D12_RESOURCE_FLAGS` (3067-3079), `D3D12_RESOURCE_STATES` (3227-3261), `D3D12_TEXTURE_LAYOUT` (3058-3064), `D3D12_DESCRIPTOR_HEAP_TYPE` (3967-3974), `D3D12_BARRIER_LAYOUT` (22120-22156), `D3D12_CLEAR_VALUE` (3124-3132), `ID3D12Device10::CreateReservedResource2` (23510-23518; C vtable 24181+), `ID3D12Device11::CreateSampler2` (24506-24508; C vtable 25183+).
- Microsoft Learn (public): `ID3D12Device10::CreateReservedResource2` (reserved/unmapped resource, optional clear/protected session, optional `ppvResource` capability probe returning `S_FALSE`, `E_OUTOFMEMORY`), `ID3D12Device::CreateReservedResource` (tile mapping via `CopyTileMappings`/`UpdateTileMappings`, tier-1 requirement), `D3D12_TILED_RESOURCES_TIER` (tier 0 cannot use reserved resources), `D3D12_TEXTURE_LAYOUT` (`64KB_UNDEFINED_SWIZZLE` required with `CreateReservedResource`), `D3D12_RESOURCE_DESC` (buffer constraints), `ID3D12Resource::GetHeapProperties` (reserved returns `E_INVALIDARG`), `ID3D12Device::GetDescriptorHandleIncrementSize` (returns implementation-dependent increment including padding), `D3D12_FILTER`, `D3D12_TEXTURE_ADDRESS_MODE`, `D3D12_COMPARISON_FUNC`, `D3D12_SAMPLER_DESC`, `Creating descriptors`, and `D3D12_BARRIER_LAYOUT`/`D3D12_CLEAR_VALUE` pages. The Learn pages for `CreateSampler2`/`D3D12_SAMPLER_DESC2` were unavailable (HTTP 404) during planning; field semantics come from the SDK header and public Win32 sampler docs above.
- Public Xbox API reference metadata on `docs.xbox.com` (public pages only): `ID3D12Device10` (tenth iteration, Agility SDK 1.7+, supported Xbox Series consoles), `ID3D12Device10::CreateReservedResource2` (same declared parameter list/header `d3d12_xs.h`, supported Xbox Series consoles), `ID3D12Device::GetDescriptorHandleIncrementSize` (supported Xbox Series/Xbox One family, increment including padding); no public `ID3D12Device11`/`CreateSampler2` page was found, so Xbox slot 79 shape remains live-observation driven.
- Pinned Gantry (`gantry-host-api`, `gantry-host` at `067f3d9`): `gantry-host-api/src/sparse.rs` (64 KiB tile types; no host implements yet), `gantry-host-api/src/host.rs` (default `Unsupported("sparse resources")` methods; `create_reserved_buffer/texture`, `update_tile_mappings`), `gantry-host-api/src/device.rs` (`Features::sparse_resources`, `extended_samplers`, `sampler_reduction`, `sampler_custom_border_colors`), `gantry-host-api/src/descriptor.rs` (`SamplerDesc`, `SamplerDescEx`, `SamplerBorder`, `SamplerReduction`, `Descriptor::SamplerEx`, `to_legacy`), `gantry-host-api/src/mock.rs` (`MockHost` defaults and descriptor write rules), `gantry-host/src/vkhost/mod.rs`, `vkhost/records.rs`, `vkhost/heaps.rs`, `vkhost/roots.rs`, `vkhost/pipelines.rs` (VkHost feature reporting, sampler validation, `sparse_resources` remains false, descriptor stride internals).
- Existing repository conventions: `designs/m8j-open-existing-heap-plan.md` (origin-aware slot 48, reserved/placed resources, `HeapTestHost` pattern), `designs/m8k-shader-cache-plan.md` (slot 73 dual-origin dispatcher, trace/validation conventions), and `crates/nyxia-d3d12/src/{device,device_stubs,types,trace,resource,heap,com}.rs` plus existing tests read during planning.

## 13. Implementation order

1. Run scratch-only observation of live Xbox-origin slots 78/79/15 using section 2.2; record private classifications and confirm Branch A or B (no repository writes besides reverted temporary diagnostics).
2. Append the privacy-safe observed ABI/backing addendum to this plan.
3. Add types/constants/conversions and pure tests; add resource reserved flag/constructor; add trace formatters/tests.
4. Extend `device_vtbl!`, implement public slot 78/79 handlers (and observed Branch B handlers if required), remove old stubs, update minimal sentinel test.
5. Add `device_78_79_tests.rs` (including both origins and #136-safe file boundaries); run fresh gates under locks.
6. Run live scratch probe under `heavy.lock`, compare progression, verify zero faults, and prepare privacy-safe PR evidence/summary.
