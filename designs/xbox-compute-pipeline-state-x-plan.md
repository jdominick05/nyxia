# Xbox Compute Pipeline State X Plan (issue #185)

## 1. Context, provenance, and privacy-safe observed contract

Base: `feat/185-create-compute-pipeline-state-x` at `8f1cd91` (`main` after #184). This 0-CPU Planner
read repository source, existing design plans, public Windows SDK `um/d3d12.h` facts, public
Microsoft Direct3D 12 documentation, the pinned public MIT Gantry crate interfaces, and the
privacy-safe issue #185 contract only. No builds, tests, rustc/cargo commands, GPU probes, locks,
commits, pushes, or writes outside this plan file were performed.

Clean-room provenance: all ABI anchors below come from public Win32/Win64 D3D12 contracts, this
repository's existing conventions, and the privacy-safe issue #185 observed-call summary. No code,
structs, text, layouts, or identifiers were copied from external emulators, private runtimes, or
the look-only reference; the observed console ABI is limited to the single slot/call-shape evidence
recorded in issue #185. No title names/identifiers, module names, raw logs, live addresses/RVAs,
machine paths, or session IDs are recorded here. All test values are synthetic.

### 1.1 Observed contract after #184 (privacy-safe)

After #184 merged, a clean-room live `--boot-probe --stage entry` probe advances through the Xbox
slot-127 committed-resource creations, render-target-view creation, root-signature serialization,
and slot 16 `CreateRootSignature`. A loaded guest helper then dispatches Xbox-origin
`ID3D12Device` vtable **slot 62** with the observed console `CreateComputePipelineStateX` call
shape:

- `rcx = this` (Xbox-origin `ID3D12Device`)
- `rdx = desc` (`*const D3D12_COMPUTE_PIPELINE_STATE_DESC`)
- `r8d = extension_count` (`u32`, observed `0`; upper 32 bits of `r8` are not part of the argument)
- `r9 = extensions` (`*const c_void`, observed `null`; opaque, never dereferenced)
- stack arg 5 at `[rsp+0x28]` = `riid` (`*const GUID`, observed `IID_ID3D12PipelineState`)
- stack arg 6 at `[rsp+0x30]` = `pp_pipeline_state` (`ID3D12PipelineState **`)
- return: `HRESULT` in `eax`

The descriptor is a standard public compute PSO descriptor (root-signature pointer, compute shader
bytecode pointer/length, zero node mask, null/zero cached PSO, zero flags).

Nyxia's current Xbox-origin vtable binds slot 62 to the public `ID3D12Device5::CreateStateObject`
`E_NOTIMPL` stub. The guest checks the returned `HRESULT`; the negative result enters a C++ throw
(`RaiseException`) and, because the existing synthetic `RaiseException` HLE path returns to its
caller, execution falls into the trailing `int3` padding of the noreturn throw helper (guest
`BREAKPOINT` and the crash-reporter path). There is no host/external VEH fault and no guest
`ACCESS_VIOLATION`. The C++ exception mechanism is a symptom of the rejected call; general MSVC
exception unwinding/SEH is out of scope. Clean-room/look-only reference observation summarized in
issue #185 establishes that console slot 62 is `CreateComputePipelineStateX`, while Windows-origin
slot 62 remains public `CreateStateObject`.

### 1.2 Verified source baseline at `8f1cd91`

- `crates/nyxia-d3d12/src/device.rs:168-213`: existing ABI-widened slot aliases
  `ID3D12DeviceSlot73Fn` (4 register args + 2 stack args), `ID3D12DeviceSlot78Fn` (9 raw words), and
  `ID3D12DeviceSlot79Fn` (5 raw words) establish the origin-dependent field pattern.
- `crates/nyxia-d3d12/src/device.rs:522-523`: `ID3D12DeviceVtbl::create_state_object` is currently
  a 4-register `E_NOTIMPL` stub slot (`unsafe extern "win64" fn(*mut c_void, usize, usize, usize) ->
  HRESULT`).
- `crates/nyxia-d3d12/src/device.rs:669-770`: `device_vtbl!` takes `$slot48, $slot73, $slot78,
  $slot79, $discovery`; slot 62 is hard-wired to `dev_create_state_object`. `DEVICE_VTBL` and
  `XBOX_DEVICE_VTBL` both build the same 80-slot public prefix plus the 64-slot discovery region.
- `crates/nyxia-d3d12/src/device_stubs.rs:199`: slot 62 is
  `hresult_notimpl_stub!(dev_create_state_object, 62, "CreateStateObject")`.
- `crates/nyxia-d3d12/src/device.rs:1649-1701`: public slot 11 `dev_create_compute_pipeline_state`
  validates `pp_pipeline_state` null -> `E_POINTER`, zeroes output, resolves device, rejects null
  `desc`, rejects null/empty `cs` and invalid root signature with `E_INVALIDARG`, compiles through
  `dev.state.shader_cache.get_or_compile_with_root(..., Compute, Some(&rs_meta))` (`E_FAIL` on
  error), creates the Gantry pipeline via `host.create_compute_pipeline` (`E_FAIL` on error),
  wraps with `new_compute_pipeline`, and returns through `return_com_interface`.
- `crates/nyxia-d3d12/src/device.rs:4057-4143, 4407-4552, 4577-4804`: existing Xbox-origin handlers
  in `device.rs` (slot 73 `CreateCommandListX`, slot 133 `CreatePlacedResourceX`, slot 127
  committed resource) show the convention: capture a small `Copy` trace snapshot, validate inside
  an inner helper, emit the dedicated Xbox trace from the wrapper after the inner returns, check
  `is_active_device(this)` before `from_raw`, and check `DeviceOrigin::Xbox` for defense in depth.
- `crates/nyxia-d3d12/src/device.rs:4710-4715`: slot 127 `num_castable_formats` protocol: count `0`
  ignores the pointer; nonzero count + null pointer -> `E_INVALIDARG`; nonzero count + non-null
  pointer -> `E_NOTIMPL` without dereferencing.
- `crates/nyxia-d3d12/src/device.rs:5051-5070`: `return_com_interface` either queries the requested
  IID (zeroes output first, drops the local `ComPtr` on QI failure) or, for null `riid`, writes the
  raw object pointer with `S_OK`.
- `crates/nyxia-d3d12/src/pipeline.rs:105-170`: `PipelineState` supports `PipelineKind::Compute`,
  declares IIDs `ID3D12Object`, `ID3D12DeviceChild`, `ID3D12Pageable`, `ID3D12PipelineState`, drops
  via `host.destroy_compute_pipeline(id)` once, and `new_compute_pipeline` wraps
  `ComputePipelineId`.
- `crates/nyxia-d3d12/src/types.rs:1368-1403`: `D3D12_COMPUTE_PIPELINE_STATE_DESC` is `#[repr(C)]`
  with offsets root signature `0`, shader bytecode pointer `8`, byte length `16`, node mask `24`,
  cached PSO `32`, cached PSO size `40`, flags `48`, size `56`, align `8` (matching public ABI
  offsets; `cached_pso`/`cached_pso_size` are ignored by both origins).
- `crates/nyxia-d3d12/src/shader.rs:725-808`: `ShaderCache::get_or_compile_with_root` handles
  SPIR-V, `NYXS`, and DXBC containers (including DXIL via `dxbc.rs:807-823`) and includes copied
  root-signature metadata in the DXBC cache key.
- `crates/nyxia-d3d12/src/com.rs:277-283`: `IID_ID3D12PIPELINE_STATE` already exists;
  `crates/nyxia-d3d12/src/trace.rs:125-126` already names it `ID3D12PipelineState`.
- `crates/nyxia-d3d12/src/trace.rs:722-740`: `trace_device_slot` first-hit trace is gated by
  `NYXIA_TRACE_D3D12`, uses a process-wide per-slot atomic bitmask for slots `0..=79`, and logs one
  line naming the method passed by whichever handler first hits that slot.
- `crates/nyxia-d3d12/tests/xbox_device_tests.rs:562-843`: layout and raw-slot tests pin every
  public field offset, `size_of::<ID3D12DeviceVtbl>() == 1152`, discovery offset `640`, and treat
  `create_device` (Windows origin) slot 62 as an `E_NOTIMPL` slot. Field name `create_state_object`
  and its offset `62 * 8 = 496` stay unchanged.

### 1.3 Scope and non-goals

In scope:

1. Origin-gated slot 62 binding: Xbox-origin devices bind `dev_xbox_create_compute_pipeline_state_x`
   with the observed console ABI; Windows-origin devices keep public `CreateStateObject` `E_NOTIMPL`
   behavior with an ABI-widened wrapper.
2. Console extension argument handling that never dereferences extension memory and returns
   explicit, tested HRESULTs for zero/nonzero counts and null/non-null pointers.
3. Reuse of the public slot-11 compute-PSO validation, shader compilation, Gantry pipeline
   creation, `ID3D12PipelineState` COM/QI/refcount/lifetime, and cleanup semantics, with slot 11
   behavior/trace/host sequence unchanged.
4. Bounded, privacy-safe trace for the observed Xbox slot-62 method.
5. Clean-room synthetic all-target tests and a privacy-safe post-merge live probe plan.

Out of scope: other unobserved Xbox console device slots; console shader-extension parsing;
NodeMask/CachedPSO/Flags semantics beyond slot-11 behavior; `RaiseException` unwinding/SEH;
title-specific workarounds; changes to Windows-origin slot 62, slot 11, slots 127/133/78/79,
`pipeline.rs`, `com.rs`, `types.rs`, `root_sig.rs`, `shader.rs`, Gantry, `nyxia-app`, or
`nyxia-hle`.

## 2. ABI and origin dispatch design

### 2.1 Exact Win64 argument mapping for slot 62

| Position | Win64 location | Windows-origin `CreateStateObject` | Xbox-origin `CreateComputePipelineStateX` |
|---|---|---|---|
| arg 1 | `rcx` | `this` (`ID3D12Device5 *`) | `this` (`ID3D12Device *`) |
| arg 2 | `rdx` | `pDesc` (`const D3D12_STATE_OBJECT_DESC *`, opaque) | `desc` (`const D3D12_COMPUTE_PIPELINE_STATE_DESC *`) |
| arg 3 | `r8` | `riid` (`REFIID`, pointer-width via `r8`) | `extension_count` (`u32` in `r8d`; consume low 32 bits only) |
| arg 4 | `r9` | `ppStateObject` (`void **`) | `extensions` (`const void *`, opaque; never deref) |
| arg 5 | `[rsp+0x28]` | unread trailing stack word | `riid` (`const GUID *`) |
| arg 6 | `[rsp+0x30]` | unread trailing stack word | `pp_pipeline_state` (`ID3D12PipelineState **`) |
| return | `eax` | `HRESULT` | `HRESULT` |

`r8` must be passed as a register-width word in the shared vtable signature because Windows uses
`r8` for a 64-bit `riid` pointer while Xbox uses `r8d` for the 32-bit extension count. The Xbox
wrapper truncates with `extension_count as u32`; upper bits must never affect validation.

### 2.2 Vtable field type and `device_vtbl!` macro change

Define one documented ABI-widened type alias in `device.rs`, matching the slot-73/78/79 pattern:

```rust
/// ABI-widened slot-62 vtable entry covering both device origins.
///
/// Windows-origin devices call public `ID3D12Device5::CreateStateObject`:
/// `rcx = this`, `rdx = pDesc`, `r8 = riid`, `r9 = ppStateObject`; trailing stack words unread.
///
/// Xbox-origin devices call observed console `CreateComputePipelineStateX`:
/// `rcx = this`, `rdx = desc`, `r8d = extension_count`, `r9 = extensions`,
/// `[rsp+0x28] = riid`, `[rsp+0x30] = pp_pipeline_state`; returns `HRESULT`.
pub type ID3D12DeviceSlot62Fn = unsafe extern "win64" fn(
    *mut c_void,
    usize,
    usize,
    usize,
    usize,
    usize,
) -> HRESULT;
```

- Change only slot 62's field type to `ID3D12DeviceSlot62Fn`, keeping the public field name
  `create_state_object` (same convention as slot 73's `create_shader_cache_session`, slot 78's
  `create_reserved_resource2`, slot 79's `create_sampler2`). Field order/offset (`62 * 8 = 496`),
  total size `1152`, alignment `8`, public 80-slot prefix, and 64-slot discovery tail are unchanged.
- Extend `device_vtbl!` with a `$slot62:ident` parameter (e.g.
  `device_vtbl!($slot48, $slot62, $slot73, $slot78, $slot79, $discovery)`), replacing the hard-wired
  `create_state_object: dev_create_state_object` with `create_state_object: $slot62`.
- `DEVICE_VTBL` passes `dev_create_state_object`; `XBOX_DEVICE_VTBL` passes
  `dev_xbox_create_compute_pipeline_state_x`. Never cast between incompatible function-pointer
  types; both handlers have the exact `ID3D12DeviceSlot62Fn` signature.
- `dev_create_state_object` in `device_stubs.rs` replaces the 4-arg
  `hresult_notimpl_stub!(dev_create_state_object, 62, "CreateStateObject")` with an explicit 6-word
  function (same `ID3D12DeviceSlot62Fn` shape) that calls
  `trace_device_slot(62, "CreateStateObject", this)` and returns `E_NOTIMPL` without dereferencing
  any argument or writing any output. Its Windows-visible behavior is unchanged.
- `dev_xbox_create_compute_pipeline_state_x` lives in `device.rs` alongside the other Xbox-origin
  handlers (`dev_xbox_create_command_queue_x`, `dev_xbox_create_command_list_x`,
  `dev_xbox_set_frame_interval_x`, `dev_xbox_schedule_frame_event_x`,
  `dev_xbox_create_placed_resource_x`, `dev_xbox_create_committed_resource3`). It casts raw words
  to pointers inside the wrapper/inner after validation and delegates to a testable inner helper.

### 2.3 Windows-origin preservation

- Windows-origin devices dispatch slot 62 to `dev_create_state_object`: `E_NOTIMPL`, arguments
  never dereferenced, output pointer untouched, no host calls, no state changes. Trailing console
  stack words are unread. This matches current behavior exactly.
- A direct/forged call to the Xbox slot-62 handler with a Windows-origin, null, inactive, or
  unregistered `this` returns `E_INVALIDARG` after `is_active_device(this)`/origin validation and
  before any dereference of `this`, `desc`, `riid`, or `output`. It writes null to a non-null aligned
  output pointer before the device/origin check, matching slot 78/127/133 zeroing order.
- No other slot binding changes: `DEVICE_VTBL` keeps Windows slot 48/73/78/79 handlers and
  `XBOX_DEVICE_VTBL` keeps Xbox slot 48/73/78/79 handlers; discovery slots 80..143 remain bound as
  today.

### 2.4 Slot 62 trace naming and first-hit implications

- The public per-slot first-hit trace (`trace::trace_device_slot`) has one process-wide bit for
  slot 62. The Xbox handler calls `trace_device_slot(62, "CreateComputePipelineStateX", this)`; the
  Windows stub calls `trace_device_slot(62, "CreateStateObject", this)`. Whichever origin calls slot
  62 first in a process emits the single line
  `[nyxia-d3d12] ID3D12Device.slot[62] <MethodName>(this=...)`; later calls on either origin emit no
  second slot-first-hit line.
- The dedicated Xbox slot-62 trace (`CreateComputePipelineStateX(slot=62, ...)`) is a separate
  emitter with its own 64-line cap, so even after a Windows-first slot first-hit line, up to 64
  Xbox calls remain identifiable by method name `CreateComputePipelineStateX`.
- Trace child-process tests isolate the first-hit assertion: an Xbox-first child expects
  `ID3D12Device.slot[62] CreateComputePipelineStateX` once; a Windows-first child expects
  `ID3D12Device.slot[62] CreateStateObject` once while a following Xbox call still emits the
  dedicated `CreateComputePipelineStateX(slot=62, ...)` line.

## 3. Console extension arguments

Observed call has `extension_count = 0` and `extensions = null`. Nyxia does not model or parse any
opaque console shader extension structures, and inventing parsing from unobserved memory is
forbidden. Recommended and required behavior, mirroring the existing slot 78/127
`NumCastableFormats`/`pCastableFormats` protocol:

| `extension_count` | `extensions` | Result | Memory access |
|---:|---|---|---|
| `0` | `null` | Continue normal validation/creation | None |
| `0` | any non-null value (including invalid/unmapped sentinel) | Continue normal validation/creation; pointer ignored | Never dereferenced |
| `> 0` | `null` | `E_INVALIDARG` (malformed argument pair) | None |
| `> 0` | non-null (including invalid/unmapped sentinel) | `E_NOTIMPL` (recognized console extension mechanism unsupported; not silently ignored) | Never dereferenced |

Rationale: nonzero extensions request console shader/PSO semantics Nyxia cannot validate or honor;
silently ignoring them could miscompile or misbind the pipeline. Returning `E_NOTIMPL` is an
honest, deterministic refusal; a nonzero count with a null pointer is an invalid argument pair
(`E_INVALIDARG`), matching slot 78/127. When count is zero the pointer carries no meaning and is
ignored even if non-null, matching slot 127. The extension check occurs after `this`/origin, `desc`
null/copy, and compute descriptor validation (`cs`/root signature) but before shader compilation or
host pipeline creation, so unsupported extensions produce no host side effects. The pointer value is
only observed as `present`/`null` for trace; it is never read or written, including for logging.
`r8` is truncated to `u32` before comparison (upper bits ignored).

Synthetic tests: count `0` + null; count `0` + unmapped sentinel pointer (success); count `0` +
guarded non-null pointer; count `1`/`2`/`u32::MAX` + null (`E_INVALIDARG`); count `1`/`2` +
unmapped sentinel pointer (`E_NOTIMPL`, no fault); raw register call with upper-32-bit garbage in
`r8` and low word `0` or `1` proving low-word truncation; each failure zeroes output and makes no
host call.

## 4. Validation, error ordering, and output/COM contract

### 4.1 Exact validation order for Xbox-origin slot 62

The handler wrapper captures a small `Copy` trace snapshot (`extension_count`, `extensions`
presence, output presence, later copied desc/riid) and calls the inner helper; the inner helper
performs exactly this order:

1. `trace_device_slot(62, "CreateComputePipelineStateX", this)` (no dereference).
2. If `pp_pipeline_state` is null -> `E_POINTER` (matches slot 11; no write possible).
3. If `pp_pipeline_state` is non-null and not pointer-aligned (`% align_of::<*mut c_void>() != 0`)
   -> `E_INVALIDARG` without writing (hardening consistent with slot 73 Xbox/78/127/133; slot 11
   stays untouched).
4. Write `*pp_pipeline_state = null` once; every subsequent failure path leaves it null.
5. If `!is_active_device(this)` -> `E_INVALIDARG` (never dereference `this`).
6. `ID3D12Device::from_raw(this)` -> `E_INVALIDARG` if `None`.
7. If `dev.state.device_origin != DeviceOrigin::Xbox` -> `E_INVALIDARG` (defense in depth for
   forged/direct calls on Windows-origin devices).
8. If `desc.is_null()` -> `E_INVALIDARG`.
9. Copy the descriptor once with `std::ptr::read_unaligned(desc.cast::<D3D12_COMPUTE_PIPELINE_STATE_DESC>())`
   (bounded 56 bytes, tolerates misaligned guest pointer, never re-read); record copied summary in
   trace.
10. Shared compute-PSO descriptor validation:
    - `cs.shader_bytecode.is_null() || cs.byte_length == 0` -> `E_INVALIDARG`.
    - `root_signature.is_null()` or `ID3D12RootSignature::from_raw(root_signature)` returns `None`
      -> `E_INVALIDARG`. As in slot 11, a non-null root-signature pointer is a live
      `ID3D12RootSignature` COM object per COM caller contract (there is no root-signature registry
      and no new one is added); tests exercise null-root-signature refusal, never arbitrary
      fabricated pointers that would be dereferenced.
11. Extension argument protocol (Section 3): count `!= 0` + null pointer -> `E_INVALIDARG`; count
    `!= 0` + non-null pointer -> `E_NOTIMPL`; count `0` ignores pointer. Never dereference pointer.
12. Shared compute-PSO creation:
    - Read shader bytecode slice `(shader_bytecode, byte_length)` (caller contract requires readable
      bytes; only after non-null/nonzero validation), clone root metadata `NyrsRootSignature {
      parameters, static_samplers }`, call
      `dev.state.shader_cache.get_or_compile_with_root(cs_bytes, ShaderStage::Compute,
      Some(&rs_meta))`. Any error (malformed/unsupported/NYXS stage mismatch/DXBC/DXIL
      compile error) -> `E_FAIL`.
    - Build `ComputePipelineDesc::new(root_sig_id, ShaderDesc::new(ShaderStage::Compute,
      ShaderCode::Spirv(&words), "main"))` and call `dev.state.host.create_compute_pipeline(&pipe_desc)`.
      Any `GpuError` (including `OutOfMemory`) -> `E_FAIL` (see 4.3).
    - Wrap returned `ComputePipelineId` via `new_compute_pipeline(Arc::clone(&dev.state.host), id)`.
13. Only after validation, compilation, and host pipeline creation succeed: if `riid` is non-null,
    read it exactly once with `read_unaligned` into a local `GUID` copy and record in trace; if
    `riid` is null, record `None` (crate convention: raw object pointer + `S_OK`). Passing the local
    aligned copy allows misaligned guest `riid` pointers and ensures validation/compile/host
    failure paths never dereference `riid`.
14. `return_com_interface(pso, riid_ptr, pp_pipeline_state)`:
    - non-null `IID_ID3D12PipelineState`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD`,
      `IID_ID3D12PAGEABLE`, or `IID_IUNKNOWN`: QI returns `S_OK`, writes same pointer, net refcount
      `1` after local `ComPtr` drop; final guest `Release` -> `0` and one
      `destroy_compute_pipeline`.
    - non-null unsupported/bogus IID: `E_NOINTERFACE`, output null, local `ComPtr` drops ->
      pipeline destroyed once, no leak.
    - null `riid`: `S_OK` with raw pointer, refcount `1`; release destroys once.
15. Wrapper emits `trace_xbox_create_compute_pipeline_state_x(...)` with the snapshot and final HR.

### 4.2 Error/result precedence summary

| Input case (Xbox-origin slot 62 unless stated) | Result | State/host effect |
|---|---|---|
| Null `pp_pipeline_state` (any other args) | `E_POINTER` | No dereference of `this`/`desc`/`riid`; no write |
| Non-null unaligned `pp_pipeline_state` | `E_INVALIDARG` | No write; no dereference of other args |
| Null/unregistered/wrong-origin `this` with aligned out | `E_INVALIDARG` | Out zeroed; no dereference of `this`/`desc`/`riid`/extensions; no host |
| Null `desc` | `E_INVALIDARG` | Out null; no host |
| Null `cs.shader_bytecode` or `byte_length == 0` | `E_INVALIDARG` | Out null; no root-sig deref if shader invalid; no compile/host |
| Null/invalid root signature (`from_raw` None) | `E_INVALIDARG` | Out null; no compile/host |
| Nonzero extension count + null extensions | `E_INVALIDARG` | Out null; no compile/host; extension pointer never deref |
| Nonzero extension count + non-null extensions (any value) | `E_NOTIMPL` | Out null; no compile/host; extension pointer never deref |
| Zero extension count + null or non-null sentinel extensions | Continue normally | Extension pointer never read/written |
| Shader compile failure (malformed, unsupported, wrong stage, DXBC/DXIL error) | `E_FAIL` | Out null; no host create/destroy |
| Host `create_compute_pipeline` error (all `GpuError` variants incl. `OutOfMemory`) | `E_FAIL` | Out null; no COM object, no destroy call, no leak |
| Non-null unsupported IID | `E_NOINTERFACE` | Out null; host pipeline destroyed once on local drop |
| Non-null supported IID (`ID3D12PipelineState`/object/child/pageable/`IUnknown`) | `S_OK` | Out object, refcount 1, one host create; release destroys once |
| Null `riid` | `S_OK` | Out raw object pointer, refcount 1; release destroys once |
| Valid observed shape (root sig, compute shader, zero mask/cached/flags, zero ext/null, `IID_ID3D12PipelineState`) | `S_OK` | One Gantry compute pipeline; guest proceeds past slot 62 |
| Windows-origin slot 62 | `E_NOTIMPL` | Args untouched, no dereference, no host; unchanged |
| Direct Xbox handler on Windows-origin device | `E_INVALIDARG` | Out zeroed; no host; no state change |

### 4.3 NodeMask, CachedPSO, Flags, and error-code choices

- **NodeMask (`node_mask`)**: ignored, matching slot 11 and public slot 10. Observed value is `0`.
  No multicast-node validation is introduced.
- **CachedPSO (`cached_pso`, `cached_pso_size`)**: ignored and never dereferenced, matching slot 11.
  Observed values are null/zero. Nyxia does not implement PSO blob caching/validation in this slice.
- **Flags (`flags`)**: accepted/ignored without validation, matching slot 11. Observed value is `0`.
  No new `D3D12_PIPELINE_STATE_FLAGS` rejection rules or tool-only/stream-out behavior are invented.
- **Extensions**: Section 3 protocol (no parsing, no deref).
- **Error mapping (`E_OUTOFMEMORY` / `E_FAIL`)**: the shared compute-PSO core maps every shader
  compile failure and every `host.create_compute_pipeline` error—including
  `GpuError::OutOfMemory`—to `E_FAIL`, exactly as slot 10/11 do today. `E_OUTOFMEMORY` is not
  produced by the compute-PSO path. Rationale: issue #185 requires matching the public slot-11
  path and not regressing it; changing slot 11's mapping is out of scope, and splitting mappings
  between slot 11 and slot 62 would make the same failure origin-dependent. Tests inject
  `GpuError::OutOfMemory`, `Unsupported`, `InvalidArgument`, `OutOfRange`, `DeviceLost`, and
  assert `E_FAIL`, null output, and no create/destroy mismatch. If finer host-error mapping is
  desired later, it must change slot 11 and slot 62 together with evidence.
- **Output zeroing**: output is zeroed before device/descriptor validation on every writable path;
  only null and misaligned output pointers (which cannot be safely written) skip the write and
  return `E_POINTER`/`E_INVALIDARG` without dereferencing other arguments.

## 5. Shared compute-PSO core and reuse

### 5.1 Refactor of slot 11

Extract two cohesive helpers in `device.rs` from the current slot-11 body without changing slot
11's observable sequence:

1. `unsafe fn validate_compute_pipeline_state(desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) ->
   Result<(RootSignatureId, NyrsRootSignature), HRESULT>`:
   - checks shader pointer non-null and `byte_length != 0` -> `E_INVALIDARG`;
   - checks root signature pointer non-null and resolves via `ID3D12RootSignature::from_raw` ->
     `E_INVALIDARG`;
   - clones `parameters` and `static_samplers` into `NyrsRootSignature` and returns the root
     signature id. No host calls, no compilation.
2. `unsafe fn create_compute_pipeline_state_object(dev: &ID3D12Device, desc:
   &D3D12_COMPUTE_PIPELINE_STATE_DESC, root_signature: RootSignatureId, rs_meta: &NyrsRootSignature)
   -> Result<ComPtr<ID3D12PipelineState>, HRESULT>`:
   - creates bytecode slice from pointer/length;
   - `dev.state.shader_cache.get_or_compile_with_root(cs_bytes, ShaderStage::Compute,
     Some(rs_meta))` -> `E_FAIL` on error;
   - `dev.state.host.create_compute_pipeline(&pipe_desc)` -> `E_FAIL` on error;
   - returns `Ok(new_compute_pipeline(Arc::clone(&dev.state.host), id))`.

Slot 11 keeps its wrapper behavior byte-for-byte: `trace_device_slot(11, ...)`, null output ->
`E_POINTER` (no new alignment check), zero output, `from_raw(this)` (no new active-registry check),
null desc -> `E_INVALIDARG`, `&*desc`, call validation then creation, return errors unchanged
(`E_INVALIDARG` for descriptor/root-sig, `E_FAIL` for compile/host), and
`return_com_interface(pso, riid, pp_pipeline_state)` with the original raw `riid` pointer. No new
trace line is added to slot 11 and no test expectation changes.

Xbox slot 62 calls the same two helpers between extension validation and `riid` copy as ordered in
Section 4.1, so descriptor validation, shader cache/root metadata, Gantry matching, and cleanup are
shared rather than duplicated.

### 5.2 Shader cache, DXBC/DXIL, Gantry pipeline, COM lifetime

- `dev.state.shader_cache` is per-device (`Arc<ShaderCache>` created in
  `create_device_with_callbacks_and_origin`) and is shared by slots 10, 11, and now Xbox slot 62.
  `get_or_compile_with_root` handles SPIR-V, `NYXS`, and `DXBC` containers; DXBC containers with a
  `DXIL` chunk route to `dxil::compile_dxil_to_spirv_with_container`; DXBC/DXIL cache keys include
  the serialized root-signature metadata. No changes to `shader.rs`, `dxbc.rs`, `dxil.rs`,
  `shader_cache.rs`, or `root_sig.rs`.
- Root signature metadata clones `rs.state.parameters`/`static_samplers` exactly like slot 11;
  root signature must remain alive at pipeline creation as today (no ownership change).
- `ComputePipelineDesc`, `ShaderDesc`, `ShaderCode::Spirv`, `ShaderStage::Compute`, `"main"` entry
  point, and `host.create_compute_pipeline` are identical to slot 11. No Gantry changes.
- `new_compute_pipeline` creates `PipelineState { host, kind: PipelineKind::Compute(id) }` with
  refcount 1 and `IIDS = [ID3D12OBJECT, ID3D12_DEVICE_CHILD, ID3D12PAGEABLE,
  ID3D12PIPELINE_STATE]` plus `IID_IUNKNOWN` special case. `PipelineState::drop` calls
  `host.destroy_compute_pipeline(id)` once. `return_com_interface` owns the local `ComPtr` until QI
  succeeds or drops; no change to `pipeline.rs` or `com.rs` is needed.

### 5.3 Files intentionally not needing production changes

`pipeline.rs` (compute PSO COM object, Drop, IIDS already complete), `com.rs`
(`IID_ID3D12PIPELINE_STATE`, `return_com_interface`, `ComImpl`, QI trace already present),
`types.rs` (`D3D12_COMPUTE_PIPELINE_STATE_DESC`/`D3D12_SHADER_BYTECODE` already exist with
compatible offsets), `root_sig.rs`, `shader.rs`, `shader_cache.rs`, `dxbc.rs`, `dxil.rs`,
`xbox_device.rs` (discovery slots 80..143 unchanged), `lib.rs`, `exports.rs`, `nyxia-app`,
`nyxia-hle`, Gantry, Cargo files.

## 6. Diagnostics

Add two functions to `crates/nyxia-d3d12/src/trace.rs`, patterned on the slot-127/133 Xbox
formatters/emitters:

- `#[must_use] pub fn format_xbox_create_compute_pipeline_state_x_trace(...) -> String`
- `pub fn trace_xbox_create_compute_pipeline_state_x(...)`:
  - first checks `if !d3d12_trace_enabled() { return; }` (no formatting/atomics when disabled);
  - uses `static EMITTED: AtomicU32 = AtomicU32::new(0);` and
    `if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 { return; }` for a 64-line per-process cap;
  - emits one `eprintln!("{formatted}")` line.

Inputs are already-copied scalars/snapshots only:

```rust
pub fn trace_xbox_create_compute_pipeline_state_x(
    this: *mut c_void,
    extension_count: u32,
    extensions_present: bool,
    desc: Option<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
    riid: Option<&GUID>,
    pp_pipeline_state_present: bool,
    hr: HRESULT,
)
```

Proposed deterministic line format (example values synthetic):

```text
[nyxia-d3d12] CreateComputePipelineStateX(slot=62, this=0x1000, extensions={count=0, ptr=null}, desc={rootSig=present, csBytes=128, nodeMask=0x0, cachedPso=null, flags=0x0}, riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}, ppPipelineState=present) -> hr=0x00000000 (S_OK)
```

Formatting rules:

- `desc=none` if `desc` is `None`; otherwise only scalar summary fields and presence booleans:
  `rootSig=present|null` (`root_signature.is_null()`), `csBytes=<byte_length>`,
  `nodeMask=<node_mask>`, `cachedPso=present|null` (`cached_pso.is_null()`), `flags=<flags:#x>`.
  Never print shader bytecode bytes, cached PSO bytes, or pointer addresses of
  `root_signature`/`cs.shader_bytecode`/`cached_pso`; never dereference them.
- `extensions={count=N, ptr=present|null}`: only the copied count and presence boolean; never print
  or read extension memory.
- `riid=` via existing `format_iid` (`null`, known name + canonical GUID, or `unknown {uuid}`); no
  guest memory read by the formatter.
- `ppPipelineState=present|null` from the raw argument presence; `this` as opaque pointer;
  `hr=` via `format_hr`.
- Dedicated trace is emitted for every Xbox slot-62 call (including early validation refusals) up
  to the 64-line cap; the wrapper passes already-validated/copied values and `None` for desc/riid
  not yet read. Slot first-hit naming caveat is in Section 2.4.
- No raw logs, title/module names, addresses/RVAs, or paths are committed; trace output is stderr
  only and tests assert privacy properties via synthetic values.

## 7. Invariants and failure modes

### 7.1 Invariants

- **I1 - ABI/layout:** `ID3D12DeviceSlot62Fn` accepts `this` (`rcx`), 3 register words (`rdx`,
  `r8`, `r9`), and 2 stack words (`[rsp+0x28]`, `[rsp+0x30]`) returning `HRESULT`; Xbox `r8` is
  truncated to `u32`. `ID3D12DeviceVtbl` remains 1152 bytes, align 8, slot 62 field
  `create_state_object` at byte offset 496, discovery field at 640 with 64 slots; 80 public slots
  remain distinct and non-null.
- **I2 - Origin dispatch:** `DEVICE_VTBL` slot 62 is the public `CreateStateObject` `E_NOTIMPL`
  stub (never dereferences any arg, output untouched); `XBOX_DEVICE_VTBL` slot 62 is
  `dev_xbox_create_compute_pipeline_state_x`; Xbox handler rejects null/inactive/Windows-origin
  `this` with `E_INVALIDARG` before dereference; no other vtable slot or Windows behavior changes.
- **I3 - Validation/error ordering:** exact Section 4.1 order; null output -> `E_POINTER`;
  misaligned output -> `E_INVALIDARG` without write; output zeroed before device/desc validation;
  extension protocol exact; descriptor/root-sig errors -> `E_INVALIDARG`; compile/host errors
  (including `OutOfMemory`) -> `E_FAIL`; QI bad IID -> `E_NOINTERFACE`; null `riid` -> `S_OK` raw
  pointer; slot 11 unchanged.
- **I4 - No unvalidated dereference:** `this` checked by live-device registry before `from_raw`;
  output checked null/aligned before write; `desc` copied once unaligned (56 bytes) only when
  non-null; shader slice only after non-null/nonzero length; root signature null-checked before
  `from_raw`; `riid` copied unaligned only after all validation/compile/host success; extension
  pointer never dereferenced for any count; cached PSO pointer never dereferenced; Windows stub
  never dereferences anything.
- **I5 - COM/lifecycle cleanup:** host `create_compute_pipeline` called at most once per call;
  `new_compute_pipeline` transfers ownership to returned `ComPtr`; `return_com_interface` QI
  success net refcount 1 / QI failure drops and destroys once; null-`riid` raw pointer owns one ref
  and final release destroys once; validation/compile/host failures create no COM object and call
  no destroy; no leaks, double destroys, or stale output pointers.
- **I6 - Reuse/slot 11 regression:** both slots use shared descriptor-validation and
  pipeline-creation helpers; slot 11's trace, output ordering, error codes, raw-`riid` QI timing,
  host create sequence, and tests are unchanged; shader cache/root metadata/DXBC/DXIL/NYXS paths
  are exercised through the same helper.
- **I7 - Trace/privacy:** dedicated emitter is gated by `d3d12_trace_enabled()`, capped at 64 lines
  via atomic counter, deterministic pure formatter, no dereference/formatting of raw descriptor
  bytes, extension memory, or pointer addresses; slot first-hit naming implication documented.
- **I8 - Privacy/clean-room/gate:** no title/module names, raw logs, live addresses/RVAs, machine
  paths, session IDs, or copied external/private code; synthetic fixtures only; full local gate
  and privacy scan pass; live counts only in PR body.

### 7.2 Failure-mode summary

| Failure mode | Behavior |
|---|---|
| Null output pointer | `E_POINTER`, no write, no deref of other args |
| Misaligned output pointer | `E_INVALIDARG`, guard unchanged, no deref of other args |
| Null/inactive/forged/Windows-origin `this` | `E_INVALIDARG`, output zeroed if writable, no host/state change |
| Null desc / null or empty shader / null root signature | `E_INVALIDARG`, output null, no compile/host |
| Nonzero extension count + null pointer | `E_INVALIDARG`, output null, no compile/host, no deref |
| Nonzero extension count + non-null pointer | `E_NOTIMPL`, output null, no compile/host, pointer never read |
| Zero extension count + any pointer | Normal path; pointer never read |
| Malformed/unsupported/wrong-stage shader or DXBC/DXIL compile error | `E_FAIL`, output null, no host pipeline created |
| Host `create_compute_pipeline` error (any `GpuError`, incl. `OutOfMemory`) | `E_FAIL`, output null, no COM object or destroy call |
| Unsupported non-null IID | `E_NOINTERFACE`, output null, host pipeline destroyed exactly once |
| Null `riid` | `S_OK`, raw pointer refcount 1, release destroys exactly once |
| Final `Release` after supported IID | `destroy_compute_pipeline` called once |
| Windows-origin slot 62 call | `E_NOTIMPL` stub, args untouched/unread |
| Windows-origin slot 62 called before Xbox slot 62 in same process | Slot first-hit line names `CreateStateObject`; Xbox dedicated line still emitted |
| Trace disabled / beyond 64 calls | Silent/no panic; no formatting/atomics when disabled; cap enforced |

### 7.3 Formal-soundness checklist (Author verifies after implementation)

- [ ] ABI proof: `ID3D12DeviceSlot62Fn` 6-argument signature; `r8` low-32 truncation test; vtable
  size/align/offset/discovery invariants; raw slot-62 Xbox dispatch with 6 args; Windows stub
  unchanged behavior with 4 public args; no other slot offsets moved.
- [ ] Origin proof: behavioral Xbox success vs Windows `E_NOTIMPL`; forged direct handler call on
  Windows device `E_INVALIDARG`; no changes to slots 11/48/73/78/79/127/133 bindings; discovery
  tail unchanged.
- [ ] Validation-order proof: each error path in Section 4.1 tested with sentinels proving output
  zeroing, no unintended dereference, no host call; extension count/pointer matrix tested without
  faults; misaligned desc/riid/pp behavior tested.
- [ ] Reuse/slot-11 proof: shared validation/creation helpers used by slot 11 and Xbox slot 62;
  slot 11 valid/null-out/null-desc/null-shader/null-root/compile-fail/host-fail/QI paths tested
  unchanged; shader cache hits/misses/root-metadata cache key and DXBC/DXIL/NYXS paths tested.
- [ ] COM/lifetime proof: refcounts across QI/AddRef/Release; QI failure destroys once; null `riid`
  raw pointer destroys once; host error creates nothing and destroys nothing; no leaks/double
  destroys.
- [ ] Trace/privacy proof: formatter deterministic for populated/missing desc, known/unknown IID,
  zero/nonzero extensions, null/present pp, all HRESULTs; pointer/bytecode values absent; child
  process tests for enabled cap 64, disabled silent, Xbox-first and Windows-first slot naming;
  privacy scans clean.
- [ ] Gate/probe proof (Author local portion; post-merge probe deferred): full gate under atomic
  locks with shared target cache; privacy self-test 23/23 and scan 0 hits; no scratch files/logs
  committed; live counts only in PR description; no advancement claim before post-merge probe.

## 8. File-touch matrix and implementation order

| File | Planned change |
|---|---|
| `designs/xbox-compute-pipeline-state-x-plan.md` | This plan only; Author may append a privacy-safe addendum (gate/probe categories only, no raw logs/addresses/module names/title identifiers/machine paths/session IDs/pinned test counts). |
| `crates/nyxia-d3d12/src/device.rs` | Add `ID3D12DeviceSlot62Fn`; change slot 62 field type/docs; extend `device_vtbl!` with `$slot62`; wire `DEVICE_VTBL` to `dev_create_state_object` and `XBOX_DEVICE_VTBL` to `dev_xbox_create_compute_pipeline_state_x`; extract shared compute-PSO validation/creation helpers from slot 11 with slot 11 observable behavior preserved; add Xbox slot-62 wrapper, trace snapshot, and inner handler per Section 4.1; import new trace functions. No changes to resource slots or other handlers. |
| `crates/nyxia-d3d12/src/device_stubs.rs` | Replace `hresult_notimpl_stub!(dev_create_state_object, 62, "CreateStateObject")` with an explicit ABI-widened 6-word `E_NOTIMPL` stub matching `ID3D12DeviceSlot62Fn`, tracing `trace_device_slot(62, "CreateStateObject", this)` and never dereferencing args. All other stubs unchanged. |
| `crates/nyxia-d3d12/src/trace.rs` | Add `format_xbox_create_compute_pipeline_state_x_trace` + gated 64-cap `trace_xbox_create_compute_pipeline_state_x`; import `D3D12_COMPUTE_PIPELINE_STATE_DESC`; add synthetic formatter unit tests. Existing formatters/gates/caps unchanged. |
| `crates/nyxia-d3d12/tests/device_62_tests.rs` (new) | Synthetic `PipelineTestHost` wrapper over `MockHost` recording compute pipeline create/destroy calls and injectable `GpuError`; full test matrix in Section 9, including child-process trace tests. |
| Existing test files | No edits expected; `xbox_device_tests.rs`, `mock_bridge_tests.rs`, `vk_bridge_e2e.rs`, `device_78_79_tests.rs`, `device_127_tests.rs`, `device_133_tests.rs`, `shader_cache_tests.rs`, `dxil_tests.rs`, `dxbc_tests.rs`, and all others must remain green unchanged. |

No-touch list: `pipeline.rs`, `com.rs`, `types.rs`, `root_sig.rs`, `shader.rs`, `shader_cache.rs`,
`dxbc.rs`, `dxil.rs`, `xbox_device.rs`, `lib.rs`, `exports.rs`, `resource.rs`, `heap.rs`,
`cmdlist.rs`, `queue.rs`, `nyxia-app/**`, `nyxia-hle/**`, Gantry crates, `Cargo.toml`,
`Cargo.lock`, `AGENTS.md`, `README.md`, `THIRD_PARTY.md`, `tools/**`, prior design plans.

Implementation order: (1) add slot-62 type alias/macro/field type + Windows widened stub;
(2) extract shared slot-11 helpers and confirm slot 11 behavior unchanged; (3) implement Xbox
slot-62 handler/extension protocol/inner helper; (4) add trace formatter/emitter; (5) add synthetic
tests; (6) run full local gate and privacy scans; (7) update plan addendum if needed (privacy-safe
categories only).

## 9. Synthetic test matrix (`crates/nyxia-d3d12/tests/device_62_tests.rs`)

All tests are deterministic, synthetic, and cross-platform/all-target (same `extern "win64"` test
pattern as existing `device_78_79_tests.rs`; no Windows-only APIs, no GPU, no title/asset data).

Test harness:
- `PipelineTestHost` wraps `MockHost` (same forwarding pattern as `ResourceTestHost`), forwards
  `create_root_signature`/`destroy_root_signature` to inner `MockHost`, records every
  `create_compute_pipeline` call (count and captured root signature/descriptor summary or SPIR-V
  words), records every `destroy_compute_pipeline(id)`, and supports injecting a `GpuError` for
  `create_compute_pipeline` (returned before delegating); on success delegates to `MockHost` so
  root-signature ids validate.
- Device helpers: `with_xbox_device` via `D3D12XboxCreateDevice` with entered
  `D3D12RuntimeContext` (`IID_ID3D12DEVICE11`), `with_windows_device` via `win64_d3d12_create_device`;
  raw slot dispatch using slot 62/11/16 vtable pointers; COM helpers mirroring existing tests.
- Synthetic shader/root-signature fixtures: synthetic NYXS compute package (hand-assembled GFX10.3
  words as in existing `mock_bridge_tests.rs`), existing checked-in synthetic/public DXC-shape DXIL
  compute fixture `fixtures/fill_cs_6_0.dxil` with a synthetic NYRS root signature containing one
  UAV root parameter at register 0 (as in `dxil_tests.rs`), and a synthetic DXBC SM5 compute
  container built in-test with the existing minimal SM5 compute instruction pattern. Root
  signatures are created through slot 16 using encoded NYRS bytes and kept alive until after PSO
  creation, then released.

1. **Vtable layout and origin dispatch invariants:**
   - `size_of::<ID3D12DeviceVtbl>() == 1152`, `align_of == 8`, `offset_of!(..., create_state_object)
     == 62 * 8 == 496`, discovery offset 640/size 512, all 144 slots non-null; public prefix and
     discovery region unchanged.
   - Xbox device raw slot 62 with valid desc + zero ext/null + `IID_ID3D12PIPELINE_STATE` returns
     `S_OK`; Windows device raw slot 62 with public `CreateStateObject`-style args (valid-looking
     desc pointer, readable GUID pointer, output sentinel) returns `E_NOTIMPL`, does not modify
     output, and works with null/sentinel pointers without dereference; direct call to captured
     Xbox slot-62 function pointer with Windows-origin device returns `E_INVALIDARG`, output null,
     no host calls.
2. **Xbox slot 62 observed-shape success, host call, cache, COM/QI/lifetime:**
   - Valid compute desc (root sig created via slot 16, synthetic NYXS shader, node mask 0, cached
     PSO null/0, flags 0), `extension_count = 0`, `extensions = null`, `IID_ID3D12PIPELINE_STATE`,
     aligned pre-filled output -> `S_OK`, non-null output, output points to `ID3D12PipelineState`
     with `PipelineKind::Compute`; `PipelineTestHost` recorded exactly one `create_compute_pipeline`
     with the expected root signature id and Compute stage; shader cache miss count incremented;
     QI to `ID3D12PIPELINE_STATE`, `ID3D12OBJECT`, `ID3D12DEVICE_CHILD`, `ID3D12PAGEABLE`,
     `IID_IUNKNOWN` returns `S_OK` same pointer and increments refcount, release each extra ref;
     final release returns 0 and records exactly one `destroy_compute_pipeline` with matching id;
     no double destroy.
   - Same shader/root sig second call after release -> `S_OK`, shader cache hit (no new cache
     entry); create a second root signature with different parameters and call same DXBC/DXIL
     container -> cache miss/new entry (proves root metadata participates in cache key).
   - QI failure after successful pipeline creation (`IID_ID3D12HEAP`/bogus GUID) -> `E_NOINTERFACE`,
     output null, host pipeline destroyed exactly once, no leak.
   - Null `riid` -> `S_OK` raw object pointer, release destroys once.
   - Supported DXIL compute fixture + UAV root signature -> `S_OK`; synthetic DXBC SM5 compute
     container -> `S_OK`; both prove shared cache/root/DXBC/DXIL path.
   - Misaligned desc pointer (guarded byte buffer +1) and misaligned `riid` pointer (guarded byte
     buffer +1) succeed via unaligned copies; misaligned output pointer (guarded +1) -> `E_INVALIDARG`
     with guard bytes unchanged.
3. **Xbox slot 62 validation errors/order and no-deref sentinels:**
   - Null output pointer with null this/desc/sentinel `riid`/bogus extensions -> `E_POINTER`.
   - Null, unregistered/forged, and Windows-origin `this` with writable out -> `E_INVALIDARG`, out
     zeroed; sentinel `desc`/`riid`/extensions pointers never dereferenced.
   - Null desc with valid out -> `E_INVALIDARG`, out null, no host call; null shader pointer; zero
     byte length; null root signature -> each `E_INVALIDARG`, out null, no compile/host; sentinel
     `riid` and extension pointers not dereferenced on these paths.
   - Malformed/unsupported shader bytes, `NYXS` wrong-stage package, DXBC/DXIL compile failure ->
     `E_FAIL`, out null, no host create/destroy; sentinel `riid` not dereferenced.
   - Host failure injection for `GpuError::OutOfMemory`, `Unsupported`, `InvalidArgument`,
     `OutOfRange`, `DeviceLost` -> `E_FAIL` (explicit documented slot-11 mapping; no `E_OUTOFMEMORY`
     emitted), out null, `create_calls` observed but no id retained, `destroyed` empty, no COM object.
   - Bad non-null IID (`IID_ID3D12HEAP`/bogus readable GUID) -> `E_NOINTERFACE`, out null, one
     destroy; null `riid` case covered in item 2.
4. **Extension argument handling and no-dereference proof:**
   - count `0` + null pointer -> success.
   - count `0` + non-null unmapped sentinel (e.g., `0x1` / `usize::MAX` cast pointer) and count `0`
     + guarded buffer pointer -> success, pointer contents untouched, no crash.
   - count `1`/`2`/`u32::MAX` + null pointer -> `E_INVALIDARG`, out null, no compile/host.
   - count `1`/`2` + non-null unmapped sentinel pointer -> `E_NOTIMPL`, out null, no compile/host,
     no crash (proves no dereference).
   - raw register call with upper bits set in `r8` (`0x1_0000_0000` low count 0; `0x1_0000_0001`
     low count 1) proves low-32 truncation: low 0 accepts sentinel pointer; low 1 returns
     `E_NOTIMPL` or `E_INVALIDARG` per pointer nullity.
5. **Slot 11 regression and existing boundaries:**
   - Same valid desc/root/shader via public slot 11 on both Windows and Xbox devices -> `S_OK`,
     one host create, release destroys once; null out -> `E_POINTER`; null desc -> `E_INVALIDARG`;
     null/empty shader -> `E_INVALIDARG`; null root sig -> `E_INVALIDARG`; malformed shader and host
     error -> `E_FAIL`; QI failure -> `E_NOINTERFACE` with one destroy; slot 11 output/trace/host
     behavior identical to baseline.
   - Slot 62 calls do not alter slot 11, slot 127, slot 133, slot 78/79 bindings or feature
     reporting; `xbox_device_tests.rs` raw-dispatch expectations (including Windows slot 62 still
     in `E_NOTIMPL` list) remain green.
6. **Trace formatter and gating/cap tests:**
   - Unit/integration formatter assertions with synthetic values: exact deterministic line for
     observed shape (`slot=62`, `this=0x1000`, `extensions={count=0, ptr=null}`,
     `desc={rootSig=present, csBytes=128, nodeMask=0x0, cachedPso=null, flags=0x0}`,
     `riid=ID3D12PipelineState {765a30f3-f624-4c6f-a828-ace948622445}`, `ppPipelineState=present`,
     `hr=0x00000000 (S_OK)`); missing desc (`desc=none`), null/unknown IID, nonzero extension
     count/present, null output, `E_POINTER`/`E_INVALIDARG`/`E_NOTIMPL`/`E_FAIL`/`E_NOINTERFACE`
     cases; assert synthetic pointer values inside desc (e.g., root-sig/bytecode/cached-PSO
     sentinel addresses) and guarded extension buffer bytes never appear in the line.
   - Child-process mode(s) with `NYXIA_TRACE_D3D12=1`: Xbox-first child performs one valid slot 62
     call then 70 invalid-device early-refusal calls -> dedicated
     `CreateComputePipelineStateX(slot=62,` lines capped at 64, first contains observed fields and
     `hr=0x00000000 (S_OK)`, slot first-hit `ID3D12Device.slot[62] CreateComputePipelineStateX`
     appears exactly once; disabled child (env removed) emits zero `[nyxia-d3d12]` lines and still
     reaches completion marker. Windows-first child calls Windows slot 62 first (returns
     `E_NOTIMPL`) then Xbox slot 62 -> slot first-hit line says `CreateStateObject` once, dedicated
     Xbox line still emitted. No in-process env mutation of the `OnceLock` trace gate.

## 10. Verification, lock, privacy, and cleanup plan

The 0-CPU Planner ran no builds/tests/GPU probes/locks. The Author runs the full gate on the final
implementation head from this worktree using the MSVC Rust toolchain only and the shared workspace
Cargo target cache configured through `CARGO_TARGET_DIR` (the shared `target-nyxia` output directory,
not a new per-worktree `target/`). Acquire `cpu-heavy.lock` atomically (exclusive `mkdir`/exclusive
creation) before any local `cargo fmt --check`, `cargo doc`, `cargo check`, `cargo test`, or
`cargo build`, and release it in a `finally` block. Acquire `heavy.lock` atomically before the GPU
release smoke run or any live probe (one GPU process at a time) and release in `finally`; hold both
if a cargo command launches the GPU process. PowerShell 5.1 has no `&&`/`||`: issue one command per
line, check `$LASTEXITCODE`/`$?`, and fail on nonzero. Do not run `cargo fmt --all` to rewrite
untouched files; `cargo fmt --all -- --check` is the gate and only changed Rust files may be
formatted if needed. Set `VK_LOADER_LAYERS_DISABLE=~implicit~` for validation/smoke if implicit
Vulkan layers interfere with `VK_LAYER_KHRONOS_validation`.

Commands (cargo commands under `cpu-heavy.lock`; smoke under `heavy.lock`):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
# If documented pre-existing parallel-test races/flakes appear, rerun serial test-thread mode
# (e.g. RUST_TEST_THREADS=1 or documented serial mode) under the lock; do not edit test code to
# work around pre-existing flakes; report only flake categories in the PR body.
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock if cargo launches the GPU process):
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: every command exits 0; fmt/doc/check/tests green; release smoke with `--device 0
--validation` reports `validation_errors=0`; privacy self-test passes 23/23 and repository scan
reports `RESULT PASS` / `0 hit(s)`. Also verify `cargo test --workspace --locked` on the final head
so all four GitHub-hosted CI jobs (`linux-check`, `windows-check`, `linux-lavapipe`, `privacy`) are
expected to pass. Never pin exact workspace test counts in tracked docs, plans, AGENTS, or README;
record live test counts only in the PR description/release notes. Ensure no scratch logs, temporary
diagnostic files, or build artifacts are left in the repository; release both locks in `finally`
and run the privacy scan after the plan addendum (if any) and all changed files are final.

## 11. Post-merge privacy-safe live probe plan

After this slice is squash-merged and the branch/worktree is cleaned up:

1. Check out merged `main` cleanly and build a debug `nyxia-app` under `cpu-heavy.lock` with the
   MSVC toolchain and shared `CARGO_TARGET_DIR`; no scratch instrumentation or modified source in
   the committed tree.
2. Run the live entry probe (`--boot-probe --stage entry`) under `heavy.lock` with
   `VK_LOADER_LAYERS_DISABLE=~implicit~`; keep any raw stderr logs in a private scratch location
   outside the repository and never paste raw logs/addresses/module names/title identifiers/paths/
   session IDs into repository files, issues, or PR text.
3. Report only privacy-safe categories: whether the slot-62 handler trace appears with
   `CreateComputePipelineStateX(slot=62, ...)`, `extensions={count=0, ptr=null}`,
   `riid=ID3D12PipelineState`, and `hr=0x00000000 (S_OK)`; whether the prior slot-62 `E_NOTIMPL` /
   C++ throw / guest `BREAKPOINT` chain clears; the next public API boundary or breakpoint/fault
   category reached (slot/public method/HRESULT category only); validation errors summary; zero
   host/external VEH faults and zero guest `ACCESS_VIOLATION` status. Do not claim slot-62
   clearance or boundary advancement before the probe confirms it.
4. If a new boundary appears, record only its privacy-safe slot/API/HRESULT/fault category in the
   PR/issue follow-up and defer further slots to new slices.

## 12. Risks, open notes, and deferred items

- **Extension semantics:** nonzero console shader extensions are refused with `E_NOTIMPL` (or
  `E_INVALIDARG` for count > 0 with null pointer); no parsing is implemented. If a future observed
  call uses nonzero extensions, a new issue must establish a privacy-safe contract before any
  parsing is added.
- **Error granularity:** host `create_compute_pipeline` failures including `OutOfMemory` map to
  `E_FAIL` to preserve slot 11. A later slice may introduce `GpuError`-aware mapping for both slot
  11 and slot 62 together if required.
- **Root signature pointer contract:** non-null root-signature pointers are assumed live COM
  objects as in slot 11; there is no root-signature registry in this slice, and tests only use
  synthetic live root signatures or null.
- **Post-merge probe uncertainty:** the guest may hit another public or console boundary after
  slot 62 succeeds; that is expected bring-up and out of scope for this slice (no invented slot
  mapping beyond observed slot 62).
- This plan is the only Planner artifact; no code or existing files were modified.
