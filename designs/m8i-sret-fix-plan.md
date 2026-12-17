# M8I follow-up (#125) plan: dual-convention sret for struct-returning `ID3D12Device` slots

- Issue: #125
- Branch: `fix/125-m8i-sret-fix` (base `c553750`)
- Scope: `crates/nyxia-d3d12` (device vtable/handlers, device stubs, new private registry module, tests) and a short revision note in `designs/m8i-xbox-d3d12-device-plan.md`.
- Planner role: 0-CPU, read-only; this plan is the only artifact written; no build, test, GPU, or git-staging command was run.
- Clean-room statement: evidence is the repository's own code and live scratch-probe placement observations stated by pointer role only (guest stack sret buffer vs live device COM `this`), plus public Win64/MSVC C++ ABI rules. No raw live logs, pointer addresses, title/archive names, machine/ROM paths, session IDs, or third-party/emulator content are reproduced here.

## 1. Root cause and exact ABI

### 1.1 Root cause at `c553750`

- Slots 25, 26, 56, 68 are modeled as MSVC x64 C++ instance methods: `(rcx = this, rdx = result, r8 = arg3, r9 = arg4, stack = arg5/arg6)`.
- The live guest uses the Win64 **sret-first** convention for all four slots: `rcx = hidden result buffer, rdx = device this, r8/r9/stack = normal args`, return result pointer in `rax`.
- Live failure chain at `c553750`: `D3D12XboxCreateDevice`/`QueryInterface(ID3D12Device11)` succeed; the guest calls slot 26 `GetCustomHeapProperties` with `rcx` = guest stack result buffer and `rdx` = live device COM pointer. The slot treats `rdx` as the result buffer and writes `D3D12_HEAP_PROPERTIES` (first field heap type `1`) over the device object's vtable word; the next guest virtual dispatch loads vtable pointer `1` and faults reading `[1 + 0xD0]` -> guest `ACCESS_VIOLATION`.
- Before the PR #124 follow-up the handlers were Rust `extern "win64" fn(this, ...) -> Aggregate`; Rust's own hidden sret was in `rcx` with `this` shifted to `rdx`, which matched the live guest. The follow-up transposed the model to MSVC member order; this slice restores the live placement while also accepting MSVC member order.
- Only the first two argument registers swap between the conventions; all user arguments after the two pointers stay in the same registers/stack slots. That makes one two-pointer vtable signature sufficient for both conventions.
- Other device-vtable check: within `ID3D12DeviceVtbl`, only slots 25, 26, 56, 68 return aggregates larger than 8 bytes by value. Slot 43 `GetAdapterLuid` returns a pointer (`*mut LUID`) with `(this, ret_val)` and is unaffected. Aggregate-returning getters on other vtables (`queue.rs` `GetDesc`, `resource.rs` `GetDesc`, etc.) are out of scope and untouched (pitfall 7).

### 1.2 Register/stack map for the four slots

Common Win64 frame: `rcx = arg1`, `rdx = arg2`, `r8d = arg3`, `r9d = arg4`, `arg5 = [rsp+0x28]`, `arg6 = [rsp+0x30]`; return pointer in `rax`. Both conventions keep `r8`, `r9`, `arg5`, `arg6` identical; only `rcx`/`rdx` roles are swapped.

| Slot | Method | Guest sret-first (live): `rcx` / `rdx` | MSVC C++ member: `rcx` / `rdx` | `r8d` (arg3) | `r9d` (arg4) | `[rsp+0x28]` (arg5) | `[rsp+0x30]` (arg6) | `rax` |
|---:|---|---|---|---|---|---|---|---|
| 25 | `GetResourceAllocationInfo` | result buffer (`*mut D3D12_RESOURCE_ALLOCATION_INFO`, 16 B) / `this` | `this` / result buffer | `VisibleNodeMask: u32` | `NumResourceDescs: u32` | `pResourceDescs: *const D3D12_RESOURCE_DESC` | — | `result` or null |
| 26 | `GetCustomHeapProperties` | result buffer (`*mut D3D12_HEAP_PROPERTIES`, 20 B) / `this` | `this` / result buffer | `NodeMask: u32` | `HeapType: D3D12_HEAP_TYPE` (`u32` alias) | — | — | `result` or null |
| 56 | `GetResourceAllocationInfo1` | result buffer (`*mut D3D12_RESOURCE_ALLOCATION_INFO`, 16 B) / `this` | `this` / result buffer | `VisibleNodeMask: u32` | `NumResourceDescs: u32` | `pResourceDescs: *const D3D12_RESOURCE_DESC` | `pResourceAllocationInfo1: *mut c_void` (never read or written) | `result` or null |
| 68 | `GetResourceAllocationInfo2` | result buffer (`*mut D3D12_RESOURCE_ALLOCATION_INFO`, 16 B) / `this` | `this` / result buffer | `VisibleNodeMask: u32` | `NumResourceDescs: u32` | `pResourceDescs: *const c_void` | `pResourceAllocationInfo1: *mut c_void` (never read or written) | `result` or null |

Vtable field types become `unsafe extern "win64" fn(*mut c_void, *mut c_void, <remaining args>) -> *mut Aggregate` for all four slots. Field names, order, offsets, vtable size (1152), and discovery region stay unchanged.

Post-resolution semantics (unchanged from the current values except invalid `this` handling):

- **Slot 25**: valid/null-or-unregistered device: if `this_is_device` is false, write default `D3D12_RESOURCE_ALLOCATION_INFO { 0, 0 }` through result and return result (never dereference `this`); if device valid: `NumResourceDescs == 0 || pResourceDescs.is_null()` -> default `{ 0, 0 }`; conversion error -> sentinel `{ u64::MAX, 0 }`; otherwise computed size/alignment as today.
- **Slot 26**: `UPLOAD -> UPLOAD`, `READBACK -> READBACK`, everything else (including `DEFAULT`, `CUSTOM = 4`, unknown) -> `DEFAULT`; `cpu_page_property = 0`, `memory_pool_preference = 0`, `creation_node_mask = node_mask`, `visible_node_mask = node_mask`. No device state needed; `this` only traced.
- **Slots 56 and 68**: always write sentinel `{ u64::MAX, 0 }` through result; never read `pResourceDescs`; never touch `pResourceAllocationInfo1`; no device state needed; `this` only traced.

## 2. Registry design

### 2.1 Data structure and resolution

New private module `crates/nyxia-d3d12/src/device_registry.rs` (declared as `mod device_registry;` in `lib.rs`, same pattern as `mod device_stubs;`), std-only, no new dependencies.

- `struct ActiveDevices { inner: RwLock<HashSet<usize>> }`; one process-wide `static ACTIVE_DEVICES: OnceLock<ActiveDevices>` initialized lazily with `HashSet::new()`.
- Methods: `register(this: usize)` (ignore 0, `write()` insert), `unregister(this: usize)` (ignore 0, `write()` remove; absent is no-op), `contains(this: usize) -> bool` (false for 0, `read()` contains), and `resolve(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedSret`.
- `ResolvedSret` is a plain `Copy` value: `{ this: *mut c_void, result: *mut c_void, this_is_device: bool, result_refused_device: bool }`.
- `resolve` takes one `read()` guard, computes `a1_is_device = a1 != 0 && set.contains(&a1)` and `a2_is_device = a2 != 0 && set.contains(&a2)`, then drops the guard before branching:
  - If `a1_is_device`: `this = arg1`, `this_is_device = true`; if `a2_is_device` then **refuse** (`result = null`, `result_refused_device = true`), else `result = arg2`.
  - Otherwise (live sret-first path): `result = arg1`, `this = arg2`, `this_is_device = a2_is_device`, `result_refused_device = false`.
- Public crate entry points: `register_device(*mut c_void)`, `unregister_device(*mut c_void)`, `is_active_device(*const c_void) -> bool`, `resolve_sret_call(arg1, arg2) -> ResolvedSret`.
- **No invalid dereference**: registry operations only cast pointers to `usize` for set lookup/insert/remove; they never read through a pointer, call `from_raw`, trace, or lock anything else. The pointers later dereferenced/written are the original argument pointers (provenance preserved). `ID3D12Device::from_raw(this)` is called in slot 25 only when `this_is_device` is true; slots 26/56/68 never dereference `this`.
- **No lock held across work**: every method grabs the guard, performs the set operation, and releases it before returning. Tracing, alignment checks, device dereference, host calls, and aggregate writes happen after the lock is released.

### 2.2 Add/remove lifecycle and Drop safety

- Add a **private** field to `DeviceState`: `com_this: AtomicUsize` (initialized to 0); all existing fields stay `pub`. Verified in the workspace: the only `DeviceState` literal is `device.rs:625` inside `create_device_with_event_signaler`, so a private field removes external literal construction and guarantees single registration path. (Tests only use `DeviceState::IIDS`.)
- In `create_device_with_event_signaler`:
  1. `let dev = ComObject::new(&DEVICE_VTBL, DeviceState { ...existing fields..., com_this: AtomicUsize::new(0) });`
  2. `let this = dev.as_void_ptr() as usize;` (equals heap COM `this`; QI returns the same pointer).
  3. `dev.state.com_this.store(this, Ordering::Release);` then `device_registry::register_device(this as *mut c_void);` before returning `dev`. No guest-visible pointer exists before this point, so no call can arrive unregistered.
- `impl Drop for DeviceState`: load `com_this` with `Ordering::Acquire`; if non-zero call `unregister_device`. Register/store ordering is unwind-safe: if something unwound after the store, `Drop` removes an absent key harmlessly.
- Refcount/drop ordering (`com.rs:594-611`): `ComObject::release` frees with `drop(Box::from_raw(this as *mut Self))` when prev == 1; `DeviceState::drop` runs before its fields (`host`, caches, arcs) are dropped. `ComObject` itself has no `Drop`. Therefore the pointer is unregistered exactly when the COM object is destroyed.
- Path coverage: `create_device`, `d3d12_create_device` (null `riid` transfers ownership via `into_raw`; stays registered until guest `Release` hits 0), `win64_d3d12_create_device`, `win64_d3d12_xbox_create_device` (QI failure drops local ref to 0 -> unregistered; success leaves guest refcount 1 -> registered). No other constructor exists.

### 2.3 Concurrency, poison, and performance

- `RwLock` read for `contains`/`resolve` (read-mostly), write for register/unregister. Every lock acquisition uses `.unwrap_or_else(|e| e.into_inner())`; no `unwrap`, no panic while holding the lock, no `debug_assert` inside the guard. Poisoned locks recover cleanly (this also covers `Drop` during unwind).
- Registry lock is a leaf lock: never held while tracing, calling host methods, taking other locks, or touching caller memory; no reentrancy/deadlock path.
- `DeviceState` remains `Send + Sync` (`AtomicUsize` is `Send + Sync`; `Drop` adds no bound), so `ComObject`/`ComPtr` auto-traits are unchanged.
- Performance: one uncontended read lock + `usize` HashSet lookup per call to the four struct-returning slots only; two write-lock operations per device lifetime; zero cost on all other device slots and no allocation on lookup.
- Multiple live devices and parallel tests: membership is per pointer; dropping one device removes only its key. Test-created devices go through the same constructor and automatically register/unregister; tests run in parallel against the global set, so tests must only assert `is_active_device(own_ptr)` and never global count/empty. Address reuse after drop is safe (old key removed before memory free; new device inserts new address).

### 2.4 Null, refusal, and write safety rules

Every slot after `resolve_sret_call`:

1. Trace with resolved `call.this` (actual device pointer, or the pointer classified as `this` when unregistered).
2. If `result` is null -> return null, no write.
3. If `result` is not aligned to `align_of::<Aggregate>()` -> return null, no write (prevents host UB and avoids writes to obvious sentinel/misaligned pointers).
4. Slot 25: if `!call.this_is_device` -> write default aggregate through result, return result (no deref of `this`). Otherwise `ID3D12Device::from_raw(call.this)` (safe, registry-verified live device held by caller ref) and normal compute.
5. Slots 26/56/68 never consult/deref `this`; they only need the result pointer.
6. Write the aggregate only via the checked `result` pointer and return that same pointer. Never write `call.this`; `result` was already checked not to be a registered device pointer by step 1 resolution.

Refusal/null matrix:

| `arg1` (rcx) | `arg2` (rdx) | Resolution | Result |
|---|---|---|---|
| registered device A | non-device buffer | this=A, result=buffer (MSVC) | write via buffer, return buffer |
| registered device A | null | this=A, result=null | return null, no write |
| registered device A | registered device B (or A) | this=A, result refused | return null, no write; A and B headers untouched |
| registered device A | aligned garbage (non-device) | this=A, result=garbage | caller out-buffer contract violated (same trust as any COM sret out param); not reachable with valid guests/tests |
| non-device buffer/null | registered device B | this=B, result=arg1 (sret-first live) | write via buffer if non-null/aligned; slot 25 uses B; 26/56/68 ignore B |
| non-device buffer | null/unregistered | this=arg2, result=buffer | slot 25 writes default if `this` null/unregistered; 26/56/68 write normal values; no deref of `arg2` |
| null | buffer | this=buffer, result=null | return null, no write (old MSVC null-`this` test changes; see section 6) |
| null | null | this=null, result=null | return null, no write, no panic |

Inherent ambiguity: a non-null, aligned, unregistered `arg1` is indistinguishable from a caller result buffer, so it is trusted as writable output when not a registered device. This is exactly the sret-first live contract and matches prior out-parameter trust; the only memory written is the result buffer, and `this` is never written.

## 3. Exact code changes and file-touch matrix

### 3.1 Code changes

- **`src/device_registry.rs` (new)**: registry, `ResolvedSret`, resolution logic, poison-tolerant methods, `#[cfg(test)]` unit tests on a local `ActiveDevices` instance (no global pollution).
- **`src/lib.rs`**: add `mod device_registry;` only (one line; stay thin; no re-exports required because tests use `nyxia_d3d12::device::is_active_device`).
- **`src/device.rs`**:
  - Import `std::sync::atomic::{AtomicUsize, Ordering}` and `crate::device_registry` (and `align_of`).
  - Update docs + field types for `get_resource_allocation_info`, `get_custom_heap_properties`, `get_resource_allocation_info1`, `get_resource_allocation_info2` to `fn(*mut c_void, *mut c_void, ...) -> *mut Aggregate`; keep field names/order.
  - `DeviceState`: add private `com_this: AtomicUsize`; add `impl Drop for DeviceState`.
  - `create_device_with_event_signaler`: store `com_this` and register after `ComObject::new`, before returning.
  - Add `pub fn is_active_device(this: *const c_void) -> bool` (documented pointer-value-only diagnostic/test hook, no deref).
  - Rewrite `dev_get_resource_allocation_info` dual-convention: resolve, trace `call.this`, alignment/null check, gate device use on `this_is_device`, existing compute/default/sentinel paths writing through typed `result`, return `result`.
- **`src/device_stubs.rs`**:
  - Update module doc (remove "MSVC instance-method sret rcx=this, rdx=result" exclusivity; describe dual-convention detection and registry).
  - Rewrite `dev_get_custom_heap_properties`, `dev_get_resource_allocation_info1`, `dev_get_resource_allocation_info2` with `(arg1: *mut c_void, arg2: *mut c_void, ...)`; resolve, trace `call.this`, check result non-null/aligned, write mapped properties or sentinel ONLY through result, return result. Ignore `this` for state.
- **`tests/xbox_device_tests.rs`**: update raw-dispatch/stub/struct-return tests to both conventions; add registry lifecycle/multi-device/refusal/unknown-pointer tests (section 4).
- **`tests/mock_bridge_tests.rs`** (~line 1314): direct field call needs result pointer cast (`std::ptr::from_mut(&mut alloc_info).cast()`) because the parameter is now `*mut c_void`; no behavioral change.
- **`tests/vk_bridge_e2e.rs`** (~line 953): same cast for `&mut rt_alloc`; no behavioral change.
- **`designs/m8i-xbox-d3d12-device-plan.md`**: append a short section 11 revision note (do not rewrite section 10) recording: live scratch observation of sret-first placement for slots 25/26/56/68, dual-convention detection via live-device registry, clean-room provenance, pointer to `designs/m8i-sret-fix-plan.md`. No raw logs/addresses/title names.

### 3.2 File-touch matrix

| File | Action | Notes |
|---|---|---|
| `crates/nyxia-d3d12/src/device_registry.rs` | **Create** | Registry + resolver + unit tests |
| `designs/m8i-sret-fix-plan.md` | **Create** | This plan (planner only) |
| `crates/nyxia-d3d12/src/lib.rs` | Modify | One module declaration line only |
| `crates/nyxia-d3d12/src/device.rs` | Modify | Vtable fn types/docs, `DeviceState` field/Drop, registration, slot 25 |
| `crates/nyxia-d3d12/src/device_stubs.rs` | Modify | Dual-convention slots 26/56/68 + module doc |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Modify | Dual-convention + registry tests |
| `crates/nyxia-d3d12/tests/mock_bridge_tests.rs` | Modify | Single result-pointer cast |
| `crates/nyxia-d3d12/tests/vk_bridge_e2e.rs` | Modify | Single result-pointer cast |
| `designs/m8i-xbox-d3d12-device-plan.md` | Modify | Append revision note only |
| `crates/nyxia-d3d12/src/com.rs` | **Untouched** | No ABI/refcount/vtable-wrapper changes |
| `crates/nyxia-d3d12/src/exports.rs` | **Untouched** | Creation/QI paths already call `create_device_with_event_signaler` |
| `crates/nyxia-d3d12/src/trace.rs` | **Untouched** | Reuse `trace_device_slot` with resolved `this`; env gating unchanged |
| `crates/nyxia-d3d12/src/{xbox_device,types,queue,cmdlist,resource,heap,dxgi,pipeline,root_sig,shader,allocator,fence,blob,dxbc,dxil}.rs` | **Untouched** | Out of scope; no vtable layout change here |
| `crates/nyxia-d3d12/tests/{dxgi_tests,dxbc_tests,dxil_tests}.rs`, `tests/fixtures/**` | **Untouched** | Existing regressions unchanged |
| `crates/nyxia-app/**` | **Untouched** | No callers of slots 25/26/56/68; homebrew emitter uses unchanged `offset_of!` field offsets |
| `crates/nyxia-hle/**`, `crates/nyxia-os/**`, `crates/nyxia-vfs/**`, `crates/nyxia-pack/**` | **Untouched** | No cross-crate changes |
| `Cargo.toml`, `Cargo.lock`, `crates/nyxia-d3d12/Cargo.toml`, CI workflow | **Untouched** | Std-only, no new dependencies |

Implementation order: `device_registry.rs` + `lib.rs` line; `device.rs` registry lifecycle + slot 25; `device_stubs.rs` slots 26/56/68; test updates/additions; M8I plan revision note; gates; live probe.

## 4. Synthetic test plan

### 4.1 Unit tests (`device_registry.rs`)

- Resolver matrix on a local `ActiveDevices`: empty set and unknown pointers -> `result=arg1, this=arg2, this_is_device=false`; registered `arg2` -> sret-first with `this_is_device=true`; registered `arg1` -> MSVC with `result=arg2`; both registered (distinct or same pointer) -> `result=null`, `result_refused_device=true`, `this=arg1`; `(null,null)`, `(null,registered)`, `(registered,null)`, `(null,unknown)`, `(unknown,null)` all return expected `result=null`/no panic.
- Register/unregister/contains: idempotent insert, remove absent no-op, null ignored, multiple entries independent, unregister then `contains == false`, re-register works.
- Poison recovery: on a local `ActiveDevices`, poison its `RwLock` via a thread that panics while holding the write guard, then assert register/contains/resolve/unregister still work with no panic.

### 4.2 Integration updates/new tests (`tests/xbox_device_tests.rs`)

Use raw `extern "win64"` function pointers with two leading `*mut c_void` params, e.g. slot 25:
`unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_ALLOCATION_INFO`; analogous for 26, 56, 68.

- **Both conventions for all four slots**: for each slot call `(dp_device, &mut out, args...)` (MSVC this-first) and `(&mut out, dp_device, args...)` (live sret-first); assert identical expected aggregate, returned pointer equals `&mut out`, and prefill/sentinel bytes outside the aggregate size are untouched.
  - Slot 25: valid buffer desc -> computed `size_in_bytes >= 256`, `alignment >= 1`, not sentinel; invalid desc -> sentinel `{u64::MAX, 0}`; count 0 or null descs -> default `{0,0}`; unregistered/null `this` in sret-first position `(out, fake_this)` / `(out, null)` -> default `{0,0}` written to `out`, fake `this` never dereferenced; null result `(dp, null)` and `(null, dp)` -> null, out untouched; misaligned result `(dp, 0xDEAD_BEEF as *mut c_void)` -> null, no write.
  - Slot 26: all mapping cases `0`, `DEFAULT`, `UPLOAD`, `READBACK`, `CUSTOM=4`, `0xFFFF_FFFF` under both conventions; node masks passed through both fields; null result both orders -> null; misaligned result -> null.
  - Slots 56/68: prefill out with non-sentinel values; both conventions write `{u64::MAX, 0}`; `pResourceAllocationInfo1` sentinel byte array `[0xA5; 64]`/`[0x5A; 64]` remains byte-identical and is never read; null result both orders -> null; misaligned result -> null.
- **Device header/refcount preservation**: read first word of device COM object (vtable word) and `dev.ref_count()` before and after all calls; assert unchanged, AddRef/Release still return expected counts before and after; assert refcount returns to 1. Include adversarial calls `(dp, dp, ...)` and two-device `(dp_a, dp_b, ...)` on all four slots: return null, `dp_a`/`dp_b` vtable word and refcounts unchanged.
- **Registry lifecycle**:
  - `create_device` -> `is_active_device(dp)` true; `drop(dev)` -> false. Also via `com_release(ptr)` to 0 for a raw-owned device (e.g. `create_device_with_event_signaler`/`win64_d3d12_xbox_create_device` success -> active true; after final release -> false).
  - QI (`QueryInterface` for Device1..11/`IUnknown`) returns the same pointer and does not duplicate/alter registry state; after all refs released, inactive.
  - Unknown pointer (`is_active_device(0xDEAD_BEEF as *const c_void)` and null) false, no panic.
  - Multiple live devices: create A and B; both active; drop A -> A inactive, B active; slot 25/26/56/68 sret-first call on B still works; drop B -> B inactive.
- **Existing tests updated**: `device_vtable_raw_slot_dispatch` (slot 25 both conventions + direct field call with cast), `new_public_stubs_dispatch_and_values` (slots 26/56/68 both conventions), `struct_returning_slots_use_instance_sret_and_preserve_device_header` renamed/updated to both conventions + refusals + drop cleanup. Remove the old `(null this, &mut out)` expectation that out receives default: under the issue rule `(null, out)` is `result=null` -> returns null/out untouched; the default-aggregate null-device path is tested with sret-first `(out, null)` instead.
- **Existing regressions**: `device_vtable_layout_matches_public_device11_prefix` (offsets/size/vtable slots unchanged), all IID/QI/xbox-create/probe/discovery/trace tests unchanged in intent; `mock_bridge_tests.rs` and `vk_bridge_e2e.rs` pass after pointer casts; workspace tests including `nyxia-app` homebrew mock smoke stay green.

## 5. Invariants, failure modes, formal-soundness checklist, gates, live probe

### 5.1 Invariants

- **I1 Resolution**: pointer-value-only membership test; `arg1` registered -> `(this=arg1, result=arg2)`; else `(result=arg1, this=arg2)`; lock released before any work.
- **I2 `this` dereference gate**: only slot 25 dereferences `this`, and only when `this_is_device` is true; slots 26/56/68 never dereference `this`. No `from_raw` on arbitrary args.
- **I3 No device-header write**: whenever result is non-null, it was verified non-registered; also non-null and aligned; only then written. No write can target any live registered `ID3D12Device` header/vtable/refcount.
- **I4 Write-through-result-only**: aggregate write and return use the same resolved result pointer; writes occur only on the success/normal branches, never on null/refused paths; `this` is never a write destination.
- **I5 Untouched inputs**: slots 56/68 never read descriptor pointers and never write `pResourceAllocationInfo1`; slot 26 maps heap type and copies node mask exactly.
- **I6 Lifecycle**: every constructed device is registered before it is returned; `DeviceState::drop` unregisters once when COM refcount reaches 0 (before fields drop); QI failure/probe paths do not leak entries; unregister of unknown/null is a no-op.
- **I7 Lock discipline**: single leaf `RwLock`, poison-recovering; never held across trace/deref/host/write/Drop/guest calls; no new dependencies.
- **I8 ABI**: vtable field layout/offsets/size unchanged; four slots use `extern "win64"` with two leading pointer args and unchanged downstream argument order; pointer return in `rax`; both conventions place `r8/r9/stack` args identically.
- **I9 Multi-device/parallel**: per-pointer set semantics; no reliance on global ordering/count; live pointer addresses distinct while simultaneously active; reassociation after free only via fresh registration.
- **I10 Provenance**: integer addresses used only for set membership; the original typed/raw argument pointers carry provenance for `from_raw` and writes; no pointer is fabricated from a registry integer.

### 5.2 Formal-soundness checklist

- [ ] Resolution never dereferences, allocates, traces, or holds the lock after return; `RwLock` poison path is `unwrap_or_else(|e| e.into_inner())` everywhere (including `Drop`).
- [ ] All four slots resolve before trace; trace logs resolved `this`; trace still `NYXIA_TRACE_D3D12`/OnceLock gated; no formatting/allocation when disabled; no new trace helper needed.
- [ ] `result` checks: null -> null/no write; registered device -> refused/null/no write; misaligned -> null/no write; otherwise aggregate written through result and returned.
- [ ] Slot 25 `this_is_device == false` branch never calls `from_raw`/host and writes default only; valid branch uses `from_raw` only after gate.
- [ ] `DeviceState.com_this` set to exact `ComPtr` address; store-before-register; Drop Acquire load/unregister; `ComObject::release` drop path verified; QI doesn't duplicate pointer; guest `into_raw`/final `Release` lifecycle verified.
- [ ] No external `DeviceState` struct literal remains (compile check); `Send/Sync` unchanged; private field documented; `is_active_device` has docs and never dereferences.
- [ ] Vtable struct field types compile with `ComVtable` wrapper; field offsets/size remain `1152`/`512`; all 144 slots non-null; direct test callers casts applied.
- [ ] Both-convention tests cover all four slots with exact values/sentinels/return pointer/unmodified trailing bytes; device vtable word, refcount, AddRef/Release unchanged before/after; adversarial `(device, device)` and two-device calls refuse cleanly.
- [ ] Registry drop cleanup, multiple live devices, QI pointer identity, unknown/null pointer queries, and parallel tests (no global count assertions) covered.
- [ ] All local gates pass and live scratch probe shows zero host/external VEH fault lines and no guest `ACCESS_VIOLATION` (section 5.3).

### 5.3 Failure modes

| Condition | Behavior |
|---|---|
| Both args null | resolve this=null/result=null -> return null, no write |
| Null result in either convention | return null, no write, no fault |
| `arg1` registered, `arg2` registered device | refuse -> return null, no write, headers intact |
| `arg1` not registered, `arg2` null/unregistered | result=`arg1`; slot 25 default aggregate (no deref), 26/56/68 normal write to result; no panic |
| `arg1` not registered, non-null misaligned | return null, no write |
| Unregistered non-null aligned pointer as `this` in sret-first position | never dereferenced; slot 25 defaults, 26/56/68 unaffected |
| Registry lock poisoned | recover via `into_inner`, operation completes |
| Device dropped before next call | entry removed; stale pointer is not treated as registered `this`; no host deref unless caller passes it as result per out-buffer contract |
| `DeviceState` dropped due to QI failure | local ref release to 0 -> Drop unregisters; no stale entry |

### 5.4 Local gates (author, under workstation lock)

Run from repo root on `fix/125-m8i-sret-fix` after implementation, with `cpu-heavy.lock` for cargo commands and `heavy.lock` for the GPU smoke:

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace --locked
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

`privacy_scan.py .` must report `0 hit(s)`; no pinned test counts in docs/README/AGENTS; no raw probe logs committed.

### 5.5 Live scratch probe expectation (scratch-only logs; privacy-safe summary in PR)

Build release and run the probe with trace enabled (`NYXIA_TRACE_D3D12=1`) at the merged head, redirecting logs outside the repository under the GPU lock; report only a summarized sequence in the PR.

- `D3D12XboxCreateDevice(... riid=ID3D12Device11 ...) -> S_OK`, then `QueryInterface(... ID3D12Device11 ...) -> S_OK`.
- `ID3D12Device.slot[25]`/`slot[26]` traces, if hit, show the live device COM pointer as `this` (same object pointer as QI/device creation), not the guest stack result buffer; the aggregate is written to the guest result buffer and normal guest virtual dispatch continues.
- Zero `[nyxia-veh] host/external fault` lines and no guest `ACCESS_VIOLATION`: the slot-26 overwrite regression is gone.
- Expected progression: past slot 26 again to `CreateCommandQueue` (slot 8) / `CreateFence` (slot 36), then slot 48 `OpenExistingHeapFromAddress -> E_NOTIMPL` and the guest's expected breakpoint/E_NOTIMPL boundary (as in the pre-P0 run) or further. If execution reaches additional public slots, record slot number and public method name only in the privacy-safe summary.

## 6. Pitfalls found in code

1. **No existing `DeviceState` Drop and public fields**: all fields are `pub`; only literal is `device.rs:625`. Add private `com_this: AtomicUsize` and `impl Drop`; a public field could let external code construct with `0` and bypass registration. Register after `ComObject::new` because the `Box` address only exists then.
2. **Drop timing/refcount**: `ComObject::release` (`com.rs:600-607`) drops the `Box` when prev == 1; `DeviceState::drop` runs before fields drop. Existing tests create borrowed `&*(dev_ptr as *const ID3D12Device)` and release the last ref (`xbox_device_tests.rs:303, 325-327`); do not touch that pointer after release, and note it is now unregistered too. QI returns the same pointer (`com.rs:637`), so one entry covers all device interface versions.
3. **Existing tests encode the transposed convention**: update `xbox_device_tests.rs` lines ~705-726 (slot 25 raw dispatch + field call), ~801-828 (slot 26), ~851-937 (slots 56/68), ~1148-1329 (dual-convention/header test); `mock_bridge_tests.rs:1314`; `vk_bridge_e2e.rs:953`. Direct field calls with a typed result pointer need `.cast()`/`as *mut _` because the parameter is now `*mut c_void`.
4. **Old `(null, out)` expectation changes**: under the mandated rule `arg1 = null` is not a registered device, so `(null, out)` resolves to `result = null` and returns null with `out` untouched; it must not be special-cased back to MSVC null-`this` behavior. Null-device default behavior is covered with `(out, null)` (sret-first).
5. **Do not pass non-null fake `this` as `arg1`**: because non-registered `arg1` is interpreted as the result buffer, tests for unknown/fake `this` must put the fake pointer in `arg2` (sret-first form) or use null/misaligned pointers so no write to an arbitrary address occurs. Unknown unregistered non-null `arg2` is never dereferenced.
6. **Stack arg positions**: slot 25's `pResourceDescs` is `[rsp+0x28]`; slots 56/68 add `pResourceAllocationInfo1` at `[rsp+0x30]`. Keep handler parameter order so both conventions line up; do not wrap handlers in helpers that reorder/consume args differently. `pResourceAllocationInfo1` must remain unused and byte-untouched in current sentinel behavior.
7. **Other aggregate-returning vtables**: `queue.rs:45` (`D3D12_COMMAND_QUEUE_DESC`, 16 B), `resource.rs:204` (`D3D12_RESOURCE_DESC`), `heap.rs` getters, etc. are outside this issue ("changing queue/cmdlist/dxgi vtables out of scope"); do not change them. Within `ID3D12DeviceVtbl`, slot 43 `GetAdapterLuid` returns `*mut LUID` with `(this, ret_val)` and is not an sret aggregate slot; leave it.
8. **Trace gating and `this`**: `trace_device_slot` is `OnceLock` env-gated and first-hit-only via bitmask; pass resolved `call.this` so a live sret-first call logs the device pointer, not the result buffer. Do not add tests that toggle `NYXIA_TRACE_D3D12` at runtime (cached) and do not hold the registry lock across `eprintln!`.
9. **Vtable slot wrapper**: app boot registers `wrap_host_thunk` (`boot_cli.rs:215`), wrapping every non-zero vtable slot while preserving Win64 registers/`rax`; the wrapped stub still sees the original first two pointer arguments and return value, so registry detection works unchanged. Tests run without the wrapper, so `dvt.<field> as usize == *vtbl.add(slot)` remains valid.
10. **Alignment/size facts**: `D3D12_RESOURCE_ALLOCATION_INFO` is 16 B (align 8), `D3D12_HEAP_PROPERTIES` is 20 B (align 4), `D3D12_HEAP_TYPE` is a `u32` alias (`CUSTOM = 4` falls to default mapping). Use `align_of::<T>()` checks before writes; live stack result buffers and test locals satisfy these.
11. **Global registry vs parallel tests**: all device-creating tests (existing and new) register/unregister in the same process-global set; never assert global count/empty and never expose a reset. Keep resolver unit tests on a local `ActiveDevices` instance; only integration tests exercise the global via real devices and per-pointer `is_active_device`.
12. **Registry lock must not be held across guest-visible work**: `resolve_sret_call` returns a plain `Copy` struct after dropping the guard; `Drop` calls `unregister_device` with no other lock held. Poison recovery `unwrap_or_else(|e| e.into_inner())` is required everywhere so a poisoned lock cannot panic host `Drop`.
13. **Clean-room/privacy**: keep probe logs in local scratch; do not paste raw logs, pointer addresses, title/archive names, machine paths, or session IDs into code/design/PR; `privacy_scan.py .` must report `0 hit(s)`. The M8I plan revision note should reference only the observed sret-first placement and dual-convention rule, not raw live output.
14. **Rustdoc/format**: all new public items (`is_active_device`) need `///` docs; module docs in `device_registry.rs` and `device_stubs.rs` must be updated accurately; no broken intra-doc links under `RUSTDOCFLAGS="-D warnings"`; run `cargo fmt --all` fix-ups only as needed (never format unrelated files).
