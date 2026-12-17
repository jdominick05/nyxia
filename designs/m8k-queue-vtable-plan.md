# M8K Plan: `ID3D12CommandQueue` canonical 19-slot public vtable + bounded discovery tail

- Issue: #129
- Branch: `feat/129-m8k-queue-vtable` (base `main` at `f7162c6`)
- Scope: `crates/nyxia-d3d12/src/queue.rs`, new `crates/nyxia-d3d12/tests/queue_vtable_tests.rs`, and this plan
- Planner role: 0-CPU, read-only. This plan file is the only artifact written by planning; no other file was modified, staged, or committed, and no build/test/GPU command was run.
- Clean-room statement: ABI evidence is taken only from the local public Windows SDK 10.0.26100.0 header `um/d3d12.h`, public Microsoft Learn `ID3D12CommandQueue` pages, and the repository's own code. No third-party emulator/runtime, private runtime, NDA documentation, commercial title/archive name, machine path, session ID, or raw live log is used or reproduced. All paths below are repository-relative.

---

## 1. Current state and target contract

### 1.1 Root cause at `d5198df`

`crates/nyxia-d3d12/src/queue.rs` currently declares `ID3D12CommandQueueVtbl` as a compressed 12-slot layout (the 3-slot `IUnknownVtbl` plus 9 named fields):

| Current slot | Current field |
|---:|---|
| 0..2 | `unknown` (`QueryInterface`, `AddRef`, `Release`) |
| 3 | `get_private_data` |
| 4 | `set_private_data` |
| 5 | `set_private_data_interface` |
| 6 | `set_name` |
| 7 | `get_device` |
| 8 | `execute_command_lists` |
| 9 | `signal` |
| 10 | `wait` |
| 11 | `get_desc` |

The canonical public `ID3D12CommandQueueVtbl` in `um/d3d12.h` has the same slots 0..7, then inserts seven public methods before/among the four real handlers: `UpdateTileMappings` (8), `CopyTileMappings` (9), `SetMarker` (11), `BeginEvent` (12), `EndEvent` (13), `GetTimestampFrequency` (16), `GetClockCalibration` (17). Consequently the current compressed table misaligns every later slot relative to a guest compiled against the public header:

- public 10 `ExecuteCommandLists` currently lands on `wait` (u32 count interpreted as a fence pointer),
- public 14 `Signal` currently lands on `get_desc`,
- public 15 `Wait` currently lands past the end of the vtable,
- public 18 `GetDesc` currently lands past the end of the vtable,
- public 11 `SetMarker` / 12 `BeginEvent` / 13 `EndEvent` currently land on `get_desc`.

The live guest already obtains the queue through `CreateCommandQueue` + `QueryInterface(IID_ID3D12CommandQueue)`; any subsequent public queue call by slot index is therefore at risk of calling the wrong handler or reading past the table. `CommandQueueState::IIDS` already accepts `IID_ID3D12COMMAND_QUEUE`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12OBJECT`, and `IID_ID3D12PAGEABLE` (plus `IID_IUNKNOWN` via `ComObject::query_interface`), so QI behavior needs no change.

### 1.2 Target contract

1. `ID3D12CommandQueueVtbl` has the exact 19-slot public prefix (slots 0..=18) in `um/d3d12.h` order, with existing real handlers moved to their canonical slots and behavior preserved.
2. Missing public methods get safe handlers: no dereference of unverified/opaque arguments, no panics/unwinding, output validation before writes, documented return values.
3. A bounded, nyxia-owned 32-slot Xbox queue-extension discovery tail (slots 19..=50, byte offsets 152..408) follows the public prefix, mirroring the `xbox_device.rs` pattern without editing `xbox_device.rs` or `trace.rs`. No official Xbox method name or slot mapping is claimed or invented.
4. `queue.rs` gains local private tracing for the discovery tail using existing public helpers `crate::trace::d3d12_trace_enabled` and `crate::trace::format_hr`; when `NYXIA_TRACE_D3D12` is unset no formatting, atomic, or output occurs.
5. No changes to QI IIDs, refcount/lifecycle, host state, or any other file in the crate or workspace.

---

## 2. Exact public slot table (0..=18)

### 2.1 Header provenance

- Local public Windows SDK 10.0.26100.0 `um/d3d12.h`:
  - `EXTERN_C const IID IID_ID3D12CommandQueue;` at line 8696;
  - `MIDL_INTERFACE("0ec870a6-5d7e-4c22-8cfc-5baae07616ed")` at line 8700, interface declaration lines 8701-8761;
  - `typedef struct ID3D12CommandQueueVtbl` lines 8767-8900; `DECLSPEC_XFGVIRT` field declarations at lines 8771 (QueryInterface), 8777 (AddRef), 8781 (Release), 8785 (GetPrivateData), 8792 (SetPrivateData), 8799 (SetPrivateDataInterface), 8805 (SetName), 8810 (GetDevice), 8816 (UpdateTileMappings), 8830 (CopyTileMappings), 8840 (ExecuteCommandLists), 8846 (SetMarker), 8853 (BeginEvent), 8860 (EndEvent), 8864 (Signal), 8870 (Wait), 8876 (GetTimestampFrequency), 8881 (GetClockCalibration), 8887/8893 (GetDesc);
  - `DEFINE_GUID(IID_ID3D12CommandQueue,0x0ec870a6,0x5d7e,0x4c22,0x8c,0xfc,0x5b,0xaa,0xe0,0x76,0x16,0xed);` at line 35711, matching existing `IID_ID3D12COMMAND_QUEUE` in `crates/nyxia-d3d12/src/com.rs`.
- Public Microsoft Learn `ID3D12CommandQueue` method pages (for behavior/remarks: `GetTimestampFrequency` returns ticks/second in `pFrequency`; `GetClockCalibration` outputs GPU and CPU timestamps; `SetMarker`/`BeginEvent`/`EndEvent` are void PIX instrumentation support methods; `UpdateTileMappings`/`CopyTileMappings` are void tiled-resource mapping methods; `GetDesc` returns `D3D12_COMMAND_QUEUE_DESC`).
- Win64 COM vtable ABI: every slot is one 8-byte function pointer; slot byte offset = `slot * 8`; `ID3D12CommandQueueVtbl` is `#[repr(C)]` with `IUnknownVtbl` first.

### 2.2 Public slot table and handler mapping

`IID_ID3D12CommandQueue` public prefix count: `PUBLIC_QUEUE_SLOT_COUNT = 19`; tail base `XBOX_QUEUE_EXT_BASE_SLOT = 19`.

| Slot | Byte offset | Public method | `um/d3d12.h` line | Rust vtable field type | Handler / behavior |
|---:|---:|---|---:|---|---|
| 0 | 0 | `IUnknown::QueryInterface` | 8771 | part of `unknown: IUnknownVtbl` | existing `ComObject::query_interface`; unchanged |
| 1 | 8 | `IUnknown::AddRef` | 8777 | part of `unknown` | existing `ComObject::add_ref`; unchanged |
| 2 | 16 | `IUnknown::Release` | 8781 | part of `unknown` | existing `ComObject::release`; unchanged |
| 3 | 24 | `ID3D12Object::GetPrivateData` | 8785 | `unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT` | existing `stub_get_private_data`; returns `E_NOTIMPL`, no deref, no writes |
| 4 | 32 | `ID3D12Object::SetPrivateData` | 8792 | `unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT` | existing `stub_set_private_data`; returns `S_OK`, no deref |
| 5 | 40 | `ID3D12Object::SetPrivateDataInterface` | 8799 | `unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT` | existing `stub_set_private_data_interface`; returns `S_OK`, no deref |
| 6 | 48 | `ID3D12Object::SetName` | 8805 | `unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT` | existing `stub_set_name`; returns `S_OK`, no deref |
| 7 | 56 | `ID3D12DeviceChild::GetDevice` | 8810 | `unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT` | existing `stub_get_device`; null `ppv` -> `E_NOTIMPL`; aligned non-null `ppv` -> write null, `E_NOTIMPL`; misaligned `ppv` -> `E_INVALIDARG` without write; `riid` never dereferenced |
| 8 | 64 | `ID3D12CommandQueue::UpdateTileMappings` | 8816 | `unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, *mut c_void, u32, *const c_void, *const c_void, *const c_void, u32)` | new `stub_update_tile_mappings`; void no-op, ignores all args, no deref |
| 9 | 72 | `ID3D12CommandQueue::CopyTileMappings` | 8830 | `unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, *mut c_void, *const c_void, *const c_void, u32)` | new `stub_copy_tile_mappings`; void no-op, ignores all args, no deref |
| 10 | 80 | `ID3D12CommandQueue::ExecuteCommandLists` | 8840 | `unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)` | existing `queue_execute_command_lists`, moved from current slot 8; behavior unchanged |
| 11 | 88 | `ID3D12CommandQueue::SetMarker` | 8846 | `unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)` | new `stub_set_marker`; void no-op, `pData` never dereferenced |
| 12 | 96 | `ID3D12CommandQueue::BeginEvent` | 8853 | `unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)` | new `stub_begin_event`; void no-op, `pData` never dereferenced |
| 13 | 104 | `ID3D12CommandQueue::EndEvent` | 8860 | `unsafe extern "win64" fn(*mut c_void)` | new `stub_end_event`; void no-op |
| 14 | 112 | `ID3D12CommandQueue::Signal` | 8864 | `unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT` | existing `queue_signal`, moved from current slot 9; behavior unchanged |
| 15 | 120 | `ID3D12CommandQueue::Wait` | 8870 | `unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT` | existing `queue_wait`, moved from current slot 10; behavior unchanged |
| 16 | 128 | `ID3D12CommandQueue::GetTimestampFrequency` | 8876 | `unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT` | new `queue_get_timestamp_frequency`; null/misaligned `pFrequency` -> `E_INVALIDARG` no write; else write synthetic `QUEUE_TIMESTAMP_FREQUENCY_HZ` and return `S_OK`; `this` never dereferenced |
| 17 | 136 | `ID3D12CommandQueue::GetClockCalibration` | 8881 | `unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT` | new `queue_get_clock_calibration`; null/misaligned either out pointer -> `E_INVALIDARG` with neither output written; else write the same monotonic virtual tick to both and return `S_OK`; `this` never dereferenced |
| 18 | 144 | `ID3D12CommandQueue::GetDesc` | 8887/8893 | `unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC` | existing `queue_get_desc`, moved from current slot 11; null `this` returns `D3D12_COMMAND_QUEUE_DESC::default()`, else copy of `state.desc`; behavior unchanged |
| 19..=50 | 152..408 | nyxia-owned discovery slots 0..=31 (no public method mapping) | n/a | `xbox_discovery: ID3D12CommandQueueXboxDiscoveryVtbl` containing `[XboxQueueExtensionFn; 32]` | 32 distinct traced `E_NOTIMPL` stubs; see section 4 |

### 2.3 Relocation of existing handlers and call-site compatibility

| Current slot | Canonical slot | Field name (preserved) | Notes |
|---:|---:|---|---|
| 8 | 10 | `execute_command_lists` | handler body unchanged |
| 9 | 14 | `signal` | handler body unchanged |
| 10 | 15 | `wait` | handler body unchanged |
| 11 | 18 | `get_desc` | handler body and signature preserved; see 2.5 |

Field names `execute_command_lists`, `signal`, `wait`, and `get_desc` are preserved. Existing tests (`mock_bridge_tests.rs`, `vk_bridge_e2e.rs`, `nyxia-app/src/bench.rs`) access these by field name and will compile and dispatch through the corrected static table automatically. `nyxia-app/src/runtime.rs` hand-assembles guest queue calls with `offset_of!(ID3D12CommandQueueVtbl, execute_command_lists)` and `offset_of!(ID3D12CommandQueueVtbl, signal)`, so its emitted guest offsets update from the struct expansion with no app edit. No repository code or test hardcodes raw queue vtable byte offsets (checked by search).

### 2.4 Public stub signature notes

- `types.rs` (explicitly untouched) does not model `D3D12_TILED_RESOURCE_COORDINATE`, `D3D12_TILE_REGION_SIZE`, `D3D12_TILE_RANGE_FLAGS`, or `D3D12_TILE_MAPPING_FLAGS`. For slots 8 and 9, opaque `*const c_void` / `*mut c_void` pointers and `u32` flag values are ABI-identical on Win64 to the C struct/enum pointer and 4-byte enum arguments, preserve the exact argument count and register/stack layout, and signal that no pointed-to memory is read. `UpdateTileMappings` has 11 arguments total (including `this`), `CopyTileMappings` 7, `SetMarker`/`BeginEvent` 4, `EndEvent` 1; all match `um/d3d12.h` order.
- Void methods (`UpdateTileMappings`, `CopyTileMappings`, `SetMarker`, `BeginEvent`, `EndEvent`) have no error channel. Their public semantics are tiled-resource mapping (no tiled-resource support is modeled in this bridge) and internal PIX marker/region instrumentation. Safe no-ops that ignore every argument are the correct refusal shape: callers do not branch on a return value, and no guest memory is touched.
- The `GetDevice` stub keeps its existing `E_NOTIMPL` + null-out behavior and adds an alignment guard before writing `*ppv = null` so a misaligned out pointer cannot cause undefined behavior; aligned valid inputs behave exactly as before.
- All new public fields are assigned distinct functions; existing stubs remain attached to their existing slots 3..7. `QUEUE_VTBL` lists every field explicitly so a missing/duplicate initializer is a compile error.

### 2.5 `GetDesc` calling-convention decision (explicit)

`um/d3d12.h` has two header views for `GetDesc`: the C++ `_MSC_VER` view `virtual D3D12_COMMAND_QUEUE_DESC GetDesc(void)` (lines 8755-8756) and the C `_WIN32` vtable view `D3D12_COMMAND_QUEUE_DESC *(STDMETHODCALLTYPE *GetDesc)(ID3D12CommandQueue *This, D3D12_COMMAND_QUEUE_DESC *RetVal)` (lines 8887-8897). The vtable slot is one 8-byte pointer in both views.

This slice **keeps the existing Rust field type and handler signature** `unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC`:

- Under Rust's `extern "win64"` by-value aggregate return (16-byte `D3D12_COMMAND_QUEUE_DESC`), the hidden result buffer is passed in `rcx`, `this` is passed in `rdx`, and the result pointer is returned in `rax` (sret-first). This is the live-guest placement recorded in `designs/m8i-sret-fix-plan.md` for aggregate-returning D3D slots and matches the existing `queue_get_desc` handler.
- Changing the field to the literal `(This, RetVal) -> *mut D3D12_COMMAND_QUEUE_DESC` shape would pass `this` in `rcx` and result buffer in `rdx` (MSVC member order) and cause the existing sret-first handler to write the queue desc over the queue object's header on a live sret-first call — precisely the failure class fixed in PR #125 for device slots.
- A safe dual-convention queue handler would require a live-object registry on the non-device object's lifecycle (the existing registry tracks only `ID3D12Device` pointers and `com.rs`/`device_registry.rs` are outside this slice's allowed files). Pointer-value guessing without a registry is rejected. MSVC-member-order `GetDesc` support is therefore recorded as a known limitation/follow-up for a future slice that can add a queue registry in the appropriate files; it is not silently guessed here.
- Tests dispatch slot 18 through the same Rust function-pointer type (raw-slot transmute to `unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC`) and assert the returned descriptor equals the created descriptor; no test invokes the unsupported MSVC member order.

### 2.6 Timestamp frequency and clock calibration decision (explicit)

`HostGpu` exposes no queue timestamp-frequency or CPU/GPU clock-calibration query, and the bridge's `CreateQueryHeap` is currently an `E_NOTIMPL` stub, so there is no real GPU timestamp counter to report. Returning `E_NOTIMPL` from `GetTimestampFrequency`/`GetClockCalibration` would be safe but would break guest timing/telemetry code that treats these common D3D12 calls as required.

Chosen behavior: a coherent synthetic virtual clock at **1 GHz** (`pub const QUEUE_TIMESTAMP_FREQUENCY_HZ: u64 = 1_000_000_000;`):

- `GetTimestampFrequency(this, pFrequency)`: validate `pFrequency` non-null and 8-byte aligned; on failure return `E_INVALIDARG` without writing; otherwise write `QUEUE_TIMESTAMP_FREQUENCY_HZ` and return `S_OK`. `this` is not dereferenced (stateless, safe for null `this`).
- `GetClockCalibration(this, pGpuTimestamp, pCpuTimestamp)`: validate both pointers non-null and 8-byte aligned before any write; if either fails return `E_INVALIDARG` and write neither. Otherwise compute a monotonic tick from a process-anchored `OnceLock<std::time::Instant>` elapsed nanoseconds (saturated to `u64`), write the same tick value to both outputs, and return `S_OK`. `this` is not dereferenced.
- Rationale: `pFrequency` is documented as GPU timestamp ticks/second; `GetClockCalibration` outputs the GPU and CPU timestamp counters. With no hardware counter exposed, a single monotonic 1 GHz virtual clock shared by both outputs is internally consistent (`gpu_ticks == cpu_ticks`, non-decreasing, frequency exactly matches the tick unit), avoids non-deterministic calendar/wall-clock dependencies, and keeps guest timing code functional without touching `HostGpu`, `types.rs`, or queue state. Both outputs are written in the same call after full validation, so no partial writes occur on invalid input.
- Tests assert the constant frequency, null/misaligned rejection with untouched guard bytes, equality of the two returned ticks, and non-decreasing values across repeated calls; timing-dependent absolute values are never asserted.

---

## 3. Public handler invariants and behavior preservation

### 3.1 Existing real handlers (moved, bodies unchanged)

- `queue_execute_command_lists(this, num_command_lists, command_lists)` (slot 10):
  - Null `this` returns immediately; `num_command_lists == 0` or null `command_lists` returns immediately.
  - Calls `upload_tracker.flush_all_mapped()`; on error returns without submitting.
  - Forms the slice only after `num_command_lists != 0` and non-null pointer; each command-list pointer goes through `ID3D12GraphicsCommandList::from_raw` (null -> early return); `collect_closed_segments()` failure -> early return; submits concatenated segment ids only if non-empty; ignores host submit result as before. No pointer is dereferenced before its null check; no behavior change.
- `queue_signal(this, fence_ptr, value)` (slot 14):
  - Null `this` or null/invalid fence returns `E_INVALIDARG` (existing `from_raw` null check).
  - Creates a `Copy` command list; failure -> `E_FAIL`; begins/ends/submits `SubmitDesc::new(&[cmd]).signalling(fence.state.id, value)`; always destroys the command list; on success `S_OK`; on failure preserves the existing fallback `fence.state.cpu_value.fetch_max(value, Ordering::AcqRel)` and returns `E_FAIL`.
- `queue_wait(this, fence_ptr, value)` (slot 15):
  - Null `this` or null/invalid fence returns `E_INVALIDARG`.
  - Creates a `Copy` command list; failure -> `E_FAIL`; begins/ends/submits `waiting_on(fence.state.id, value)`; always destroys the command list; returns `S_OK` on success else `E_FAIL`.
- `queue_get_desc(this)` (slot 18):
  - Null `this` returns `D3D12_COMMAND_QUEUE_DESC::default()`; otherwise returns `obj.state.desc` by value under the sret-first signature above. No state mutation.

### 3.2 New/safe public handlers

- Existing `UploadTracker` locking is already poison-tolerant (`unwrap_or_else(|e| e.into_inner())`); no new locks are introduced by this slice.
- New stateless stubs never call `ID3D12CommandQueue::from_raw` and never dereference `this`; they accept null `this` and hostile argument values.
- Out-parameter checks happen before any write:
  - `GetDevice`: null `ppv` -> `E_NOTIMPL`; misaligned `ppv` -> `E_INVALIDARG`; aligned non-null `ppv` -> `*ppv = null` then `E_NOTIMPL`. `riid` is never read.
  - `GetTimestampFrequency`: null or misaligned `pFrequency` -> `E_INVALIDARG`, no write; otherwise write `QUEUE_TIMESTAMP_FREQUENCY_HZ` and return `S_OK`.
  - `GetClockCalibration`: null or misaligned either pointer -> `E_INVALIDARG`, neither output written; otherwise write both timestamps and return `S_OK`.
  - `GetPrivateData` returns `E_NOTIMPL` without reading/writing any pointer; `SetPrivateData*`/`SetName` return `S_OK` without reading/writing any pointer.
  - Void stubs return `()` and never read/write any pointer.
- Alignment checks use `align_of::<u64>()` / `align_of::<*mut c_void>()` on the pointer value, so Rust typed writes can never be performed through a misaligned address.
- No new handler uses `unwrap`, `expect`, indexing that can panic, or any operation that can unwind across `extern "win64"`. Existing handlers keep their existing safe null checks. `OnceLock::get_or_init` has an infallible closure; tick conversion saturates.

### 3.3 Refcount and lifecycle

- `CommandQueueState` fields (`host`, `upload_tracker`, `desc`) are unchanged.
- `CommandQueueState::IIDS` is unchanged: `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12PAGEABLE`, `IID_ID3D12COMMAND_QUEUE`, plus `IID_IUNKNOWN` handled by `ComObject::query_interface`.
- `unknown_vtbl::<ID3D12CommandQueueVtbl, CommandQueueState>()`, `ComObject`, `ComPtr`, and `new_command_queue` are unchanged.
- New stubs and discovery stubs never call `AddRef`/`Release`, never allocate/drop a queue, and never mutate `CommandQueueState`. Only the vtable layout changes.
- `ID3D12CommandQueueVtbl` remains in `com.rs`'s existing `impl_com_vtable!` list, so `ComVtable` is satisfied; `wrap_vtbl_with` iterates `size_of::<V>() / size_of::<usize>() = 51` slots with no fixed-slot assumption, so process-wide vtable slot wrapping in `nyxia-app` remains valid.

---

## 4. Bounded nyxia-owned Xbox queue discovery tail

### 4.1 Constants and layout

Following the `crates/nyxia-d3d12/src/xbox_device.rs` pattern (without modifying that file):

- `pub const PUBLIC_QUEUE_SLOT_COUNT: u32 = 19;`
- `pub const XBOX_QUEUE_EXT_BASE_SLOT: u32 = 19;` — first tail slot, byte offset `19 * 8 = 152`.
- `pub const XBOX_QUEUE_EXT_SLOT_COUNT: usize = 32;` — slots `19..=50`, byte offsets `152..408`.
- `pub type XboxQueueExtensionFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;`
- `#[repr(C)] pub struct ID3D12CommandQueueXboxDiscoveryVtbl { pub slots: [XboxQueueExtensionFn; XBOX_QUEUE_EXT_SLOT_COUNT] }` — 256 bytes, alignment 8, added as the trailing `pub xbox_discovery: ID3D12CommandQueueXboxDiscoveryVtbl` field of `ID3D12CommandQueueVtbl` (field offset 152).
- Total `ID3D12CommandQueueVtbl`: `(19 + 32) * 8 = 51 * 8 = 408` bytes, alignment 8.
- `pub const fn discovery_vtbl() -> ID3D12CommandQueueXboxDiscoveryVtbl` returns all 32 slots, mirroring `xbox_device::discovery_vtbl`.
- 32 distinct `unsafe extern "win64"` stub functions generated by a local macro (`queue_xbox_ext_slot_00` .. `queue_xbox_ext_slot_31`), each passing its index constant to the private tracer and returning `E_NOTIMPL` (`0x80004001`) as `i32`.
- Choice of 32 slots: one `AtomicU64` bitmask covers all 32 first-hit bits, keeping the tail bounded at 256 bytes / at most 32 emitted trace lines; 32 is ample headroom for a narrow queue extension surface and avoids inventing any per-method mapping. If live evidence later shows an invocation at slot >= 51, that is an out-of-bounds vtable read beyond this nyxia-owned allocation (documented residual risk); the next slice would extend the count based on that observed slot index, not by guessing names now.

### 4.2 No invented Xbox slot mapping

Every slot in 19..=50 is a **nyxia-owned discovery slot**, not a Microsoft/Xbox ABI claim. No real Xbox queue-extension method name, signature, or slot index is bound or asserted here; public Xbox docs/API surface metadata does not publish 0-based vtable slot numbers and is not imported. Each stub:

1. Never dereferences `this` or any of the three observed register arguments (`arg1`, `arg2`, `arg3`); more stack arguments from the guest are ignored (Win64 caller cleans its own stack).
2. Calls the private tracer with its fixed tail index.
3. Returns `E_NOTIMPL` for HRESULT-style callers; void or ignored-return callers continue without a crash. (A caller expecting a different return width is bounded by the same limitation as the existing device discovery tail; only the first four integer/pointer register roles are observed.)

### 4.3 Private tracing in `queue.rs` (`NYXIA_TRACE_D3D12`-gated)

`trace.rs` is untouched. Uses only existing public helpers `crate::trace::d3d12_trace_enabled()` and `crate::trace::format_hr(HRESULT)`.

```rust
fn trace_queue_ext_slot(index: usize, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if index >= XBOX_QUEUE_EXT_SLOT_COUNT {
        return;
    }
    static HIT_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let bit = 1u64 << index;
    if HIT_MASK.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
        return;
    }
    eprintln!(
        "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[{}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        XBOX_QUEUE_EXT_BASE_SLOT as usize + index,
        crate::trace::format_hr(E_NOTIMPL)
    );
}
```

- Disabled path: `d3d12_trace_enabled()` is the `OnceLock`-cached presence check already in `trace.rs`; when false the function returns before range computation, atomics, formatting, allocation, or output (zero-cost disabled path, same gate as all other D3D12 tracing).
- Enabled path: bounds check before shift; per-slot first hit via single `AtomicU64::fetch_or`; repeated hits return before formatting/output. At most 32 lines per process (one per slot 19..=50). Lock-free; no guest memory is formatted; only raw register values and pointers plus the named `E_NOTIMPL` HRESULT.
- `slot` printed is the absolute vtable slot index (`19 + index`, i.e. 19..=50), matching the vtable indexing a guest uses.
- Pure helpers kept private for unit testing: `ext_slot_index(slot: u32) -> Option<usize>` (range classification) and `mark_first_hit(mask: &AtomicU64, index: usize) -> bool` (bounds-checked bit set), plus `format_ext_slot_trace(slot: u32, this, arg1, arg2, arg3) -> String` called only after first-hit success. Inline `#[cfg(test)] mod tests` in `queue.rs` asserts pure formatting and first-hit/bounds behavior on local masks without touching process-global env or stderr.

---

## 5. ABI safety / validation invariants and failure table

### 5.1 Invariants

1. **Layout exactness**: slots 0..=18 exactly match `ID3D12CommandQueueVtbl` (`um/d3d12.h` lines 8767-8900) in name, order, signature shape, and 8-byte pointer stride; slot 19 is `xbox_discovery` at byte offset 152; total size 408 with alignment 8; tail has 32 distinct non-null stubs (256 bytes).
2. **Assignment totality**: every public field has exactly one non-null handler in `QUEUE_VTBL`; existing real handlers occupy slots 10, 14, 15, 18; all 51 raw slots are non-null; tail pointers are pairwise distinct and disjoint from all 19 public pointers.
3. **ABI/signature safety**: every field and handler is `unsafe extern "win64"`; HRESULT is `i32`; `u32`/`u64`/pointer/return shapes match the public methods; `GetDesc` uses the existing sret-first aggregate signature documented in 2.5; opaque tiling signatures preserve argument count/order/width; `GetDevice` stub preserves `E_NOTIMPL` + null-write behavior with an alignment guard.
4. **Pointer validation**: every new handler checks null (and alignment where it writes through an out pointer) before any dereference/write; no handler dereferences opaque resource/heap/region/metadata/name/IID arguments; `this` is never dereferenced in stateless stubs; existing handlers retain their existing null checks.
5. **Output discipline**: no partial writes on invalid `GetClockCalibration` inputs; `GetTimestampFrequency` writes only after validation; `GetDevice` writes null only for aligned non-null `ppv`; no-op stubs write nothing.
6. **No panic/unwind**: new code has no `unwrap`/`expect`, no panicking indexing, no arithmetic overflow in release/debug (saturating tick conversion; shift bounded by constant `index < 32`), no unwinding across `extern "win64"`; existing handler bodies unchanged.
7. **Refcount/lifecycle**: `CommandQueueState`, `IIDS`, `ComObject` methods, `new_command_queue`, and `ComPtr` lifecycle unchanged; new stubs/discovery do not touch refcounts or state; vtable remains static/immutable; vtable-slot wrapping works over 51 slots.
8. **Trace boundedness**: `NYXIA_TRACE_D3D12` gate checked before atomics/formatting; at most one line per discovery slot per process and at most 32 lines total; no guest memory contents in output; no trace output when disabled.
9. **Clean-room/privacy**: only public SDK headers/docs and repo code used; no third-party emulator/runtime content; no invented Xbox names/slots; no machine paths/title/archive/session/log data in code, tests, plan, or PR.

### 5.2 Failure / refusal modes

| Condition / edge case | Behavior / guarantee |
|---|---|
| Guest calls public slot 8/9 `UpdateTileMappings`/`CopyTileMappings` with null/sentinel pointers | void no-op; no dereference, no write, no crash |
| Guest calls public slot 11/12/13 `SetMarker`/`BeginEvent`/`EndEvent` with null/sentinel `pData` | void no-op; `pData` never read; no crash |
| `GetDevice` with null `ppv` | `E_NOTIMPL`, no write |
| `GetDevice` with aligned non-null `ppv` and any/null `riid` | `*ppv = null`, `E_NOTIMPL`; `riid` never read |
| `GetDevice` with misaligned `ppv` | `E_INVALIDARG`, no write |
| `GetTimestampFrequency` with null or misaligned `pFrequency` | `E_INVALIDARG`, no write, no deref |
| `GetTimestampFrequency` with valid `pFrequency` (any/null `this`) | writes `QUEUE_TIMESTAMP_FREQUENCY_HZ` (1 GHz), returns `S_OK` |
| `GetClockCalibration` with either out pointer null or misaligned | `E_INVALIDARG`, neither output written, no deref |
| `GetClockCalibration` with both valid out pointers | writes same monotonic virtual tick to both, returns `S_OK`; repeated calls non-decreasing |
| `ExecuteCommandLists` null `this`, 0 count, null list array, or null list entry | early return, no panic, no submit; existing behavior preserved |
| `Signal`/`Wait` null `this` or null fence | `E_INVALIDARG`; valid fence behavior unchanged (`S_OK`/`E_FAIL` paths preserved) |
| `GetDesc` null `this` | returns default `D3D12_COMMAND_QUEUE_DESC`; valid queue returns exact created desc |
| Guest calls discovery slot 19..50 with null/sentinel `this`/args | distinct stub returns `E_NOTIMPL`, never dereferences args; first hit traced when enabled |
| Repeated discovery slot call | first call emits one trace line when enabled; later calls return `E_NOTIMPL` with no output |
| Trace disabled (`NYXIA_TRACE_D3D12` unset) | discovery stubs return `E_NOTIMPL` with no formatting/atomics/output |
| Discovery slot >= 51 called by guest | residual out-of-bounds vtable read beyond the 408-byte nyxia-owned table; documented limitation for next-slice count extension based on observed slot |
| `GetDesc` invoked through MSVC member order (`this` in `rcx`, result in `rdx`) | not supported in this slice; live guest uses sret-first; queue registry/dual-convention follow-up noted in 2.5 |
| QueryInterface for supported IIDs / unknown IID / null `ppv` | unchanged: `S_OK` same pointer + AddRef / `E_NOINTERFACE` with `*ppv=null` / `E_POINTER` |
| Poisoned `UploadTracker` mutex | existing `unwrap_or_else(|e| e.into_inner())` recovery; no new locks introduced |

---

## 6. Synthetic test plan

New file `crates/nyxia-d3d12/tests/queue_vtable_tests.rs` (clean-room, deterministic, no GPU, no network, no title data; uses `MockHost`, `UploadTracker::default()`, `new_command_queue`, `create_device`, `new_fence`/device `CreateFence`). Existing tests are not modified. Inline `#[cfg(test)] mod tests` in `queue.rs` covers private pure tracer helpers.

### 6.1 Compile-time and runtime layout assertions (every public slot + tail)

- Compile-time (`const _: () = assert!(...)`) and runtime `assert_eq!` checks:
  - `PUBLIC_QUEUE_SLOT_COUNT == 19`, `XBOX_QUEUE_EXT_BASE_SLOT == 19`, `XBOX_QUEUE_EXT_SLOT_COUNT == 32`;
  - `size_of::<ID3D12CommandQueueVtbl>() == 408`, `align_of::<ID3D12CommandQueueVtbl>() == 8`;
  - `size_of::<ID3D12CommandQueueXboxDiscoveryVtbl>() == 256`, `align_of::<...>() == 8`;
  - `offset_of!(ID3D12CommandQueueVtbl, xbox_discovery) == 19 * 8 == 152`;
  - for every public field: `offset_of!(ID3D12CommandQueueVtbl, field) == slot * 8` for slots 0..=18 (explicitly `unknown` 0, `get_private_data` 24, `get_device` 56, `update_tile_mappings` 64, `copy_tile_mappings` 72, `execute_command_lists` 80, `set_marker` 88, `begin_event` 96, `end_event` 104, `signal` 112, `wait` 120, `get_timestamp_frequency` 128, `get_clock_calibration` 136, `get_desc` 144).
- Created queue raw vtable checks (`let vtbl = *(queue.as_void_ptr() as *const *const usize)`):
  - all 51 raw slots 0..51 are non-zero;
  - for every public slot `s`, `*vtbl.add(s)` equals the corresponding field function pointer (`&QUEUE_VTBL`-equivalent through `dvt`/queue's `vtbl`), including `slot 10 == execute_command_lists`, `14 == signal`, `15 == wait`, `18 == get_desc`;
  - `vtbl.add(19 + i)` equals `xbox_discovery.slots[i]`; all 32 tail pointers are pairwise distinct and form a set disjoint from the 19 public pointers.

### 6.2 QueryInterface / refcount / lifecycle

- Create queue directly with `new_command_queue(Arc::new(MockHost::new()), Arc::new(UploadTracker::default()), non_default_desc)`.
- For each of `IID_IUNKNOWN`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12PAGEABLE`, `IID_ID3D12COMMAND_QUEUE`: QI through the raw vtable returns `S_OK`, writes the same queue pointer, increments refcount; release returns refcount to 1.
- Unknown GUID / all-`0xFF` GUID returns `E_NOINTERFACE` with `*ppv` null; null `ppv` returns `E_POINTER`.
- Queue header word (vtable pointer) and `queue.ref_count() == 1` are unchanged before/after `GetDesc`, public stubs, and discovery calls; final drop frees cleanly.

### 6.3 `GetDesc` round-trip

- Use a non-default desc (copy/compute list type, nonzero custom priority/flags/node mask distinct per field).
- Call through field `(q_vt.get_desc)(queue_ptr)` and through raw slot 18 transmuted to `unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC`; assert exact equality with created desc both ways.
- Assert null `this` returns `D3D12_COMMAND_QUEUE_DESC::default()`; repeated calls do not alter desc/refcount/header.

### 6.4 Existing handler behavior via synthetic `MockHost`

- Build device + queue + fence on `MockHost` (same synthetic pattern as existing tests, no GPU).
- Raw slot 10 `ExecuteCommandLists`: `(queue, 0, null)` and `(queue, 1, [null])` and `(null, 0, null)` are safe early-return no-ops; field call with a valid closed list (or existing mock bridge covers full copy flow) remains unchanged.
- Raw slot 14 `Signal(queue, fence, 1)` returns `S_OK`; raw slot 15 `Wait(queue, fence, 1)` after signal returns `S_OK`; null `this` or null fence on either returns `E_INVALIDARG`; fence releases cleanly.
- Verify field-based calls `(q_vt.execute_command_lists)`, `(q_vt.signal)`, `(q_vt.wait)` still compile/dispatch after relocation.

### 6.5 Public stub safety and values

- Slots 3/4/5/6/7 via raw dispatch with null `this`, null/sentinel pointer arguments and valid guard buffers: `GetPrivateData` -> `E_NOTIMPL` no write; `SetPrivateData`/`SetPrivateDataInterface`/`SetName` -> `S_OK` no write; `GetDevice` null `ppv` -> `E_NOTIMPL`; aligned `&mut ppv` prefilled non-null -> `E_NOTIMPL` + null; misaligned `ppv` -> `E_INVALIDARG` and surrounding guard bytes unchanged.
- Slots 8/9/11/12/13: call with null `this`, null pointers, invalid sentinel pointers (`0xDEAD_BEEF...`-style values cast to pointers), and valid guard arrays filled with `0xA5`; assert return is `()` (call completes without fault) and every guard byte is unchanged (proves no dereference/write).
- Slot 16 `GetTimestampFrequency`: null `pFrequency` -> `E_INVALIDARG`; misaligned pointer (byte offset 1 into aligned buffer) -> `E_INVALIDARG` and bytes untouched; valid `&mut u64` via queue and null `this` -> `S_OK`, value equals `QUEUE_TIMESTAMP_FREQUENCY_HZ` (1_000_000_000), adjacent guard word untouched.
- Slot 17 `GetClockCalibration`: null `pGpuTimestamp` or null `pCpuTimestamp` -> `E_INVALIDARG` and neither target/guard modified; misaligned either pointer -> `E_INVALIDARG`, neither target modified; both valid -> `S_OK`, `gpu == cpu`, guard words untouched; second call -> `S_OK`, `second.gpu >= first.gpu` and `second.cpu >= first.cpu`.

### 6.6 Discovery tail no-deref + bounded first-hit/disabled tracing

- Raw dispatch every slot 19..=50 through `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32` with: (a) null `this` and zero args, (b) sentinel pointer/values `(0xDEAD_BEEF as *mut c_void, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF)`, (c) real queue pointer, and (d) pointers into `0xA5` guard buffers as args; assert every call returns `E_NOTIMPL` and guard bytes are byte-identical. Assert all 32 slot pointers are distinct/non-null (section 6.1).
- **Trace first-hit and disabled tests without cross-test env races**: `d3d12_trace_enabled()` caches `NYXIA_TRACE_D3D12` in a process-wide `OnceLock`, so the parent test process never mutates the environment. Instead, a child-mode test helper returns immediately unless `NYXIA_QUEUE_TRACE_CHILD_MODE` is set; a parent test spawns `std::env::current_exe()` with `--exact <child_test> --nocapture --test-threads=1`:
  - Enabled child: set `NYXIA_TRACE_D3D12=1` and child marker; child creates a queue with `MockHost` + `UploadTracker::default()` and calls raw tail slots 19 twice, 20 once, and 50 once. Parent captures combined stdout/stderr, asserts child success, exactly one `ID3D12CommandQueue.ext_slot[19]` line, one `[20]` line, one `[50]` line, total occurrences of `ID3D12CommandQueue.ext_slot[` is 3 (first-hit suppression + per-slot distinction), and lines include `a1=0x...`, `a2=0x...`, `a3=0x...` and `-> hr=0x80004001 (E_NOTIMPL)`.
  - Disabled child: remove `NYXIA_TRACE_D3D12` (`env_remove`) with child marker; same calls; parent asserts success and zero occurrences of `ID3D12CommandQueue.ext_slot[` in captured output.
  - Child process has a fresh `OnceLock`, so no race with parallel tests; no env mutation in the parent; no test relies on stderr capture hooks. Child test is inert in a normal single-process test run when marker env is absent.
- Inline `#[cfg(test)] mod tests` in `queue.rs`: test `format_ext_slot_trace` exact string for boundary slots 19 and 50 (contains `[nyxia-d3d12]`, absolute slot, `a1/a2/a3` lowercase hex, `0x80004001 (E_NOTIMPL)`); test `mark_first_hit` on a local `AtomicU64` returns true once per bit 0..31 and false on repeat, ignores out-of-range index without shift panic; test `ext_slot_index` boundaries (18 -> None, 19 -> Some(0), 50 -> Some(31), 51 -> None).

### 6.7 Regression expectations

- All existing `nyxia-d3d12` tests (`mock_bridge_tests.rs`, `dxgi_tests.rs`, `dxbc_tests.rs`, `dxil_tests.rs`, `vk_bridge_e2e.rs`, `xbox_device_tests.rs`) compile and pass unchanged; `nyxia-app` homebrew mock tests compile/pass with `offset_of!`-driven queue offsets; `nyxia-hle` tests unchanged.

---

## 7. Exact file-touch matrix

### Created

| File | Contents |
|---|---|
| `designs/m8k-queue-vtable-plan.md` | This plan (planner-written; author leaves unchanged) |
| `crates/nyxia-d3d12/tests/queue_vtable_tests.rs` | New clean-room synthetic tests per section 6 |

### Modified

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/queue.rs` | Expand `ID3D12CommandQueueVtbl` to canonical 19 public slots in header order + trailing `xbox_discovery` field; preserve field names `execute_command_lists`, `signal`, `wait`, `get_desc` and move their handlers to slots 10/14/15/18; add safe public stubs for slots 8/9/11/12/13 and timestamp/calibration handlers for slots 16/17; harden `stub_get_device` alignment/null handling; add `ID3D12CommandQueueXboxDiscoveryVtbl`, tail constants/type alias/`discovery_vtbl`/32 distinct macro stubs; add private `NYXIA_TRACE_D3D12`-gated first-hit tracer and pure helpers; update module/field docs; optional inline `#[cfg(test)] mod tests` for private tracer helpers; update `QUEUE_VTBL` initializer. No QI/state/lifecycle changes. |

### Explicitly untouched

| Path | Why untouched |
|---|---|
| `crates/nyxia-d3d12/src/{com.rs,trace.rs,types.rs,lib.rs,device.rs,exports.rs,resource.rs,cmdlist.rs,heap.rs,xbox_device.rs,device_stubs.rs,device_registry.rs,fence.rs,allocator.rs,blob.rs,dxgi.rs,pipeline.rs,root_sig.rs,shader.rs,dxbc.rs,dxil.rs}` | Owned by base/other slices (PR #128 and parallel cmdlist lane); queue vtable is already in `impl_com_vtable!`, `trace.rs` exports `d3d12_trace_enabled`/`format_hr` as needed, `types.rs` types reused as-is, no IID/device/cmdlist/heap/resource changes |
| `crates/nyxia-d3d12/tests/{mock_bridge_tests.rs,dxgi_tests.rs,dxbc_tests.rs,dxil_tests.rs,vk_bridge_e2e.rs,xbox_device_tests.rs}` and `tests/fixtures/**` | Existing regression coverage must pass unchanged; new tests live only in new `queue_vtable_tests.rs` |
| `crates/nyxia-d3d12/Cargo.toml`, root `Cargo.toml`, `Cargo.lock`, `THIRD_PARTY.md` | No new dependencies or workspace changes |
| `crates/nyxia-app/**`, `crates/nyxia-hle/**` | No app/HLE edits; queue field names preserved so `offset_of!` and field access sites update automatically |
| `AGENTS.md`, `README.md`, `tools/**`, `.github/**`, `docs/**`, `designs/m8g-xmem-sync-diag-plan.md`, `designs/m8i-sret-fix-plan.md`, `designs/m8i-xbox-d3d12-device-plan.md` | No policy/tool/CI/prior-plan edits; no test counts added to docs |
| Base repository and other worktrees | Read-only; no edits, no staging/commit by planner, no GitHub operations by planner |

---

## 8. Formal-soundness checklist

- [ ] Count and order of slots 0..18 re-verified against `um/d3d12.h` `ID3D12CommandQueueVtbl` lines 8767-8900 (19 entries: 3 IUnknown + 4 ID3D12Object + 1 ID3D12DeviceChild + 11 ID3D12CommandQueue methods); no missing/duplicated/reordered slots.
- [ ] `#[repr(C)]` field order equals section 2.2 table; static `QUEUE_VTBL` initializer names every field; `size_of == 408`, `align_of == 8`, every public offset `slot * 8`, `xbox_discovery` offset 152, discovery size 256; all checked at compile time and runtime.
- [ ] All 51 raw vtable slots non-null; public slots equal their named handler pointers; 32 tail pointers are pairwise distinct and disjoint from public pointers; `ComVtable`/vtable wrapper compatibility preserved over 51 slots without editing `com.rs`.
- [ ] `CommandQueueState::IIDS` and `unknown_vtbl` unchanged; QI for `IUnknown`/`ID3D12Object`/`ID3D12DeviceChild`/`ID3D12Pageable`/`ID3D12CommandQueue` returns same pointer + AddRef; unknown returns `E_NOINTERFACE` with null out; null out returns `E_POINTER`.
- [ ] Existing `ExecuteCommandLists`/`Signal`/`Wait`/`GetDesc` bodies and behavior preserved exactly except slot relocation; `offset_of!`-based guest emitter and field-name test callers work with canonical offsets.
- [ ] `GetDesc` sret-first signature preserved and justified (section 2.5); MSVC-member-order limitation documented rather than guessed; test roundtrip through slot 18 and field call; null `this` returns default.
- [ ] Every missing public stub returns documented value/no-op, never dereferences unverified arguments, never writes invalid output; `GetDevice` zeroes aligned non-null `ppv` before `E_NOTIMPL` and rejects misaligned pointers.
- [ ] Timestamp frequency returns constant 1 GHz on valid output; calibration validates both pointers before writing, returns equal monotonic ticks, no partial writes on error, null/`this` handling documented and tested.
- [ ] No new panic/unwind path across `extern "win64"`; no `unwrap`/`expect`/panicking indexing; alignment checks protect all typed writes; no new locks; existing poison-tolerant upload tracker lock unchanged.
- [ ] Discovery tail is 32 distinct nyxia-owned traced `E_NOTIMPL` stubs at base slot 19/offset 152; no official Xbox names/slot mapping claimed; no argument dereference; sentinel/null/guard tests pass.
- [ ] Trace gate `d3d12_trace_enabled()` checked before atomics/formatting/output; first-hit bitmask bounds checked before shift; max 32 lines; isolated child test proves first-hit-once for slots 19/20/50 and zero output when disabled; inline pure formatter/first-hit tests pass; parent env never mutated.
- [ ] No edits outside the three files in section 7; no changes to existing tests, other vtables/objects, app, HLE, Cargo files, or docs counts.
- [ ] Clean-room/privacy: only public Windows SDK 10.0.26100.0 header + public Learn docs + repo code; no third-party emulator/runtime/title/archive/machine-path/session/raw-log content; `tools/privacy_scan.py .` reports `0 hit(s)`, self-test passes.
- [ ] Verification oracle: all local gates in section 9 pass on final head under the workstation lock; test counts recorded only in PR body, never pinned in repo docs.

---

## 9. Local gates and privacy-safe PR expectations

### 9.1 Local gates (author, final head, under `cpu-heavy.lock` released in `finally`)

Run from the repository root on branch `feat/129-m8k-queue-vtable` (acquire the shared CPU build lock atomically before any cargo command and release it in `finally`; never build while a runtime process is running):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build -p nyxia-app --locked
python tools/privacy_scan.py .
python -I tools/privacy_scan.py --self-test
```

Expected:
- `cargo fmt --all -- --check`: exit 0, no formatting diff (all new public items/fields documented).
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: exit 0, no rustdoc warnings.
- `cargo check --workspace --all-targets --locked`: exit 0 including new integration test and inline tests.
- `cargo test --workspace --locked`: exit 0; new queue vtable tests pass; all existing `nyxia-d3d12`, `nyxia-hle`, `nyxia-app` tests pass unchanged; live test counts only in PR body.
- `cargo build -p nyxia-app --locked`: exit 0.
- `python tools/privacy_scan.py .`: `0 hit(s)`; self-test exits 0.
- No live GPU probe is required. Optional zero-regression smoke (`cargo run --release -p nyxia-app -- --smoke --device 0 --validation` with `VK_LOADER_LAYERS_DISABLE=~implicit~` if needed) may be run only under `heavy.lock`; no live boot probe required for this slice. Any optional probe logs stay outside the repository and are never quoted raw.

### 9.2 Privacy-safe PR expectations

- PR references `Closes #129`, branch `feat/129-m8k-queue-vtable`, and records actual local test results/counts only in the PR body.
- Include evidence lines:
  - `Demo: cargo test --workspace --locked` (new `queue_vtable_tests` + inline tracer tests + existing suites pass; actual counts in PR body only)
  - `Visual: not applicable — no rendering or GUI code changed`
  - `Reuses: ComObject/ComPtr/IUnknownVtbl, UploadTracker, MockHost, trace::d3d12_trace_enabled/format_hr, xbox_device discovery-region pattern`
  - `Removes: compressed 12-slot ID3D12CommandQueueVtbl and misaligned ExecuteCommandLists/Signal/Wait/GetDesc slots`
- PR body and code must contain no machine paths, worktree paths, session IDs, raw live logs, title/archive names, or third-party emulator/runtime references; describe any optional probe only as a privacy-safe summary (slot index/HRESULT, zero host faults). Plan file stays committed as written; no changes to unrelated files or other lanes.
