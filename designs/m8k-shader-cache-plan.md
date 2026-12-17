# M8K (#131) plan: `ID3D12Device9::CreateShaderCacheSession` + minimal `ID3D12ShaderCacheSession`

- Issue: #131 — `feat(d3d12): implement ID3D12Device9::CreateShaderCacheSession + minimal ID3D12ShaderCacheSession (M8K)`
- Workflow role: 0-CPU, read-only Planner (decision 0035). This file is the only artifact written; no build, test, GPU, live probe, staging, or commit command was run.
- Worktree/branch: issue #131 feature branch of the `nyxia` repository, based on `main` at `f7162c6` (final head recorded in PR).
- Clean-room provenance: public Microsoft Learn documentation for `ID3D12Device9::CreateShaderCacheSession`, `ID3D12ShaderCacheSession`, `FindValue`, `StoreValue`, `SetDeleteOnDestroy`, `GetDesc`, `D3D12_SHADER_CACHE_SESSION_DESC`, `D3D12_SHADER_CACHE_MODE`, `D3D12_SHADER_CACHE_FLAGS`, `D3D12_FEATURE_DATA_SHADER_CACHE`, and `D3D12_SHADER_CACHE_SUPPORT_FLAGS`; local public Windows SDK 10.0.26100.0 `um/d3d12.h` and `shared/winerror.h`; the workspace's own source and tests; and the live boundary facts recorded in issue #131 (public slot/method names and HRESULTs only). No third-party emulator/runtime, commercial title/archive name, machine path, raw live log, or session ID is used or reproduced.

## 1. Context verified at slice base (read from this worktree)

- `crates/nyxia-d3d12/src/device.rs` defines `ID3D12DeviceVtbl` as the 80-slot public `ID3D12Device11` prefix (slots 0..=79) plus the 64-slot nyxia discovery region. Slot 73 is currently typed as the generic four-`usize` HRESULT stub:
  `create_shader_cache_session: unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT`.
- `static DEVICE_VTBL` and `static XBOX_DEVICE_VTBL` are both built from the single `device_vtbl!($slot48)` macro in `device.rs`; every slot except slot 48 is shared by construction. Slot 73 is wired to the imported `dev_create_shader_cache_session`, which lives in `crates/nyxia-d3d12/src/device_stubs.rs` as
  `hresult_notimpl_stub!(dev_create_shader_cache_session, 73, "CreateShaderCacheSession")` (returns `E_NOTIMPL`, dereferences nothing, traces slot 73 first hit).
- `DeviceState` carries `device_origin: DeviceOrigin { Windows, Xbox }`, private `com_this: AtomicUsize`, and `Drop` unregisters from `device_registry`. `create_device_with_callbacks_and_origin` registers the live device. `is_active_device(this)` is a pointer-value-only live-device registry query.
- `return_com_interface(ptr, riid, ppv)` in `device.rs` is the shared creation-handler convention: null `riid` writes the raw pointer and returns `S_OK`; non-null `riid` delegates to `ComObject::query_interface` (zeroing the out pointer first, supporting `IID_IUNKNOWN` or `S::IIDS`, returning `E_NOINTERFACE` for anything else) and drops the local `ComPtr` on refusal, so no object leaks.
- `device.rs` `dev_check_feature_support` currently handles `D3D12_FEATURE` values 0, 1, 2, 3, 4, 6, 7, 8, 16, 22, 27, 32, 41 and falls through to `E_INVALIDARG` for everything else (including `D3D12_FEATURE_SHADER_CACHE = 19`). Every feature arm validates exact `feature_support_data_size` (`size_of::<D3D12_FEATURE_DATA_*>()`), writes through the non-null checked out pointer, and returns `S_OK` or `E_INVALIDARG`.
- Existing COM objects (`heap.rs`, `queue.rs`, `resource.rs`) establish the module pattern: `#[repr(C)]` vtable struct with `unknown: IUnknownVtbl` first, `ComImpl::IIDS` for QI, `ComObject` static vtable with `unknown_vtbl::<V, S>()`, a `new_*` constructor, `Drop` cleanup, and small `GetPrivateData`/`SetPrivateData`/`SetPrivateDataInterface`/`SetName`/`GetDevice` stubs (`E_NOTIMPL`, `S_OK`, `S_OK`, `S_OK`, and `GetDevice` zeroing `*ppv` onto as `E_NOTIMPL`).
- `com.rs` keeps the privacy of the `sealed::Sealed` trait inside `com.rs`; `ComVtable` is implemented only through the `impl_com_vtable!(...)` list there. Adding a new COM vtable type therefore requires one mechanical entry in `com.rs`'s list (in addition to the new IID constant), because `ComObject::new` requires `V: ComVtable`.
- `trace.rs` conventions: env-gated once by `d3d12_trace_enabled()`, per-event trace functions return before formatting, touching atomics, or allocating when disabled, then use a bounded `static EMITTED: AtomicU32` cap (64) and `eprintln!`; pure `format_*_trace` functions are unit-tested with synthetic values; `iid_name` maps known IIDs to names; `trace_device_slot(slot, method, this)` emits one first-hit line per public slot (0..=79) via a two-word atomic bitmask; `trace_query_interface` is called generically from `ComObject::query_interface` (capped at 128).
- `crates/nyxia-d3d12/tests/xbox_device_tests.rs` has a stale slot-73 expectation that this slice must account for:
  - `device_vtable_layout_matches_public_device11_prefix` asserts `assert_slot_offset!(73, create_shader_cache_session)` and raw vtable slot 73 equals the `create_shader_cache_session` field pointer; both remain valid.
  - `device_vtable_raw_slot_dispatch` includes `73` in `notimpl_slots` and calls every listed slot with sentinel args `(dp, usize::MAX, usize::MAX - 1, 0x7FFF_FFFF_FFFF_FFFF)` and `(null, 0, 0, 0)`, asserting `E_NOTIMPL` for each; it also asserts `notimpl_slots.contains(&73)`. Those two expectations directly contradict the new real slot-73 handler and must be minimally updated (section 7).
- Public SDK `um/d3d12.h` facts (10.0.26100.0):
  - `ID3D12Device9` inherits `ID3D12Device8` and declares at lines 22535-22538:
    `HRESULT CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC *pDesc, REFIID riid, _COM_Outptr_opt_ void **ppvSession);`
    The C vtable form for `ID3D12Device9`/`ID3D12Device10`/`ID3D12Device11` is at lines 23163-23168, 24133-24138, 25123-25128 (slot 73 in the repo's public 80-slot prefix; slot offset 584 bytes in `ID3D12DeviceVtbl`).
  - `D3D12_SHADER_CACHE_SESSION_DESC` (lines 22109-22118): `GUID Identifier; D3D12_SHADER_CACHE_MODE Mode; D3D12_SHADER_CACHE_FLAGS Flags; UINT MaximumInMemoryCacheSizeBytes; UINT MaximumInMemoryCacheEntries; UINT MaximumValueFileSizeBytes; UINT64 Version;` — 48 bytes, 8-byte alignment on x64 (implicit 4-byte padding before `Version`).
  - `D3D12_SHADER_CACHE_MODE`: `MEMORY = 0`, `DISK = 1` (lines 22093-22098). `D3D12_SHADER_CACHE_FLAGS`: `NONE = 0`, `DRIVER_VERSIONED = 0x1`, `USE_WORKING_DIR = 0x2` (lines 22100-22108). There is **no** `D3D12_SHADER_CACHE_VERSION` constant in public `d3d12.h`; `Version` is an application-chosen `UINT64` and no constant is invented.
  - `ID3D12ShaderCacheSession : public ID3D12DeviceChild`, IID `28e2495d-0f64-4ae4-a6ec-129255dc49a8` (lines 22306, 35745; public Learn page). Its Win64 C vtable (lines 22340-22426) has 12 slots: 0 `QueryInterface`, 1 `AddRef`, 2 `Release`, 3 `GetPrivateData`, 4 `SetPrivateData`, 5 `SetPrivateDataInterface`, 6 `SetName`, 7 `GetDevice`, 8 `FindValue`, 9 `StoreValue`, 10 `SetDeleteOnDestroy` (`void`), 11 `GetDesc`. Note the public method names are `FindValue` and `SetDeleteOnDestroy` (not `OpenValue`/`SetDeleteOnClose`), `SetDeleteOnDestroy` returns `void`, and `GetDesc` on `_WIN32` is the sret-pointer form `D3D12_SHADER_CACHE_SESSION_DESC *(This, D3D12_SHADER_CACHE_SESSION_DESC *RetVal)`.
  - Signatures: `FindValue(This, const void *pKey, UINT KeySize, void *pValue, UINT *pValueSize) -> HRESULT`; `StoreValue(This, const void *pKey, UINT KeySize, const void *pValue, UINT ValueSize) -> HRESULT`; `GetDesc(This, ...)` returns `D3D12_SHADER_CACHE_SESSION_DESC`.
  - `D3D12_FEATURE_SHADER_CACHE = 19` (line 2343); `D3D12_SHADER_CACHE_SUPPORT_FLAGS` (lines 2644-2654): `NONE = 0`, `SINGLE_PSO = 0x1`, `LIBRARY = 0x2`, `AUTOMATIC_INPROC_CACHE = 0x4`, `AUTOMATIC_DISK_CACHE = 0x8`, `DRIVER_MANAGED_CACHE = 0x10`, `SHADER_CONTROL_CLEAR = 0x20`, `SHADER_SESSION_DELETE = 0x40`; `D3D12_FEATURE_DATA_SHADER_CACHE { D3D12_SHADER_CACHE_SUPPORT_FLAGS SupportFlags; }` (lines 2657-2660).
  - Public `shared/winerror.h` HRESULTs: `DXGI_ERROR_NOT_FOUND = 0x887A0002` (already `crate::dxgi::DXGI_ERROR_NOT_FOUND`), `DXGI_ERROR_CACHE_FULL = 0x887A0034`, `DXGI_ERROR_CACHE_HASH_COLLISION = 0x887A0035`, `DXGI_ERROR_ALREADY_EXISTS = 0x887A0036`.
- Public Learn docs behavior: `CreateShaderCacheSession` creates an object granting access to a shader cache; returns `DXGI_ERROR_ALREADY_EXISTS` when creating a disk cache with an existing identifier and a mismatched version while other sessions are open. Descriptor defaults when fields are zero: `MaximumInMemoryCacheSizeBytes` 1 KB, `MaximumInMemoryCacheEntries` 128, `MaximumValueFileSizeBytes` 128 MB; `Mode = MEMORY` discs all stores on session destroy, `Mode = DISK` persists unless cleared; `FindValue` performs exact-key lookup, is documented as a two-call size-then-data pattern, and returns `DXGI_ERROR_NOT_FOUND` when absent (and documents `DXGI_ERROR_CACHE_HASH_COLLISION`); `StoreValue` returns `DXGI_ERROR_ALREADY_EXISTS` for an existing key and `DXGI_ERROR_CACHE_FULL` when the cache would exceed its maximum; `SetDeleteOnDestroy` is `void` and clears the cache when all session objects for it are destroyed; `GetDesc` returns the description used to create the session.
- Live boundary facts from issue #131 on merged `main`: the probe already observes `D3D12XboxCreateDevice`/QI `ID3D12Device11` `S_OK`, slot 26, slot 8, queue QI, slot 36, fence QI, slot 48 Xbox `CreateCommandQueueX` x4 `S_OK`, queue/fence QIs, slot 9 + allocator QI `S_OK`, then `ID3D12Device.slot[73]` reaching the generic `E_NOTIMPL` stub followed by guest `BREAKPOINT` with zero host/guest faults. The same public 80-slot ordering has matched every previously observed slot; slot 73 is therefore treated as public `ID3D12Device9::CreateShaderCacheSession` for both device origins, with residual ABI uncertainty recorded in section 5.

## 2. Decision 1 — slot 73 `CreateShaderCacheSession` Win64 ABI and handler

### 2.1 Vtable field and wiring

- Change `ID3D12DeviceVtbl::create_shader_cache_session` in `crates/nyxia-d3d12/src/device.rs` to the canonical public signature:
  ```rust
  /// `ID3D12Device9::CreateShaderCacheSession` (slot 73, both device origins).
  pub create_shader_cache_session: unsafe extern "win64" fn(
      *mut c_void,
      *const D3D12_SHADER_CACHE_SESSION_DESC,
      *const GUID,
      *mut *mut c_void,
  ) -> HRESULT,
  ```
- Win64 ABI mapping: `rcx = this`, `rdx = pDesc`, `r8 = riid`, `r9 = ppvSession`, `eax = HRESULT`. This is a scalar `HRESULT` return (no sret), unlike slots 25/26/56/68.
- The `device_vtbl!` macro's single `create_shader_cache_session: dev_create_shader_cache_session,` entry is retained; the function name resolves to the new local `dev_create_shader_cache_session` in `device.rs`, so both `DEVICE_VTBL` (Windows) and `XBOX_DEVICE_VTBL` (Xbox) share the same real handler automatically. Slot 73 stays at byte offset `73 * 8 = 584`; total vtable size/alignment remain unchanged (1152 / 8).
- Remove `dev_create_shader_cache_session` from the `use crate::device_stubs::{...}` import list in `device.rs`, and delete its `hresult_notimpl_stub!(dev_create_shader_cache_session, 73, "CreateShaderCacheSession");` declaration in `device_stubs.rs` (all other generic stubs, including slot 74 `ShaderCacheControl`, stay untouched and `E_NOTIMPL`). Optionally refresh the `device_stubs.rs` module header wording to say "remaining generic stubs" without changing behavior.
- Handler placement: in `device.rs` next to the other creation handlers (`dev_create_heap` / `dev_create_fence` area), using the same two-layer wrapper/inner shape as slot 48 (`dev_open_existing_heap_from_address`) so the trace is emitted exactly once with the final HRESULT and copies of the parsed desc/riid. `device.rs` already owns `return_com_interface`, `is_active_device`, and `ID3D12Device::from_raw`; the new object constructor lives in `crates/nyxia-d3d12/src/shader_cache.rs`.

### 2.2 Exact validation order and behavior (`create_shader_cache_session_inner`)

1. `trace_device_slot(73, "CreateShaderCacheSession", this)` (first-hit, env-gated).
2. If `ppv_session.is_null()` -> return `E_POINTER`. No other argument is read or dereferenced. Rationale: public header SAL marks `ppvSession` `_COM_Outptr_opt_` (optional) and Learn docs define no probe/S_FALSE behavior; issue acceptance and every existing device creation handler in this crate (`CreateCommandQueue`, `CreateCommandList`, `CreateDescriptorHeap`, `CreateRootSignature`, `CreateGraphicsPipelineState`, `CreateComputePipelineState`, `CreateCommittedResource`, `CreateFence`, `CreateHeap`, `CreatePlacedResource`, `CreateCommandQueueX`) treat a null out pointer as `E_POINTER`. Keep that repo-wide convention; do not invent an S_FALSE probe or allocate an unreturned session.
3. If `(ppv_session as usize) % align_of::<*mut c_void>() != 0` -> return `E_INVALIDARG`. A misaligned out pointer cannot be safely zeroed; nothing is written. (This is a safe refutation beyond existing handlers and matches the issue's null/alignment validation requirement.)
4. Write `*ppv_session = std::ptr::null_mut()` once. Every subsequent failure leaves `*ppv_session == null`; success writes exactly once through `return_com_interface`/QI.
5. If `desc.is_null()` -> return `E_INVALIDARG`. Public `pDesc` is `_In_` (non-null required) and Learn docs describe it as the descriptor to create; do **not** synthesize a default descriptor on null — refuse safely with zeroed output. `D3D12_SHADER_CACHE_SESSION_DESC` has no size/length field, so the bounded read is exactly one 48-byte struct.
6. If `!is_active_device(this)` -> return `E_INVALIDARG`. This is a pointer-value-only live-device registry check; null, fabricated, or stale `this` is never dereferenced. Only after this gate call `let Some(_dev) = ID3D12Device::from_raw(this) else { return E_INVALIDARG; }`. No `DeviceOrigin` restriction: both origins share the canonical public slot 73 handler (section 5).
7. Copy the descriptor **once** with `std::ptr::read_unaligned(desc)` into a local `D3D12_SHADER_CACHE_SESSION_DESC` (tolerates a misaligned guest pointer without UB; never re-reads `desc`; reads exactly 48 bytes). Record `trace.desc = Some(desc_val)` before field validation so rejected descriptors are diagnosable.
8. Validate public enum fields:
   - `desc_val.mode` must be `D3D12_SHADER_CACHE_MODE_MEMORY` (0) or `D3D12_SHADER_CACHE_MODE_DISK` (1); otherwise return `E_INVALIDARG`.
   - `desc_val.flags & !(D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR) != 0` -> return `E_INVALIDARG` (reserved bits rejected, matching the public bitflags definition).
   - `MaximumInMemoryCacheSizeBytes`, `MaximumInMemoryCacheEntries`, `MaximumValueFileSizeBytes`, `Version`, and `Identifier` are accepted verbatim (any `u32`/`u64`/GUID); zero values are stored verbatim and interpreted at cache-use time using the documented defaults (section 3.2). No allocation or host call happens at create, so "huge" descriptor numbers are safe and `GetDesc` round-trips the exact bytes.
9. Read `riid` once into `let riid_copy: Option<GUID> = if riid.is_null() { None } else { Some(std::ptr::read_unaligned(riid)) };`. Reading occurs only after pointer/device validation; `riid` is never re-read. Record `trace.riid = riid_copy`.
10. Construct the session COM object with `new_shader_cache_session(desc_val)` (no `HostGpu` call, no disk I/O, no global cache table; independent in-memory session per successful call), then `return_com_interface(session, riid_ptr, ppv_session)` where `riid_ptr` points to `riid_copy` or is null.
    - Null `riid` -> existing convention: writes the raw `*mut ID3D12ShaderCacheSession` pointer, returns `S_OK`, caller owns one reference.
    - Non-null supported `riid` (`IID_ID3D12SHADER_CACHE_SESSION`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12OBJECT`, `IID_IUNKNOWN`) -> `S_OK`, `*ppv_session` is the session pointer with one caller reference (QI adds one, local `ComPtr` drop releases one); refcount is 1 on return.
    - Non-null unsupported `riid` -> `ComObject::query_interface` zeroes `*ppv_session` and returns `E_NOINTERFACE`; the local `ComPtr` drops, runs `ShaderCacheSessionState::drop` (unregisters from the live-session registry; the state/map are freed), so no leak.
11. Wrapper `dev_create_shader_cache_session` returns the inner HRESULT after emitting exactly one `trace_create_shader_cache_session(this, trace.desc, trace.riid, hr)` line (gated/capped; section 4.3).
- Error mapping: only `E_POINTER`, `E_INVALIDARG`, `E_NOINTERFACE`, `S_OK` from validation/QI, and (if allocation fallible paths inside the session state ever run at create) no fallible allocation occurs during create; `ComObject::new` follows the crate's existing infallible-box convention. There is no `DXGI_ERROR_ALREADY_EXISTS` cross-session check in this slice because sessions have independent in-memory maps and no process-wide identifier table (documented residual semantics; section 3.2).
- `ShaderCacheControl` (slot 74) remains the existing generic `E_NOTIMPL` stub; it is out of scope until live evidence/issue scope calls for it. `CheckFeatureSupport` is extended separately in section 4.1.

## 3. Decision 2 — `ID3D12ShaderCacheSession` vtable and minimal safe object

### 3.1 Exact public vtable layout and signatures (`crates/nyxia-d3d12/src/shader_cache.rs`)

`ID3D12ShaderCacheSessionVtbl` is `#[repr(C)]`, 12 pointer slots (96 bytes, align 8), field order and Win64 C vtable signatures from public `um/d3d12.h` lines 22340-22426:

| Slot | Byte offset | Field | Rust type (`unsafe extern "win64"`) |
|---|---|---|---|
| 0..2 | 0, 8, 16 | `unknown: IUnknownVtbl` | `QueryInterface(this, riid, ppv)`, `AddRef`, `Release` |
| 3 | 24 | `get_private_data` | `fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT` |
| 4 | 32 | `set_private_data` | `fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT` |
| 5 | 40 | `set_private_data_interface` | `fn(*mut c_void, *const GUID, *const c_void) -> HRESULT` |
| 6 | 48 | `set_name` | `fn(*mut c_void, *const u16) -> HRESULT` |
| 7 | 56 | `get_device` | `fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT` |
| 8 | 64 | `find_value` | `fn(*mut c_void, *const c_void, u32, *mut c_void, *mut u32) -> HRESULT` |
| 9 | 72 | `store_value` | `fn(*mut c_void, *const c_void, u32, *const c_void, u32) -> HRESULT` |
| 10 | 80 | `set_delete_on_destroy` | `fn(*mut c_void)` (returns `void`) |
| 11 | 88 | `get_desc` | `fn(*mut c_void, *mut c_void) -> *mut D3D12_SHADER_CACHE_SESSION_DESC` (dual-convention sret, below) |

- `get_desc` uses two opaque pointer arguments (`arg1`, `arg2`) returning the out pointer because the public header exposes both the Win64 C sret-pointer form `(This, RetVal)` and the C++ return-by-value form, and the live guest has already demonstrated sret-first calls (`arg1 = result buffer`, `arg2 = this`) on struct-returning device slots 25/26/56/68. The handler resolves roles by live-session registry membership (section 3.2) and supports both this-first and sret-first calls for live sessions without ever blindly dereferencing `arg1` as `this`. Layout is still one function-pointer slot at offset 88.
- `ID3D12ShaderCacheSessionVtbl` is added to `impl_com_vtable!(...)` in `com.rs` with a safety comment (all slots `extern "win64"` fn pointers plus nested `IUnknownVtbl`, `#[repr(C)]`, size 96, align 8). `com.rs` also gains `IID_ID3D12SHADER_CACHE_SESSION = GUID::new(0x28e2_495d, 0x0f64, 0x4ae4, [0xa6, 0xec, 0x12, 0x92, 0x55, 0xdc, 0x49, 0xa8])` with doc comment. This one mechanical `com.rs` registration is required because `sealed::Sealed` is private to `com.rs`; no other `com.rs` behavior changes.

### 3.2 Object state, registry, lifecycle, and method semantics

- `ShaderCacheSessionState` (public fields documented; constructed only via `new_shader_cache_session`):
  - `pub desc: D3D12_SHADER_CACHE_SESSION_DESC` — exact stored descriptor returned by `GetDesc`.
  - `entries` / `total_bytes` — private `Mutex<CacheEntries>` where `CacheEntries { entries: HashMap<Vec<u8>, Vec<u8>>, total_bytes: usize }`; all lock acquisition uses `.unwrap_or_else(|p| p.into_inner())` (poison-tolerant); no guest memory is read or written while the lock is held in a way that can re-enter; no `unwrap`/indexing/overflow panic paths across `extern "win64"`.
  - `pub delete_on_destroy: AtomicBool` — set by `SetDeleteOnDestroy` (initial `false`); the per-session map is dropped with the object (so clearing on last-session destroy is inherent for this volatile in-memory model).
  - `com_this: AtomicUsize` — private, zero before registration, set to the exact `ComObject` pointer by `new_shader_cache_session`; `Drop` unregisters it from the live-session registry.
- `impl ComImpl for ShaderCacheSessionState { const IIDS: &'static [GUID] = &[IID_ID3D12OBJECT, IID_ID3D12DEVICE_CHILD, IID_ID3D12SHADER_CACHE_SESSION]; }` — `IID_IUNKNOWN` is accepted automatically by `ComObject::query_interface`. Public inheritance `ID3D12ShaderCacheSession : ID3D12DeviceChild : ID3D12Object : IUnknown` is covered. Do **not** add `IID_ID3D12PAGEABLE` (session is not a Pageable interface; test QI `IID_ID3D12PAGEABLE` returns `E_NOINTERFACE` with zeroed out and unchanged refcount).
- `pub type ID3D12ShaderCacheSession = ComObject<ID3D12ShaderCacheSessionVtbl, ShaderCacheSessionState>;`
- Live-session registry (private to `shader_cache.rs`, mirroring `device_registry`): `static ACTIVE_SESSIONS: OnceLock<RwLock<HashSet<usize>>>`; `register_session`/`unregister_session` ignore `0`, recover from poison, and operate on pointer values only. `is_active_session(this)` checks membership without dereferencing; every non-sret handler calls it before `ID3D12ShaderCacheSession::from_raw(this)`. The registry lock is a leaf lock and is never held across session-state access, guest memory access, or tracing.
- `pub fn new_shader_cache_session(desc: D3D12_SHADER_CACHE_SESSION_DESC) -> ComPtr<ID3D12ShaderCacheSession>`: `ComObject::new(&SHADER_CACHE_SESSION_VTBL, ShaderCacheSessionState { desc, entries: Mutex::new(CacheEntries::default()), delete_on_destroy: AtomicBool::new(false), com_this: AtomicUsize::new(0) })`; store `this` into `com_this` with `Release`; `register_session(this as *mut c_void)`; return the `ComPtr`. No `HostGpu` calls, no filesystem calls, no global identifier table: every successful `CreateShaderCacheSession` produces an independent volatile in-memory cache session. `Mode = DISK` is accepted and round-tripped but has no host disk backing (`USE_WORKING_DIR`/`DRIVER_VERSIONED` are stored, no path/file side effects); creating two sessions with the same `Identifier` succeeds independently (documented residual; public `DXGI_ERROR_ALREADY_EXISTS` cross-session behavior for disk caches is not modeled in this minimal slice).
- `FindValue` (`session_find_value`):
  1. If `!is_active_session(this)` -> `E_INVALIDARG` (no deref of fabricated/null/stale `this`).
  2. If `p_value_size.is_null()` -> `E_INVALIDARG` (nothing else read/written).
  3. If `p_key.is_null() && key_size != 0` -> `E_INVALIDARG`. Null `pKey` with `KeySize == 0` is treated as an empty key with no dereference.
  4. Compute effective `max_bytes = if desc.maximum_in_memory_cache_size_bytes == 0 { 1024 } else { desc.maximum_in_memory_cache_size_bytes }`. If `u64::from(key_size) > u64::from(max_bytes)` -> return `DXGI_ERROR_NOT_FOUND` immediately without reading `pKey` (no stored key can be that large; this also makes a huge `KeySize` with a sentinel pointer safe/deterministic).
  5. Copy the key bytes (when `key_size > 0`, after the non-null check) into a fallibly reserved `Vec<u8>` (`try_reserve_exact` -> `E_OUTOFMEMORY` on failure) without holding the mutex; lock once, look up exact key bytes, clone the stored value into a local `Vec<u8>` using fallible `try_reserve_exact`/extend -> `E_OUTOFMEMORY` on failure, unlock before any guest out-pointer writes. Exact byte-key matching means no hash-collision error is exposed (`DXGI_ERROR_CACHE_HASH_COLLISION` is unreachable by construction; documented).
  6. Miss -> return `DXGI_ERROR_NOT_FOUND` (`0x887A0002`); `pValue` and `*pValueSize` are left untouched (caller must check HRESULT first), and no guest writes occur.
  7. Hit with stored length `L` (`u32::try_from(L)`; on impossible failure return `E_FAIL`): read caller capacity via `read_unaligned(p_value_size)`; if `p_value.is_null()` **or** `capacity < L`: write `*p_value_size = L` via `write_unaligned`, copy nothing, return `S_OK`. Else if `L > 0`: `copy_nonoverlapping(value.as_ptr(), p_value.cast::<u8>(), L as usize)` (never more than `L` bytes and only when capacity >= L, so guard bytes after the value and any excess capacity bytes are untouched), then write `*p_value_size = L` via `write_unaligned`, return `S_OK`. This implements the documented two-call size-then-data pattern; public docs list no insufficient-buffer error code for `FindValue`.
- `StoreValue` (`session_store_value`):
  1. If `!is_active_session(this)` -> `E_INVALIDARG`.
  2. If `p_key.is_null() && key_size != 0` -> `E_INVALIDARG`; if `p_value.is_null() && value_size != 0` -> `E_INVALIDARG`. Null pointer with size 0 is treated as an empty byte slice with no dereference.
  3. Compute effective limits from immutable `desc`: `max_bytes = if maximum_in_memory_cache_size_bytes == 0 { 1024 } else { ... }`; `max_entries = if maximum_in_memory_cache_entries == 0 { 128 } else { ... }`. (`MaximumValueFileSizeBytes` is stored/round-tripped but not enforced as a disk-file limit in this volatile in-memory model; documented.)
  4. If `u64::from(key_size) + u64::from(value_size) > u64::from(max_bytes)` -> return `DXGI_ERROR_CACHE_FULL` immediately without reading `pKey`/`pValue` (checked `u64` sum; huge sizes with sentinel pointers are therefore safe and deterministic).
  5. Copy key and value bytes into fallibly reserved local `Vec<u8>` buffers (`try_reserve_exact` failure -> `E_OUTOFMEMORY`; `try_reserve_exact` before copying avoids aborting on over-large allocations) with no locks held.
  6. Lock `entries` once:
     - If `entries.contains_key(&key)` -> return `DXGI_ERROR_ALREADY_EXISTS` (`0x887A0036`; public docs say an existing key is not overwritten; original value unchanged).
     - If `entries.len() >= max_entries` -> return `DXGI_ERROR_CACHE_FULL` (`0x887A0034`).
     - Let `entry_bytes = key.len().checked_add(value.len())` (already <= `max_bytes`) and `new_total = total_bytes.checked_add(entry_bytes)`; if overflow or `new_total > max_bytes as usize` -> return `DXGI_ERROR_CACHE_FULL`.
     - Insert `(key, value)`, set `total_bytes = new_total`, return `S_OK`. Drop guard before returning.
  7. `DXGI_ERROR_ALREADY_EXISTS` and `DXGI_ERROR_CACHE_FULL` constants are defined with docs in `shader_cache.rs` from public `shared/winerror.h`; `DXGI_ERROR_NOT_FOUND` is reused from `crate::dxgi`.
- `SetDeleteOnDestroy` (`session_set_delete_on_destroy`, returns `()`): if `!is_active_session(this)` return (no-op); otherwise `from_raw` and store `true` into `state.delete_on_destroy` with `Release`. Safe for null/fabricated/stale `this` (no deref), safe to call repeatedly; subsequent `FindValue`/`StoreValue` on the same live session still operate normally; final `Release` drops the state/map (cache cleared).
- `GetDesc` (`session_get_desc`):
  - Private `ResolvedSessionSret { this, result, this_is_session, result_refused_session }` from pointer-value-only registry membership:
    - `arg1` registered, `arg2` registered (same or distinct) -> `result_refused_session = true`, `result = null`.
    - `arg1` registered, `arg2` not -> `this = arg1`, `result = arg2`, `this_is_session = true`.
    - `arg1` not registered, `arg2` registered -> `this = arg2`, `result = arg1`, `this_is_session = true` (guest sret-first order).
    - neither registered -> `this_is_session = false`, `result = arg1` (handler will refuse without writing).
  - Handler requires `this_is_session && !result_refused_session && !result.is_null() && (result as usize) % align_of::<D3D12_SHADER_CACHE_SESSION_DESC>() == 0`. If any condition fails, return `std::ptr::null_mut()` and write nothing (never dereference unregistered `this`, never write to a registered session pointer, never write through null/misaligned result; this is stricter than device sret defaults and safe for fabricated pointers). Only after all checks pass, `from_raw(this)` (live registered session), cast `result` to `*mut D3D12_SHADER_CACHE_SESSION_DESC`, write the stored `desc` (48 bytes) through the aligned out pointer, and return `result`. Trailing bytes beyond 48 in caller storage are untouched.
- Object/DeviceChild stubs follow existing `heap.rs`/`queue.rs`/`resource.rs` conventions with no pointer dereference: `GetPrivateData` -> `E_NOTIMPL`; `SetPrivateData` -> `S_OK`; `SetPrivateDataInterface` -> `S_OK`; `SetName` -> `S_OK`; `GetDevice(this, riid, ppv)` -> zero `*ppv` if non-null then `E_NOTIMPL` (does not dereference `riid`/`this`; device back-pointer plumbing is not needed for this slice).
- Panic safety: all vtable functions are `unsafe extern "win64"`; no `unwrap`, no slice indexing, no unchecked arithmetic (`checked_add`/`u64` widening), lock poison recovered via `into_inner`, pointer null/alignment checks precede all writes, `read_unaligned`/`write_unaligned` used for possibly misaligned guest scalar/struct pointers, `copy_nonoverlapping` only after capacity/pointer checks, and 0-length copies are skipped. Only `ComObject::new`'s Box allocation is infallible per crate convention.

## 4. Decision 3 — types, feature support, IID, trace

### 4.1 `types.rs` additions (public SDK values, fully documented)

Add `use crate::com::GUID;` and a cohesive documented block (near the feature-support section) with no semantic changes to existing types:

```rust
/// `D3D12_SHADER_CACHE_MODE`.
pub type D3D12_SHADER_CACHE_MODE = u32;
/// `D3D12_SHADER_CACHE_MODE_MEMORY` (`0`): volatile in-memory cache.
pub const D3D12_SHADER_CACHE_MODE_MEMORY: D3D12_SHADER_CACHE_MODE = 0;
/// `D3D12_SHADER_CACHE_MODE_DISK` (`1`): disk-backed cache mode.
pub const D3D12_SHADER_CACHE_MODE_DISK: D3D12_SHADER_CACHE_MODE = 1;

/// `D3D12_SHADER_CACHE_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_FLAGS = u32;
/// No shader cache flags.
pub const D3D12_SHADER_CACHE_FLAG_NONE: D3D12_SHADER_CACHE_FLAGS = 0;
/// Cache implicitly versioned by the driver (`0x1`).
pub const D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED: D3D12_SHADER_CACHE_FLAGS = 0x1;
/// Store cache in the working directory (`0x2`).
pub const D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR: D3D12_SHADER_CACHE_FLAGS = 0x2;

/// `D3D12_SHADER_CACHE_SESSION_DESC` (48 bytes on x64, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct D3D12_SHADER_CACHE_SESSION_DESC {
    /// Unique cache identifier (`GUID`).
    pub identifier: GUID,
    /// Cache mode (`D3D12_SHADER_CACHE_MODE`).
    pub mode: D3D12_SHADER_CACHE_MODE,
    /// Cache flags (`D3D12_SHADER_CACHE_FLAGS`).
    pub flags: D3D12_SHADER_CACHE_FLAGS,
    /// Maximum in-memory cache size in bytes (0 -> documented default 1 KB).
    pub maximum_in_memory_cache_size_bytes: u32,
    /// Maximum in-memory cache entries (0 -> documented default 128).
    pub maximum_in_memory_cache_entries: u32,
    /// Maximum value file size for disk mode (0 -> documented default 128 MB).
    pub maximum_value_file_size_bytes: u32,
    /// Application/driver cache version (`UINT64`; any value accepted).
    pub version: u64,
}
```
plus a manual `impl Default` zeroing `identifier` via `GUID::new(0, 0, 0, [0; 8])` and all other fields to 0 (GUID does not implement `Default`; do not change `GUID` in `com.rs`). No `D3D12_SHADER_CACHE_VERSION` constant is added because none exists in public `d3d12.h`.

Feature support additions in the same file:

```rust
/// Query `D3D12_FEATURE_DATA_SHADER_CACHE` (`19`).
pub const D3D12_FEATURE_SHADER_CACHE: D3D12_FEATURE = 19;

/// `D3D12_SHADER_CACHE_SUPPORT_FLAGS` bitmask.
pub type D3D12_SHADER_CACHE_SUPPORT_FLAGS = u32;
/// No shader caching support.
pub const D3D12_SHADER_CACHE_SUPPORT_NONE: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0;
/// CachedPSO pipeline-state member support (`0x1`).
pub const D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x1;
/// Pipeline library support (`0x2`).
pub const D3D12_SHADER_CACHE_SUPPORT_LIBRARY: D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x2;
/// Automatic in-process cache (`0x4`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE:
    D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x4;
/// Automatic disk cache (`0x8`).
pub const D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE:
    D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x8;
/// Driver-managed cache (`0x10`).
pub const D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE:
    D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x10;
/// Explicit shader-cache clear control (`0x20`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR:
    D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x20;
/// Shader cache session deletion support (`0x40`).
pub const D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE:
    D3D12_SHADER_CACHE_SUPPORT_FLAGS = 0x40;

/// `D3D12_FEATURE_DATA_SHADER_CACHE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12_FEATURE_DATA_SHADER_CACHE {
    /// Supported shader-caching feature bits.
    pub support_flags: D3D12_SHADER_CACHE_SUPPORT_FLAGS,
}
```

Decision: **do** add the `CheckFeatureSupport` arm in `device.rs` (`dev_check_feature_support`), because the live guest is actively probing shader-cache session support and this feature is the documented public gate for `ID3D12Device9::CreateShaderCacheSession`/session deletion; leaving it on the `E_INVALIDARG` fallback risks an avoidable next boundary. Exact arm:
- `D3D12_FEATURE_SHADER_CACHE`: if `size != size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>()` -> `E_INVALIDARG`; else write `out.support_flags = D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE` (`0x40`) and return `S_OK`.
- Value rationale: `0x40` (`SHADER_SESSION_DELETE`) is the only public support bit directly matched by this slice's implemented explicit session-deletion behavior (`SetDeleteOnDestroy`). Do not advertise `SINGLE_PSO`, `LIBRARY`, automatic caches, driver-managed cache, or `SHADER_CONTROL_CLEAR` because cached-PSO consumption, pipeline libraries, automatic/driver caches, and `ShaderCacheControl` (slot 74) are not implemented; `0x40` is deterministic, honest, and testable on both origins. (Residual note: if live evidence shows the guest requires a different documented bit, adjust in follow-up with public docs evidence rather than guessing now.)

### 4.2 `com.rs` / `lib.rs`

- `com.rs`: add documented `IID_ID3D12SHADER_CACHE_SESSION` constant (value in section 3.1) and add `crate::shader_cache::ID3D12ShaderCacheSessionVtbl` to `impl_com_vtable!` with a one-line safety comment. No other changes (existing IIDs `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD`, `IID_IUNKNOWN` already exist; no `ID3D12Pageable` added).
- `lib.rs`: add only `pub mod shader_cache;` (thin module declaration between `pub mod shader;` and `pub mod trace;`). No bulk code. Tests import `nyxia_d3d12::shader_cache::{ID3D12ShaderCacheSession, ID3D12ShaderCacheSessionVtbl, ...}`.

### 4.3 `trace.rs`

- Import `IID_ID3D12SHADER_CACHE_SESSION` from `crate::com` and `D3D12_SHADER_CACHE_SESSION_DESC` from `crate::types`; add `IID_ID3D12SHADER_CACHE_SESSION => "ID3D12ShaderCacheSession"` to `iid_name`.
- Add pure formatter:
  ```rust
  /// Format one `CreateShaderCacheSession` trace line.
  #[must_use]
  pub fn format_create_shader_cache_session_trace(
      this: *mut c_void,
      desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>,
      riid: Option<GUID>,
      hr: HRESULT,
  ) -> String
  ```
  Format (exact spaces/fields for unit tests):
  - `desc = Some(d)` -> `desc={identifier=<format_guid(&d.identifier)>, mode=<d.mode>, flags=<flags:#x>, maxMemoryBytes=<...:#x>, maxEntries=<...:#x>, maxValueFileSize=<...:#x>, version=<...:#x>}`; `None` -> `desc=none`.
  - `riid = Some(g)` -> `riid=<format_iid(Some(&g))> bytes=<format_iid_bytes(Some(guid_to_bytes(&g)))>`; `None` -> `riid=null`.
  - Whole line: `[nyxia-d3d12] CreateShaderCacheSession(this={this:p}, {desc_desc}, {riid_desc}) -> hr={format_hr(hr)}`.
  - Synthetic example for the unit test (no live data): descriptor identifier `01234567-89ab-cdef-0123-456789abcdef`, mode 0, flags 0x3, maxMemoryBytes 0x10000, maxEntries 0x80, maxValueFileSize 0x100000, version 0x2; `IID_ID3D12SHADER_CACHE_SESSION`; `this = 0x1000`; `S_OK`:
    `[nyxia-d3d12] CreateShaderCacheSession(this=0x1000, desc={identifier=01234567-89ab-cdef-0123-456789abcdef, mode=0, flags=0x3, maxMemoryBytes=0x10000, maxEntries=0x80, maxValueFileSize=0x100000, version=0x2}, riid=ID3D12ShaderCacheSession {28e2495d-0f64-4ae4-a6ec-129255dc49a8} bytes=5d49e228640fe44aa6ec129255dc49a8) -> hr=0x00000000 (S_OK)`.
  - Missing paths: `this = null`, `desc = None`, `riid = None`, `E_INVALIDARG` -> `[nyxia-d3d12] CreateShaderCacheSession(this=0x0, desc=none, riid=null) -> hr=0x80070057 (E_INVALIDARG)`.
- Add `pub fn trace_create_shader_cache_session(this, desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>, riid: Option<GUID>, hr: HRESULT)`: first statement `if !d3d12_trace_enabled() { return; }` (no formatting, allocation, env reinterpretation, or atomic touch when disabled); then `static EMITTED: AtomicU32 = AtomicU32::new(0); if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 { return; }`; then `eprintln!("{}", format_create_shader_cache_session_trace(this, desc, riid, hr));`. `this` is opaque pointer only; desc/riid are copied values, never guest memory reads.
- Unit tests in `trace.rs`'s existing `#[cfg(test)] mod tests`: add full/none formatter assertions, `iid_name(&IID_ID3D12SHADER_CACHE_SESSION)` = `Some("ID3D12ShaderCacheSession")`, and synthetic values only (no raw live addresses/identifiers). Session methods are intentionally untraced (no extra first-hit lines); existing generic `trace_query_interface` covers QI of the session, and slot-73 create line plus slot first-hit cover the live probe visibility.

## 5. Decision 4 — device origin / family compatibility

- Both `DEVICE_VTBL` (Windows `D3D12CreateDevice`/`create_device`) and `XBOX_DEVICE_VTBL` (Xbox `D3D12XboxCreateDevice`) are built by the same `device_vtbl!` macro and wire slot 73 to the single new `dev_create_shader_cache_session`; only slot 48 differs between the two statics. Slot 73 therefore has identical Win64 ABI and validation/session semantics on both origins; there is no origin gate in slot 73 and no per-origin state.
- Windows synthetic tests (`create_device`, `create_device_with_callbacks`, `win64_d3d12_create_device`) continue to use the 80-slot public prefix and existing slot-48 `OpenExistingHeapFromAddress` behavior; `CheckFeatureSupport(EXISTING_HEAPS)` stays origin-dependent and unchanged; slot 48 behavior is untouched. Existing layout tests (`size_of::<ID3D12DeviceVtbl>() == 1152`, offset 584 for slot 73, all 80 public slots non-null/distinct) remain true; only the raw-slot sentinel list in `xbox_device_tests.rs` is minimally updated because slot 73 is no longer an `E_NOTIMPL` stub.
- Xbox console availability assumption: the installed public Windows SDK 10.0.26100.0 includes `um/d3d12.h` only (not `d3d12_xs.h`). Public Microsoft docs pages for the Xbox D3D12 device interfaces document the standard `ID3D12Device1`..`ID3D12Device10` interfaces as supported on Xbox platforms, and issue #131's live trace on an Xbox-created device (after QI `ID3D12Device11` `S_OK`) reaches device slot 73 in the public 80-slot ordering after previously matching public slots 26/8/36/9/48. The design therefore assumes Xbox `ID3D12Device9::CreateShaderCacheSession` is the same public `(this, pDesc, riid, ppvSession)` method at slot 73. Residual ABI uncertainty: if the live probe shows a different call shape at slot 73 (for example descriptor pointer/layout differs or guest passes non-null `riid`/`ppvSession` in unexpected registers), the trace/HRESULT and safe refusal paths prevent host/guest faults and the next slice adjusts from observed public-slot evidence; no external/third-party ABI material is consulted.
- Descriptor layout assumption: `D3D12_SHADER_CACHE_SESSION_DESC` is assumed to be the public 48-byte layout at `pDesc` on both origins; the bounded 48-byte `read_unaligned` copy never reads beyond the struct, and `GetDesc` returns the exact stored bytes.

## 6. Decision 5 — synthetic clean-room tests (`crates/nyxia-d3d12/tests/shader_cache_tests.rs`)

All tests are deterministic, synthetic, clean-room, and use `MockHost` (slot 73 and session methods make no `HostGpu` calls, so no test host wrapper or gantry change is needed). Device creation per test:
- Windows origin: either `create_device(Arc::new(MockHost::new()))` or, for a raw ABI helper matching existing integration tests, `D3D12RuntimeContext::new(Arc::new(MockHost::new()), Arc::new(FrameSink::new()), None)` + `ctx.enter()` + `win64_d3d12_create_device(null, 0xB000, &IID_ID3D12DEVICE11, &mut dev_ptr)`; release with COM `Release`.
- Xbox origin: context as above + `ctx.enter()` + `win64_d3d12_xbox_create_device(null, null, &guid_to_bytes(&IID_ID3D12DEVICE11), &mut dev_ptr)`; release with COM `Release`.
- Slot 73 invocation helper: typed fn pointer from `((*dev.vtbl).create_shader_cache_session)` and one raw `*raw_vtbl.add(73)` transmute test to prove raw-slot ABI. Session vtable helpers call fields via `&*sess.vtbl`; session pointers are cast to `&ID3D12ShaderCacheSession` for `ref_count()`/state checks; `com_release`/`com_qi` helpers mirror existing tests.

Planned tests:
1. **`constants_layout_and_iid_match_public_sdk`**: numeric parity for `D3D12_SHADER_CACHE_MODE_MEMORY == 0`, `_DISK == 1`; `D3D12_SHADER_CACHE_FLAG_NONE == 0`, `DRIVER_VERSIONED == 0x1`, `USE_WORKING_DIR == 0x2`; all 8 support-flag constants; `D3D12_FEATURE_SHADER_CACHE == 19`; `size_of::<D3D12_SHADER_CACHE_SESSION_DESC>() == 48`, `align_of == 8`, `offset_of!` identifier 0 / mode 16 / flags 20 / maximum_in_memory_cache_size_bytes 24 / maximum_in_memory_cache_entries 28 / maximum_value_file_size_bytes 32 / version 40; `size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() == 4`; `IID_ID3D12SHADER_CACHE_SESSION` equals `GUID::new(0x28e2_495d, 0x0f64, 0x4ae4, [0xa6, 0xec, 0x12, 0x92, 0x55, 0xdc, 0x49, 0xa8])`, `guid_to_bytes` = `5d49e228640fe44aa6ec129255dc49a8`, `iid_name`/`format_iid` produce `ID3D12ShaderCacheSession {28e2495d-0f64-4ae4-a6ec-129255dc49a8}`; `ID3D12ShaderCacheSessionVtbl` size 96, align 8, `offset_of!` for slots 3..=11 = 24,32,40,48,56,64,72,80,88; local `DXGI_ERROR_ALREADY_EXISTS == 0x887A0036`, `DXGI_ERROR_CACHE_FULL == 0x887A0034`, `dxgi::DXGI_ERROR_NOT_FOUND == 0x887A0002`.
2. **`create_session_succeeds_on_windows_and_xbox_origins`**: for both origins, valid synthetic descriptor (mode 0, flags 0, explicit limits, synthetic identifier GUID) -> prefilled out pointer replaced with non-null session, `hr == S_OK`; QI `IID_ID3D12SHADER_CACHE_SESSION` -> `S_OK`/same pointer/refcount 2 -> release back to 1; QI `IID_IUNKNOWN`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD` -> `S_OK`/same pointer/refcount 2 -> release 1; QI bogus GUID and `IID_ID3D12PAGEABLE` -> `E_NOINTERFACE`, out zeroed, refcount 1; raw slot-73 dispatch path also returns `S_OK`, session usable/released; final release -> 0 and device release -> 0. Include `Mode = DISK` + known flags accepted and `GetDesc` round-trips them verbatim.
3. **`create_session_validation_output_zeroing_and_riid_conventions`**: on Windows and Xbox devices: null `ppvSession` -> `E_POINTER`; misaligned `ppvSession` (guarded byte buffer offset 1) -> `E_INVALIDARG` and guard bytes unchanged; null `pDesc` with valid out -> `E_INVALIDARG` and out zeroed; null `this` with valid desc/riid/out -> `E_INVALIDARG`, out zeroed; fabricated sentinel `this` with sentinel desc/riid pointers (never dereferenced) -> `E_INVALIDARG`, out zeroed; invalid `Mode` values (`2`, `u32::MAX`) -> `E_INVALIDARG`, out zeroed; invalid `Flags` bits (`0x4`, `u32::MAX`) -> `E_INVALIDARG`, out zeroed; misaligned stack `desc` and `riid` pointers (byte offset 1 in guarded byte arrays) -> safe unaligned copy, `S_OK`, `GetDesc` equals expected descriptor and QI works; null `riid` -> `S_OK` raw pointer, usable/released; unsupported `riid` (bogus GUID and `IID_ID3D12HEAP`) -> `E_NOINTERFACE`, out zeroed, no leak (local session dropped; registry unregistration covered in test 4).
4. **`session_get_desc_roundtrips_both_sret_orders_and_refuses_unsafe_targets`**: synthetic descriptor with distinctive identifier/mode/flags/limits/version; for both origins: `GetDesc` via field this-first `(session_ptr, out_ptr)` and raw sret-first `(out_ptr, session_ptr)` calls both return `out_ptr` and fill exact descriptor; guarded out buffer trailing bytes beyond 48 untouched; null result -> null; misaligned result (`0x1001` sentinel in either order) -> null and no write; unregistered fabricated session pointer with valid out in sret-first order `(out, fake)` -> null and out unchanged (never writes without a live session `this`); two live session pointers `(sess_a, sess_b)` -> null and neither session header (vtable/refcount) changes; after final release of a session, using the stale pointer value as the second arg with a valid out `(out, stale)` -> null and out unchanged (proves registry unregistration without dereferencing the freed pointer); raw vtable slot 11 typed call matches.
5. **`session_find_store_two_call_pattern_and_error_codes`**: descriptor with explicit limits; empty session `FindValue` -> `DXGI_ERROR_NOT_FOUND` (`pValue` guard bytes and `*pValueSize` unchanged, pValue may be null); `StoreValue` key/value -> `S_OK`; duplicate same key -> `DXGI_ERROR_ALREADY_EXISTS` and original value remains; `FindValue` two-call: first `pValue = null`, `*pValueSize = 0` -> `S_OK`, size = value length; second call with larger guarded buffer -> `S_OK`, size = length, value bytes copied, trailing guard and excess buffer bytes untouched; hit with non-null `pValue` and too-small `*pValueSize` -> `S_OK`, size set to required, buffer/guard untouched; hit with null `pValue` and any capacity -> `S_OK`, size set, no write; null `pValueSize` -> `E_INVALIDARG`; null `pKey` with nonzero `KeySize` -> `E_INVALIDARG`; null `pValue` with nonzero `ValueSize` in `StoreValue` -> `E_INVALIDARG`; null pointers with zero sizes accepted as empty key/value and round-trip (exact-key lookup distinguishes empty vs non-empty); guard-buffer bounds and `pValueSize` u32 guard bytes preserved on all paths; null/fabricated/stale `this` via vtable pointer -> `E_INVALIDARG` with no deref.
6. **`session_store_value_cache_full_defaults_and_huge_size_guards`**: explicit small `MaximumInMemoryCacheSizeBytes`/`MaximumInMemoryCacheEntries`: fill entries up to count cap -> next new key `DXGI_ERROR_CACHE_FULL` (existing key still `DXGI_ERROR_ALREADY_EXISTS`); size cap: value/key sum exceeding max bytes -> `DXGI_ERROR_CACHE_FULL`; descriptor with both maxima 0 uses documented defaults (1 KB size, 128 entries: a small entry succeeds, an entry > 1 KB is `DXGI_ERROR_CACHE_FULL`; fill 128 small entries -> 129th `DXGI_ERROR_CACHE_FULL`); huge `KeySize`/`ValueSize` (`u32::MAX`) with sentinel non-null buffer pointers on a small-cap session -> `DXGI_ERROR_CACHE_FULL` (StoreValue) / `DXGI_ERROR_NOT_FOUND` (FindValue) without dereferencing guest pointers; no partial state inserted on refused stores (subsequent `FindValue` still sees only successful entries).
7. **`session_set_delete_on_destroy_and_stub_methods_are_safe`**: `delete_on_destroy` initially false; call `SetDeleteOnDestroy` on both origins -> returns void, flag true; repeated call safe; null/fabricated/stale `this` via vtable pointer -> no-op without crash; `FindValue`/`StoreValue` still work while alive; final release -> 0 and registry unregistered (GetDesc stale test); `GetDevice` with non-null out -> `E_NOTIMPL` and out zeroed, null out safe; `GetPrivateData` -> `E_NOTIMPL`; `SetPrivateData`/`SetPrivateDataInterface`/`SetName` -> `S_OK` with null/sentinel args safe (no deref).
8. **`check_feature_support_shader_cache_and_remaining_slot74_stub`**: Windows and Xbox devices: `CheckFeatureSupport(D3D12_FEATURE_SHADER_CACHE, &mut data, size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() as u32)` -> `S_OK`, `support_flags == D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE` (0x40); wrong sizes `0`, `3`, `5` and null data -> `E_INVALIDARG`; unknown feature (e.g. 9999) -> `E_INVALIDARG`; slot 74 raw call with sentinel args still returns `E_NOTIMPL`; slot 73 raw pointer equals field pointer and is not null on both origins; existing generic slots still `E_NOTIMPL`.
9. **`trace_formatter_integration`**: call public `format_create_shader_cache_session_trace` with synthetic descriptor/riid/no-desc/no-riid paths and assert exact strings (including `ID3D12ShaderCacheSession` name + UUID + LE bytes); assert `format_create_shader_cache_session_trace` missing paths; calling `trace_create_shader_cache_session` with env unset does not panic. All pointer values synthetic constants (null or `0x1000`-style), no live values.

Minimal existing-test edit (strictly justified and documented in matrix): `crates/nyxia-d3d12/tests/xbox_device_tests.rs` in `device_vtable_raw_slot_dispatch` only: remove `73` from the `notimpl_slots` array (lines 818-821) and replace `assert!(notimpl_slots.contains(&73));` (line 836) with `assert!(!notimpl_slots.contains(&73));` (optional short comment: slot 73 has dedicated tests in `shader_cache_tests.rs`). Reason: the old sentinel loop passes `ppvSession = 0x7FFF_FFFF_FFFF_FFFF` / null and asserts `E_NOTIMPL`; with the real handler that returns `E_INVALIDARG`/`E_POINTER` (and must not treat the sentinel as a writable out pointer), the stale test would fail. Do not weaken any other assertion; layout/offset slot-73 assertions and slot 48/queue/feature tests remain untouched and must pass.

## 7. Decision 6 — exact file-touch matrix

| File | Action | Notes |
|---|---|---|
| `designs/m8k-shader-cache-plan.md` | **Create** | This plan (planner only) |
| `crates/nyxia-d3d12/src/shader_cache.rs` | **Create** | New cohesive module: `ID3D12ShaderCacheSessionVtbl`, `ShaderCacheSessionState`, `ID3D12ShaderCacheSession`, live-session registry, `new_shader_cache_session`, `FindValue`/`StoreValue`/`SetDeleteOnDestroy`/`GetDesc` handlers, object/DeviceChild stubs, local DXGI error constants, unit/integration-test-friendly public items with docs |
| `crates/nyxia-d3d12/tests/shader_cache_tests.rs` | **Create** | New clean-room synthetic integration tests (section 6), including both Windows and Xbox origins |
| `crates/nyxia-d3d12/src/device.rs` | Modify | Slot 73 field real signature; remove generic stub import; add `create_shader_cache_session` wrapper/inner handler + trace struct; add `D3D12_FEATURE_SHADER_CACHE` arm in `dev_check_feature_support`; imports for new types/trace; no changes to slot 48/origins/other slots |
| `crates/nyxia-d3d12/src/device_stubs.rs` | Modify | Delete `hresult_notimpl_stub!(dev_create_shader_cache_session, 73, ...)`; leave all other stubs (including slot 74 `ShaderCacheControl`); optional module-doc wording refresh for "remaining" stubs |
| `crates/nyxia-d3d12/src/trace.rs` | Modify | Import new IID/desc; `iid_name` arm; pure `format_create_shader_cache_session_trace`; gated/capped `trace_create_shader_cache_session`; synthetic formatter unit tests |
| `crates/nyxia-d3d12/src/types.rs` | Modify | Add documented shader-cache mode/flags/desc, `D3D12_FEATURE_SHADER_CACHE`, support flags, `D3D12_FEATURE_DATA_SHADER_CACHE`; add `use crate::com::GUID;`; no semantic changes to existing types |
| `crates/nyxia-d3d12/src/com.rs` | Modify | Add `IID_ID3D12SHADER_CACHE_SESSION`; add `crate::shader_cache::ID3D12ShaderCacheSessionVtbl` to `impl_com_vtable!` (required for `ComObject::new` because `sealed::Sealed` is private here); no other behavior changes |
| `crates/nyxia-d3d12/src/lib.rs` | Modify | Thin line only: `pub mod shader_cache;` (no bulk code) |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Modify (minimal, justified) | Remove `73` from `notimpl_slots` array and change its `contains(&73)` sanity assertion; required because the old test demands `E_NOTIMPL` from slot 73 with sentinel args; no other assertions touched |
| `crates/nyxia-d3d12/src/queue.rs`, `crates/nyxia-d3d12/src/cmdlist.rs` | **Untouched** | Parallel issue lanes #129/#130 own these files; slot 73 work requires no queue/cmdlist changes |
| `crates/nyxia-d3d12/tests/queue_vtable_tests.rs`, `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs` | **Untouched** | New parallel test files owned by #129/#130 |
| `designs/m8k-queue-vtable-plan.md`, `designs/m8k-cmdlist-vtable-plan.md` | **Untouched** | Parallel lane plans |
| `crates/nyxia-d3d12/src/xbox_device.rs` | **Untouched** | Discovery region slots 80..=143 already safe `E_NOTIMPL`; slot 73 is public prefix |
| `crates/nyxia-d3d12/src/device_registry.rs` | **Untouched** | Reuse pointer-only `is_active_device`; session registry is private to `shader_cache.rs` |
| `crates/nyxia-d3d12/src/exports.rs` | **Untouched** | Existing device creation thunks already use both origins; no new export/context field needed |
| `crates/nyxia-d3d12/src/{shader,heap,resource,allocator,fence,pipeline,root_sig,blob,dxgi,dxbc,dxil}.rs` | **Untouched** | Reuse `dxgi::DXGI_ERROR_NOT_FOUND`; existing object/vtable conventions followed in new module; `shader.rs` BLAKE3 `ShaderCache` is unrelated and unchanged |
| `crates/nyxia-d3d12/tests/{open_existing_heap_tests,mock_bridge_tests,dxgi_tests,dxbc_tests,dxil_tests,vk_bridge_e2e}.rs`, `tests/fixtures/**` | **Untouched** | Existing tests compile/pass unchanged; only `xbox_device_tests.rs` has stale slot-73 sentinel expectation |
| `crates/nyxia-app/**`, `crates/nyxia-hle/**`, `crates/nyxia-os/**`, `crates/nyxia-vfs/**`, `crates/nyxia-pack/**` | **Untouched** | No app/hle wiring or dependency changes needed for device-internal shader cache session |
| Workspace `Cargo.toml`, `Cargo.lock`, crate manifests, `THIRD_PARTY.md`, CI/workflows, `tools/privacy_scan.py`, other `designs/**` | **Untouched** | Std-only, no new dependencies, no Gantry edits, no provenance changes |

Implementation order: `types.rs` constants/structs + `com.rs` IID/registration + `lib.rs` module line; `shader_cache.rs`; `device.rs` slot 73 handler + feature arm + `device_stubs.rs` stub removal; `trace.rs`; new `shader_cache_tests.rs` + minimal `xbox_device_tests.rs` edit; local gates; live scratch probe.

## 8. Invariants, failure/refusal tables, formal-soundness checklist

### 8.1 Invariants

- **I1 Pointer safety (slot 73)**: `ppvSession` is never written unless non-null and aligned; `pDesc` is null-checked and read exactly once via 48-byte `read_unaligned`; `riid` is read at most once via 16-byte `read_unaligned` only when non-null and after device validation; `this` is dereferenced only after pointer-value-only `is_active_device(this)` succeeds; neither `pDesc` nor `riid` is dereferenced for null/invalid `this` or null `ppvSession`.
- **I2 Output contract**: null `ppvSession` -> `E_POINTER` (no other arg read); misaligned `ppvSession` -> `E_INVALIDARG` (nothing written); any non-null aligned `ppvSession` is zeroed before any failure after that point; every failure leaves `*ppvSession == null`; success writes once via `return_com_interface`/QI; null `riid` raw pointer convention preserved; unsupported `riid` returns `E_NOINTERFACE` with local session dropped/unregistered (no leak).
- **I3 Descriptor semantics**: `pDesc` is required (`_In_`, no default synthesized); copied once bounded 48 bytes; invalid `Mode`/reserved `Flags` rejected `E_INVALIDARG`; `Maximum*`/`Version`/`Identifier` stored verbatim and returned identically by `GetDesc`; no `D3D12_SHADER_CACHE_VERSION` invented; no allocation/host/disk I/O at session create.
- **I4 Session object registry & dual sret**: every session registered on construction and unregistered in `Drop`; all session handlers validate `this` via pointer-value-only registry before dereference; `GetDesc` resolves this-first/sret-first using registry membership, refuses when `this` unregistered, both args registered, result null/misaligned; writes only to a non-null aligned non-session out pointer after a live session `this` is confirmed; registry lock never held across state access/writes/trace.
- **I5 Cache method safety**: `FindValue`/`StoreValue` validate `this`, `pValueSize`/`pKey`/`pValue` null rules, and size-vs-effective-limit bounds before reading/copying guest buffers; `FindValue` hit writes only `min(L, capacity)` behavior (copies at most `L` bytes and only when capacity >= L); miss leaves `pValue`/`*pValueSize` untouched and returns `DXGI_ERROR_NOT_FOUND`; `StoreValue` returns `DXGI_ERROR_ALREADY_EXISTS` on duplicate key without overwriting, `DXGI_ERROR_CACHE_FULL` on entries/bytes limits, `E_OUTOFMEMORY` on fallible allocation failure, and inserts only after all checks; fallible `try_reserve_exact` used before copies; lock poison-tolerant; no guest memory access while lock held beyond copied locals; no writes while lock held.
- **I6 Effective limits**: zero `MaximumInMemoryCacheSizeBytes` uses documented 1024-byte default; zero `MaximumInMemoryCacheEntries` uses documented 128 default; `MaximumValueFileSizeBytes` round-tripped only in this volatile in-memory model; `Mode = DISK` accepted but no filesystem side effects; sessions with same `Identifier` are independent (cross-session sharing/`DXGI_ERROR_ALREADY_EXISTS` on create is explicitly out of scope for this minimal slice).
- **I7 SetDeleteOnDestroy/stubs**: `SetDeleteOnDestroy` is void, idempotent, no-op for invalid `this`, sets observable flag; dropping session frees map (cleared); `GetPrivateData` `E_NOTIMPL`; `SetPrivateData`/`SetPrivateDataInterface`/`SetName` `S_OK`; `GetDevice` zeroes non-null `ppv` and returns `E_NOTIMPL` without dereferencing other args.
- **I8 Vtable/ABI compatibility**: device slot 73 field has real `(this, desc, riid, ppv)->HRESULT` signature at offset 584; both `DEVICE_VTBL` and `XBOX_DEVICE_VTBL` share it; vtable size/alignment and all other slots unchanged; `ID3D12ShaderCacheSessionVtbl` is 12 slots/96 bytes/align 8 in public order; `ID3D12ShaderCacheSession` QI set is exactly `IID_IUNKNOWN`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12SHADER_CACHE_SESSION` (not `PAGEABLE`); `ComVtable` registration added in `com.rs`; `CheckFeatureSupport` new arm exact-size-checked and other arms unchanged.
- **I9 Trace/privacy**: new trace line only emitted after `d3d12_trace_enabled()`; capped 64; disabled path no format/alloc/atomic; descriptors/riids are copied values formatted with pure formatters; guest pointers are opaque `{:p}`; no live addresses/title/archive names/machine paths/session IDs in code, plan, tests, or docs; privacy scan 0 hits.
- **I10 Non-overlap**: `queue.rs`, `cmdlist.rs`, their new tests/plans, and all unrelated crates are untouched; only the single minimal `xbox_device_tests.rs` slot-73 list edit is made and justified.

### 8.2 Slot 73 failure/refusal table

| Condition | HRESULT | `*ppvSession` | Notes |
|---|---|---|---|
| `ppvSession == null` | `E_POINTER` | n/a | no other arg read; SDK SAL optional but repo/issue convention |
| `ppvSession` misaligned | `E_INVALIDARG` | no write | no arg read |
| `pDesc == null` | `E_INVALIDARG` | null | no default descriptor synthesized |
| `this` null/unregistered/stale | `E_INVALIDARG` | null | device registry gate; `pDesc`/`riid` never deref |
| `Mode` not 0/1 | `E_INVALIDARG` | null | trace records copied desc |
| `Flags` has bits outside `0x3` | `E_INVALIDARG` | null | reserved bits rejected |
| `riid == null` | `S_OK` | raw session ptr | one caller reference; repo convention |
| supported `riid` (`ShaderCacheSession`/`DeviceChild`/`Object`/`IUnknown`) | `S_OK` | session ptr | net refcount 1 |
| unsupported `riid` | `E_NOINTERFACE` | null | local session dropped/unregistered; no leak |
| valid desc (Mode MEMORY or DISK, known flags, any limits/version/identifier) | `S_OK` | session ptr | no host/disk call; desc stored verbatim |
| `CheckFeatureSupport(SHADER_CACHE)` right size / wrong size | `S_OK` (`0x40`) / `E_INVALIDARG` | n/a | same both origins |

### 8.3 Session-method failure/refusal table

| Method / condition | Result | Output/state effect |
|---|---|---|
| any method with invalid/null/unregistered `this` | `E_INVALIDARG` (`void` no-op for `SetDeleteOnDestroy`) | no deref, no state/output write |
| `GetDesc` valid live `this`, both sret orders, non-null aligned non-session out | returns out ptr | writes exact 48-byte stored desc |
| `GetDesc` out null/misaligned or both args sessions or `this` not live | null | no write to any pointer/session header |
| `FindValue` null `pValueSize` / null `pKey && KeySize != 0` | `E_INVALIDARG` | no lookup/output write |
| `FindValue` miss (including `KeySize > max_bytes` early) | `DXGI_ERROR_NOT_FOUND` | `pValue`/`*pValueSize` untouched; no guest write |
| `FindValue` hit, `pValue == null` or `*pValueSize < L` | `S_OK` | `*pValueSize = L`; no bytes copied |
| `FindValue` hit, capacity >= L | `S_OK` | exactly L bytes copied, `*pValueSize = L` |
| `FindValue` allocation failure | `E_OUTOFMEMORY` | no partial writes |
| `StoreValue` null `pKey && KeySize != 0` or null `pValue && ValueSize != 0` | `E_INVALIDARG` | no lookup/insert |
| `StoreValue` total entry bytes > effective max bytes (including huge `u32::MAX` sizes with sentinel pointers) | `DXGI_ERROR_CACHE_FULL` | pointers not read; no insert |
| `StoreValue` duplicate key | `DXGI_ERROR_ALREADY_EXISTS` | original value unchanged |
| `StoreValue` entries/size limit exceeded after existing entries | `DXGI_ERROR_CACHE_FULL` | no insert/total unchanged |
| `StoreValue` allocation failure | `E_OUTOFMEMORY` | no insert |
| `StoreValue` valid new key within limits | `S_OK` | entry inserted, total updated |
| `SetDeleteOnDestroy` valid `this` | void | `delete_on_destroy = true`; idempotent |
| `FindValue` collision error | not returned | exact byte-key `HashMap` has no collision error path |
| `GetPrivateData` / `SetPrivateData` / `SetPrivateDataInterface` / `SetName` / `GetDevice` | `E_NOTIMPL` / `S_OK` / `S_OK` / `S_OK` / `E_NOTIMPL` (+ zero `*ppv` if non-null) | stubs never deref guest pointers |

### 8.4 Formal-soundness checklist

- [ ] Slot 73 field type is real `(this, desc, riid, ppv) -> HRESULT` `extern "win64"` at offset 584; both `DEVICE_VTBL` and `XBOX_DEVICE_VTBL` reference the new handler; vtable size 1152 / align 8 / all public slot uniqueness assertions hold; generic stub declaration removed from `device_stubs.rs` and import removed from `device.rs`; slot 74 remains generic `E_NOTIMPL`.
- [ ] `ppvSession` null -> `E_POINTER` before any deref; misaligned -> `E_INVALIDARG` with no write; non-null aligned zeroed on every failure path; success writes once; `pDesc` null -> `E_INVALIDARG` with no default synthesized; `this` validated via pointer-only `is_active_device` before `from_raw`; sentinel `pDesc`/`riid` never read when `this` invalid or `ppvSession` null.
- [ ] `pDesc` copied once via 48-byte `read_unaligned`; `riid` copied once via 16-byte `read_unaligned` only after device validation; invalid `Mode`/reserved `Flags` rejected `E_INVALIDARG`; zero/maximum/version/identifier values stored verbatim; no `D3D12_SHADER_CACHE_VERSION` invented; null `riid` raw convention and unsupported-`riid` `E_NOINTERFACE` with no leak verified on both origins.
- [ ] `ID3D12ShaderCacheSessionVtbl` matches public 12-slot order/size/signatures; `IID_ID3D12SHADER_CACHE_SESSION` exact GUID value/bytes; `ComImpl::IIDS` covers `OBJECT`/`DEVICE_CHILD`/`SHADER_CACHE_SESSION` (plus automatic `IUNKNOWN`) and rejects `PAGEABLE`; `com.rs` `impl_com_vtable!` entry present so `ComObject::new` and vtable slot wrapper work.
- [ ] Live-session registry registers on construction, unregisters on `Drop`, is pointer-value-only, poison-tolerant, never held across state/guest writes/trace; every non-sret handler validates `this` before dereference; `GetDesc` handles both this-first and sret-first orders on live sessions, refuses unregistered `this`, both-registered args, null/misaligned result, and never writes to a registered session pointer or unregistered pointer.
- [ ] `FindValue` two-call pattern: size query with null/too-small buffer sets required size + `S_OK` without copy; sufficient buffer copies exactly value length and leaves guard/excess bytes untouched; miss returns `DXGI_ERROR_NOT_FOUND` with no output write; huge `KeySize` with sentinel pointer returns `NOT_FOUND` without deref on small-cap session; null `pValueSize`/`pKey` cases return `E_INVALIDARG`; allocation failure maps to `E_OUTOFMEMORY`.
- [ ] `StoreValue` enforces documented zero-field defaults (1 KB/128), rejects null pointers with nonzero sizes `E_INVALIDARG`, rejects total entry size > max (including huge `u32::MAX` sizes without pointer read) `DXGI_ERROR_CACHE_FULL`, returns `DXGI_ERROR_ALREADY_EXISTS` without overwrite on duplicate key, enforces entries/byte caps across existing entries `DXGI_ERROR_CACHE_FULL`, uses fallible reservation before copies, updates `total_bytes` only on successful insert, and holds no lock while reading guest memory/writing outputs.
- [ ] `SetDeleteOnDestroy` is void, idempotent, safe on invalid `this`, sets observable flag; `GetPrivateData`/`SetPrivateData`/`SetPrivateDataInterface`/`SetName`/`GetDevice` stubs match existing object conventions and never deref guest pointers (GetDevice zeroes non-null out then `E_NOTIMPL`); all handlers panic-free (no unwrap/index/overflow; poison-tolerant locks; unaligned-safe reads/writes).
- [ ] `types.rs` adds exact public values/layouts with docs and `Default` for desc; `D3D12_FEATURE_SHADER_CACHE == 19`, `D3D12_FEATURE_DATA_SHADER_CACHE` size 4; `CheckFeatureSupport` new arm exact-size-checked, writes `0x40`, works both origins, wrong size/null data/unknown feature `E_INVALIDARG`, existing feature arms unchanged.
- [ ] `trace.rs`: pure formatter exact full/none lines tested with synthetic values only; gated/capped `trace_create_shader_cache_session` returns before formatting/atomics when `NYXIA_TRACE_D3D12` disabled; `iid_name` maps new IID; slot-73 wrapper emits exactly one trace per call with final HRESULT and copied desc/riid.
- [ ] New `shader_cache_tests.rs` covers all cases in section 6 on both origins (including raw slot-73 and raw session-slot calls); minimal `xbox_device_tests.rs` edit removes only slot-73 sentinel-list expectation and updates its sanity assertion; no other existing test edits; existing workspace tests still pass.
- [ ] Non-overlap verified by `git status`/diff: `queue.rs`, `cmdlist.rs`, parallel new tests/plans, other crates/configs untouched; only the file-touch matrix files changed; no new deps; `THIRD_PARTY.md` untouched.
- [ ] Local gates all pass under `cpu-heavy.lock` (released in finally), including `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo check --workspace --all-targets --locked`, `cargo test --workspace --locked`, `cargo build -p nyxia-app --locked`, `python tools/privacy_scan.py --self-test`, and `python tools/privacy_scan.py .` -> `0 hit(s)` (new files tracked/staged before final scan so the tracked-file scanner actually covers them).
- [ ] Live scratch probe on the author branch under `heavy.lock` (build under `cpu-heavy.lock`; logs only in scratch outside git): slot 73 trace shows `CreateShaderCacheSession` -> `S_OK`; zero `[nyxia-veh]` host/external fault lines; zero guest `ACCESS_VIOLATION`; observe next D3D12 boundary/breakpoint/timeout privacy-safely (public method/slot names/counts/HRESULT/exit code/elapsed ms only); no raw logs, observed identifiers, addresses, title/archive names, machine paths, or session IDs placed in PR/issue/repo.

### 8.5 Local gates and locks (author)

From repository root on the issue #131 feature branch, never commit logs/scratch artifacts:
- Acquire `cpu-heavy.lock` atomically (`mkdir`/exclusive create) before any local cargo command and release it in a `finally` block; never run more than one build/check/test/doc at once:
  - `cargo fmt --all -- --check`
  - `$env:RUSTDOCFLAGS="-D warnings"; cargo doc --workspace --no-deps`
  - `cargo check --workspace --all-targets --locked`
  - `cargo test --workspace --locked`
  - `cargo build -p nyxia-app --locked`
- Privacy scan (no lock needed; new untracked files must be tracked/staged before the final scan so `tools/privacy_scan.py`'s tracked-file scan covers them):
  - `python tools/privacy_scan.py --self-test`
  - `python tools/privacy_scan.py .` -> must report `0 hit(s)`.
- No visual regression contract applies (no rendering/GUI/output-image code changed). Do not run unrelated GPU smoke/demo runs during this slice beyond the required scratch probe.

### 8.6 Live scratch probe plan (privacy-safe reporting only)

- Build the release app on the author branch under `cpu-heavy.lock` (release build command consistent with the issue/AGENTS gate; e.g., `cargo build --release -p nyxia-app --locked`), release the build lock in `finally`; never compile more than one app at a time.
- Acquire `heavy.lock` atomically before launching the probe and release it in `finally`. Run the probe with `--boot-probe <local.szvd> --stage entry --timeout-ms 15000 --trace-hle` and `NYXIA_TRACE_D3D12=1`, redirecting stdout/stderr only to a scratch directory outside the git repository. Do not copy raw logs, addresses, descriptor identifiers, title/archive names, machine paths, or session IDs into the repo, PR, or issue.
- Expected observation on the live path (privacy-safe summary only):
  - Prior sequence still present: `D3D12XboxCreateDevice` with `IID_ID3D12Device11` -> `S_OK`, device QI -> `S_OK`, slot 26 `GetCustomHeapProperties`, slot 8 `CreateCommandQueue` + queue QI, slot 36 `CreateFence` + fence QI, slot 48 Xbox `CreateCommandQueueX` x4 `S_OK` + queue/fence QIs, slot 9 `CreateCommandAllocator` + allocator QI `S_OK`.
  - New: `ID3D12Device.slot[73] CreateShaderCacheSession` first-hit trace and `[nyxia-d3d12] CreateShaderCacheSession(...) -> hr=0x00000000 (S_OK)` (raw desc/riid values only inspected in scratch to confirm public layout/format, not reported). If the guest passes a null/unknown riid or invalid mode/flags, capture the HRESULT and refusal category in scratch notes; zero faults still required and plan/slice adjusts from public evidence.
  - Zero `[nyxia-veh]` host/external fault lines, zero guest `ACCESS_VIOLATION`; record exit code and elapsed ms. Observe the next boundary privacy-safely: next public device slot trace name/number and HRESULT (e.g., slot 74 `ShaderCacheControl` still `E_NOTIMPL` or another slot), QI trace for session interface, guest `BREAKPOINT`, or flushed timeout; report only public method/slot names, counts, HRESULT, exit code, and elapsed ms.
  - If the next observable is a guest `BREAKPOINT` immediately after slot 73 despite `S_OK`, inspect scratch trace for QI/session method cues and report only public method/slot names/HRESULTs (no raw logs) for the follow-up slice.

## 9. Pitfalls found in code / API verification notes

1. **Public method names differ from issue guesses**: `ID3D12ShaderCacheSession` exposes `FindValue` (not `OpenValue`) and `SetDeleteOnDestroy` (not `SetDeleteOnClose`); `SetDeleteOnDestroy` returns `void`, not `HRESULT`; `GetDesc` is a struct return (Win64 sret-pointer form in the C vtable and by-value in C++). The vtable order is `IUnknown` -> `ID3D12Object` -> `ID3D12DeviceChild::GetDevice` -> `FindValue` -> `StoreValue` -> `SetDeleteOnDestroy` -> `GetDesc`.
2. **`ID3D12ShaderCacheSession` is not `ID3D12Pageable`**: its public inheritance is `ID3D12DeviceChild`; QI should accept `ID3D12OBJECT`, `ID3D12DEVICE_CHILD`, `ID3D12SHADER_CACHE_SESSION`, and `IID_IUNKNOWN` only; do not copy the Pageable IID from heap/queue/resource objects.
3. **`xbox_device_tests.rs` failed slot-73 expectation**: `notimpl_slots` contains 73 and the test calls it with sentinel args expecting `E_NOTIMPL`, plus `assert!(notimpl_slots.contains(&73))`. Removing 73 from the list and updating that sanity assertion is mandatory; otherwise `cargo test --workspace` fails. Do not edit any other assertion in that file.
4. **`com.rs` sealed trait**: `ComVtable` cannot be implemented from `shader_cache.rs` because `sealed::Sealed` is private to `com.rs`; add the new vtable to `impl_com_vtable!` in `com.rs` alongside the new IID constant. `ComObject::new` otherwise fails to compile.
5. **Sret calling-convention risk**: live guest evidence from earlier device slices shows struct-returning slots can arrive sret-first (`result` in first arg, `this` in second). `GetDesc` must not assume `arg1` is `this`; resolve both orders via the live-session registry, require a registered live session, and refuse to write when result is null/misaligned/a registered session. Never dereference unregistered `this`; never write default desc to an unregistered pointer.
6. **Public SAL says `ppvSession` is optional (`_COM_Outptr_opt_`)**, but Learn docs define no probe behavior and repo device creation handlers/issue acceptance use `E_POINTER` for null out pointers. Follow `E_POINTER`; document this explicitly so a reviewer does not mistake it for an accidental omission.
7. **`pDesc` is `_In_` required**: no default descriptor exists for null; return `E_INVALIDARG` with zeroed output rather than inventing one. `D3D12_SHADER_CACHE_SESSION_DESC` has no size field; read exactly 48 bytes with `read_unaligned`, validate `Mode` in `{0,1}` and `Flags` bits subset of `0x3`, store all other fields verbatim.
8. **No `D3D12_SHADER_CACHE_VERSION` constant exists** in public `d3d12.h`; `Version` is a free `UINT64`; do not add an invented version constant.
9. **No host allocations/calls**: slot 73 and session methods are purely in-memory COM state, so tests can use plain `MockHost` and need no `HeapTestHost`-style wrapper; creating sessions never touches `dev.state.host`, `VkHost`, or the filesystem.
10. **Bounded/fallible memory handling**: `StoreValue` must check key+value size against effective max bytes before copying/allocating (huge `u32::MAX` sizes with sentinel pointers should return `DXGI_ERROR_CACHE_FULL` without deref), use `try_reserve_exact` to map allocation failure to `E_OUTOFMEMORY`, and check duplicate key before overwrite (`DXGI_ERROR_ALREADY_EXISTS`) and limits (`DXGI_ERROR_CACHE_FULL`). `FindValue` should copy key bytes safely, clone value with fallible reservation, and never write `pValue` beyond `L` nor on miss.
11. **`SetDeleteOnDestroy` is void and must be panic-free**; use an `AtomicBool` flag, validate `this` by registry membership before `from_raw`, and rely on `Drop` to drop the map; null/fabricated pointers must be no-ops.
12. **Trace rules**: emit nothing/format nothing/touch no atomic when `NYXIA_TRACE_D3D12` is unset; cap create lines at 64; `trace_device_slot(73, ...)` is separate first-hit; don't trace raw guest memory; tests use synthetic values only; no raw live values in committed docs/tests.
13. **Privacy scan scope**: `tools/privacy_scan.py` scans tracked files (`git ls-files`); ensure new `designs/m8k-shader-cache-plan.md`, `shader_cache.rs`, and `shader_cache_tests.rs` are tracked/staged (author will commit them) before trusting the final `0 hit(s)` result, and never add machine paths, title/archive names, raw logs, or session IDs to any artifact.
14. **Non-overlap with #129/#130**: do not touch `queue.rs`, `cmdlist.rs`, new queue/cmdlist tests, or their plan files; `device.rs` change is limited to slot 73 field/handler/feature arm/imports, and `xbox_device_tests.rs` change is limited to the slot-73 notimpl list membership/assertion.
15. **Rustdoc `-D warnings`**: every new public module/item/field/constant/function needs `///` docs; avoid broken intra-doc links (use plain backticks for public SDK names not defined as Rust items); keep `lib.rs` thin.

## 10. Provenance / references

- Public Microsoft Learn pages: `ID3D12Device9::CreateShaderCacheSession`, `ID3D12ShaderCacheSession`, `ID3D12ShaderCacheSession::FindValue`, `ID3D12ShaderCacheSession::StoreValue`, `ID3D12ShaderCacheSession::SetDeleteOnDestroy`, `ID3D12ShaderCacheSession::GetDesc`, `D3D12_SHADER_CACHE_SESSION_DESC`, `D3D12_SHADER_CACHE_MODE`, `D3D12_SHADER_CACHE_FLAGS`, `D3D12_SHADER_CACHE_SUPPORT_FLAGS`, `D3D12_FEATURE_DATA_SHADER_CACHE`.
- Public Windows SDK 10.0.26100.0: `um/d3d12.h` (`D3D12_SHADER_CACHE_*`, `D3D12_SHADER_CACHE_SESSION_DESC`, `ID3D12ShaderCacheSession`/IID/vtable, `ID3D12Device9::CreateShaderCacheSession` and C vtable form, `D3D12_FEATURE_SHADER_CACHE = 19`, `D3D12_SHADER_CACHE_SUPPORT_FLAGS`, `D3D12_FEATURE_DATA_SHADER_CACHE`); `shared/winerror.h` (`DXGI_ERROR_NOT_FOUND`, `DXGI_ERROR_CACHE_FULL`, `DXGI_ERROR_CACHE_HASH_COLLISION`, `DXGI_ERROR_ALREADY_EXISTS`).
- Repo files inspected: `AGENTS.md`; `designs/m8j-open-existing-heap-plan.md`; `crates/nyxia-d3d12/src/{device.rs,device_stubs.rs,trace.rs,types.rs,com.rs,lib.rs,xbox_device.rs,queue.rs,resource.rs,heap.rs,exports.rs,device_registry.rs}`; `crates/nyxia-d3d12/tests/{open_existing_heap_tests.rs,xbox_device_tests.rs,mock_bridge_tests.rs}`; `tools/privacy_scan.py` header.
- Issue #131 live facts: public slot sequence through 9/26/8/36/48/73, `CreateShaderCacheSession` currently `E_NOTIMPL` followed by guest `BREAKPOINT`, zero host/guest faults; no raw addresses/identifiers/logs/titles recorded.

## 11. Author follow-up addendum: Xbox-origin slot-73 console contract and list-vtable tail

Added after PR #134 open, from a fresh live scratch probe of the final branch under the machine lock. The original plan's public-header assumption for Xbox-origin slot 73 did not match the live guest; this addendum records the observed console contract and the minimal supporting list-vtable tail correction. Provenance: live guest structural/register observation (scratch logs outside git; no raw logs, addresses, or title names in the repo/PR) + public Microsoft Xbox D3D12 API metadata naming the device extension `CreateCommandListX` ("Creates a command list"; its descriptor layout is NDA-gated and is not asserted from external sources) + public Windows SDK 10.0.26100.0 `um/d3d12.h` `ID3D12GraphicsCommandList` public prefix and `CreateCommandList` semantics; no third-party emulator/runtime material.

- Observed Xbox-origin slot-73 call shape: `rcx = live ID3D12Device`, `rdx = readable 16-byte console descriptor pointer` whose first little-endian `u32` is the command-list type (live value matched the live allocator's `D3D12_COMMAND_LIST_TYPE_DIRECT`), `r8 = live ID3D12CommandAllocator` COM object, `r9 = optional initial ID3D12PipelineState` (null observed), stack arg 5 = `REFIID riid` (live value is a console command-list IID absent from public `d3d12.h`, sharing its `data1` prefix with public `ID3D12GraphicsCommandList6`; recorded as `IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST`), stack arg 6 = `void **ppCommandList`. Caller stack words beyond the two declared stack arguments are not part of the contract.
- Origin dispatch (`crates/nyxia-d3d12/src/device.rs`): `ID3D12DeviceVtbl::create_shader_cache_session` is typed `ID3D12DeviceSlot73Fn` (six Win64 argument positions): Windows-origin slot 73 receives the public four-register `CreateShaderCacheSession(this, pDesc, riid, ppvSession)` and delegates to the unchanged public handler/inner (trailing stack positions unread); Xbox-origin slot 73 receives the console six-argument `CreateCommandListX(this, pDesc, pCommandAllocator, pInitialState, riid, ppCommandList)`. `device_vtbl!` now takes `($slot48, $slot73)` so `DEVICE_VTBL` keeps slot 48 `OpenExistingHeapFromAddress` and public slot-73 session creation, while `XBOX_DEVICE_VTBL` keeps slot 48 `CreateCommandQueueX` and routes slot 73 to `dev_xbox_create_command_list_x`. Public vtable offsets/size are unchanged (slot 73 at byte 584; 1152-byte device vtable).
- Xbox slot-73 validation/failure table: null `ppCommandList` -> `E_POINTER` before any other argument read; misaligned `ppCommandList` -> `E_INVALIDARG` with no write; non-null aligned out pointer zeroed before later failures; null `pDesc` or null `pCommandAllocator` -> `E_INVALIDARG`; null/fabricated/stale `this` -> `E_INVALIDARG` without dereferencing descriptor/allocator/riid (pointer-value-only `is_active_device`); descriptor read once as first little-endian `D3D12_COMMAND_LIST_TYPE` word with `read_unaligned` after validation; `riid` read once with `read_unaligned` only when non-null; `new_command_list(host, descriptors, buffer_addrs, type, initialState)` creates the list; `initialState` is passed through under the same valid-PSO-or-null caller contract as public slot 12; construction failure -> `E_FAIL`; null `riid` -> raw `S_OK` pointer convention; `riid == IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST` maps to public `IID_ID3D12GRAPHICS_COMMAND_LIST` for creation and `CommandListState` QI answers the console IID alias via `ComObject::query_interface`; public `IID_ID3D12COMMAND_LIST`/`IID_ID3D12GRAPHICS_COMMAND_LIST`/object/DeviceChild/`IID_IUNKNOWN` succeed; unsupported `riid` -> `E_NOINTERFACE` with zeroed out and local list dropped (no leak).
- Feature support: `CheckFeatureSupport(D3D12_FEATURE_SHADER_CACHE)` returns `S_OK` with `0x40` only on Windows-origin devices; Xbox-origin devices return `E_INVALIDARG` (the public shader-cache slot is not exposed there). Other feature arms unchanged.
- Tracing (`crates/nyxia-d3d12/src/trace.rs`): `format_xbox_create_command_list_trace` / gated, capped `trace_xbox_create_command_list` emit `[nyxia-d3d12] CreateCommandListX(this=..., type=..., riid=...) -> hr=...` with parsed type, copied riid (console IID name `ID3D12GraphicsCommandListX`), and result; never addresses of guests or raw descriptor bytes. Existing `CreateShaderCacheSession` trace remains Windows-origin only.
- List-vtable tail correction from live evidence: after Xbox slot 73 returned a live command list, the guest invoked methods at console command-list slots 131 and 132, beyond the merged #132 64-slot discovery tail (`60..=123`), causing out-of-range vtable reads. `XBOX_CMDLIST_EXT_SLOT_COUNT` is extended to 80 (`60..=139`) with 16 additional distinct non-dereferencing `E_NOTIMPL` stubs and a two-word atomic first-hit mask (all 80 tail slots traced once); public slots `0..=59` and their offsets are unchanged, and `cmdlist_vtable_tests.rs` layout/count assertions are updated to the 1120-byte vtable / 80-slot tail. This is a justified deviation from the original "cmdlist.rs untouched" matrix line (the parallel #129/#130 lanes were already merged at `b91fb90`); `queue.rs`, `device_stubs` semantics other than slot 73, and all unrelated crates remain untouched.
- Tests (`crates/nyxia-d3d12/tests/shader_cache_tests.rs`): all public `CreateShaderCacheSession`/session tests run on Windows-origin devices; new `xbox_slot73_create_command_list_x_returns_queryable_list` (S_OK command list, parsed type, console/public QI, raw slot-73 dispatch, unsupported-riid no-leak) and `xbox_slot73_create_command_list_x_validation_and_origin_dispatch` (null/misaligned/null-desc/null-allocator/null-this/sentinel args, unaligned descriptor, Windows-origin wrong-ABI refusal); feature-support test covers Windows S_OK vs Xbox `E_INVALIDARG`; trace integration and `trace.rs` unit tests cover the new formatter/name; `cmdlist_vtable_tests.rs` covers 80 discovery slots.
- Amended file-touch addendum: `cmdlist.rs` and `cmdlist_vtable_tests.rs` are modified only for the 80-slot tail/mask and its layout assertions; `com.rs` adds the console command-list IID alias and QI mapping; `device.rs`, `trace.rs`, `shader_cache_tests.rs`, and this plan are updated as above. `xbox_device_tests.rs` needs no further edit for this addendum: its stale slot-73 notimpl-sentinel expectation was already removed in the first M8K commit. No queue, app, HLE, or other crate changes; no new dependencies; synthetic fixtures only.
