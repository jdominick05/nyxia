# M8I Plan: `D3D12XboxCreateDevice` with `IID_ID3D12Device11` and full public device vtable layout

- Issue: #123
- Worktree / branch: `feat/123-m8i-xbox-d3d12-device` (base `88acc78`)
- Scope: `crates/nyxia-d3d12` (`device`, `com`, `exports`, new cohesive submodules, new synthetic tests)
- Planner role: 0-CPU, read-only. This plan file is the only artifact written by planning; no other file was modified and no build/test command was run.
- Clean-room statement: all ABI and method-name evidence below comes only from the public Windows SDK 10.0.26100.0 headers `um/d3d12.h` / `um/d3d12.idl`, public Microsoft `docs.xbox.com` / `learn.microsoft.com` pages, and official Microsoft GitHub samples under `microsoft/Xbox-GDK-Samples`. No third-party emulator, private runtime, NDA documentation, reverse-engineering site, commercial title/archive name, machine path, session ID, or raw live log is cited or copied. No title/archive names, machine/ROM paths, session IDs, or raw live logs are added to the repository.

> **Planner finding that drives the Xbox-extension design:** the public Windows SDK fixes the exact 80-slot `ID3D12Device11` Win64 COM vtable (slots 0..79), but public Microsoft sources do **not** publish 0-based vtable slot numbers for Xbox X-suffixed device methods. Public docs and official samples establish names and C++ call shapes, not slot placement. Therefore this slice aligns the 80 public slots exactly and adds a bounded, traced, fail-safe discovery region after them (slots 80..143) instead of inventing or importing a slot layout. The first live run will reveal the exact slot index invoked by the guest.

---

## 1. Confirmed root cause and target behavior

### 1.1 Root cause at `88acc78`

1. `crates/nyxia-d3d12/src/exports.rs:224-267` (`win64_d3d12_xbox_create_device`):
   - Reads the 16-byte `riid` bytes, creates a runtime device, and calls `ComObject::query_interface` with the guest IID.
   - The live IID bytes `44c3055457d44e44b4dd2366e45aee39` decode (little-endian) to `{5405C344-D457-444E-B4DD-2366E45AEE39}`, public `IID_ID3D12Device11` (`um/d3d12.idl:6186`, declared `um/d3d12.h:24498`).
2. `crates/nyxia-d3d12/src/device.rs:287-289`:
   - `DeviceState::IIDS` contains only `[IID_ID3D12OBJECT, IID_ID3D12DEVICE]`.
   - `crates/nyxia-d3d12/src/com.rs:542` accepts an IID only when `iid == IID_IUNKNOWN || S::IIDS.contains(&iid)`, so `IID_ID3D12Device11` returns `E_NOINTERFACE` (`0x80004002`). The guest then hits its `BREAKPOINT (0x80000003)` with `rcx = 0x80004002`.
3. `crates/nyxia-d3d12/src/device.rs:93-322`:
   - `ID3D12DeviceVtbl` is a compressed **29-slot** struct (the issue text says 28; the actual field count is 3 + 26 = 29), not the 80-slot public `ID3D12Device11` layout. Slots 0..22 match public order, but slots 23..28 are wrong:
     - current 23 `create_committed_resource` (public 27),
     - current 24 `create_fence` (public 36),
     - current 25 `create_heap` (public 28),
     - current 26 `create_placed_resource` (public 29),
     - current 27 `get_resource_allocation_info` (public 25),
     - current 28 `get_copyable_footprints` (public 38).
   - Public slots 23 `CopyDescriptors`, 24 `CopyDescriptorsSimple`, 26 `GetCustomHeapProperties`, 30..37, 39..79 are absent. Accepting `IID_ID3D12Device11` without fixing the table would let a guest call public methods by slot index and land on the wrong function or past the end of the vtable.
4. `win64_d3d12_xbox_create_device` traces arguments but not the IID name or the resulting `HRESULT`, and there is no device-method/QueryInterface boundary trace under `NYXIA_TRACE_D3D12`.
5. Duplicate registration ordering (verified):
   - `KernelContext::new` (`crates/nyxia-hle/src/kernel.rs:760-769`) builds `ModuleManager::new(Self::default_exports(), ...)`; `default_exports()` calls `register_kernel_exports`, which calls `register_gamecore_exports` (`kernel.rs:2763`), registering the stale `d3d12_xs!D3D12XboxCreateDevice` stub from `crates/nyxia-hle/src/gamecore.rs:1432-1446` (returns `E_NOTIMPL`).
   - `boot_cli::run_boot_probe` (`crates/nyxia-app/src/boot_cli.rs:200-204`) and `runtime.rs` (`crates/nyxia-app/src/runtime.rs:688-695`, plus registry at `657-661`) then call `manager.register_export` / `registry.register_fn` for every `d3d12_export_table()` entry. `ModuleManager::register_export` (`crates/nyxia-hle/src/modules.rs:129-134`) overwrites both `base_exports` and `combined_exports` via `ExportRegistry::register_fn` (HashMap `insert`), so live probe/runtime paths resolve `d3d12_xs!D3D12XboxCreateDevice` to `nyxia_d3d12`'s thunk, not the stale stub.
   - `nyxia-hle`-only audit paths (`audit_pe_imports`, `ucrt_and_gamecore_tests.rs`) still resolve the stale stub. This slice keeps `gamecore.rs` and its registration untouched (no cross-crate ripple); see section 8 for the rationale and follow-up note.

### 1.2 Target contract for `D3D12XboxCreateDevice`

Signature stays `unsafe extern "win64" fn(adapter: *mut c_void, params: *const c_void, riid: *const [u8; 16], ppv_device: *mut *mut c_void) -> i32` (same `extern "win64"` export ABI and address in `d3d12_export_table()`).

| Condition | Behavior | Return |
|---|---|---|
| `ppv_device` non-null (any path) | Write `*ppv_device = null` before validation | — |
| `riid` null | No dereference of `riid`; `*ppv_device` stays null if non-null | `E_INVALIDARG` (`0x80070057`) |
| `riid` non-null, supported IID, no active `D3D12RuntimeContext::current()` | No device created | `E_FAIL` |
| `ppv_device` null (probe path), `riid` supported (`IID_IUNKNOWN`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE`, `IID_ID3D12DEVICE1..11`) | Probe only; no device/object allocated; preserve existing `S_FALSE` probe contract | `S_FALSE` (`1`) |
| `ppv_device` null (probe path), unknown IID | Probe only | `E_NOINTERFACE` |
| `ppv_device` non-null, unknown IID | Create runtime device, QI fails, `*ppv_device` remains null, device dropped/freed (refcount 1 -> 0) | `E_NOINTERFACE` |
| `ppv_device` non-null, supported IID (including `IID_ID3D12Device11`) | Create device; QI returns `S_OK`, same object pointer stored in `*ppv_device`; net refcount = 1 (create adds 1, QI adds 1, local `ComPtr` drop releases 1) | `S_OK` (`0`) |
| `adapter` (any value, typically null) | Opaque; never dereferenced, logged as pointer only | — |
| `params` (null or non-null) | Opaque; never dereferenced, logged as pointer only (`params` contents are not read or copied) | — |
| `riid` non-null | Read exactly once into a local `GUID` copy before validation/trace/QI; never read again | — |

Supported device IIDs (`DeviceState::IIDS`, plus `IID_IUNKNOWN` handled specially by `ComObject::query_interface`): `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE`, `IID_ID3D12DEVICE1`..`IID_ID3D12DEVICE11`. `ID3D12Device12`..`Device14` are intentionally **not** accepted in this slice; an unknown IID returns `E_NOINTERFACE` and is traced, so the next live run can reveal any further request.

The same expanded `DeviceState::IIDS` makes `D3D12CreateDevice` (`d3d12_create_device` and `win64_d3d12_create_device`) accept `IID_ID3D12Device11` through the existing `query_interface` path without changing its control flow.

### 1.3 Public IID constants (`crates/nyxia-d3d12/src/com.rs`)

Add constants following the existing `IID_ID3D12DEVICE` naming style; values from `um/d3d12.idl` and declarations in `um/d3d12.h`:

| Constant | UUID | `um/d3d12.idl` line | `um/d3d12.h` declaration |
|---|---|---|---|
| `IID_ID3D12DEVICE` (existing) | `189819f1-1db6-4b57-be54-1821339b85f7` | 3797 | 8996 |
| `IID_ID3D12DEVICE1` | `77acce80-638e-4e65-8895-c1f23386863e` | 4076 | 10160 |
| `IID_ID3D12DEVICE2` | `30baa41e-b15b-475c-a0bb-1af5c5b64328` | 4101 | 10753 |
| `IID_ID3D12DEVICE3` | `81dadc15-2bad-4392-93c5-101345c4aa98` | 4119 | 11360 |
| `IID_ID3D12DEVICE4` | `e865df17-a9ee-46f9-a463-3098315aa2e5` | 4214 | 12373 |
| `IID_ID3D12DEVICE5` | `8b4f173b-2fea-4b80-8f58-4307191ab95d` | 5108 | 14964 |
| `IID_ID3D12DEVICE6` | `c70b221b-40e4-4a17-89af-025a0727a6dc` | 5478 | 16743 |
| `IID_ID3D12DEVICE7` | `5c014b53-68a1-4b9b-8bd1-dd6046b9358b` | 5519 | 17764 |
| `IID_ID3D12DEVICE8` | `9218e6bb-f944-4f7e-a75c-b1b2c7b701f3` | 5536 | 18598 |
| `IID_ID3D12DEVICE9` | `4c80e962-f032-4f60-bc9e-ebc2cfa1d83c` | 6126 | 22527 |
| `IID_ID3D12DEVICE10` | `517f8718-aa66-49f9-b02b-a7ab89c06031` | 6147 | 23479 |
| `IID_ID3D12DEVICE11` | `5405c344-d457-444e-b4dd-2366e45aee39` | 6186 | 24498 |

`IID_ID3D12DEVICE11` little-endian byte check (matches the observed live request): `44 c3 05 54 57 d4 44 4e b4 dd 23 66 e4 5a ee 39`. Each new constant gets a `///` doc comment with its canonical UUID (rustdoc `-D warnings`).

`DeviceState::IIDS` becomes:
`&[IID_ID3D12OBJECT, IID_ID3D12DEVICE, IID_ID3D12DEVICE1, ..., IID_ID3D12DEVICE11]` (13 entries; `IID_IUNKNOWN` is the special case in `ComObject::query_interface`).

### 1.4 Target trace line for device creation

Under `NYXIA_TRACE_D3D12` (same gate semantics as today: `std::env::var_os("NYXIA_TRACE_D3D12").is_some()`, cached once), emit one concise line per call after the result is known, including args, IID name/canonical GUID/raw LE bytes, and result, e.g.:

```
[nyxia-d3d12] D3D12XboxCreateDevice(adapter=0x0, params=0x0, riid=ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39} bytes=44c3055457d44e44b4dd2366e45aee39, ppv_device=0x... ) -> hr=0x00000000 (S_OK)
```

Null/unknown forms: `riid=null` (no bytes), `riid=unknown {<guid>} bytes=<32 hex>`. `params` is always formatted as a pointer only (opaque, never dereferenced). Early return paths (null `riid`, no context, probe `S_FALSE`, unknown IID `E_NOINTERFACE`) emit the same line with their actual `hr`. Trace output is never committed.

---

## 2. Exact public `ID3D12Device`..`ID3D12Device11` vtable layout plan

### 2.1 Source and slot table (0-based; slot byte offset = slot * 8 on Win64)

The canonical 80-slot layout is `ID3D12Device11Vtbl` in `um/d3d12.h:24515-25190` (declaration `EXTERN_C const IID IID_ID3D12Device11;` at line 24498). The earlier public interface sections in the same header are prefixes: `ID3D12DeviceVtbl` `9231-9580` (44 slots), `ID3D12Device1Vtbl` `10191-10564` (+3), `ID3D12Device2Vtbl` `10771-11151` (+1), `ID3D12Device3Vtbl` `11390-11793` (+3), `ID3D12Device4Vtbl` `12437-12906` (+6), `ID3D12Device5Vtbl` `15016-15540` (+8), `ID3D12Device6Vtbl` `16762-17294` (+1), `ID3D12Device7Vtbl` `17788-18335` (+2), `ID3D12Device8Vtbl` `18660-19269` (+5), `ID3D12Device9Vtbl` `22555-23185` (+3), `ID3D12Device10Vtbl` `23525-24194` (+3), `ID3D12Device11Vtbl` (+1 = 80).

Line numbers below are the `DECLSPEC_XFGVIRT` declaration lines inside `ID3D12Device11Vtbl`.

| Slot | Public method | `um/d3d12.h` line | nyxia mapping / behavior |
|---:|---|---:|---|
| 0 | `IUnknown::QueryInterface` | 24519 | existing `ComObject::query_interface` via `unknown_vtbl`; add capped trace (section 4) |
| 1 | `IUnknown::AddRef` | 24525 | existing `ComObject::add_ref` via `unknown_vtbl` |
| 2 | `IUnknown::Release` | 24529 | existing `ComObject::release` via `unknown_vtbl` |
| 3 | `ID3D12Object::GetPrivateData` | 24533 | existing `stub_get_private_data` (`E_NOTIMPL`); trace once |
| 4 | `ID3D12Object::SetPrivateData` | 24540 | existing `stub_set_private_data` (`S_OK`); trace once |
| 5 | `ID3D12Object::SetPrivateDataInterface` | 24547 | existing `stub_set_private_data_interface` (`S_OK`); trace once |
| 6 | `ID3D12Object::SetName` | 24553 | existing `stub_set_name` (`S_OK`); trace once |
| 7 | `ID3D12Device::GetNodeCount` | 24558 | existing `dev_get_node_count` (returns `1`); trace once |
| 8 | `ID3D12Device::CreateCommandQueue` | 24562 | existing `dev_create_command_queue`; trace once |
| 9 | `ID3D12Device::CreateCommandAllocator` | 24569 | existing `dev_create_command_allocator`; trace once |
| 10 | `ID3D12Device::CreateGraphicsPipelineState` | 24576 | existing `dev_create_graphics_pipeline_state`; trace once |
| 11 | `ID3D12Device::CreateComputePipelineState` | 24583 | existing `dev_create_compute_pipeline_state`; trace once |
| 12 | `ID3D12Device::CreateCommandList` | 24590 | existing `dev_create_command_list`; trace once |
| 13 | `ID3D12Device::CheckFeatureSupport` | 24600 | existing `dev_check_feature_support`; trace once |
| 14 | `ID3D12Device::CreateDescriptorHeap` | 24607 | existing `dev_create_descriptor_heap`; trace once |
| 15 | `ID3D12Device::GetDescriptorHandleIncrementSize` | 24614 | existing `dev_get_descriptor_handle_increment_size` (returns `32`); trace once |
| 16 | `ID3D12Device::CreateRootSignature` | 24619 | existing `dev_create_root_signature`; trace once |
| 17 | `ID3D12Device::CreateConstantBufferView` | 24628 | existing `dev_create_constant_buffer_view`; trace once |
| 18 | `ID3D12Device::CreateShaderResourceView` | 24634 | existing `dev_create_shader_resource_view`; trace once |
| 19 | `ID3D12Device::CreateUnorderedAccessView` | 24641 | existing `dev_create_unordered_access_view`; trace once |
| 20 | `ID3D12Device::CreateRenderTargetView` | 24649 | existing `dev_create_render_target_view`; trace once |
| 21 | `ID3D12Device::CreateDepthStencilView` | 24656 | existing `dev_create_depth_stencil_view`; trace once |
| 22 | `ID3D12Device::CreateSampler` | 24663 | existing `dev_create_sampler`; trace once |
| 23 | `ID3D12Device::CopyDescriptors` | 24669 | **new** void no-op stub (no deref of descriptor ranges); trace once |
| 24 | `ID3D12Device::CopyDescriptorsSimple` | 24680 | **new** void no-op stub; trace once |
| 25 | `ID3D12Device::GetResourceAllocationInfo` | 24688 | existing `dev_get_resource_allocation_info`, moved from current slot 27 to 25; keep exact 16-byte struct return (MSVC sret) |
| 26 | `ID3D12Device::GetCustomHeapProperties` | 24706 | **new** minimal implementation (20-byte struct return): return `D3D12_HEAP_PROPERTIES { ty: mapped_heap_type, cpu_page_property: 0, memory_pool_preference: 0, creation_node_mask: node_mask, visible_node_mask: node_mask }` where UPLOAD/READBACK pass through and DEFAULT/unknown map to DEFAULT; trace once |
| 27 | `ID3D12Device::CreateCommittedResource` | 24722 | existing `dev_create_committed_resource`, moved from current slot 23 to 27; trace once |
| 28 | `ID3D12Device::CreateHeap` | 24733 | existing `dev_create_heap`, moved from current slot 25 to 28; trace once |
| 29 | `ID3D12Device::CreatePlacedResource` | 24740 | existing `dev_create_placed_resource`, moved from current slot 26 to 29; trace once |
| 30 | `ID3D12Device::CreateReservedResource` | 24751 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 31 | `ID3D12Device::CreateSharedHandle` | 24760 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 32 | `ID3D12Device::OpenSharedHandle` | 24769 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 33 | `ID3D12Device::OpenSharedHandleByName` | 24776 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 34 | `ID3D12Device::MakeResident` | 24784 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 35 | `ID3D12Device::Evict` | 24790 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 36 | `ID3D12Device::CreateFence` | 24796 | existing `dev_create_fence`, moved from current slot 24 to 36; trace once |
| 37 | `ID3D12Device::GetDeviceRemovedReason` | 24804 | **new** minimal: return `S_OK` (device not removed); trace once |
| 38 | `ID3D12Device::GetCopyableFootprints` | 24808 | existing `dev_get_copyable_footprints`, moved from current slot 28 to 38; trace once |
| 39 | `ID3D12Device::CreateQueryHeap` | 24820 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 40 | `ID3D12Device::SetStablePowerState` | 24827 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 41 | `ID3D12Device::CreateCommandSignature` | 24832 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 42 | `ID3D12Device::GetResourceTiling` | 24840 | **new** void no-op stub (no out-param writes); trace once |
| 43 | `ID3D12Device::GetAdapterLuid` | 24851 (`#if defined(_WIN32)` branch 24851-24863) | **new** minimal Win64 signature `LUID *GetAdapterLuid(LUID *RetVal)`: if `RetVal` non-null write zero `LUID` and return `RetVal`, else return null; trace once |
| 44 | `ID3D12Device1::CreatePipelineLibrary` | 24863 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 45 | `ID3D12Device1::SetEventOnMultipleFenceCompletion` | 24871 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 46 | `ID3D12Device1::SetResidencyPriority` | 24880 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 47 | `ID3D12Device2::CreatePipelineState` | 24887 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 48 | `ID3D12Device3::OpenExistingHeapFromAddress` | 24894 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 49 | `ID3D12Device3::OpenExistingHeapFromFileMapping` | 24901 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 50 | `ID3D12Device3::EnqueueMakeResident` | 24908 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 51 | `ID3D12Device4::CreateCommandList1` | 24917 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 52 | `ID3D12Device4::CreateProtectedResourceSession` | 24926 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 53 | `ID3D12Device4::CreateCommittedResource1` | 24933 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 54 | `ID3D12Device4::CreateHeap1` | 24945 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 55 | `ID3D12Device4::CreateReservedResource1` | 24953 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 56 | `ID3D12Device4::GetResourceAllocationInfo1` | 24963 | **new** struct-returning safe stub: return `D3D12_RESOURCE_ALLOCATION_INFO { size_in_bytes: u64::MAX, alignment: 0 }`; do not write `pResourceAllocationInfo1`; trace once |
| 57 | `ID3D12Device5::CreateLifetimeTracker` | 24983 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 58 | `ID3D12Device5::RemoveDevice` | 24990 | **new** void no-op stub; trace once |
| 59 | `ID3D12Device5::EnumerateMetaCommands` | 24994 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 60 | `ID3D12Device5::EnumerateMetaCommandParameters` | 25000 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 61 | `ID3D12Device5::CreateMetaCommand` | 25009 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 62 | `ID3D12Device5::CreateStateObject` | 25019 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 63 | `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo` | 25026 | **new** void no-op stub; trace once |
| 64 | `ID3D12Device5::CheckDriverMatchingIdentifier` | 25032 | **new** returns `D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE` (`1`); trace once |
| 65 | `ID3D12Device6::SetBackgroundProcessingMode` | 25038 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 66 | `ID3D12Device7::AddToStateObject` | 25046 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 67 | `ID3D12Device7::CreateProtectedResourceSession1` | 25054 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 68 | `ID3D12Device8::GetResourceAllocationInfo2` | 25061 | **new** struct-returning safe stub: same `{ u64::MAX, 0 }` sentinel; no out-array write; trace once |
| 69 | `ID3D12Device8::CreateCommittedResource2` | 25081 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 70 | `ID3D12Device8::CreatePlacedResource1` | 25093 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 71 | `ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView` | 25104 | **new** void no-op stub; trace once |
| 72 | `ID3D12Device8::GetCopyableFootprints1` | 25111 | **new** void no-op stub (no out-param writes); trace once |
| 73 | `ID3D12Device9::CreateShaderCacheSession` | 25123 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 74 | `ID3D12Device9::ShaderCacheControl` | 25130 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 75 | `ID3D12Device9::CreateCommandQueue1` | 25136 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 76 | `ID3D12Device10::CreateCommittedResource3` | 25144 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 77 | `ID3D12Device10::CreatePlacedResource2` | 25158 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 78 | `ID3D12Device10::CreateReservedResource2` | 25171 | **new** `HRESULT` `E_NOTIMPL` stub; trace once |
| 79 | `ID3D12Device11::CreateSampler2` | 25183 | **new** void no-op stub; trace once |
| 80..143 | Xbox discovery region (not public `d3d12.h`; nyxia-defined bounded region) | this plan | **new** 64 distinct traced `E_NOTIMPL` stubs; see section 3 |

All stub bodies that are new do not dereference any argument pointer. For methods returning non-`HRESULT` values, the safe refusal/sentinel values above are explicit; for `HRESULT` methods `E_NOTIMPL` is returned as `i32` (Win64 zero-extends `eax` to `rax`). The 80 public slots shift from the current 29-slot struct to the canonical table above.

### 2.2 Current slot-order bugs and relocation summary

| Current slot (88acc78) | Current field | Public slot | Correct field placement |
|---:|---|---:|---|
| 23 | `create_committed_resource` | 27 | move to slot 27; slot 23 becomes `copy_descriptors` (void no-op) |
| 24 | `create_fence` | 36 | move to slot 36; slot 24 becomes `copy_descriptors_simple` (void no-op) |
| 25 | `create_heap` | 28 | move to slot 28; slot 25 becomes `get_resource_allocation_info` |
| 26 | `create_placed_resource` | 29 | move to slot 29; slot 26 becomes `get_custom_heap_properties` |
| 27 | `get_resource_allocation_info` | 25 | move to slot 25 |
| 28 | `get_copyable_footprints` | 38 | move to slot 38 |

Field names for existing methods are preserved unchanged: `unknown`, `get_private_data`, `set_private_data`, `set_private_data_interface`, `set_name`, `get_node_count`, `create_command_queue`, `create_command_allocator`, `create_graphics_pipeline_state`, `create_compute_pipeline_state`, `create_command_list`, `check_feature_support`, `create_descriptor_heap`, `get_descriptor_handle_increment_size`, `create_root_signature`, `create_constant_buffer_view`, `create_shader_resource_view`, `create_unordered_access_view`, `create_render_target_view`, `create_depth_stencil_view`, `create_sampler`, `create_committed_resource`, `create_fence`, `create_heap`, `create_placed_resource`, `get_resource_allocation_info`, `get_copyable_footprints`. New fields use snake_case public method names (e.g., `copy_descriptors`, `copy_descriptors_simple`, `get_custom_heap_properties`, `create_reserved_resource`, ..., `create_sampler2`, plus trailing `xbox_discovery`).

### 2.3 Existing guest/homebrew/demo call sites

- `crates/nyxia-app/src/runtime.rs` hand-assembles the built-in clean-room D3D12 homebrew PE and computes every device vtable offset via `offset_of!(ID3D12DeviceVtbl, <field>)` (`runtime.rs:1395, 1428, 1444, 1482, 1499, 1521, 1541` for `create_command_queue`, `create_command_allocator`, `create_root_signature`, `create_compute_pipeline_state`, `create_command_list`, `create_committed_resource`, `create_fence`). `emit_com_call` (`runtime.rs:1360-1370`) takes the COM object register number and the byte offset; the second numeric argument is a register id, not a slot index. Therefore keeping field names stable and reordering/extending the struct automatically regenerates correct guest offsets; no `runtime.rs` edit is needed. The homebrew PE still exercises the same methods with the new public slot offsets (e.g. `create_committed_resource` byte offset moves from `0xB8` to `0xD8`; `create_fence` from `0xC0` to `0x120`).
- Existing Rust tests in `crates/nyxia-d3d12/tests/mock_bridge_tests.rs`, `dxgi_tests.rs`, `vk_bridge_e2e.rs` access `ID3D12DeviceVtbl` by field name; they compile and dispatch through the corrected static table unchanged.
- No code or test in the worktree hardcodes raw device-vtable byte offsets or asserts a 28/29-slot size (verified by search). New raw-slot dispatch tests are added in the new test file to prove external guest slot indexing works.

### 2.4 Struct composition and wrapper invariants

- `ID3D12DeviceVtbl` stays `#[repr(C)]` with `unknown: IUnknownVtbl` first, then the 80 public fields in section 2.1 order, then `pub xbox_discovery: crate::xbox_device::ID3D12DeviceXboxDiscoveryVtbl`.
- `xbox_device.rs` defines `#[repr(C)] pub struct ID3D12DeviceXboxDiscoveryVtbl { pub slots: [XboxDeviceExtensionFn; XBOX_DEVICE_EXT_SLOT_COUNT] }` with `XBOX_DEVICE_EXT_BASE_SLOT = 80`, `XBOX_DEVICE_EXT_SLOT_COUNT = 64`, `XboxDeviceExtensionFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32`. Add it to `impl_com_vtable!` in `com.rs` with a safety comment: `#[repr(C)]`, `align_of == align_of::<usize>()`, size `64 * 8 = 512`, all elements `extern "win64"` function pointers.
- Compile-time/runtime layout target: `size_of::<ID3D12DeviceVtbl>() == (80 + 64) * 8 == 1152`, `align_of == 8`, `offset_of!(ID3D12DeviceVtbl, xbox_discovery) == 80 * 8 == 640`, and every public field offset equals its 0-based slot index times 8.
- `ComObject::new` with `set_com_vtable_slot_wrapper(wrap_host_thunk)` calls `wrap_vtbl_with` (`com.rs:384-435`), which flattens `size_of::<V>() / size_of::<usize>()` = 144 slots and wraps every non-zero slot through the TLS bridge; cache key `(vtbl_addr, size, wrapper)` distinguishes the full device vtable from any prefix at the same address. The wrapper loops over the full 144-slot size with no slot-count assumption. Existing `com.rs` wrapper unit tests remain valid; no need to change wrapper code. (Note: `wrap_host_thunk` seals one trampoline page per distinct slot; 144 slots is bounded and the pool allocates slabs dynamically.)
- `DEVICE_VTBL` static is initialized with the 80 correct public functions/stubs and `crate::xbox_device::discovery_vtbl()`; all 144 slots are non-null.

### 2.5 New public stub signatures and behavior groups

Put new public stub functions in `crates/nyxia-d3d12/src/device_stubs.rs` (keeps `device.rs` from growing by ~50 tiny functions; no bulk logic in `lib.rs`).

- **HRESULT `E_NOTIMPL` stubs** (slots 30-35, 39-41, 44-55, 57, 59-62, 65-67, 69-70, 73-78): accept the exact public SDK parameter list or a safe register-compatible subset with `this: *mut c_void` first, ignore arguments, return `E_NOTIMPL`. Prefer exact public signatures where types already exist; where a new D3D12 type is not modeled in `nyxia-d3d12::types`, use opaque pointer/integer parameter types that match Win64 register widths so the first four integer/pointer args align (caller handles stack cleanup; extra stack args are ignored). Never dereference.
- **Void no-op stubs**: slots 23 `CopyDescriptors`, 24 `CopyDescriptorsSimple`, 42 `GetResourceTiling`, 58 `RemoveDevice`, 63 `GetRaytracingAccelerationStructurePrebuildInfo`, 71 `CreateSamplerFeedbackUnorderedAccessView`, 72 `GetCopyableFootprints1`, 79 `CreateSampler2`. Exact `this` + register-width args; no writes/derefs; return `()`.
- **Small value stubs**:
  - 26 `GetCustomHeapProperties(this, node_mask: u32, heap_type: u32) -> D3D12_HEAP_PROPERTIES`: map UPLOAD/READBACK to themselves, else DEFAULT; set node masks to `node_mask`; zero other fields.
  - 37 `GetDeviceRemovedReason(this) -> HRESULT`: `S_OK`.
  - 43 `GetAdapterLuid(this, ret_val: *mut LUID) -> *mut LUID`: Windows SDK `#else` branch (`um/d3d12.h:24851-24863`); if `ret_val` non-null write zero `LUID` (`low_part: 0, high_part: 0`) and return `ret_val`, else return null. (Use `crate::dxgi::LUID`; do not deref null.)
  - 56 `GetResourceAllocationInfo1` and 68 `GetResourceAllocationInfo2`: return `D3D12_RESOURCE_ALLOCATION_INFO { size_in_bytes: u64::MAX, alignment: 0 }` without touching output arrays (matches the existing invalid-desc sentinel style at `device.rs:1750-1753`; 16-byte aggregate uses MSVC hidden return pointer).
  - 64 `CheckDriverMatchingIdentifier`: return `1` (`D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE`, `um/d3d12.h:14784-14789`).
- Every new public stub calls `crate::trace::trace_device_slot(slot, "MethodName", this)` first (first-hit gated, section 4). Existing device functions get the same one-line trace call at entry; no behavior change to existing methods.

### 2.6 Adjacent queue/command-list vtables are explicitly deferred

Read-only inspection found that `queue.rs` and `cmdlist.rs` vtables are also compressed subsets relative to the public header:
- Public `ID3D12CommandQueueVtbl` (`um/d3d12.h:8767-8900`) has 19 slots: 8 `UpdateTileMappings`, 9 `CopyTileMappings`, 10 `ExecuteCommandLists`, 14 `Signal`, 15 `Wait`, 18 `GetDesc`; `queue.rs:22-46` has 10 slots with `ExecuteCommandLists` at 8, `Signal` at 9, `Wait` at 10, `GetDesc` at 11.
- Public `ID3D12GraphicsCommandListVtbl` (`um/d3d12.h:6593-6997`) has 60 slots; `cmdlist.rs:75-205` omits public slots such as 18 `CopyTiles`, 19 `ResolveSubresource`, 27 `ExecuteBundle`, 45 `SOSetTargets`, shifting later methods.

This slice does **not** modify `queue.rs`, `cmdlist.rs`, `dxgi.rs`, or any other object vtable. Homebrew/demo callers use `offset_of!` on those structs too, so a future alignment slice can preserve field names without breaking them. If the live probe advances past device creation into queue creation/method calls, the device slot trace will record `CreateCommandQueue`/`CreateCommandQueue1` and QueryInterface trace will record requested IIDs; queue/command-list public alignment and Xbox queue/list extension IIDs (`PresentX`, `SuspendX`, `ResumeX`, `CreateCommandListX`, etc.) are deferred to the next slice once the live boundary reveals them.

---

## 3. Xbox-specific extension strategy

### 3.1 What public Microsoft sources actually establish

Only public sources are used:

| Method (public name) | Public call shape / semantics established | Public source | Slot number publicly documented? |
|---|---|---|---|
| `ID3D12Device::SetFrameIntervalX(output, interval/period, maxFrameLatency, flags)` | 4 args; return used with `ThrowIfFailed` (HRESULT); sets frame interval and period | Official sample `microsoft/Xbox-GDK-Samples` `Samples/IntroGraphics/SimpleTriangle/DeviceResources.cpp` (call near lines 469-473), `Samples/Graphics/HDR10/DeviceResources.cpp`; sample readme `Samples/Graphics/Simple120Hz/readme.md` names `ID3D12Device::SetFrameIntervalX` | No |
| `ID3D12Device::ScheduleFrameEventX(event, offset, ancillary, flags)` | 4 args; HRESULT | Official sample `SimpleTriangle/DeviceResources.cpp` (lines 475-479) and `FramePacing/readme.md` | No |
| `ID3D12Device::WaitFrameEventX(event, timeout_ms, ancillary, flags, out_token)` | 5 args; HRESULT; out `D3D12XBOX_FRAME_PIPELINE_TOKEN` | Official sample `SimpleTriangle/DeviceResources.cpp` (lines 441-448) and `FramePacing/readme.md` | No |
| `ID3D12Device::GetFrameStatisticsX(...)` | Named as frame statistics query; public GDK page mentions frame statistics types/structs (`D3D12XBOX_RENDER_STATISTICS`, `D3D12XBOX_POWERSCALING_STATISTICS`); call shapes appear in samples | Public `docs.xbox.com` page `build/game-principles/sustainability/dynamic-power-states`; official sample readmes (`FramePacing/readme.md`) | No |
| `ID3D12Device::GetDebugFlagsX()` | No-arg read of flags (used as value) | Official sample `Samples/Graphics/FramePacing/FramePacing.cpp` (lines ~1825-1828) | No |
| `ID3D12Device::SetDebugFlagsX(flags)` | 1 arg; return ignored | Same sample (`FramePacing.cpp` lines ~1825-1828) | No |
| `ID3D12Device::SetDebugErrorFilterX(filter, flags)` | 2 args; return ignored | Official sample `Samples/xCloud/CustomResolution/CustomResolution.cpp` and `Samples/Graphics/PipelinedPostprocess/PipelinedPostprocess.cpp` | No |
| `ID3D12Device::SetDriverHintX(feature, value)` | `SetDriverHintX(UINT feature, UINT value)` on the graphics device; e.g. `DRIVER_HINT_SET_DYNAMIC_POWER` / `0xEFF1C1E7`, value `1`/`0` | Public `docs.xbox.com` page `build/game-principles/sustainability/dynamic-power-states` | No |
| `ID3D12Device::CreatePlacedResourceX(...)` | Device method used by official Xbox samples/tools with GPU VA + resource arguments; HRESULT | Official sample repo `Samples/Tools/xtexconv/readme.md`, `Samples/xCloud/CustomResolution/ResolutionSet.cpp`, `Kits/DirectXTex/DirectXTexXboxD3D12X.cpp` | No |
| `ID3D12Device::CreateCommandQueueX(&queueDesc, iid, ppQueue)` | 3 args; HRESULT (`ThrowIfFailed`) | Official sample `Samples/Graphics/FramePacing/FramePacing.cpp` (line ~1746) | No |
| `ID3D12CommandQueue::PresentX(planeCount, planes, params)` | 3 args; HRESULT (`ThrowIfFailed`); lives on command queue, not device | Official sample `SimpleTriangle/DeviceResources.cpp` (lines 58, 229, 386-398) | No (and queue interface, not device) |
| `SetDebugCallbackX` | Name appears in public GDK method index/task brief; no public slot | Public index/task brief only in this review | No |

Also verified:
- Public `um/d3d12.h` (Windows SDK 10.0.26100.0) contains **no** `D3D12XboxCreateDevice` and **no** X-suffixed device methods; `ID3D12Device11Vtbl` ends at slot 79 `CreateSampler2`.
- Public `docs.xbox.com` pages for `ID3D12Device1`..`ID3D12Device10` (`reference/graphics/d3d12/interfaces/...`) document standard Windows D3D12 interfaces (headers `d3d12_xs.h or d3d12_x.h`, supported Xbox platforms) and list only standard methods.
- Public `docs.xbox.com` links to `d3d12_x` console-interface pages either have no public content or redirect to non-public/NDA documentation; NDA pages are excluded and were not used as a source.
- Conclusion: **no public Microsoft source establishes 0-based vtable slot positions for any Xbox X-suffixed device method.** A fixed X-method slot table would be invented or imported from non-public/third-party material and is rejected by the clean-room rules. The correct clean-room design is a bounded traced discovery region after the 80-slot public prefix.

### 3.2 Bounded traced discovery region (slots 80..143)

- Constants: `XBOX_DEVICE_EXT_BASE_SLOT = 80`, `XBOX_DEVICE_EXT_SLOT_COUNT = 64` (slots 80..=143, bytes 640..1152). 64 slots cover the known public X-method surface plus headroom; this is a nyxia-owned fail-safe region, **not** a claim about Xbox ABI layout.
- Every slot 80..143 points to its own distinct `unsafe extern "win64" fn(this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) -> i32` function generated by a macro in `xbox_device.rs`. Distinct functions are required so the trace can identify the invoked slot index without knowing the method signature. A `[XboxDeviceExtensionFn; 64]` array is initialized with all 64 functions; all are non-null and pairwise distinct.
- Runtime behavior of every discovery slot (this slice):
  1. Never dereference `this` or any argument register (only read raw register values already in `rcx`, `rdx`, `r8`, `r9`).
  2. Call `trace::trace_xbox_ext_slot(slot_index, this, arg1, arg2, arg3)` which is gated by `NYXIA_TRACE_D3D12`, logs the first hit for that slot only (`AtomicU64` bitmask `fetch_or`), and caps total lines at 64.
  3. Return `E_NOTIMPL` (`0x80004001`) as `i32`. For guest callers that check `HRESULT`, this is a clean documented refusal; for callers ignoring the return (e.g., `SetDebugFlagsX`/`SetDebugErrorFilterX` style methods), execution continues safely.
- No invented Xbox slot mapping is wired in this slice. Once the live probe shows e.g. `ID3D12DeviceX.ext_slot[<observed>] (a1=..., a2=..., a3=...) -> E_NOTIMPL`, the next slice can bind that exact slot to a real implementation and replace the placeholder stub at that index with a contract test.
- Residual risk / refusal mode: a guest call to slot >= 144 reads past the vtable allocation and is an out-of-bounds host jump (cannot be trapped by a COM vtable pointer alone). Mitigations: 64-slot region is deliberately oversized for the known method set; the first call to any slot in the region is traced; `[nyxia-veh] host/external fault` diagnostics catch an out-of-range jump; if the live run ever reports a slot >= 144, extend `XBOX_DEVICE_EXT_SLOT_COUNT` in the next slice based on that evidence.

### 3.3 Next-slice binding contract for known Xbox device methods

These are the target semantics to wire after the live run reveals their slot indices. They are **not** bound in this slice; every discovery slot currently returns `E_NOTIMPL`.

| Known Xbox device method | Planned binding behavior (next slice) | Default if slot not yet verified |
|---|---|---|
| `SetFrameIntervalX(output, interval, period, flags)` | Validate/stash frame interval state on `DeviceState` (atomic/mutex), trace arguments, return `S_OK`; no display dependency in headless mode | `E_NOTIMPL` via discovery stub |
| `ScheduleFrameEventX(event, offset, ancillary, flags)` | Record scheduled event, return `S_OK`; never block | `E_NOTIMPL` |
| `WaitFrameEventX(event, timeout, ancillary, flags, out_token)` | Non-blocking synthetic token engine (monotonic nonzero `u64`, `0 = null` on failure); write `*out_token` only if non-null; never sleep forever in probe | `E_NOTIMPL` |
| `GetFrameStatisticsX(...)` | Return `S_FALSE` with zeroed statistics (bounded write only after validating size/count) | `E_NOTIMPL` |
| `GetDebugFlagsX()` | Return stored debug flags (initial `0`) | `E_NOTIMPL` (as raw `i32` bits; still bounded) |
| `SetDebugFlagsX(flags)` | Store flags in `DeviceState`; no-op/trace | `E_NOTIMPL` |
| `SetDebugErrorFilterX(filter, flags)` | Record/trace filter; no-op | `E_NOTIMPL` |
| `SetDriverHintX(feature, value)` | Record/trace hint (e.g. dynamic power hint); return sensible success/void per observed ABI | `E_NOTIMPL` |
| `CreatePlacedResourceX(...)` | Map to existing placed-resource path if arguments align, or return `E_NOTIMPL` until a sample call is analyzed; never deref unvalidated descriptors | `E_NOTIMPL` |
| `CreateCommandQueueX(&desc, iid, ppQueue)` | Forward to public `CreateCommandQueue` once queue/extension slice lands; until then `E_NOTIMPL` | `E_NOTIMPL` |
| `CreateCommandListX(...)` / other X device factories | Defer to queue/list slice; traced `E_NOTIMPL` | `E_NOTIMPL` |

### 3.4 Queue / command-list Xbox extension scope decision

Explicitly **deferred to the next slice** after the live run reveals the next boundary:
- No changes to `ID3D12CommandQueueVtbl` / `ID3D12GraphicsCommandListVtbl`, their `IIDS`, or Xbox queue/list IIDs in this slice.
- Rationale: `PresentX`/`SuspendX`/`ResumeX` live on the queue interface and `CreateCommandListX`/list-X methods live on related interfaces; their slots and IIDs are also not publicly documented, and `queue.rs`/`cmdlist.rs` public prefixes are already compressed and need their own alignment slice. Guessing them now would expand the ABI surface without live evidence.
- The device-side discovery region already captures `CreateCommandQueueX`/`CreateCommandListX` if called on the device vtable, and `QueryInterface` trace captures any queue/list Xbox IID requested on the device or queue objects (`ComObject::query_interface` hook is generic in `com.rs`).

### 3.5 Clean-room provenance

- Public slots 0..79: public Windows SDK `um/d3d12.h` `ID3D12Device11Vtbl` order; IIDs from `um/d3d12.idl` UUID attributes / `um/d3d12.h` declarations.
- Xbox method names/call shapes: public `docs.xbox.com` pages and official `microsoft/Xbox-GDK-Samples` GitHub sample calls listed in 3.1; public docs establish names/signatures/usage only.
- Discovery region slot indices 80..143: nyxia-owned synthetic layout, explicitly not attributed to Microsoft/Xbox ABI and not populated from NDA documentation or third-party emulator/runtime findings.

---

## 4. Logging and diagnostics under `NYXIA_TRACE_D3D12`

Centralize in new `crates/nyxia-d3d12/src/trace.rs`; move/keep the existing `OnceLock<bool>` gate (`std::env::var_os("NYXIA_TRACE_D3D12").is_some()`) as `d3d12_trace_enabled()`. When disabled, every helper returns immediately before formatting, atomics, or `eprintln!` (zero-overhead path). All traces are stderr lines prefixed `[nyxia-d3d12]`, format only pointers/GUIDs/HRESULTs/slot indices, never read guest strings or `params` contents, and never enter the repository.

1. **`D3D12XboxCreateDevice`**: one line per call, args + IID name/canonical GUID/LE bytes + result (format in 1.4); capped at 64 lines per process (calls are rare). `riid` is read once; `params` printed as opaque pointer.
2. **QueryInterface trace** (`ComObject::query_interface` in `com.rs`, after computing result, including failure paths): e.g.
   `[nyxia-d3d12] QueryInterface(this=0x..., riid=ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39} bytes=44c3055457d44e44b4dd2366e45aee39) -> hr=0x00000000 (S_OK)`
   and `... -> hr=0x80004002 (E_NOINTERFACE)` for unknown/new IIDs; skip successful `IID_IUNKNOWN` queries to reduce noise; capped at 128 lines per process via atomic counter; no formatting when disabled. This covers device QI failures/new IIDs and also queue/list QI boundaries (default IID names plus unknown GUID bytes).
3. **Device public-slot boundary trace** (first hit per slot, slots 0..79; AddRef/Release not logged; QueryInterface handled by #2): `trace_device_slot(slot, "MethodName", this)` called at entry of existing device functions and new public stubs. First-hit per slot tracked with `[AtomicBool; 80]` (or `[AtomicU64; 2]`) atomic `swap`/`fetch_or`, so each slot emits at most one line; format:
   `[nyxia-d3d12] ID3D12Device.slot[27] CreateCommittedResource(this=0x...)`
   Includes newly added public stubs so e.g. `CreateSampler2`, `CreateCommandQueue1`, `CreateShaderCacheSession` are immediately observable.
4. **Xbox discovery-slot trace** (first hit per slot, slots 80..143): `trace_xbox_ext_slot(slot, this, a1, a2, a3)` with `AtomicU64` bitmask, at most 64 lines; format:
   `[nyxia-d3d12] ID3D12DeviceX.ext_slot[<slot>] (this=0x..., a1=0x..., a2=0x..., a3=0x...) -> hr=0x80004001 (E_NOTIMPL)`
   First live hit identifies the exact invoked slot and raw register arguments without dereferencing them.
5. **Boundedness**: theoretical worst case per process = 64 create lines + 128 QI lines + 80 public-slot lines + 64 discovery-slot lines, total < 340 lines; repeated calls to the same method/slot emit nothing after the first hit; counters are atomics, no guest-visible locks held; poisoned/hostile args cannot cause formatting of guest memory.
6. **Testability**: `trace.rs` exposes pure formatting helpers (`format_iid`, `format_iid_bytes`, `format_hr`, `iid_name`) with unit tests; trace emission itself is validated by the live scratch probe (avoid mutating process-global `NYXIA_TRACE_D3D12` in parallel unit tests because the gate is `OnceLock`-cached).

---

## 5. Exact file-touch matrix

### Created

| File | Contents |
|---|---|
| `designs/m8i-xbox-d3d12-device-plan.md` | This plan (planner-written; author leaves as-is). |
| `crates/nyxia-d3d12/src/trace.rs` | New cohesive module: `d3d12_trace_enabled`, GUID/bytes/IID-name/HRESULT formatters, capped `trace_query_interface`, first-hit `trace_device_slot`, first-hit `trace_xbox_ext_slot`; pure formatter unit tests with `///` docs on public items. |
| `crates/nyxia-d3d12/src/xbox_device.rs` | New cohesive module: `XBOX_DEVICE_EXT_BASE_SLOT = 80`, `XBOX_DEVICE_EXT_SLOT_COUNT = 64`, `XboxDeviceExtensionFn`, `#[repr(C)] ID3D12DeviceXboxDiscoveryVtbl { pub slots: [XboxDeviceExtensionFn; 64] }`, macro-generated 64 distinct traced `E_NOTIMPL` stubs (no deref), `discovery_vtbl()`, provenance docs for known public Xbox method names/call shapes. |
| `crates/nyxia-d3d12/src/device_stubs.rs` | New cohesive module (private `mod` in `lib.rs`): new public Device1..11 stub functions per section 2.1/2.5 (HRESULT `E_NOTIMPL`, void no-ops, small value stubs) with per-slot trace and docs. |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | New clean-room synthetic integration tests (section 6): IID constants, device creation contract, vtable size/order/offsets, raw-slot dispatch, extension discovery slots. |

### Modified

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/com.rs` | Add `IID_ID3D12DEVICE1`..`IID_ID3D12DEVICE11` constants with docs; add `crate::xbox_device::ID3D12DeviceXboxDiscoveryVtbl` to `impl_com_vtable!`; call `crate::trace::trace_query_interface(this, &iid, hr)` in `ComObject::query_interface` on success/failure paths (gated/capped in trace module); keep all existing behavior/error precedence. |
| `crates/nyxia-d3d12/src/device.rs` | Expand `ID3D12DeviceVtbl` to 80 public fields in canonical order + trailing `xbox_discovery`; rebuild `DEVICE_VTBL` with correct function/stub assignments; expand `DeviceState::IIDS` to `ID3D12OBJECT` + `ID3D12DEVICE` + `DEVICE1..11`; add `trace::trace_device_slot` at entry of existing device methods; `///` docs for every new field; no change to existing method semantics. |
| `crates/nyxia-d3d12/src/exports.rs` | Update `win64_d3d12_xbox_create_device` to read `riid` once, preserve exact validation/probe/error ordering, and emit one trace line (args + IID name/bytes + result) via `trace.rs`; move/remove duplicated trace helpers or delegate to `trace.rs`; keep `d3d12_export_table()` entries and count (14) unchanged; update safety/doc comments for opaque `params`. |
| `crates/nyxia-d3d12/src/lib.rs` | Thin entry module: add only `pub mod trace; pub mod xbox_device; mod device_stubs;` (no bulk logic, existing re-exports unchanged). |

### Explicitly untouched

| Path | Why untouched |
|---|---|
| `crates/nyxia-d3d12/src/{allocator.rs,blob.rs,cmdlist.rs,dxbc.rs,dxgi.rs,dxil.rs,fence.rs,heap.rs,pipeline.rs,queue.rs,resource.rs,root_sig.rs,shader.rs,types.rs}` | Out of slice; existing IIDs/vtables/types unchanged. Queue/command-list compressed vtables and Xbox queue/list extensions are deferred (section 2.6/3.4); `dxgi::LUID` is reused read-only. |
| `crates/nyxia-d3d12/tests/{mock_bridge_tests.rs,dxgi_tests.rs,dxbc_tests.rs,dxil_tests.rs,vk_bridge_e2e.rs}` and `tests/fixtures/**` | Existing tests remain valid and must keep passing unchanged (including `d3d12_xbox_create_device_probe_create_and_validation`, `table.len() == 14`, homebrew mock test); new tests live in the new test file to keep diffs disjoint. |
| `crates/nyxia-d3d12/Cargo.toml` | No new dependencies. |
| `crates/nyxia-hle/**` (including `src/gamecore.rs`, `tests/ucrt_and_gamecore_tests.rs`, `src/modules.rs`) | Stale `d3d12_xs!D3D12XboxCreateDevice` fallback stub is overwritten by `nyxia-app` overlay (`register_export` last-wins) on every live path; removing it would break `nyxia-hle`-only import audit tests and expand the lane. No changes. |
| `crates/nyxia-app/src/**` (`runtime.rs`, `boot_cli.rs`, `main.rs`, `ui.rs`, `bench.rs`, `demo3d.rs`, etc.) | Homebrew PE uses `offset_of!(ID3D12DeviceVtbl, <field>)`, so corrected offsets are generated automatically; `d3d12_export_table()` registration order is already correct; no app edit required. |
| `Cargo.toml`, `Cargo.lock`, `THIRD_PARTY.md`, `docs/**`, `README.md`, `AGENTS.md`, `.github/**`, `tools/**`, `designs/m8g-xmem-sync-diag-plan.md` | No workspace, doc, CI, tool, or prior-plan changes. |

Implementation order recommendation: `trace.rs` + `xbox_device.rs` + `device_stubs.rs`; `com.rs` IIDs + QI trace + ComVtable impl; `device.rs` vtable expansion/IIDS/static; `exports.rs` create-device trace; `lib.rs` module declarations; new `tests/xbox_device_tests.rs`; run local gates; live scratch probe.

---

## 6. Synthetic test plan (clean-room, deterministic, cross-platform)

New file `crates/nyxia-d3d12/tests/xbox_device_tests.rs` (uses existing `MockHost` / `D3D12RuntimeContext` / `FrameSink`; no title assets, no GPU, no network). Existing tests remain unchanged and serve as regression coverage. Use the same `#[cfg(target_arch = "x86_64")]`-free pattern as `mock_bridge_tests.rs` if the workspace already compiles `extern "win64"` tests there; otherwise gate only raw guest-ABI dispatch tests appropriately (no new target support required).

### 6.1 IID constants and QueryInterface

- `iid_device1_through_device11_match_public_sdk_values`: assert all fields of `IID_ID3D12DEVICE1`..`IID_ID3D12DEVICE11` against the UUID table in 1.3; assert `IID_ID3D12DEVICE11` little-endian bytes equal `44 c3 05 54 57 d4 44 4e b4 dd 23 66 e4 5a ee 39`; assert existing `IID_ID3D12DEVICE` unchanged.
- `device_query_interface_supports_all_device_iids`: create device via `create_device(MockHost)`; for each of `IID_IUNKNOWN`, `IID_ID3D12OBJECT`, `IID_ID3D12DEVICE`, `IID_ID3D12DEVICE1..11`, call `unknown.query_interface`, assert `S_OK`, same pointer, refcount increments; release each extra ref and verify counts. Unknown GUID and `[0xFF;16]` return `E_NOINTERFACE` with output nulled; null `ppv` returns `E_POINTER`.

### 6.2 `D3D12XboxCreateDevice` contract (`MockHost` + entered `D3D12RuntimeContext`)

- `xbox_create_device_iid11_returns_s_ok_and_device`: call with null adapter, opaque `params` pointer (use a non-dereferenceable sentinel value cast to pointer, plus a real small array in another case to prove no dereference), `riid = IID_ID3D12DEVICE11 LE bytes`, non-null `ppv`; assert `S_OK`, non-null pointer; access returned device's vtable `check_feature_support` (`D3D12_FEATURE_D3D12_OPTIONS` -> `S_OK`, `resource_binding_tier == 3`); QI the returned device for `IID_ID3D12DEVICE11` returns `S_OK` same pointer; release both refs cleanly (final release returns 0).
- `xbox_create_device_accepts_all_supported_iids`: iterate Device, Device1..11, `IID_ID3D12OBJECT`, `IID_IUNKNOWN`; each non-null `ppv` returns `S_OK` and non-null device with QI support; release each.
- `xbox_create_device_rejects_unknown_and_null_args`: null `riid` -> `E_INVALIDARG` and `*ppv` zeroed; unknown IID `[0xFF;16]` -> `E_NOINTERFACE`, `*ppv` null (no object leak); probe path (`ppv` null) supported IIDs incl. `IID_ID3D12Device11` and `IID_IUNKNOWN` -> `S_FALSE`; unknown probe -> `E_NOINTERFACE`.
- `d3d12_create_device_accepts_iid11`: `d3d12_create_device(&host, 0xB000, &IID_ID3D12DEVICE11, &mut dev_ptr)` -> `S_OK`, non-null, release works; `win64_d3d12_create_device` with Device11 -> `S_OK`.
- Note on `D3D12RuntimeContext::current()` process fallback: keep all tests that need an active context inside `let _guard = ctx.enter();`; do not add a parallel "no context -> E_FAIL" test that could race other tests' process-global context stack (existing behavior unchanged).

### 6.3 Vtable layout, slot-order, and wrapper invariants

- `device_vtable_layout_matches_public_device11_prefix`:
  - `size_of::<ID3D12DeviceVtbl>() == 1152`; `align_of::<ID3D12DeviceVtbl>() == 8`; `size_of::<ID3D12DeviceXboxDiscoveryVtbl>() == 512`; `offset_of!(ID3D12DeviceVtbl, xbox_discovery) == 640`.
  - Assert offsets for all 80 public fields (via a test macro/table using `offset_of!`) equal `slot * 8`; in particular: 3 `get_private_data`=24, 7 `get_node_count`=56, 8 `create_command_queue`=64, 12 `create_command_list`=96, 16 `create_root_signature`=128, 22 `create_sampler`=176, 23 `copy_descriptors`=184, 24 `copy_descriptors_simple`=192, 25 `get_resource_allocation_info`=200, 26 `get_custom_heap_properties`=208, 27 `create_committed_resource`=216, 28 `create_heap`=224, 29 `create_placed_resource`=232, 36 `create_fence`=288, 38 `get_copyable_footprints`=304, 43 `get_adapter_luid`=344, 44 `create_pipeline_library`=352, 47 `create_pipeline_state`=376, 56 `get_resource_allocation_info1`=448, 64 `check_driver_matching_identifier`=512, 73 `create_shader_cache_session`=584, 75 `create_command_queue1`=600, 76 `create_committed_resource3`=608, 79 `create_sampler2`=632.
  - Through a created device's raw vtable pointer (`let vtbl = *(dev.as_void_ptr() as *const *const usize);`), assert all 144 slot pointers are non-zero; assert `vtbl.add(27)` equals `dvt.create_committed_resource as usize`, `vtbl.add(36)` equals `dvt.create_fence as usize`, `vtbl.add(25)` equals `dvt.get_resource_allocation_info as usize`, etc.; assert all 64 discovery slot pointers in `dvt.xbox_discovery.slots` are pairwise distinct and distinct from public slot pointers.
- `device_vtable_raw_slot_dispatch`: call by raw public slot indices (simulating a guest compiled against public `d3d12.h`): slot 27 as `CreateCommittedResource` with upload heap/buffer desc -> `S_OK` non-null resource, release; slot 25 as `GetResourceAllocationInfo` -> sensible size/alignment matching field call; slot 36 as `CreateFence` -> `S_OK` non-null, release; slot 24 `CopyDescriptorsSimple` and slot 79 `CreateSampler2` as void calls with null/sentinel args do not crash; slot 30 `CreateReservedResource` -> `E_NOTIMPL`; slot 73 `CreateShaderCacheSession` -> `E_NOTIMPL`; slot 75 `CreateCommandQueue1` -> `E_NOTIMPL`.
- `new_public_stubs_dispatch_and_values`: exercise slot 26 `GetCustomHeapProperties` for DEFAULT/UPLOAD/READBACK + node mask; slot 37 `GetDeviceRemovedReason` -> `S_OK`; slot 43 `GetAdapterLuid` with a valid `LUID` buffer writes zero and returns pointer, null buffer returns null; slot 56/68 return `{size: u64::MAX, alignment: 0}` without touching a sentinel out-array; slot 64 returns `1`; void no-op stubs callable with null/sentinel args without deref.
- `xbox_discovery_region_is_safe_e_notimpl`: from created device, for each slot index 80..143 call raw slot pointer with `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32` and invalid pointer/sentinel arguments (e.g. `0xDEAD_BEEF...` cast to pointer/values) and assert `E_NOTIMPL` every time; assert all 64 slots distinct; verifies no dereference and bounded region present.
- Existing `com.rs` wrapper tests remain; optionally add a `device_vtable_wrap_vtbl_with` unit test in `com.rs` using a 144-slot synthetic or `DEVICE_VTBL` if exposed, verifying wrapper transforms all 144 slots and caches per `(vtbl, size, wrapper)`; not required if existing wrapper logic is unchanged.

### 6.4 Trace formatting unit tests (`trace.rs`)

- `format_iid(Some(&IID_ID3D12DEVICE11))` contains `ID3D12Device11` and canonical `5405c344-d457-444e-b4dd-2366e45aee39`; `format_iid_bytes` equals 32 lowercase hex; `format_iid(None) == "null"`; unknown GUID includes canonical UUID and unknown marker; `format_hr(S_OK/E_NOINTERFACE/E_INVALIDARG/E_NOTIMPL/S_FALSE)` names correct; `iid_name` returns expected names for all device IIDs and `None` for bogus GUID. No env mutation in tests.

### 6.5 Regression expectations

- All existing `nyxia-d3d12` tests pass unchanged (`mock_bridge_tests`, `dxgi_tests`, `dxbc_tests`, `dxil_tests`, `vk_bridge_e2e`).
- `nyxia-app` homebrew demo mock test (`homebrew_pe_executes_on_mock_host`) passes and exercises corrected device offsets via `offset_of!`; release `--smoke --device 0 --validation` passes.
- `nyxia-hle` tests (`ucrt_and_gamecore_tests`, etc.) pass unchanged; export table still has 14 entries and `d3d12_xs!D3D12XboxCreateDevice` still points to `win64_d3d12_xbox_create_device`.

---

## 7. Invariants, failure/refusal modes, and formal-soundness checklist

### 7.1 Invariants

1. **Layout exactness**: slots 0..79 equal `ID3D12Device11Vtbl` (`um/d3d12.h:24515-25190`) in name, order, and 8-byte Win64 pointer stride; `size_of::<ID3D12DeviceVtbl>() == 1152`; `offset_of!(xbox_discovery) == 640`; slots 80..143 are 64 distinct nyxia-owned discovery stubs.
2. **Assignment totality**: every one of the 80 public fields is assigned exactly one function/stub in `DEVICE_VTBL`; no duplicates/missing slots; all 144 slot pointers non-zero; old existing method implementations are attached to their correct public slots.
3. **ABI fidelity**: `extern "win64"` signatures match Win64/MSVC x64 rules: `HRESULT`/`i32`, `u32`, `void`, pointer returns, pointer params; 16-byte `D3D12_RESOURCE_ALLOCATION_INFO` and 20-byte `D3D12_HEAP_PROPERTIES` aggregates use the MSVC hidden-return-address convention as existing `dev_get_resource_allocation_info` already does; `GetAdapterLuid` uses the Windows SDK `#else` branch `LUID *GetAdapterLuid(LUID *RetVal)`; no signature is changed for existing implemented methods.
4. **COM identity and support set**: `DeviceState::IIDS` = `{ID3D12Object, Device, Device1..Device11}` plus special `IID_IUNKNOWN`; QI returns `S_OK` + same `this` + AddRef for supported IIDs; full-GUID equality only; unknown/Device12+ IIDs return `E_NOINTERFACE` with `*ppv = null`; null `ppv` returns `E_POINTER`.
5. **Creation semantics**: `D3D12XboxCreateDevice` writes `*ppv_device = null` before validation when non-null; null `riid` -> `E_INVALIDARG`; no active context -> `E_FAIL`; probe (`ppv == null`) supported -> `S_FALSE` and no device allocated; unknown -> `E_NOINTERFACE`; supported non-probe -> `S_OK` with net refcount 1; failed QI frees runtime device; `adapter`/`params` never dereferenced; `riid` copied once if non-null.
6. **Pointer/argument safety**: new stubs and trace helpers never read guest memory through unknown args; `riid` only dereferenced when non-null; `ppv_device` only written when non-null; `CopyDescriptors*`, `GetResourceTiling`, `GetCopyableFootprints1`, `CreateSampler2`, `RemoveDevice`, etc. are no-ops; `GetAdapterLuid` writes only when `RetVal` non-null.
7. **Bounded diagnostics**: `NYXIA_TRACE_D3D12` gate is checked before any allocation/formatting/atomic; caps are exact (create 64, QI 128, public slots 80 first-hit, discovery 64 first-hit); no unbounded spam; traces contain no guest memory contents or private terms.
8. **Clean-room/provenance**: every cited ABI fact comes from public Windows SDK 10.0.26100.0 headers or public Microsoft docs/official samples; discovery slots are explicitly nyxia-owned, not asserted as Microsoft ABI; no NDA/third-party emulator findings; no raw logs/paths/names committed.

### 7.2 Failure / refusal modes

| Failure/edge case | Result / guarantee |
|---|---|
| Null `riid` | `E_INVALIDARG`; non-null `ppv_device` zeroed; trace shows `riid=null` |
| Null `ppv_device` with supported IID | `S_FALSE` probe; no device created |
| Null `ppv_device` with unknown IID | `E_NOINTERFACE` |
| Unknown/Device12+ IID with non-null `ppv_device` | `E_NOINTERFACE`; `*ppv_device` stays null; temporary device dropped/freed |
| No active runtime context | `E_FAIL` (matches current ordering; no device created) |
| Non-null opaque `params`/`adapter` | Never dereferenced, creation proceeds normally; trace prints pointer only |
| QueryInterface null `ppv` | `E_POINTER` |
| QueryInterface unknown IID | `E_NOINTERFACE`; `*ppv` nulled |
| Device vtable call on newly added unimplemented public slot | `E_NOTIMPL` (HRESULT methods), void no-op (void methods), safe sentinel (struct/status returns); no deref |
| Xbox discovery slot call (80..143) | distinct traced `E_NOTIMPL`, first hit logged, no deref, bounded 64-slot region |
| Slot >= 144 guest call | Residual unguarded out-of-bounds vtable read; documented limitation; VEH diagnostics + next slice extension if observed |
| Trace disabled (`NYXIA_TRACE_D3D12` unset) | Zero trace output, no formatting/atomic cost |
| Trace enabled with repeated calls | At most one line per slot/method plus capped QI/create budgets; no unbounded spam |
| Duplicate `d3d12_xs!D3D12XboxCreateDevice` registration | `nyxia-app` overlay last-wins; live path uses `nyxia-d3d12` thunk; `nyxia-hle` fallback remains for hle-only audits |
| Existing 3-pointer/SDK calls | `ID3D12DeviceVtbl` field names preserved; homebrew `offset_of!` auto-updates; existing tests unchanged |

### 7.3 Formal-soundness checklist

- [ ] Public slot table re-checked against `um/d3d12.h` `ID3D12Device11Vtbl` 80 entries (count 80, order, no missing/duplicated names).
- [ ] `ID3D12DeviceVtbl` `#[repr(C)]` field order equals table; static `DEVICE_VTBL` initializer field list matches struct field list (no silent reorder if named fields are used; verify via tests).
- [ ] Nested `IUnknownVtbl` starts at offset 0 (slots 0..2); `get_private_data` at 24; `xbox_discovery` at 640; total 1152.
- [ ] `ComVtable` safety requirements hold for `ID3D12DeviceVtbl` and `ID3D12DeviceXboxDiscoveryVtbl`; `wrap_vtbl_with` size/align asserts pass with 144 slots; wrapper test expectations unchanged.
- [ ] All new IID constants have exact field values and docs; `DeviceState::IIDS` includes all 13 device/object IIDs and no Device12+.
- [ ] `win64_d3d12_xbox_create_device` early-return paths all report trace result and preserve `*ppv_device` zeroing; `riid` dereferenced only once; refcount balance proven (supported success vs unknown failure vs probe).
- [ ] New public stubs do not dereference any pointer; void stubs return `()`; sret stubs return the intended aggregate type; `CheckDriverMatchingIdentifier` returns `1`; `GetDeviceRemovedReason` returns `0`.
- [ ] Xbox discovery stubs are 64 distinct extern win64 functions in an array; every slot returns `E_NOTIMPL`; trace bitmask handles all 64 bits without shift overflow (`1u64 << (slot - 80)` where 0..=63).
- [ ] Trace helpers are gated first, use only atomics, never format guest memory, and cap line counts; `format_iid` handles null/known/unknown.
- [ ] Existing homebrew PE call offsets compile from `offset_of!`; `create_committed_resource`/`create_fence` etc. still land on their implementations; mock/real smoke tests pass.
- [ ] Queue/command-list and other vtables untouched; export table count 14 unchanged; `gamecore.rs` untouched; no unintended file touches.
- [ ] `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo check --workspace --all-targets`, `cargo test --workspace --locked`, `python tools/privacy_scan.py .` all pass.
- [ ] Live scratch probe: device creation `S_OK`, QI `IID_ID3D12Device11` `S_OK`, next device slot/discovery slot traced, zero `[nyxia-veh] host/external fault` lines; logs only in scratch and only privacy-safe summary shared.

### 7.4 Verification oracle

The oracle for correctness is: (a) new synthetic tests fail before the fix (`E_NOINTERFACE` on IID11, wrong vtable size/offsets) and pass after; (b) existing `nyxia-d3d12` + `nyxia-app` homebrew tests remain green, proving no demo regression; (c) live scratch probe moves past the previous `D3D12XboxCreateDevice` `E_NOINTERFACE` breakpoint and produces the next traced slot boundary with no host/external fault.

---

## 8. Pitfalls found in actual code

1. **Vtable is 29 slots, not 28; slots 23..28 are shifted** (section 1.1). Do not just append 51 fields; move `create_committed_resource`, `create_fence`, `create_heap`, `create_placed_resource`, `get_resource_allocation_info`, `get_copyable_footprints` to slots 27, 36, 28, 29, 25, 38 and insert the missing public methods.
2. **Duplicate `D3D12XboxCreateDevice` registration**: `gamecore.rs:1432-1446, 1895-1900` registers a stale `E_NOTIMPL` stub under `d3d12_xs` during `KernelContext::new` (`kernel.rs` -> `register_kernel_exports` -> `register_gamecore_exports`). `boot_cli.rs:200-204` and `runtime.rs:688-695` overwrite it via `register_export` (HashMap last-wins in `ExportRegistry::register_fn`, updating both `base_exports` and `combined_exports`). Keep `gamecore.rs` untouched in this slice: `nyxia-hle` tests/audit (`ucrt_and_gamecore_tests.rs:445-473`, `audit.rs:252-255`) rely on resolution via `register_kernel_exports` alone and would report missing `d3d12_xs!D3D12XboxCreateDevice` if removed. `nyxia-hle` cannot depend on `nyxia-d3d12` without an architectural change. Note as follow-up doc comment/cleanup candidate in a separate hle slice.
3. **`com.rs` IID check is exact-slice membership**: `ComObject::query_interface` (`com.rs:527-551`) only accepts `IID_IUNKNOWN` or `S::IIDS`; adding IIDs to `DeviceState::IIDS` is necessary and sufficient for both `D3D12XboxCreateDevice` and `D3D12CreateDevice`. Do not use prefix/version comparisons; GUID equality only. Keep `IID_ID3D12OBJECT` and `IID_IUNKNOWN` accepted (existing tests depend on both).
4. **Existing xbox test assumptions**: `mock_bridge_tests.rs:1686-1811` expects null `riid` -> `E_INVALIDARG` with `*ppv` zeroed, probe (`ppv == null`) supported -> `S_FALSE`, unknown IID -> `E_NOINTERFACE`, creation with `IID_ID3D12Device`/`IID_IUnknown` -> `S_OK`, and `check_feature_support` on returned device. Preserve ordering and refcounts; do not remove `S_FALSE` probe behavior.
5. **`dxgi_tests.rs:80-111` asserts `d3d12_export_table().len() == 14`** and checks entries; do not add/remove export table rows in this slice.
6. **Homebrew demo uses `offset_of!`**: `runtime.rs` emits guest machine code with `offset_of!(ID3D12DeviceVtbl, ...)`; the helper `emit_com_call(&mut c, obj_reg, vt_off)` second parameter is a register number (`12`, `1`, `15`...), not a slot index. Keeping field names preserves compilation and automatically updates guest offsets; `create_committed_resource` offset changes from `0xB8` to `0xD8` and `create_fence` from `0xC0` to `0x120`, instruction lengths stay the same (`assert!(text_sec.len() <= 0x2000)` remains valid). Verify with `homebrew_pe_executes_on_mock_host` and smoke run.
7. **Voice/return ABI traps**: public methods returning `void` cannot return `E_NOTIMPL`; they need no-op stubs. `GetResourceAllocationInfo`/`GetResourceAllocationInfo1`/`GetResourceAllocationInfo2` return 16-byte structs via hidden return pointer (MSVC sret); `GetCustomHeapProperties` returns 20-byte struct; `GetAdapterLuid` differs between `#if !defined(_WIN32)` and Windows branch in `um/d3d12.h:24851-24863` (Windows guest uses `LUID *` return + `LUID *RetVal` out param); `CheckDriverMatchingIdentifier` returns enum `i32` (`1` = unsupported type). Do not declare all stubs as `-> i32`.
8. **`wrap_vtbl_with` / TLS bridge**: `ComObject::new` (`com.rs:452-459`) wraps all nonzero slots via registered `wrap_host_thunk` when `boot_cli` sets it (`boot_cli.rs:215`). The full vtable now has 144 slots instead of 29; wrapper cache key includes size and vtable address so prefixes don't alias. `wrap_host_thunk` seals one trampoline page per distinct slot (`tls_bridge.rs:497-504`), so boot allocates ~144 sealed RX pages (~576 KiB) for the device vtable; bounded and acceptable, do not change `tls_bridge` in this slice. The unit tests `com.rs:699-775` cover flattening/caching/fallback; keep them passing.
9. **`NYXIA_TRACE_D3D12` is `OnceLock`-cached**: `exports.rs:109-112` reads the env var once per process. Do not write unit tests that set/unset the env var expecting per-test toggling; test pure formatters and validate emission in the live scratch probe. Ensure no trace formatting/allocation occurs when disabled.
10. **Trace caps/atomics**: use `fetch_or`/`swap`/`fetch_add` with `Ordering::Relaxed` (diagnostic only) and check `d3d12_trace_enabled()` first; first-hit bitmask for 64 slots must shift `1u64 << (slot - 80)` only for slot in 80..=143; guard index before shift to avoid overflow panic.
11. **Rustdoc `-D warnings`**: every new public module/constant/struct/field/function/type alias needs `///` docs; avoid broken intra-doc links (e.g., link only existing items or use plain code spans for `ID3D12Device11Vtbl`, `D3D12XboxCreateDevice` since they are not Rust items). Modules `xbox_device` and `trace` are public; `device_stubs` private still gets module docs. Keep `lib.rs` thin (module declarations only; no bulk code).
12. **Queue/command-list compressed vtables**: `queue.rs` and `cmdlist.rs` are misaligned relative to public `d3d12.h` too (section 2.6). Do not opportunistically edit them here; note for next slice. If the live probe reaches queue creation/QI, QueryInterface trace and device slot trace observe it; `ID3D12CommandQueue`/`ID3D12GraphicsCommandList` public alignment + Xbox queue extensions should be the next slice after the live trace.
13. **Test concurrency with runtime context**: `D3D12RuntimeContext::current()` falls back to process-global `PROCESS_CONTEXTS`, so tests that enter a context in parallel already share fallback behavior. Keep new tests entering context per test and avoid asserting "no context" outcomes in parallel.
14. **Privacy scanner**: no user-profile, repo-root, or home-directory absolute paths, session IDs, credentials, or private terms in code/plan/tests/PR; keep any live probe output in local scratch only and share a privacy-safe summary. Do not name or paste title/archive names or external emulator findings.

---

## 9. Local gates and live scratch probe procedure

### 9.1 Local gates (run under the workstation `cpu-heavy.lock`; GPU smoke under `heavy.lock`)

From the repo root on branch `feat/123-m8i-xbox-d3d12-device`:

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace --locked
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

Expected outputs:
- `cargo fmt --all -- --check`: exit 0, no diff.
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: exit 0, no rustdoc warnings (all new public items documented, no broken links).
- `cargo check --workspace --all-targets`: exit 0 (all new modules/tests compile, including `nyxia-app` homebrew emitter and `nyxia-hle` duplicate-stub path).
- `cargo test --workspace --locked`: exit 0; new `xbox_device_tests` pass; existing `nyxia-d3d12`, `nyxia-hle`, `nyxia-app` tests pass unchanged (no pinned test counts in docs; record actual count in PR body only).
- `python -I tools/privacy_scan.py --self-test`: exit 0; `python -I tools/privacy_scan.py .`: `0 hit(s)`.
- Release smoke with `VK_LOADER_LAYERS_DISABLE=~implicit~` (if needed for implicit layers): exit 0, smoke succeeds, `0` validation errors, homebrew D3D12 frame published.

### 9.2 Live scratch probe procedure and privacy-safe expected outcome

1. Build release `nyxia-app` locally (under `cpu-heavy.lock`). Never commit probe logs, title/archive names, paths, or output files.
2. In a local scratch shell outside the repo, set trace env and run the probe (under `heavy.lock`, one GPU process at a time):
   - `NYXIA_TRACE_D3D12=1` (present/any value enables; unset disables).
   - `nyxia-app --boot-probe <local.szvd> --stage entry --timeout-ms 15000 --trace-hle` redirecting stderr/stdout to a local scratch log outside the repository.
3. Expected observable boundaries (log contents remain scratch-only):
   - `[nyxia-d3d12] D3D12XboxCreateDevice(adapter=0x0, params=0x..., riid=ID3D12Device11 {5405c344-d457-444e-b4dd-2366e45aee39} bytes=44c3055457d44e44b4dd2366e45aee39, ppv_device=0x...) -> hr=0x00000000 (S_OK)` (exact pointer values vary).
   - One `[nyxia-d3d12] QueryInterface(... riid=ID3D12Device11 ...) -> hr=0x00000000 (S_OK)` trace from the internal QI; any subsequent guest QI for another/unknown IID is traced with name or unknown GUID/bytes and `E_NOINTERFACE`.
   - Next device boundary: either a `[nyxia-d3d12] ID3D12Device.slot[<n>] <MethodName>(this=0x...)` line for a public method/stub (e.g. `CheckFeatureSupport`, `CreateCommandQueue`, `CreateCommandQueue1`, `CreateShaderCacheSession`, `CreateSampler2`, etc.), or `[nyxia-d3d12] ID3D12DeviceX.ext_slot[<n>] (this=0x..., a1=0x..., a2=0x..., a3=0x...) -> hr=0x80004001 (E_NOTIMPL)` if the guest invokes an Xbox X extension method through the discovery region. A guest breakpoint/abort after `E_NOTIMPL` is still an observable boundary; what matters is the trace naming the slot/method and zero host/external faults.
   - Zero `[nyxia-veh] host/external fault` lines. Either guest exits or a flushed timeout report (`Status: TIMEOUT after ...`, thread summary/recent HLE calls) is produced without hanging.
4. Report only a privacy-safe summary in the PR/issue comment (e.g., "Probe at `<head>`: `D3D12XboxCreateDevice -> S_OK` for `IID_ID3D12Device11`; `QueryInterface -> S_OK`; next traced device slot `<n>` returned `E_NOTIMPL`; zero host/external faults"). Do not paste raw logs, title/archive names, or machine paths. If an unknown Xbox IID or slot outside 80..143 is revealed, record only the public GUID/slot index in scratch notes for the next slice design.

---

## 10. Follow-up revision (PR #124 review): MSVC instance-method sret placement

Pullfrog review found that the first implementation modeled slots 25, 26, 56, and 68 with
Rust free-function aggregate returns (`fn(this, ...) -> Aggregate`). Under Rust's free-function
`extern "win64"` ABI a hidden sret pointer is passed in `rcx` (shifting `this` to `rdx`), while
an MSVC x64 C++ instance method returning a struct/union passes `rcx = this` and `rdx = hidden
result pointer`, then normal arguments in `r8`/`r9`/stack. This revision models those four slots
as `unsafe extern "win64" fn(this: *mut c_void, result: *mut Aggregate, args...) -> *mut Aggregate`:
each implementation writes the computed aggregate or sentinel only through a non-null `result`
pointer, never writes through `this`, returns `result` in `rax`, and returns null when `result`
is null. Raw-slot tests dispatch slots 25, 26, 56, and 68 through guest-convention function
pointers and assert the out buffer receives the expected value, the returned pointer equals the
out buffer, and the device COM object header (vtable pointer and refcount) is unchanged with
AddRef/Release still working before and after. Slot names, offsets, vtable size, and all other
slot behavior are unchanged.

---

## 11. Revision (issue #125): restore live guest sret-first placement with dual-convention detection

Live scratch-probe observations (kept outside the repository) showed that the guest uses the
Win64 sret-first convention for the struct-returning device slots 25 (`GetResourceAllocationInfo`),
26 (`GetCustomHeapProperties`), 56 (`GetResourceAllocationInfo1`), and 68
(`GetResourceAllocationInfo2`): `rcx` is the hidden writable result buffer, `rdx` is the device
COM `this`, and normal arguments follow in `r8`/`r9`/stack. Under the section 10 model the slot
read `rdx` as the result buffer and wrote the aggregate over the live device object's header,
breaking subsequent guest virtual dispatch.

The four slots now use two leading `*mut c_void` parameters returning the aggregate pointer
(`*mut Aggregate` in `rax`) with unchanged field names, offsets, downstream argument registers,
and vtable size (`1152`). A process-wide, poison-tolerant live-device pointer registry
(`crates/nyxia-d3d12/src/device_registry.rs`, populated on device creation and cleared from
`DeviceState::drop`) disambiguates the convention by pointer value only:

- if `arg1` is a registered live device pointer, it is the MSVC member order (`this = arg1`,
  `result = arg2`); if `arg2` is also a registered device the write is refused (null result);
- otherwise it is the live guest sret-first order (`result = arg1`, `this = arg2`).

Resolution never dereferences, traces, or allocates while holding the registry lock; it returns
a plain `Copy` resolution before any slot work. All four slots trace the resolved `this`, reject
null or misaligned results without writing, and write the aggregate only through the checked
non-device result pointer. Slot 25 uses `ID3D12Device::from_raw` only when the resolved `this` is
a registered device and otherwise writes the default aggregate; slots 26, 56, and 68 never
dereference `this`, and slots 56/68 never read `pResourceDescs` or touch
`pResourceAllocationInfo1`. This accepts both the live guest sret-first placement and the standard
MSVC member order, with synthetic dual-convention, refusal, header-preservation, and registry
lifecycle tests. See `designs/m8i-sret-fix-plan.md` for the full file-touch matrix, invariants,
and test plan. Clean-room provenance is unchanged: only repository code, public Win64/MSVC ABI
rules, and pointer-role-only live placement observations were used; no raw logs, addresses,
title/archive names, or machine paths are recorded here.
