# M8K Plan: canonical `ID3D12GraphicsCommandList` vtable prefix + bounded Xbox discovery tail

- Issue: #130
- Worktree / branch: `feat/130-m8k-cmdlist-vtable` (base `f7162c6`)
- Scope: `crates/nyxia-d3d12/src/cmdlist.rs`, new `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs`, and this plan file only.
- Planner role: 0-CPU, read-only. This plan is the only artifact written by planning; no other file was modified and no build/test/GPU command was run.
- Clean-room statement: all ABI facts below come only from the local public Windows SDK 10.0.26100.0 header `um/d3d12.h`, public Microsoft documentation (only if referenced; none is needed to name discovery slots), and this repository's code. No third-party emulator/runtime content, NDA material, commercial title/archive name, machine path, session ID, or raw live log is cited or included. No live GPU probe is required for this slice.

---

## 1. Root cause and target contract

### 1.1 Current state at `d5198df`

`crates/nyxia-d3d12/src/cmdlist.rs:73-205` defines a **45-slot compressed** `ID3D12GraphicsCommandListVtbl`:

- `unknown: IUnknownVtbl` = slots 0..2.
- 42 named fields after it = slots 3..44.
- Slots 0..17 already match public `d3d12.h` order (`GetPrivateData`..`CopyResource`).
- At slot 18 the table diverges: current slot 18 is `ia_set_primitive_topology`, which is public slot 20. Public slots 18 `CopyTiles` and 19 `ResolveSubresource` are absent, so every later field is shifted. Further absences at public 27 `ExecuteBundle`, 45 `SOSetTargets`, and 49..59 (`ClearUnorderedAccessViewUint`..`ExecuteIndirect`) cause additional shifts; the current last field `clear_render_target_view` is at compressed slot 44 but public slot 48.

Public Windows SDK 10.0.26100.0 `um/d3d12.h` fixes the exact 60-slot `ID3D12GraphicsCommandList` vtable:

| Public interface header section | `um/d3d12.h` lines | Public slots | Methods |
|---|---:|---:|---|
| `ID3D12ObjectVtbl` | 1861-1905 | 3..6 | `GetPrivateData`, `SetPrivateData`, `SetPrivateDataInterface`, `SetName` |
| `ID3D12DeviceChildVtbl` | 1974-2024 | 7 | `GetDevice` |
| `ID3D12CommandListVtbl` | 6218-6272 | 8 | `GetType` |
| `ID3D12GraphicsCommandListVtbl` | 6593-6997 | 9..59 | `Close`..`ExecuteIndirect` (51 methods, ending at `ExecuteIndirect` at slot 59) |

The full public prefix is therefore **60 slots (0..=59), 480 bytes** on Win64. Derived interfaces (`ID3D12GraphicsCommandList1..8`) are separate IIDs whose vtables repeat this 60-slot prefix and then append derived-interface methods (`d3d12.h:7265-7722` for `ID3D12GraphicsCommandList1`); they are **out of scope** for this slice (section 2.4).

### 1.2 Target contract

1. `ID3D12GraphicsCommandListVtbl` becomes a 60-slot canonical public prefix followed by a 64-slot nyxia-owned discovery tail = **124 slots, 992 bytes, align 8**. Every public field keeps its current Rust field name (existing direct field callers, tests, and `nyxia-app` `offset_of!` sites must keep compiling and auto-regenerate correct guest offsets).
2. All 42 existing named fields and the 3-slot `IUnknownVtbl` are preserved and placed at their canonical public slot. Existing handler function bodies/behavior are unchanged.
3. The 15 missing public `ID3D12GraphicsCommandList` methods are inserted at their exact slots with their exact public Win64 signatures and safe void no-op stubs (all 15 are `void` in `d3d12.h`; no return-value convention is invented).
4. A bounded 64-slot discovery region follows slot 59 at slots 60..=123. Each slot is a distinct `extern "win64"` stub that never dereferences `this` or any argument, emits a first-hit per-slot trace only when `NYXIA_TRACE_D3D12` is enabled, and returns `E_NOTIMPL`.
5. `CommandListState::IIDS`, `ComObject` refcounting/QI, `Drop`, recording/submission state, and all crate entry points remain untouched.

---

## 2. Exact canonical public slot table (slots 0..=59)

All vtable fields are `#[repr(C)]` function pointers of the form `unsafe extern "win64" fn(...)`. Byte offset = slot * 8. The table below is the exact field order required in `ID3D12GraphicsCommandListVtbl` and the exact order in static `CMDLIST_VTBL`. “New” stubs are silent `void` no-ops (no argument dereference, no output writes, no lock, no panic); “moved” existing handlers retain their current names and bodies.

### 2.1 Base prefix (slots 0..=8)

| Slot | `um/d3d12.h` line | Public method | Rust field & exact Win64 signature | Mapping / behavior |
|---:|---:|---|---|---|
| 0 | 6597 | `IUnknown::QueryInterface` | `unknown.query_interface: fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT` | existing `ComObject::query_interface` via `unknown_vtbl` |
| 1 | 6603 | `IUnknown::AddRef` | `unknown.add_ref: fn(*mut c_void) -> u32` | existing `ComObject::add_ref` via `unknown_vtbl` |
| 2 | 6607 | `IUnknown::Release` | `unknown.release: fn(*mut c_void) -> u32` | existing `ComObject::release` via `unknown_vtbl` |
| 3 | 6611 | `ID3D12Object::GetPrivateData` | `get_private_data: fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT` | existing `stub_get_private_data` -> `E_NOTIMPL` (unchanged) |
| 4 | 6618 | `ID3D12Object::SetPrivateData` | `set_private_data: fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT` | existing `stub_set_private_data` -> `S_OK` (unchanged) |
| 5 | 6625 | `ID3D12Object::SetPrivateDataInterface` | `set_private_data_interface: fn(*mut c_void, *const GUID, *const c_void) -> HRESULT` | existing `stub_set_private_data_interface` -> `S_OK` (unchanged) |
| 6 | 6631 | `ID3D12Object::SetName` | `set_name: fn(*mut c_void, *const u16) -> HRESULT` | existing `stub_set_name` -> `S_OK` (unchanged) |
| 7 | 6636 | `ID3D12DeviceChild::GetDevice` | `get_device: fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT` | existing `stub_get_device`: if `ppv` non-null write null, return `E_NOTIMPL` (zeroing convention preserved) |
| 8 | 6642 | `ID3D12CommandList::GetType` | `get_type: fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE` | existing `cmd_get_type`: returns recorded `list_type`, `0` on null `this` |

### 2.2 `ID3D12GraphicsCommandList` (slots 9..=59)

All fields in this table are `unsafe extern "win64" fn(...)`. Where a public parameter type is not modeled in `crates/nyxia-d3d12/src/types.rs` (and `types.rs` is out of scope), the stub uses the register-width-compatible opaque form shown and documents the exact `d3d12.h` type in its doc comment; no pointer is dereferenced. `DXGI_FORMAT` is the existing `u32` alias in `types.rs`; `D3D12_GPU_VIRTUAL_ADDRESS` is `u64`; descriptor handles are existing `#[repr(C)]` 8-byte wrappers.

| Slot | Line | Public method | Rust field & exact signature | Mapping / behavior |
|---:|---:|---|---|---|
| 9 | 6646 | `Close` | `close: fn(*mut c_void) -> HRESULT` | existing `cmd_close` |
| 10 | 6650 | `Reset` | `reset: fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT` | existing `cmd_reset` |
| 11 | 6656 | `ClearState` | `clear_state: fn(*mut c_void, *mut c_void)` | existing `cmd_clear_state` |
| 12 | 6661 | `DrawInstanced` | `draw_instanced: fn(*mut c_void, u32, u32, u32, u32)` | existing `cmd_draw_instanced` |
| 13 | 6669 | `DrawIndexedInstanced` | `draw_indexed_instanced: fn(*mut c_void, u32, u32, u32, i32, u32)` | existing `cmd_draw_indexed_instanced` |
| 14 | 6678 | `Dispatch` | `dispatch: fn(*mut c_void, u32, u32, u32)` | existing `cmd_dispatch` |
| 15 | 6685 | `CopyBufferRegion` | `copy_buffer_region: fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64)` | existing `cmd_copy_buffer_region` |
| 16 | 6694 | `CopyTextureRegion` | `copy_texture_region: fn(*mut c_void, *const D3D12_TEXTURE_COPY_LOCATION, u32, u32, u32, *const D3D12_TEXTURE_COPY_LOCATION, *const D3D12_BOX)` | existing `cmd_copy_texture_region` |
| 17 | 6704 | `CopyResource` | `copy_resource: fn(*mut c_void, *mut c_void, *mut c_void)` | existing `cmd_copy_resource` |
| 18 | 6710 | `CopyTiles` | `copy_tiles: fn(*mut c_void, *mut c_void, *const c_void, *const c_void, *mut c_void, u64, u32)` — exact C: `(ID3D12Resource*, const D3D12_TILED_RESOURCE_COORDINATE*, const D3D12_TILE_REGION_SIZE*, ID3D12Resource*, UINT64, D3D12_TILE_COPY_FLAGS)` | **new** `stub_copy_tiles` void no-op |
| 19 | 6720 | `ResolveSubresource` | `resolve_subresource: fn(*mut c_void, *mut c_void, u32, *mut c_void, u32, DXGI_FORMAT)` — exact C: `(ID3D12Resource*, UINT, ID3D12Resource*, UINT, DXGI_FORMAT)` | **new** `stub_resolve_subresource` void no-op |
| 20 | 6729 | `IASetPrimitiveTopology` | `ia_set_primitive_topology: fn(*mut c_void, D3D_PRIMITIVE_TOPOLOGY)` | existing `cmd_ia_set_primitive_topology` (moved from 18) |
| 21 | 6734 | `RSSetViewports` | `rs_set_viewports: fn(*mut c_void, u32, *const D3D12_VIEWPORT)` | existing `cmd_rs_set_viewports` (from 19) |
| 22 | 6740 | `RSSetScissorRects` | `rs_set_scissor_rects: fn(*mut c_void, u32, *const D3D12_RECT)` | existing `cmd_rs_set_scissor_rects` (from 20) |
| 23 | 6746 | `OMSetBlendFactor` | `om_set_blend_factor: fn(*mut c_void, *const [f32; 4])` | existing `cmd_om_set_blend_factor` (from 21) |
| 24 | 6751 | `OMSetStencilRef` | `om_set_stencil_ref: fn(*mut c_void, u32)` | existing `cmd_om_set_stencil_ref` (from 22) |
| 25 | 6756 | `SetPipelineState` | `set_pipeline_state: fn(*mut c_void, *mut c_void)` | existing `cmd_set_pipeline_state` (from 23) |
| 26 | 6761 | `ResourceBarrier` | `resource_barrier: fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)` | existing `cmd_resource_barrier` (from 24) |
| 27 | 6767 | `ExecuteBundle` | `execute_bundle: fn(*mut c_void, *mut c_void)` — exact C: `(ID3D12GraphicsCommandList*)` | **new** `stub_execute_bundle` void no-op |
| 28 | 6772 | `SetDescriptorHeaps` | `set_descriptor_heaps: fn(*mut c_void, u32, *const *mut c_void)` | existing `cmd_set_descriptor_heaps` (from 25) |
| 29 | 6778 | `SetComputeRootSignature` | `set_compute_root_signature: fn(*mut c_void, *mut c_void)` | existing `cmd_set_compute_root_signature` (from 26) |
| 30 | 6783 | `SetGraphicsRootSignature` | `set_graphics_root_signature: fn(*mut c_void, *mut c_void)` | existing `cmd_set_graphics_root_signature` (from 27) |
| 31 | 6788 | `SetComputeRootDescriptorTable` | `set_compute_root_descriptor_table: fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)` | existing `cmd_set_compute_root_descriptor_table` (from 28) |
| 32 | 6794 | `SetGraphicsRootDescriptorTable` | `set_graphics_root_descriptor_table: fn(*mut c_void, u32, D3D12_GPU_DESCRIPTOR_HANDLE)` | existing `cmd_set_graphics_root_descriptor_table` (from 29) |
| 33 | 6800 | `SetComputeRoot32BitConstant` | `set_compute_root_32bit_constant: fn(*mut c_void, u32, u32, u32)` | existing `cmd_set_compute_root_32bit_constant` (from 30) |
| 34 | 6807 | `SetGraphicsRoot32BitConstant` | `set_graphics_root_32bit_constant: fn(*mut c_void, u32, u32, u32)` | existing `cmd_set_graphics_root_32bit_constant` (from 31) |
| 35 | 6814 | `SetComputeRoot32BitConstants` | `set_compute_root_32bit_constants: fn(*mut c_void, u32, u32, *const c_void, u32)` | existing `cmd_set_compute_root_32bit_constants` (from 32) |
| 36 | 6822 | `SetGraphicsRoot32BitConstants` | `set_graphics_root_32bit_constants: fn(*mut c_void, u32, u32, *const c_void, u32)` | existing `cmd_set_graphics_root_32bit_constants` (from 33) |
| 37 | 6830 | `SetComputeRootConstantBufferView` | `set_compute_root_constant_buffer_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_compute_root_constant_buffer_view` (from 34) |
| 38 | 6836 | `SetGraphicsRootConstantBufferView` | `set_graphics_root_constant_buffer_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_graphics_root_constant_buffer_view` (from 35) |
| 39 | 6842 | `SetComputeRootShaderResourceView` | `set_compute_root_shader_resource_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_compute_root_shader_resource_view` (from 36) |
| 40 | 6848 | `SetGraphicsRootShaderResourceView` | `set_graphics_root_shader_resource_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_graphics_root_shader_resource_view` (from 37) |
| 41 | 6854 | `SetComputeRootUnorderedAccessView` | `set_compute_root_unordered_access_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_compute_root_unordered_access_view` (from 38) |
| 42 | 6860 | `SetGraphicsRootUnorderedAccessView` | `set_graphics_root_unordered_access_view: fn(*mut c_void, u32, D3D12_GPU_VIRTUAL_ADDRESS)` | existing `cmd_set_graphics_root_unordered_access_view` (from 39) |
| 43 | 6866 | `IASetIndexBuffer` | `ia_set_index_buffer: fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)` | existing `cmd_ia_set_index_buffer` (from 40) |
| 44 | 6871 | `IASetVertexBuffers` | `ia_set_vertex_buffers: fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)` | existing `cmd_ia_set_vertex_buffers` (from 41) |
| 45 | 6878 | `SOSetTargets` | `so_set_targets: fn(*mut c_void, u32, u32, *const c_void)` — exact C: `(UINT, UINT, const D3D12_STREAM_OUTPUT_BUFFER_VIEW*)` | **new** `stub_so_set_targets` void no-op |
| 46 | 6885 | `OMSetRenderTargets` | `om_set_render_targets: fn(*mut c_void, u32, *const D3D12_CPU_DESCRIPTOR_HANDLE, i32, *const D3D12_CPU_DESCRIPTOR_HANDLE)` (`BOOL` = `i32`) | existing `cmd_om_set_render_targets` (from 42) |
| 47 | 6893 | `ClearDepthStencilView` | `clear_depth_stencil_view: fn(*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const D3D12_RECT)` | existing `cmd_clear_depth_stencil_view` (from 43) |
| 48 | 6903 | `ClearRenderTargetView` | `clear_render_target_view: fn(*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE, *const [f32; 4], u32, *const D3D12_RECT)` | existing `cmd_clear_render_target_view` (from 44) |
| 49 | 6911 | `ClearUnorderedAccessViewUint` | `clear_unordered_access_view_uint: fn(*mut c_void, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, *mut c_void, *const [u32; 4], u32, *const D3D12_RECT)` | **new** `stub_clear_unordered_access_view_uint` void no-op |
| 50 | 6921 | `ClearUnorderedAccessViewFloat` | `clear_unordered_access_view_float: fn(*mut c_void, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, *mut c_void, *const [f32; 4], u32, *const D3D12_RECT)` | **new** `stub_clear_unordered_access_view_float` void no-op |
| 51 | 6931 | `DiscardResource` | `discard_resource: fn(*mut c_void, *mut c_void, *const c_void)` — exact C: `(ID3D12Resource*, const D3D12_DISCARD_REGION*)` | **new** `stub_discard_resource` void no-op |
| 52 | 6937 | `BeginQuery` | `begin_query: fn(*mut c_void, *mut c_void, u32, u32)` — exact C: `(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)` | **new** `stub_begin_query` void no-op |
| 53 | 6944 | `EndQuery` | `end_query: fn(*mut c_void, *mut c_void, u32, u32)` — exact C: `(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT)` | **new** `stub_end_query` void no-op |
| 54 | 6951 | `ResolveQueryData` | `resolve_query_data: fn(*mut c_void, *mut c_void, u32, u32, u32, *mut c_void, u64)` — exact C: `(ID3D12QueryHeap*, D3D12_QUERY_TYPE, UINT, UINT, ID3D12Resource*, UINT64)` | **new** `stub_resolve_query_data` void no-op |
| 55 | 6961 | `SetPredication` | `set_predication: fn(*mut c_void, *mut c_void, u64, u32)` — exact C: `(ID3D12Resource*, UINT64, D3D12_PREDICATION_OP)` | **new** `stub_set_predication` void no-op |
| 56 | 6968 | `SetMarker` | `set_marker: fn(*mut c_void, u32, *const c_void, u32)` — exact C: `(UINT, const void*, UINT)` | **new** `stub_set_marker` void no-op |
| 57 | 6975 | `BeginEvent` | `begin_event: fn(*mut c_void, u32, *const c_void, u32)` — exact C: `(UINT, const void*, UINT)` | **new** `stub_begin_event` void no-op |
| 58 | 6982 | `EndEvent` | `end_event: fn(*mut c_void)` | **new** `stub_end_event` void no-op |
| 59 | 6986 | `ExecuteIndirect` | `execute_indirect: fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64)` — exact C: `(ID3D12CommandSignature*, UINT, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64)` | **new** `stub_execute_indirect` void no-op |

### 2.3 Relocation summary for existing fields

Slots 0..17 are unchanged. The following 27 existing named fields move (same names, signatures, function bodies, and behavior; only struct position changes). `static CMDLIST_VTBL` continues to use named-field initialization so the compiler enforces one function per field.

`18->20 ia_set_primitive_topology`, `19->21 rs_set_viewports`, `20->22 rs_set_scissor_rects`, `21->23 om_set_blend_factor`, `22->24 om_set_stencil_ref`, `23->25 set_pipeline_state`, `24->26 resource_barrier`, `25->28 set_descriptor_heaps`, `26->29 set_compute_root_signature`, `27->30 set_graphics_root_signature`, `28->31 set_compute_root_descriptor_table`, `29->32 set_graphics_root_descriptor_table`, `30->33 set_compute_root_32bit_constant`, `31->34 set_graphics_root_32bit_constant`, `32->35 set_compute_root_32bit_constants`, `33->36 set_graphics_root_32bit_constants`, `34->37 set_compute_root_constant_buffer_view`, `35->38 set_graphics_root_constant_buffer_view`, `36->39 set_compute_root_shader_resource_view`, `37->40 set_graphics_root_shader_resource_view`, `38->41 set_compute_root_unordered_access_view`, `39->42 set_graphics_root_unordered_access_view`, `40->43 ia_set_index_buffer`, `41->44 ia_set_vertex_buffers`, `42->46 om_set_render_targets`, `43->47 clear_depth_stencil_view`, `44->48 clear_render_target_view`.

All 42 existing named fields keep their exact names and signatures. Existing call sites found by search:
- `nyxia-app/src/runtime.rs` computes offsets with `offset_of!(ID3D12GraphicsCommandListVtbl, <field>)` at lines 1504, 1601, 1609, 1622, 1635, 1648, 1687, 1762, 1785; regenerated offsets update automatically with no app edit.
- `nyxia-d3d12/tests/{mock_bridge_tests.rs,vk_bridge_e2e.rs}` and `nyxia-app/src/bench.rs` call vtable fields by name (`resource_barrier`, `copy_buffer_region`, `set_pipeline_state`, `set_compute_root_signature`, `dispatch`, `copy_texture_region`, `rs_set_viewports`, `rs_set_scissor_rects`, `om_set_render_targets`, `clear_render_target_view`, `clear_depth_stencil_view`, `ia_set_primitive_topology`, `ia_set_vertex_buffers`, `set_descriptor_heaps`, `set_graphics_root_signature`, `set_graphics_root_descriptor_table`, `set_graphics_root_32bit_constants`, `set_compute_root_32bit_constants`, `set_compute_root_shader_resource_view`, `set_compute_root_unordered_access_view`, `close`, `reset`, etc.). Field-name preservation keeps them source-compatible; raw-slot invocation through those field pointers reaches the same handlers with unchanged behavior.

### 2.4 Scope decision: stop at end of public `ID3D12GraphicsCommandList`

- Include the complete public base chain (IUnknown 0..2, ID3D12Object 3..6, ID3D12DeviceChild 7, ID3D12CommandList 8) and all 51 `ID3D12GraphicsCommandList` methods 9..59. Do **not** add `ID3D12GraphicsCommandList1..8` derived methods: those interfaces have separate IIDs that `CommandListState::IIDS` does not advertise, the issue targets the public `ID3D12GraphicsCommandList` prefix, and inventing derived-interface support is unrelated to the stale-prefix bug.
- `CommandListState::IIDS` stays `[IID_ID3D12OBJECT, IID_ID3D12DEVICE_CHILD, IID_ID3D12COMMAND_LIST, IID_ID3D12GRAPHICS_COMMAND_LIST]`; `IID_IUNKNOWN` remains handled specially by `ComObject::query_interface`. No new IID constants are added (which would require editing `com.rs`).
- Xbox console command-list / DMA command-list extension IIDs and Xbox extension method names are out of scope; they are not claimed, not added to `IIDS`, and any unknown guest QI is already traced by the existing `com.rs` QueryInterface trace. No `docs.xbox.com` method-name table is needed for this slice because discovery slots are deliberately unnamed.

---

## 3. Bounded discovery tail (slots 60..=123)

### 3.1 Public layout and constants in `cmdlist.rs`

- `pub const XBOX_CMDLIST_EXT_BASE_SLOT: u32 = 60;` — immediately follows public slot 59.
- `pub const XBOX_CMDLIST_EXT_SLOT_COUNT: usize = 64;` — mirrors `xbox_device.rs`'s 64-slot bounded region; 64 fits one `AtomicU64` first-hit mask and covers the known public X-method surface plus headroom.
- `pub type XboxGraphicsCommandListExtensionFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;` — shared Win64 ABI shape; only raw register values are observed, never dereferenced.
- Trailing field in `ID3D12GraphicsCommandListVtbl`:
  `pub xbox_discovery: [XboxGraphicsCommandListExtensionFn; XBOX_CMDLIST_EXT_SLOT_COUNT]`
  at byte offset `60 * 8 = 480`, discovery size `64 * 8 = 512`, total struct size `124 * 8 = 992`.
- **Composition choice (no `com.rs` edit):** use a direct `[fn; 64]` array field inside the existing `#[repr(C)]` `ID3D12GraphicsCommandListVtbl` rather than introducing a second nested struct. `ID3D12GraphicsCommandListVtbl` is already the `ComVtable` type registered in `com.rs`; an array of `extern "win64"` function pointers keeps the struct composed exclusively of 8-byte function-pointer slots and satisfies `ComVtable`'s layout invariants (`#[repr(C)]`, `align_of == 8`, non-zero size multiple of `usize`) without needing a new `impl_com_vtable!` entry. (`com.rs` and `xbox_device.rs` are untouched.)
- Static `CMDLIST_VTBL` initializes `xbox_discovery` from a private `const fn xbox_discovery_slots()` returning the 64 distinct stub pointers (or an equivalent inline array), all non-null and pairwise distinct.
- All 64 discovery slots are nyxia-owned fail-safe slots indexed `60..=123`. No slot is attributed to a real Xbox method; trace labels use `ID3D12GraphicsCommandList.ext_slot[<slot>]` and never a guessed method name or `X`-interface name.

### 3.2 Discovery stubs

A private macro in `cmdlist.rs` generates 64 distinct functions `xbox_ext_slot_00`..`xbox_ext_slot_63`:

```rust
unsafe extern "win64" fn $name(this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) -> i32 {
    trace_xbox_cmdlist_ext_slot(XBOX_CMDLIST_EXT_BASE_SLOT + $index, this, arg1, arg2, arg3);
    E_NOTIMPL
}
```

- Each stub ignores/dereferences nothing: it passes only raw register values to the tracer, then returns `E_NOTIMPL` (`0x80004001`) as `i32`. No panics, no locking, no allocation on the disabled path.
- Distinct function addresses let a first live hit identify the exact invoked slot without knowing the method signature.
- Discovery calls are not wired to recording state; they never call `ID3D12GraphicsCommandList::from_raw` and never touch `CommandListState`.

### 3.3 Private trace implementation in `cmdlist.rs`

`trace.rs` public helpers inspected: `d3d12_trace_enabled()` (OnceLock env gate), `format_hr(HRESULT) -> String`, `format_iid`, `format_guid`, `guid_from_bytes`/`guid_to_bytes`, etc. `trace::trace_xbox_ext_slot` is public but hardcodes device base slot 80/count 64 and the `ID3D12DeviceX.ext_slot` label, and `trace::trace_device_slot` caps to public device slots 0..79; neither can be used for command-list slots 60..123 without editing `trace.rs` (forbidden). Therefore `cmdlist.rs` implements its own private emitter and reuses the public gate and HRESULT formatter:

- `pub fn format_xbox_cmdlist_ext_slot_trace(slot: u32, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) -> Option<String>` — pure, documented formatter (no env read, no atomics, no stderr, no pointer dereference). Returns `None` if `slot.checked_sub(XBOX_CMDLIST_EXT_BASE_SLOT)` is `None` or `index as usize >= XBOX_CMDLIST_EXT_SLOT_COUNT`; otherwise `Some` line:
  `[nyxia-d3d12] ID3D12GraphicsCommandList.ext_slot[<slot>] (this=<ptr>, a1=0x<hex>, a2=0x<hex>, a3=0x<hex>) -> hr=0x80004001 (E_NOTIMPL)` using `{this:p}`, `{arg1:#x}`, and `crate::trace::format_hr(E_NOTIMPL)`.
  Public so the new integration test can assert boundedness and pure formatting; no real method name is emitted.
- Private `fn claim_xbox_cmdlist_ext_slot_once(mask: &AtomicU64, slot: u32) -> bool` — bounds-checks `slot` before shifting (`checked_sub`, `< COUNT`, `< u64::BITS`), then `let bit = 1u64 << index; mask.fetch_or(bit, Ordering::Relaxed) & bit == 0`. One bit per slot, at most 64 lines per process. Out-of-range slots return `false` without shifting.
- Private `fn trace_xbox_cmdlist_ext_slot_with(slot, this, arg1, arg2, arg3, enabled: bool, mask: &AtomicU64) -> Option<String>` — if `!enabled` returns `None` before any atomic/formatting; otherwise if `claim...` returns `false` returns `None`; otherwise returns `format_xbox_cmdlist_ext_slot_trace(...)`. This dependency-injected form lets unit tests prove disabled-path zero-atomic/formatting behavior with a local mask and no environment mutation.
- Private `fn trace_xbox_cmdlist_ext_slot(...)` — has `static HIT_MASK: AtomicU64 = AtomicU64::new(0);`, calls `trace_xbox_cmdlist_ext_slot_with(..., crate::trace::d3d12_trace_enabled(), &HIT_MASK)`, and `eprintln!("{line}")` only when `Some`. Fast path when `NYXIA_TRACE_D3D12` is unset: one cached bool check, no formatting/atomic/stderr.

`NYXIA_TRACE_D3D12` itself is not modified or parsed in tests; the existing `OnceLock<bool>` gate is read-only.

---

## 4. ABI safety, concurrency, lifecycle, and regression invariants

### 4.1 ABI safety invariants

1. `#[repr(C)]` field sequence equals the 60-row public table in section 2; `IUnknownVtbl` is the first field at offset 0; every public method slot offset is `slot * 8`; `xbox_discovery` offset is 480; `size_of == 992`; `align_of == 8`.
2. No aggregate/struct returns exist in the public prefix; returns are `HRESULT` (`i32`), `u32` (`AddRef`/`Release`), `D3D12_COMMAND_LIST_TYPE` (`u32`), or `void`. Therefore no hidden-sret convention ambiguity arises in this vtable.
3. New public stubs use exact `d3d12.h` parameter order and Win64 register widths (`*mut c_void`/`*const c_void` for unmodeled pointer types, `u32`/`u64` for integral/enum types, 8-byte `#[repr(C)]` descriptor handles by value). All arguments are unused (`_`-prefixed or ignored), never read or written; all return `()`.
4. Existing stub semantics are preserved exactly: slots 3..6 return `E_NOTIMPL`/`S_OK` as today; slot 7 (`GetDevice`) writes null to non-null `ppv` then returns `E_NOTIMPL`.
5. No `extern "win64"` function may unwind/panic: new stubs have no `unwrap`/indexing/slice construction; discovery stubs only shift-after-bounds-check, copy raw integers/pointers, and format only under enabled trace; existing handlers are unchanged.

### 4.2 Lock poisoning, refcount, and lifecycle

- `CommandListState`/`Recording` mutex usage, `Drop` draining segments, `collect_closed_segments`, `new_command_list`, and all existing handler lock blocks are **not modified**. Existing handlers already use `.lock().unwrap_or_else(|p| p.into_inner())`; no new lock is introduced by this slice.
- `ComImpl for CommandListState` (`IIDS`) is unchanged. `ComObject` QueryInterface/AddRef/Release, `ComPtr`, the 124-slot `wrap_vtbl_with` path (which wraps every non-zero slot for `size_of::<V>() / 8 = 124`), and `Drop` are unchanged.
- Existing test call compatibility: every current field name remains; tests and `nyxia-app` built-in homebrew use `offset_of!`/field names, so no existing test edits are needed and all existing recording/submit/mock bridge tests must remain green without modification.
- `queue.rs` is untouched; `ExecuteCommandLists` still obtains closed segment IDs through `collect_closed_segments()` and does not depend on numeric vtable offsets. No behavior change to command submission, render pass scoping, root-state replay, or resource copies.

### 4.3 Failure / refusal-mode table

| Condition / edge case | Guarantee |
|---|---|
| Guest calls a previously omitted public slot (18, 19, 27, 45, 49..59) with valid or hostile/null pointer args | Silent `void` no-op stub with exact slot/signature; arguments not dereferenced; no state change; no panic |
| Guest calls any public slot 0..59 by raw offset | Lands on the canonical `ID3D12GraphicsCommandList` / base-chain function listed in section 2 (no compressed shift) |
| Null/closed command list passed to existing handlers | Existing behavior unchanged (`GetType` -> 0; `Close`/`Reset` -> `E_INVALIDARG`; void handlers return; `GetDevice` nulls non-null `ppv`) |
| `GetPrivateData` on command list | Existing `E_NOTIMPL`; no dereference of null guid/data |
| `GetDevice` with null `ppv` | Existing handling: no write, returns `E_NOTIMPL`; with non-null `ppv` writes null then `E_NOTIMPL` |
| Discovery slot 60..123 first call with trace disabled | Returns `E_NOTIMPL`; no dereference; no formatting, atomic RMW, or stderr |
| Discovery slot 60..123 first call with trace enabled | Emits exactly one `ext_slot[slot]` line with raw pointer/arg hex and `format_hr(E_NOTIMPL)`; returns `E_NOTIMPL` |
| Repeated discovery call (enabled or disabled) | Always returns `E_NOTIMPL`; no second trace line (per-slot bit already set); at most 64 lines per process total |
| Out-of-range slot passed to formatter/claim helper | Returns `None`/`false` before shift; no panic or mask corruption |
| Trace formatting with non-dereferenceable sentinel `this`/args | Prints pointer/integer values only; never dereferences; safe |
| Mutex poisoned in existing recording state | Existing `unwrap_or_else(|p| p.into_inner())` paths unchanged; new stubs never touch state/mutex |
| Guest calls slot >= 124 | Residual unguarded out-of-bounds vtable read (inherent COM limit); documented; discovery region is oversized for known surface and first hit in 60..123 will be traced; out-of-range would be caught by existing VEH diagnostics and handled in a later slice from evidence |
| Parallel PR #128 / queue owner edits | Worktree files touched are only `cmdlist.rs`, new `tests/cmdlist_vtable_tests.rs`, and this plan; no overlap with `device.rs`/`exports.rs`/`trace.rs`/`types.rs`/`lib.rs`/`resource.rs`/`queue.rs`/`nyxia-app`/`nyxia-hle` |

---

## 5. Synthetic test plan (`crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs`)

Clean-room, deterministic, cross-platform, no GPU/network/title data; uses `MockHost`, `DescriptorRegistry`, `BufferAddressRegistry`, and `new_command_list` (or device-created lists). No existing test files are edited. Tests avoid mutating process environment (the `NYXIA_TRACE_D3D12` gate is `OnceLock`-cached in `trace.rs`), so first-hit gating is tested through pure helpers/local masks rather than env toggling.

### 5.1 Layout & raw slot dispatch tests

1. `vtable_layout_matches_public_graphics_command_list_prefix`
   - Assert `size_of::<ID3D12GraphicsCommandListVtbl>() == 992`, `align_of == 8`, `offset_of!(..., xbox_discovery) == 480`, `XBOX_CMDLIST_EXT_BASE_SLOT == 60`, `XBOX_CMDLIST_EXT_SLOT_COUNT == 64`.
   - Assert `offset_of!(..., unknown) == 0` and IUnknown nested offsets 0/8/16 (or `unknown.query_interface`/`add_ref`/`release`), then assert offsets for all 57 named public fields via a macro/table against explicit slot numbers from section 2 (`3 get_private_data` .. `59 execute_indirect`), including spot checks: new stubs 18 `copy_tiles`, 19 `resolve_subresource`, 27 `execute_bundle`, 45 `so_set_targets`, 49/50 `clear_unordered_access_view_uint/float`, 51..59; relocated 20 `ia_set_primitive_topology`, 26 `resource_barrier`, 28 `set_descriptor_heaps`, 46 `om_set_render_targets`, 48 `clear_render_target_view`.
   - Create a direct list via `new_command_list(Arc::new(MockHost::new()), Arc::new(DescriptorRegistry::new()), Arc::new(BufferAddressRegistry::default()), D3D12_COMMAND_LIST_TYPE_DIRECT, null)`; take `let vtbl = *(cl.as_void_ptr() as *const *const usize);`. Assert all 124 raw slot pointers are non-zero; for every public field assert `*vtbl.add(slot) == dvt.<field> as usize` (proves static initializer field-to-slot mapping, not just struct offset); for every discovery slot assert raw pointer equals `dvt.xbox_discovery[i] as usize`.
   - Assert the 64 discovery pointers are pairwise distinct and disjoint from the 60 public pointers.
2. `get_type_returns_recorded_command_list_type`
   - For each `D3D12_COMMAND_LIST_TYPE_DIRECT`, `_BUNDLE` (via literal 1 if not imported), `_COMPUTE`, `_COPY`, create list and assert raw slot 8 / field `get_type` returns that type as `u32`; assert `get_type(std::ptr::null_mut()) == 0`.
3. `base_object_and_device_child_slots_have_expected_safe_results`
   - Check `stub_get_private_data` slot 3 returns `E_NOTIMPL` with null args; `get_device` slot 7 with `ppv` initialized sentinel writes null and returns `E_NOTIMPL`, with null `ppv` returns `E_NOTIMPL` without crash; slots 4..6 return `S_OK` with null args (matching current behavior).
4. `new_public_void_stubs_do_not_dereference_arguments`
   - For each of the 15 new public slots (18, 19, 27, 45, 49..59), call the slot both by the struct field with its exact declared signature and through a raw slot pointer cast to a typed `unsafe extern "win64" fn(...)` alias matching that method's exact public signature (no mismatched-arity transmute; each distinct signature group gets its own alias), with `this = 0xDEAD_BEEFusize as *mut c_void` and pointer/integer arguments set to sentinel values (e.g. `0xFFFF_FFFFusize as *const c_void`, `usize::MAX` truncated to the declared `u32`/`u64` width, null), and again with all-null/zero arguments. The call must return without crashing and produce no state change observable on a valid list (e.g. `get_type` unchanged, `close` still `S_OK`). Because stubs return `()`, absence of fault/panic is the contract; this proves no unverified pointer dereference and no panics across `extern "win64"`, and every new field signature compiles.
5. `representative_existing_handlers_on_null_and_minimal_args`
   - Use a valid direct list from `new_command_list`; call representative existing handlers by field name and raw slots:
     - `close(null)` -> `E_INVALIDARG`; `reset(null, null, null)` -> `E_INVALIDARG`; `close(list)` -> `S_OK`; second `close(list)` -> `E_INVALIDARG`; `reset(list, null, null)` -> `S_OK` (existing `_allocator` is ignored); `close(list)` -> `S_OK`.
     - Void handlers with null `this` + null/zero args return safely: `clear_state`, `draw_instanced`, `draw_indexed_instanced`, `dispatch`, `copy_buffer_region`, `copy_texture_region`, `copy_resource`, `ia_set_primitive_topology`, `rs_set_viewports`, `rs_set_scissor_rects`, `om_set_blend_factor`, `om_set_stencil_ref`, `set_pipeline_state`, `resource_barrier`, `set_descriptor_heaps`, all root-signature/table/constant/view setters, `ia_set_index_buffer`, `ia_set_vertex_buffers`, `om_set_render_targets`, `clear_depth_stencil_view`, `clear_render_target_view`.
     - With the valid list and null/zero args: `rs_set_viewports(ptr, 0, null)`, `rs_set_scissor_rects(ptr, 0, null)`, `resource_barrier(ptr, 0, null)`, `set_descriptor_heaps(ptr, 0, null)`, `set_pipeline_state(ptr, null)`, `clear_render_target_view(ptr, default handle, null, 0, null)`, `om_set_render_targets(ptr, 0, null, 0, null)` return safely.
   - Existing `mock_bridge_tests.rs` / `vk_bridge_e2e.rs` remain the full behavioral regression oracle for recording, copies, draws/dispatch, barriers, render passes, and queue submission.

### 5.2 QueryInterface tests

6. `query_interface_supports_command_list_iids_and_rejects_unknown`
   - Create a `ComPtr<ID3D12GraphicsCommandList>` via `new_command_list`; assert initial refcount 1.
   - For each IID in `[IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12COMMAND_LIST, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_IUNKNOWN]`: call `unknown.query_interface(this, &iid, &mut out)` -> `S_OK`, `out == this`, refcount increments by 1; release `out` -> refcount returns to previous.
   - Unknown GUID (`GUID::new(0x1111_2222, ...)` and all-`0xFF` bytes) -> `E_NOINTERFACE`, output pointer zeroed/null, refcount unchanged.
   - Null `ppv` -> `E_POINTER`, refcount unchanged.

### 5.3 Discovery tail and trace tests

7. `xbox_discovery_region_is_safe_bounded_e_notimpl`
   - Assert constants 60/64, discovery array size is `64 * 8 = 512`, `offset_of!(xbox_discovery) == 480`.
   - Fetch raw vtable pointer and iterate `i in 0..64`, `slot = 60 + i`: non-null; raw pointer equals `dvt.xbox_discovery[i] as usize`; pairwise distinct; disjoint from all 60 public pointers; call as `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32` with sentinel `this = 0xDEAD_BEEFusize as *mut c_void`, `arg1 = usize::MAX`, `arg2 = usize::MAX - 1`, `arg3 = 0x7FFF_FFFF_FFFF_FFFF` -> `E_NOTIMPL`; call with null/zero args -> `E_NOTIMPL`; call slot 60 repeatedly -> `E_NOTIMPL` each time (first-hit trace state never changes stub return).
8. `xbox_discovery_trace_formatter_is_bounded_and_pure`
   - Call public `format_xbox_cmdlist_ext_slot_trace` for slots 59, 124, `u32::MAX` -> `None` (bounded, no shift panic); for slots 60 and 123 -> `Some` string containing `ID3D12GraphicsCommandList.ext_slot[60]` / `[123]`, raw `this`/argument hex fields, and `format_hr(E_NOTIMPL)` (`0x80004001 (E_NOTIMPL)`); sentinel pointer value is formatted without dereference; repeated calls produce identical strings; test does not read or mutate `NYXIA_TRACE_D3D12`.
   - First-hit / disabled-gating logic is covered without cross-test env races by unit tests inside `cmdlist.rs` (`#[cfg(test)] mod tests`, private helper accessible there): local `AtomicU64` mask with `trace_xbox_cmdlist_ext_slot_with(..., enabled=false, &mask)` -> returns `None` and `mask.load(...) == 0` (proves no formatting/atomic on disabled path); `...enabled=true` -> first call `Some`, second call `None`, mask bit set; independent slots get independent first-hit; out-of-range slots return `None`/`false` without changing mask or shifting out of range; formatter output pure for slots 60..=123 and out-of-range `None`.

### 5.4 Regression expectations

- All existing `nyxia-d3d12` tests (`mock_bridge_tests`, `xbox_device_tests`, `vk_bridge_e2e`, `dxgi_tests`, `dxbc_tests`, `dxil_tests`), `nyxia-hle` tests, and `nyxia-app` tests pass unchanged.
- `nyxia-app` homebrew mock test and `cargo build -p nyxia-app --locked` pass; built-in homebrew offsets automatically follow `offset_of!` field positions.
- No existing test file, `trace.rs`, `types.rs`, `lib.rs`, `device.rs`, `queue.rs`, `resource.rs`, `heap.rs`, `xbox_device.rs`, `exports.rs`, or `com.rs` is modified.

---

## 6. Exact file-touch matrix

### Created

| File | Contents |
|---|---|
| `designs/m8k-cmdlist-vtable-plan.md` | This plan (planner-written; author leaves as-is). |
| `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs` | New clean-room synthetic integration tests from section 5: slot offsets, 124 non-null/distinct pointers, QI IIDs, `GetType`, base-stub behavior, 15 new void stubs no-deref, discovery 60..123 stubs, formatter bounds/purity, representative existing-handler null/minimal calls. |

### Modified

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/cmdlist.rs` | Expand `ID3D12GraphicsCommandListVtbl` from compressed 45 slots to canonical 60 public slots (42 existing named fields relocated per section 2, 15 missing public methods with exact signatures and silent void no-op stubs) + `xbox_discovery: [XboxGraphicsCommandListExtensionFn; 64]` (slots 60..=123, offset 480, total 992 bytes); add documented public `XBOX_CMDLIST_EXT_BASE_SLOT`/`XBOX_CMDLIST_EXT_SLOT_COUNT`/`XboxGraphicsCommandListExtensionFn` and public pure `format_xbox_cmdlist_ext_slot_trace`; add private 64-stub macro, private bounded first-hit trace emitter using `crate::trace::d3d12_trace_enabled` + `format_hr`, private testable gating helper, and `#[cfg(test)] mod tests` for pure formatter/first-hit/disabled-path unit coverage; update field/vtable doc comments (slots, provenance, discovery non-claim). Existing handlers, `CommandListState`, `IIDS`, `Drop`, `new_command_list`, and static vtable handler assignments keep behavior/names. |

### Explicitly untouched

| Path | Why untouched |
|---|---|
| `crates/nyxia-d3d12/src/com.rs` | Already implements `ComVtable` for `ID3D12GraphicsCommandListVtbl`, defines all needed IIDs, and has QI/refcount logic; PR #128 lane / non-overlap. |
| `crates/nyxia-d3d12/src/trace.rs` | Owned by PR #128/lane; not needed because `trace_xbox_ext_slot` is device-bound and public gate/formatter are reusable from `cmdlist.rs`. |
| `crates/nyxia-d3d12/src/{types.rs,lib.rs,device.rs,exports.rs,resource.rs,heap.rs,xbox_device.rs,root_sig.rs,pipeline.rs,queue.rs,allocator.rs,blob.rs,dxgi.rs,fence.rs,shader.rs,dxbc.rs,dxil.rs,device_registry.rs,device_stubs.rs}` | Out of scope; parallel PR #128 edits `types.rs/lib.rs/device.rs/exports.rs/resource.rs/trace.rs`, parallel slice owns `queue.rs`. `types.rs` is not extended for tiled/query/discard types; opaque register-width stub params avoid touching it. `queue.rs` submission path unchanged. |
| `crates/nyxia-d3d12/tests/{mock_bridge_tests.rs,xbox_device_tests.rs,vk_bridge_e2e.rs,dxgi_tests.rs,dxbc_tests.rs,dxil_tests.rs}` and `tests/fixtures/**` | Existing regression tests must remain unchanged and green. |
| `crates/nyxia-d3d12/Cargo.toml` and `Cargo.toml`/`Cargo.lock` | No new dependencies/features/workspace changes. |
| `crates/nyxia-app/**`, `crates/nyxia-hle/**` | Homebrew emitter already uses `offset_of!`; PR #128 lane touches app/HLE; no app/HLE edits. |
| `THIRD_PARTY.md`, `README.md`, `AGENTS.md`, `docs/**`, `.github/**`, `tools/**`, other `designs/**` | No doc/CI/tool/prior-plan changes; only this plan is committed. |

---

## 7. Verification gates and PR expectations

### 7.1 Local gates (author, under workstation `cpu-heavy.lock`, released in `finally`)

Run from the repo root on branch `feat/130-m8k-cmdlist-vtable`:

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build -p nyxia-app --locked
python tools/privacy_scan.py .
```

(Host shell is private to the local workstation; the plan intentionally does not record machine paths. If the shell requires PowerShell syntax for the rustdoc env, set `$env:RUSTDOCFLAGS = "-D warnings"` before `cargo doc`.)

Expected: all exit 0; rustdoc has no warnings (all new public items documented, no broken intra-doc links); `cargo test --workspace --locked` passes new `cmdlist_vtable_tests` plus existing suites unchanged (do not pin test counts in docs/README/AGENTS—record live counts only in PR body); `cargo build -p nyxia-app --locked` succeeds (homebrew `offset_of!` regenerates); `python tools/privacy_scan.py .` prints `0 hit(s)`.

### 7.2 Live probe policy

No live GPU probe is required for this slice. If the author chooses an optional regression probe to confirm zero regression, acquire `heavy.lock` in addition to `cpu-heavy.lock` (one GPU process at a time), keep any trace logs outside the repository, and report only a privacy-safe summary (no raw logs, addresses, title/archive names, or machine paths). `NYXIA_TRACE_D3D12=1` discovery trace lines, if observed, identify only `ID3D12GraphicsCommandList.ext_slot[<slot>]` indices 60..123 and return `E_NOTIMPL`; no Xbox method name is claimed.

### 7.3 Pull request expectations

- Open the PR with `Closes #130` and a privacy-safe body.
- Include `Demo:`, `Reuses:`, and `Removes:` evidence lines, e.g.:
  - `Demo:` local synthetic test/build evidence from `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs` and workspace gates (live test count in PR body only).
  - `Reuses:` existing `com.rs` `ComObject`/`IUnknownVtbl`/`ComVtable`, `trace.rs` `d3d12_trace_enabled`/`format_hr`, and existing handlers/`MockHost` tests.
  - `Removes:` the compressed 45-slot command-list vtable misalignment (no dependencies added, no public field names removed; compressed slot layout replaced in place).
- State plan committed at `designs/m8k-cmdlist-vtable-plan.md`; mention the clean-room header provenance (`Windows SDK 10.0.26100.0 um/d3d12.h`) and that discovery slots 60..123 are nyxia-owned unnamed slots (not a Microsoft/Xbox ABI claim).
- Do not include raw probe logs, machine paths, session IDs, title/archive names, or pinned test counts in docs. No edits to existing tests or non-lane files; `python tools/privacy_scan.py .` must report `0 hit(s)`.

---

## 8. Formal-soundness checklist

- [ ] Public slot table re-counted against public `um/d3d12.h` `ID3D12GraphicsCommandListVtbl` lines 6593-6997: exactly 60 slots 0..59, base chain (`IUnknownVtbl` 1861-1905, `ID3D12Object` 3..6, `ID3D12DeviceChild` 7, `ID3D12CommandList` 8) plus 51 `ID3D12GraphicsCommandList` methods 9..59, ending at `ExecuteIndirect` slot 59; no missing/duplicated/out-of-order public method.
- [ ] `#[repr(C)]` field order equals section 2; static `CMDLIST_VTBL` names bind every one of the 60 public fields and `xbox_discovery` (compiler-enforced); `size_of == 992`, `align_of == 8`, `offset_of!(xbox_discovery) == 480`; all 60 public offsets verified by test.
- [ ] All 42 existing named fields retain names/signatures/handler bodies; 27 relocated fields tested at canonical slots (not compressed slots); existing `mock_bridge`/`vk_bridge_e2e`/`app` behavior unchanged.
- [ ] All 15 omitted public methods are present at exact public slots with exact `d3d12.h` signatures/register widths; all are `void` no-op stubs; none dereferences `this` or any argument; none can panic; no output writes.
- [ ] Existing base stubs preserve behavior (`GetPrivateData -> E_NOTIMPL`; `SetPrivateData*`/`SetName -> S_OK`; `GetDevice` zeroes non-null `ppv` then returns `E_NOTIMPL`); `GetType` returns stored `D3D12_COMMAND_LIST_TYPE` or 0 for null.
- [ ] `CommandListState::IIDS` unchanged and supports QI for `IID_ID3D12GRAPHICS_COMMAND_LIST`, `IID_ID3D12COMMAND_LIST`, `IID_ID3D12DEVICE_CHILD`, `IID_ID3D12OBJECT`, plus special `IID_IUNKNOWN`; unknown GUIDs return `E_NOINTERFACE` with output nulled; null `ppv` returns `E_POINTER`; refcounts balanced.
- [ ] Discovery region base 60/count 64/offset 480/size 512; 64 distinct non-null `extern "win64"` function pointers pairwise distinct and disjoint from all public pointers; each returns `E_NOTIMPL` with sentinel and null args and never dereferences; no claimed Xbox method names/IIDs.
- [ ] Trace gate (`d3d12_trace_enabled`) checked before formatting/atomics; disabled path zero atomic/formatting; enabled first-hit per slot via one `AtomicU64` bitmask; bounds checked before `1u64 << index`; formatter returns `None` out of range and emits only raw pointer/arg hex; at most 64 lines per process.
- [ ] No lock poisoning regression: no new locks; existing handlers untouched; new stubs/lifecycle paths cannot panic across `extern "win64"`; `Drop`/`collect_closed_segments`/`new_command_list`/`ComPtr`/`wrap_vtbl_with` behavior unchanged (124 slots wrapped lazily when wrapper active, bounded).
- [ ] `queue.rs`, `device.rs`, `exports.rs`, `trace.rs`, `types.rs`, `lib.rs`, `resource.rs`, `heap.rs`, `xbox_device.rs`, `com.rs`, existing tests, and `nyxia-app`/`nyxia-hle` are untouched; no lane overlap with PR #128 or the queue slice.
- [ ] All new public constants/type alias/formatter/field docs present with no broken rustdoc links; no unused code/variables/imports; `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo check --workspace --all-targets --locked`, `cargo test --workspace --locked`, `cargo build -p nyxia-app --locked`, and `python tools/privacy_scan.py .` (0 hits) pass.
- [ ] Clean-room/privacy audit: no machine paths, session IDs, title/archive names, raw logs, or third-party emulator/runtime citations in plan, code, tests, or PR; discovery layout explicitly nyxia-owned and not attributed to Microsoft/Xbox ABI.
