# Design Plan: Public D3D12 Residency, `ResourceDesc1` Creation, `ClearUAV`, and `ResolveSubresource`

- **Issue:** #192 (`feat(d3d12): implement public D3D12 residency, ResourceDesc1 creation, ClearUAV, and ResolveSubresource`)
- **Base:** `main`
- **Scope:** Clean-room implementation from public Windows SDK 10.0.26100.0 `um/d3d12.h`, existing `nyxia-d3d12` helpers, and the pinned Gantry `gantry-host-api` `HostGpu` trait (`rev = d5e25580b0890fc720be26cd176360cddfbd6ab0`).
- **Out of scope / strict file isolation:** Do not modify `dxil.rs`, `dxgi.rs`, `queue.rs`, `lib.rs`, `resource.rs`, `heap.rs`, `trace.rs`, `com.rs`, `tests/vk_bridge_e2e.rs`, or `tests/dxil_*`.

---

## 1. Summary of Audit Findings

### 1.1 Existing Reusable Types & Helpers
- `crates/nyxia-d3d12/src/types.rs` already defines:
  - `D3D12_MIP_REGION` (12 bytes, align 4).
  - `D3D12_RESOURCE_DESC1` (64 bytes, align 8, `sampler_feedback_mip_region` at offset 52..64) with `D3D12_RESOURCE_DESC1::prefix() -> D3D12_RESOURCE_DESC`.
  - `D3D12_BARRIER_LAYOUT` (`UNDEFINED`, `COMMON`/`PRESENT`..=`VIDEO_QUEUE_COMMON`) and `d3d12_barrier_layout_to_gantry`.
  - `D3D12_RECT` (16 bytes, align 4).
  - **No edits to `types.rs` are required.**
- `crates/nyxia-d3d12/src/device.rs` already defines:
  - `is_active_device`, `validate_committed_heap_properties`, `classify_committed_heap_flags`, `validate_committed_resource_shape`, `validate_resource_barrier_layout`.
  - `d3d12_resource_desc_to_gantry`, `d3d12_resource_desc_to_gantry_with_state`.
  - `create_committed_buffer_with_guest`, `create_committed_texture_with_guest`, `return_com_interface`.
  - `dev_create_heap` (slot 28), `dev_create_committed_resource` (slot 27), `dev_create_placed_resource` (slot 29).
  - Existing `dev_create_committed_resource` and `dev_create_placed_resource` must keep their exact current behavior (e.g., `E_POINTER` on null `pp_resource`, ignoring `_heap_flags` on slot 27) to avoid regressing existing callers.
- `crates/nyxia-d3d12/src/cmdlist.rs` already defines:
  - `is_active_cmdlist`, `ffi_array`, `checked_ffi_slice_len`.
  - `Recording::end_pass_if_active`, `Recording::active_segment`, `Recording::record_err`.
  - `descriptors.resolve_cpu_handle`, `decode_gpu_handle`.

### 1.2 Pinned `gantry-host-api` `HostGpu` Capabilities (`rev = d5e2558`)
Auditing `gantry-host-api` (`HostGpu` trait) and `gantry-host` (`VkHost`) reveals three important API facts:

| Needed Operation | Present on `HostGpu` (`d5e2558`)? | Notes / Impact |
|---|---|---|
| Explicit residency (`MakeResident`/`Evict`) | No (automatic) | Residency is managed internally by the host; return `S_OK` after validation. |
| Placed heaps & resources (`CreateHeap1`, `CreatePlacedResource1/2`) | Yes (`placed_resources` RFC 0021) | `create_heap`, `create_placed_buffer`, `create_placed_texture` already wired in slots 28/29. |
| Buffer fill (`vkCmdFillBuffer`) | **No** | Lower buffer `ClearUAV` via a capped upload staging buffer + `map_buffer` + `copy_buffer` (chunked). |
| Color image clear outside pass (`vkCmdClearColorImage`) | **No** (internal in `gantry-host` only) | `clear_render_target` exists for full-view clears on RT-capable textures; general/rect/bit-exact `ClearUAV` lowers via upload staging buffer + `copy_buffer_to_texture`. |
| Multisample resolve (`vkCmdResolveImage`) | **No** (internal in `gantry-host` only) | `copy_texture` exists for `sample_count` matches (`1 -> 1`); `VkHost::copy_texture` rejects mismatched sample counts with `InvalidArgument("copy sample counts differ")`. |

**Critical `VkHost` lifecycle invariant:** In `VkHost` (`commands.rs`), destroying a buffer referenced by a recorded command invalidates the command buffer and causes `end_command_list`/`submit` to return `GpuError::InvalidHandle`. Any temporary staging `BufferId` created during `ClearUnorderedAccessViewUint/Float` **must be retained in `Recording::scratch_buffers: Vec<BufferId>`** and destroyed only in `cmd_reset` and `CommandListState::drop` (mirroring segment lifetime).

### 1.3 Critical Safety Finding: Lack of Live Resource Registry
`crates/nyxia-d3d12/src/resource.rs` does not maintain a live-object pointer registry, and `ComObject::from_raw` only checks `!this.is_null()`. Because `resource.rs` is outside this slice's file-touch scope:
- Command-list methods **must** check `is_active_cmdlist(this)` before any `ID3D12GraphicsCommandList::from_raw`.
- Resource pointers (`p_resource`, `p_dst_resource`, `p_src_resource`) **must** be checked non-null and aligned to `align_of::<ID3D12Resource>()` before calling `ID3D12Resource::from_raw`.
- For `ClearUAV`, validate `view_cpu_handle` via `descriptors.resolve_cpu_handle` *before* reading `p_resource`, ensuring fabricated CPU handles fail closed without dereferencing `p_resource`.
- For `device_stubs.rs` (`MakeResident`/`Evict`), pointers inside `pp_objects[0..num_objects]` are **only checked for non-null** and are **never dereferenced**.

---

## 2. Exact Win64 ABI Signatures & Struct Layouts

All vtable slot indices and byte offsets remain identical; every function pointer is 8 bytes on Win64.
- `ID3D12DeviceVtbl`: 144 slots = 1152 bytes, align 8 (`xbox_discovery` remains at offset 640).
- `ID3D12GraphicsCommandListVtbl`: 140 slots = 1120 bytes, align 8 (`xbox_discovery` remains at offset 480).

### 2.1 `D3D12_RESOURCE_DESC1` Layout (already in `types.rs`)
Matches public Windows SDK 10.0.26100.0 `um/d3d12.h` (64 bytes, align 8):

| Offset | Size | Field | Type |
|---:|---:|---|---|
| 0 | 4 | `dimension` | `D3D12_RESOURCE_DIMENSION` (`u32`) |
| 4 | 4 | *(padding)* | — |
| 8 | 8 | `alignment` | `u64` |
| 16 | 8 | `width` | `u64` |
| 24 | 4 | `height` | `u32` |
| 28 | 2 | `depth_or_array_size` | `u16` |
| 30 | 2 | `mip_levels` | `u16` |
| 32 | 4 | `format` | `DXGI_FORMAT` (`u32`) |
| 36 | 8 | `sample_desc` | `DXGI_SAMPLE_DESC` (`count: u32`, `quality: u32`) |
| 44 | 4 | `layout` | `D3D12_TEXTURE_LAYOUT` (`u32`) |
| 48 | 4 | `flags` | `D3D12_RESOURCE_FLAGS` (`u32`) |
| 52 | 12 | `sampler_feedback_mip_region` | `D3D12_MIP_REGION` (`width/height/depth: u32`) |

### 2.2 `ID3D12Device`..`ID3D12Device10` Method Signatures

```rust
// Slot 34 (offset 272) — ID3D12Device::MakeResident
pub make_resident: unsafe extern "win64" fn(
    this: *mut c_void,          // rcx
    num_objects: u32,           // edx
    pp_objects: *const *mut c_void, // r8
) -> HRESULT;

// Slot 35 (offset 280) — ID3D12Device::Evict
pub evict: unsafe extern "win64" fn(
    this: *mut c_void,          // rcx
    num_objects: u32,           // edx
    pp_objects: *const *mut c_void, // r8
) -> HRESULT;

// Slot 54 (offset 432) — ID3D12Device4::CreateHeap1
pub create_heap1: unsafe extern "win64" fn(
    this: *mut c_void,               // rcx
    p_desc: *const D3D12_HEAP_DESC,  // rdx
    p_protected_session: *mut c_void,// r8
    riid: *const GUID,               // r9
    ppv_heap: *mut *mut c_void,      // [rsp+0x28]
) -> HRESULT;

// Slot 69 (offset 552) — ID3D12Device8::CreateCommittedResource2
pub create_committed_resource2: unsafe extern "win64" fn(
    this: *mut c_void,                      // rcx
    p_heap_properties: *const D3D12_HEAP_PROPERTIES, // rdx
    heap_flags: D3D12_HEAP_FLAGS,           // r8d
    p_desc: *const D3D12_RESOURCE_DESC1,    // r9
    initial_resource_state: D3D12_RESOURCE_STATES, // [rsp+0x28]
    p_optimized_clear_value: *const c_void, // [rsp+0x30]
    p_protected_session: *mut c_void,       // [rsp+0x38]
    riid_resource: *const GUID,             // [rsp+0x40]
    ppv_resource: *mut *mut c_void,         // [rsp+0x48]
) -> HRESULT;

// Slot 70 (offset 560) — ID3D12Device8::CreatePlacedResource1
pub create_placed_resource1: unsafe extern "win64" fn(
    this: *mut c_void,                      // rcx
    p_heap: *mut c_void,                    // rdx
    heap_offset: u64,                       // r8
    p_desc: *const D3D12_RESOURCE_DESC1,    // r9
    initial_state: D3D12_RESOURCE_STATES,   // [rsp+0x28]
    p_optimized_clear_value: *const c_void, // [rsp+0x30]
    riid: *const GUID,                      // [rsp+0x38]
    ppv_resource: *mut *mut c_void,         // [rsp+0x40]
) -> HRESULT;

// Slot 76 (offset 608) — ID3D12Device10::CreateCommittedResource3
pub create_committed_resource3: unsafe extern "win64" fn(
    this: *mut c_void,                      // rcx
    p_heap_properties: *const D3D12_HEAP_PROPERTIES, // rdx
    heap_flags: D3D12_HEAP_FLAGS,           // r8d
    p_desc: *const D3D12_RESOURCE_DESC1,    // r9
    initial_layout: D3D12_BARRIER_LAYOUT,   // [rsp+0x28]
    p_optimized_clear_value: *const c_void, // [rsp+0x30]
    p_protected_session: *mut c_void,       // [rsp+0x38]
    num_castable_formats: u32,              // [rsp+0x40]
    p_castable_formats: *const DXGI_FORMAT, // [rsp+0x48]
    riid_resource: *const GUID,             // [rsp+0x50]
    ppv_resource: *mut *mut c_void,         // [rsp+0x58]
) -> HRESULT;

// Slot 77 (offset 616) — ID3D12Device10::CreatePlacedResource2
pub create_placed_resource2: unsafe extern "win64" fn(
    this: *mut c_void,                      // rcx
    p_heap: *mut c_void,                    // rdx
    heap_offset: u64,                       // r8
    p_desc: *const D3D12_RESOURCE_DESC1,    // r9
    initial_layout: D3D12_BARRIER_LAYOUT,   // [rsp+0x28]
    p_optimized_clear_value: *const c_void, // [rsp+0x30]
    num_castable_formats: u32,              // [rsp+0x38]
    p_castable_formats: *const DXGI_FORMAT, // [rsp+0x40]
    riid: *const GUID,                      // [rsp+0x48]
    ppv_resource: *mut *mut c_void,         // [rsp+0x50]
) -> HRESULT;
```

### 2.3 `ID3D12GraphicsCommandList` Method Signatures (already exact in `cmdlist.rs`)

```rust
// Slot 19 (offset 152) — ID3D12GraphicsCommandList::ResolveSubresource
pub resolve_subresource: unsafe extern "win64" fn(
    this: *mut c_void,            // rcx
    p_dst_resource: *mut c_void,  // rdx
    dst_subresource: u32,         // r8d
    p_src_resource: *mut c_void,  // r9
    src_subresource: u32,         // [rsp+0x28]
    format: DXGI_FORMAT,          // [rsp+0x30]
);

// Slot 49 (offset 392) — ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint
pub clear_unordered_access_view_uint: unsafe extern "win64" fn(
    this: *mut c_void,                            // rcx
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE, // rdx
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE, // r8
    p_resource: *mut c_void,                      // r9
    values: *const [u32; 4],                      // [rsp+0x28]
    num_rects: u32,                               // [rsp+0x30]
    p_rects: *const D3D12_RECT,                   // [rsp+0x38]
);

// Slot 50 (offset 400) — ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat
pub clear_unordered_access_view_float: unsafe extern "win64" fn(
    this: *mut c_void,                            // rcx
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE, // rdx
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE, // r8
    p_resource: *mut c_void,                      // r9
    values: *const [f32; 4],                      // [rsp+0x28]
    num_rects: u32,                               // [rsp+0x30]
    p_rects: *const D3D12_RECT,                   // [rsp+0x38]
);
```

---

## 3. Detailed Design & Validation Rules

### 3.1 `MakeResident` (slot 34) & `Evict` (slot 35) — `device_stubs.rs`
Share a single private helper `validate_residency_batch(slot: u32, method: &'static str, this: *mut c_void, num_objects: u32, pp_objects: *const *mut c_void) -> HRESULT`:
1. Emit `trace_device_slot(slot, method, this)` (preserves first-hit tracing).
2. If `!is_active_device(this)` -> `E_INVALIDARG` (never dereference `this` or `pp_objects`).
3. If `num_objects == 0` -> `S_OK` (ignore `pp_objects` entirely; do not dereference).
4. If `pp_objects.is_null()` -> `E_INVALIDARG`.
5. If `!(pp_objects as usize).is_multiple_of(align_of::<*mut c_void>())` -> `E_INVALIDARG`.
6. Check `(num_objects as usize).checked_mul(size_of::<*mut c_void>())` is `Some(bytes)` with `bytes <= isize::MAX as usize`; otherwise `E_INVALIDARG`.
7. Loop `i in 0..num_objects as usize`: read `entry = unsafe { pp_objects.add(i).read() }`; if `entry.is_null()` -> `E_INVALIDARG`. Never dereference `entry`.
8. Return `S_OK`.

### 3.2 `CreateHeap1` (slot 54) — `device.rs`
1. Emit `trace_device_slot(54, "CreateHeap1", this)`.
2. If `!ppv_heap.is_null()`:
   - Check `(ppv_heap as usize).is_multiple_of(align_of::<*mut c_void>())` else `E_INVALIDARG` (without writing).
   - Zero `*ppv_heap = std::ptr::null_mut()`.
3. If `!is_active_device(this)` -> `E_INVALIDARG`.
4. If `p_desc.is_null()` -> `E_INVALIDARG`.
5. If `!p_protected_session.is_null()` -> `E_NOTIMPL`.
6. Capability probe: if `ppv_heap.is_null()`:
   - Copy `hd = std::ptr::read_unaligned(p_desc)`.
   - Validate `hd.properties.to_memory_class().is_some()` else `E_INVALIDARG`.
   - If `!dev.state.host.features().placed_resources` -> `E_NOTIMPL`.
   - Return `S_FALSE`.
7. Otherwise delegate directly to `dev_create_heap(this, p_desc, riid, ppv_heap)`.

### 3.3 `read_and_validate_desc1` Helper — `device.rs`
Used by public slots 69, 70, 76, 77 (**not** by Xbox slot 127; under issue `#176` and `designs/m8u-xbox-slot127-committed-plan.md` §14, bounded live Xbox-origin verification confirmed the full 64-byte `D3D12_RESOURCE_DESC1` caller shape for slot 127, superseding the earlier 52-byte `read_resource_desc_prefix` guard, and slot 127 now uses its own bounded readability-probed 64-byte reader in `device/xbox_slots/resources.rs` returning `E_INVALIDARG` on unreadable ranges and `E_NOTIMPL` on nonzero `SamplerFeedbackMipRegion` tails):
1. Copy `desc1 = unsafe { std::ptr::read_unaligned(p_desc) }`.
2. Inspect `desc1.sampler_feedback_mip_region`:
   - If `width != 0 || height != 0 || depth != 0` -> return `Err(E_NOTIMPL)` (consistent with `sampler_feedback_tier == 0` in `D3D12_FEATURE_DATA_D3D12_OPTIONS7`).
3. Return `Ok(desc1.prefix())` (56-byte `D3D12_RESOURCE_DESC`).

### 3.4 `CreateCommittedResource2` (slot 69) & `CreateCommittedResource3` (slot 76) — `device.rs`
Share `create_committed_resource_public_inner(...)`:
- `CreateCommittedResource2` passes `InitialState` (`d3d12_state_to_gantry`), `num_castable_formats = 0`, `p_castable_formats = null`, `trace_device_slot(69, "CreateCommittedResource2", this)`.
- `CreateCommittedResource3` passes `InitialLayout` (`validate_resource_barrier_layout`), caller's `num_castable_formats` & `p_castable_formats`, `trace_device_slot(76, "CreateCommittedResource3", this)`.
- Validation order (mirrors `xbox_create_committed_resource3_inner` and `create_reserved_resource2_inner`, with **strict public flags**):
  1. If `!ppv_resource.is_null()`: check alignment (else `E_INVALIDARG`, no write), then zero `*ppv_resource`.
  2. If `!is_active_device(this)` -> `E_INVALIDARG`.
  3. Obtain `dev = ID3D12Device::from_raw(this)` (always `Some` after step 2).
  4. If `p_heap_properties.is_null() || p_desc.is_null()` -> `E_INVALIDARG`.
  5. Read `hp = read_unaligned(p_heap_properties)` and `rd = read_and_validate_desc1(p_desc)?`.
  6. `memory_class = validate_committed_heap_properties(&hp)?`.
  7. `classify_committed_heap_flags(heap_flags)?`.
  8. `validate_committed_resource_shape(&rd, heap_flags, memory_class, D3D12_RESOURCE_FLAG_NONE)?` (**strictly forbids `XBOX_CONSOLE_RESOURCE_FLAGS_MASK`** on public slots 69 & 76).
  9. Resolve `initial_state`:
     - Slot 69: `d3d12_state_to_gantry(initial_resource_state)`.
     - Slot 76: `validate_resource_barrier_layout(&rd, initial_layout)?` (buffers require `D3D12_BARRIER_LAYOUT_UNDEFINED`; layouts `9..=30` return `E_NOTIMPL`; other unknown values return `E_INVALIDARG`).
  10. If `rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null()` -> `E_INVALIDARG`.
  11. If `!p_protected_session.is_null()` -> `E_NOTIMPL`.
  12. If `num_castable_formats != 0`:
      - If `p_castable_formats.is_null()` -> `E_INVALIDARG`.
      - Return `E_NOTIMPL` (consistent with `relaxed_format_casting_supported == 0` in `D3D12_FEATURE_DATA_D3D12_OPTIONS12` and slot 78/127 behavior).
  13. Convert `gantry_desc = d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state)?`.
  14. Capability probe: if `ppv_resource.is_null()` -> return `S_FALSE` (no allocation, no `riid` read, no `buffer_addrs` insert).
  15. Read `riid` once via `read_unaligned` when non-null.
  16. Reuse `d3d12_committed_resource_footprint`, `d3d12_guest_committed_resource_attributes`, `create_committed_buffer_with_guest` / `create_committed_texture_with_guest`, `new_resource_with_guest_allocation` (storing caller's `heap_flags` so `GetHeapProperties` reports them accurately), `return_com_interface`, and `buffer_addrs.insert` on `S_OK`. Map host errors via `map_resource_host_error`.
  - **Note:** Slot 27 (`dev_create_committed_resource`) remains unchanged so its existing contract is preserved.

### 3.5 `CreatePlacedResource1` (slot 70) & `CreatePlacedResource2` (slot 77) — `device.rs`
Share `create_placed_resource_public_inner(...)`:
- `CreatePlacedResource1` passes `InitialState`, `num_castable_formats = 0`, `p_castable_formats = null`, `trace_device_slot(70, "CreatePlacedResource1", this)`.
- `CreatePlacedResource2` passes `InitialLayout`, caller's `num_castable_formats` & `p_castable_formats`, `trace_device_slot(77, "CreatePlacedResource2", this)`.
- Validation order:
  1. If `!ppv_resource.is_null()`: check alignment (else `E_INVALIDARG`, no write), then zero `*ppv_resource`.
  2. If `!is_active_device(this)` -> `E_INVALIDARG`.
  3. Check `p_heap` non-null and aligned to `align_of::<ID3D12Heap>()` (else `E_INVALIDARG`), then resolve `heap = ID3D12Heap::from_raw(p_heap)`.
  4. If `p_desc.is_null()` -> `E_INVALIDARG`.
  5. Read `rd = read_and_validate_desc1(p_desc)?`.
  6. `validate_committed_resource_shape(&rd, heap.state.desc.flags, heap.state.memory_class, D3D12_RESOURCE_FLAG_NONE)?` (Wait: note `ID3D12Heap` uses `heap.state.desc.flags`, which may have `DENY_BUFFERS` / `DENY_RT_DS_TEXTURES` / `DENY_NON_RT_DS_TEXTURES` / `ALLOW_ONLY_*`; `validate_committed_resource_shape` handles all of those correctly!).
  7. Resolve `initial_state`:
     - Slot 70: `d3d12_state_to_gantry(initial_state)`.
     - Slot 77: `validate_resource_barrier_layout(&rd, initial_layout)?`.
  8. If `rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null()` -> `E_INVALIDARG`.
  9. If `num_castable_formats != 0`:
     - If `p_castable_formats.is_null()` -> `E_INVALIDARG`.
     - Return `E_NOTIMPL`.
  10. Convert `gantry_desc = d3d12_resource_desc_to_gantry_with_state(&rd, heap.state.memory_class, initial_state)?`.
  11. Check `dev.state.host.features().placed_resources`: if `false` -> `E_NOTIMPL`.
  12. Capability probe: if `ppv_resource.is_null()` -> return `S_FALSE` (no host call, no `riid` read).
  13. Read `riid` once via `read_unaligned` when non-null.
  14. Call `dev.state.host.create_placed_buffer` / `create_placed_texture` (RFC 0021). Map errors via `map_resource_host_error`.
  15. Construct `new_resource(...)` with `heap.state.desc.properties` and `heap.state.desc.flags`.
  16. Call `return_com_interface`; **only insert into `dev.state.buffer_addrs` when `hr == S_OK`** (preventing leaked VA entries if `QueryInterface` returns `E_NOINTERFACE`).
  - **Note:** Slot 29 (`dev_create_placed_resource`) remains unchanged.

### 3.6 `ClearUnorderedAccessViewUint` (slot 49) & `ClearUnorderedAccessViewFloat` (slot 50) — `cmdlist.rs`
Introduce a shared private enum `UavClearValue { Uint([u32; 4]), Float([f32; 4]) }` and helper `record_clear_uav(...)`:

#### Constants
- `const MAX_UAV_CLEAR_STAGING_BYTES: u64 = 64 * 1024 * 1024;` (64 MiB hard cap per call).
- `const UAV_BUFFER_CLEAR_CHUNK_BYTES: u64 = 256 * 1024;` (256 KiB reusable staging buffer for buffer clears).

#### Recording Lifetime Extension
- Add `scratch_buffers: Vec<BufferId>` to `Recording`.
- Drain and call `host.destroy_buffer(id)` for every entry in `scratch_buffers` inside:
  - `cmd_reset` (after resetting segments, when prior submission is done per D3D12 contract).
  - `CommandListState::drop` (alongside segment destruction).

#### Validation Order (whole-call no-op on any failure)
1. If `!is_active_cmdlist(this)` -> return.
2. Validate `view_cpu_handle`: resolve via `obj.state.descriptors.resolve_cpu_handle(view_cpu_handle)`:
   - Must have `entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV`.
   - Read slot from `entry.slots`; must be `CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))` or `CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view_id))`.
3. Validate `view_gpu_handle`:
   - If `view_gpu_handle.ptr != 0`, require `decode_gpu_handle(view_gpu_handle)` succeeds and resolves to a live shader-visible `CBV_SRV_UAV` heap with `slot < desc.num_descriptors`. (If `view_gpu_handle.ptr == 0`, allow CPU-handle-only synthetic callers or keep consistent? Per public D3D12 spec, `view_gpu_handle` must be a valid handle in the current shader-visible heap; rejecting malformed non-zero handles catches bugs while documenting whether `0` is rejected or allowed — recommend: require `decode_gpu_handle` valid for any live `ClearUAV` call, failing closed on `0` as well, matching `record_root_table`.)
4. If `p_resource.is_null() || !(p_resource as usize).is_multiple_of(align_of::<ID3D12Resource>())` -> return.
5. If `values.is_null()` -> return.
6. If `num_rects > 0`: validate `rects = unsafe { ffi_array(p_rects, num_rects, u32::MAX) }?` and copy to a local slice/vec while iterating.
7. Copy `values` once via `std::ptr::read_unaligned(values)`.
8. Obtain `res = ID3D12Resource::from_raw(p_resource)`.
9. Lock `rec`; if `rec.closed` or `rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY` -> return.
10. Call `rec.end_pass_if_active(&*obj.state.host)`; obtain `cmd = rec.active_segment()?.id`.

#### Lowering — Buffer UAV (`ResourceHandle::Buffer(dst_buf)` + `Descriptor::Buffer(bv)`)
- Require `res.state.inner.memory_class == MemoryClass::Device` (Upload/Readback buffers do not have `BufferUsage::copy_dest`).
- Compute base byte range inside `dst_buf`:
  - `buf_size = res.state.inner.desc.width`.
  - If `bv.size > 0 && bv.address >= res.state.inner.gpu_address`: `view_off = bv.address - res.state.inner.gpu_address`, `view_len = bv.size.min(buf_size.saturating_sub(view_off))`.
  - Else: `(view_off, view_len) = (0, buf_size)`.
  - If `view_len == 0` -> return (no-op).
- Determine 32-bit fill word:
  - `Uint(v)` -> `v[0].to_le_bytes()`
  - `Float(v)` -> `v[0].to_bits().to_le_bytes()`
- Resolve byte spans `(offset, len)` from `rects`:
  - `num_rects == 0` -> single span `(view_off, view_len)`.
  - `num_rects > 0` -> for each rect with `rect.top <= 0 && rect.bottom >= 1` (or `rect.top < rect.bottom`), interpret `[left, right)` in 4-byte elements (clamped to `0..view_len / 4`), skipping empty spans (`left >= right` or `left < 0`).
- If no non-empty spans -> return.
- Allocate **one** `MemoryClass::Upload` staging buffer sized `chunk_bytes = max_span_len.min(UAV_BUFFER_CLEAR_CHUNK_BYTES)` with `BufferUsage { copy_source: true, ..BufferUsage::NONE }` (rounded up to multiple of 4 when `max_span_len >= 4`, else `max_span_len`).
- Fill staging buffer via `map_buffer` -> `write` repeating 4-byte pattern (truncating tail if `len % 4 != 0`) -> `unmap_buffer`.
- Push `staging_id` to `rec.scratch_buffers`.
- Emit:
  1. `Barrier::buffer(dst_buf, ResourceState::UnorderedAccess, ResourceState::CopyDest)`.
  2. For each `(off, len)`: emit `host.copy_buffer(cmd, &BufferCopy::new(BufferRange::new(staging_id, 0, take), dst_buf, cursor))` in steps of `chunk_bytes`.
  3. `Barrier::buffer(dst_buf, ResourceState::CopyDest, ResourceState::UnorderedAccess)`.
- Record any host error via `rec.record_err`.

#### Lowering — Texture2D UAV (`ResourceHandle::Texture { id: tex_id, format }` + `Descriptor::StorageTexture(view_id)`)
- Require `res.state.inner.desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D`, `!format.is_block_compressed()`, and `format.bytes_per_pixel()` is `Some(bpp)`.
- **Fast path** (only when `num_rects == 0` AND `(res.state.inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0` AND `UavClearValue::Float(color)`):
  - Record `Barrier::texture(tex_id, whole, UnorderedAccess, RenderTarget)` -> `host.clear_render_target(cmd, view_id, color)` -> `Barrier::texture(tex_id, whole, RenderTarget, UnorderedAccess)`.
  - *Note:* Do **not** use `clear_render_target` for `Uint` values (float conversion loses precision above `2^24`) or when `num_rects > 0` (it clears the whole view).
- **Exact staging path** (all `Uint`, non-RT textures, and `num_rects > 0` clears):
  - Pack one texel via pure helpers `pack_uav_clear_texel_uint(format, [u32; 4]) -> Option<([u8; 16], usize)>` and `pack_uav_clear_texel_float(format, [f32; 4]) -> Option<([u8; 16], usize)>`:
    - Return `None` for depth/stencil, BCn, or unmapped formats (safe no-op, never fabricate bits).
    - Cover all uncompressed color formats mapped by `dxgi_to_format` (`R32G32B32A32*`, `R32G32*`, `R32*`, `R16G16B16A16*`, `R16G16*`, `R16*`, `R8G8B8A8*`, `B8G8R8A8Unorm`, `R8G8*`, `R8*`, `A8Unorm`, `R10G10B10A2*`, `R11G11B10Float`).
    - Include a pure `f32_to_f16_bits(f: f32) -> u16` helper for `R16*Float` formats (round-to-nearest-even, handles zero/Inf/NaN/subnormal cleanly).
    - `Uint`: write masked little-endian integer channels; `Float`: write IEEE-754 float (or clamped/rounded unorm/snorm) channels.
  - Clip each rect (or full `(0, 0, tex_w, tex_h)` when `num_rects == 0`) to `[0, tex_w] x [0, tex_h]`; skip empty rects (`x0 >= x1 || y0 >= y1`).
  - For each non-empty rect: compute `row_pitch = align_up(rect_w * bpp, 256)` and `staging_size = row_pitch * rect_h` with checked arithmetic; reject/skip if `staging_size > MAX_UAV_CLEAR_STAGING_BYTES`.
  - Create one `MemoryClass::Upload` staging buffer sized `staging_size`, fill rows with the packed texel via `map_buffer` + `write` + `unmap_buffer`, push to `rec.scratch_buffers`.
  - Emit:
    1. `Barrier::texture(tex_id, range, ResourceState::UnorderedAccess, ResourceState::CopyDest)`.
    2. `host.copy_buffer_to_texture(cmd, &BufferTextureCopy { buffer: staging_id, buffer_offset: 0, row_pitch, slice_pitch: staging_size as u32, texture: TextureSubresource::whole(tex_id, format.aspect()).at(Offset3::new(x0, y0, 0)), extent: Extent3::texture_2d(rect_w, rect_h) })`.
    3. `Barrier::texture(tex_id, range, ResourceState::CopyDest, ResourceState::UnorderedAccess)`.
- **Residual limitation (documented):** `CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_))` does not currently store `base_mip` (and `heap.rs` is outside this slice's file-touch scope), so texture UAV clears target mip 0 / layer 0.

### 3.7 `ResolveSubresource` (slot 19) — `cmdlist.rs`
Validation order (whole-call no-op on any failure):
1. If `!is_active_cmdlist(this)` -> return.
2. Require `p_dst_resource` and `p_src_resource` non-null and aligned to `align_of::<ID3D12Resource>()`.
3. Resolve `dst` and `src` via `ID3D12Resource::from_raw`.
4. Require both are `ResourceHandle::Texture { id, format }` (buffers are ignored).
5. If `format != DXGI_FORMAT_UNKNOWN`, require `dxgi_to_format(format)` is `Some(_)` and has the same `TextureAspect` as `src_fmt`/`dst_fmt` (and matches `copy_compatible` on `HostGpu`).
6. Lock `rec`; if `rec.closed` or `rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY` -> return.
7. Compute subresource `(mip, layer)` for `dst_subresource` and `src_subresource`:
   - `mip_levels = u32::from(desc.mip_levels).max(1)`, `array_layers = u32::from(desc.depth_or_array_size).max(1)`.
   - Reject if `subresource >= mip_levels * array_layers` (checked mul).
   - Reject self-resolve (`dst_tex == src_tex && dst_subresource == src_subresource`).
   - Compute `src_w = (src_desc.width as u32 >> src_mip).max(1)`, `src_h = (src_desc.height >> src_mip).max(1)`, `src_d = if 3D { (depth_or_array_size >> src_mip).max(1) } else { 1 }`; validate matching `dimension` and mip extent in `dst`.
8. Check sample counts:
   - **`src_samples == 1 && dst_samples == 1`:**
     - Call `rec.end_pass_if_active(&*obj.state.host)`; obtain `cmd = rec.active_segment()?.id`.
     - Build `TextureSubresource` with `SubresourceRange { aspect, base_mip, mip_count: 1, base_layer, layer_count: 1 }` and `Offset3::ZERO` for both `src` and `dst`.
     - Call `obj.state.host.copy_texture(cmd, &TextureCopy { src, dst, extent: Extent3::new(src_w, src_h, src_d) })` and `rec.record_err(r)`.
     - *Caller precondition:* Same as `cmd_copy_texture_region` and `cmd_copy_resource` — no fabricated layout barriers are inserted because `HostGpu` tracks layouts explicitly.
   - **`src_samples > 1 && dst_samples == 1` (true MSAA resolve):**
     - `HostGpu` at pinned `d5e2558` has no `resolve_texture` method (and `VkHost::copy_texture` explicitly rejects `src.sample_count != dst.sample_count`).
     - Emit a one-shot diagnostic line (only when `crate::trace::d3d12_trace_enabled()` is true) and return without calling `copy_texture` and without poisoning `rec.last_error`.
   - **Any other sample count (`dst_samples != 1`):** whole-call no-op (invalid per public D3D12 spec).

### 3.8 Future Gantry RFC Note
Exposing the following optional methods on `gantry-host-api::HostGpu` (and wiring `gantry-host`'s existing `cmd_clear_color_image` / `cmd_resolve_image` plus `vkCmdFillBuffer`) would make `ClearUAV` zero-staging and enable hardware MSAA `ResolveSubresource`:
- `HostGpu::fill_buffer(&self, list, dst, offset, size, value)`
- `HostGpu::clear_color_texture(&self, list, texture, subresource, color)`
- `HostGpu::resolve_texture(&self, list, src, dst, extent)`

---

## 4. Existing Test Impact Audit

Every file under `crates/nyxia-d3d12/src/` and `crates/nyxia-d3d12/tests/` was audited for references to slots `34, 35, 54, 69, 70, 76, 77` and command-list slots `19, 49, 50`.

| File | Location | Current Assertion | Required Update |
|---|---|---|---|
| `tests/xbox_device_tests.rs` | lines 819–822 (`device_vtable_raw_slot_dispatch`) | `notimpl_slots` array includes `34, 35, 54, 69, 70, 76, 77` asserting `E_NOTIMPL` on `(dp, usize::MAX, ...)` and `(null, 0, 0, 0)` | Remove `34, 35, 54, 69, 70, 76, 77` from `notimpl_slots`; add brief comment/assert referencing `public_d3d12_gaps_tests.rs` (matching existing lines 837–841 for slots 73/78/79). |
| `tests/device_127_tests.rs` | lines 1040–1045, 1102–1107, 2401–2405, 2412–2416 | Calls `(*dev.vtbl).create_committed_resource3(0xDEAD_BEEF, 1, 2, 3)` and asserts `E_NOTIMPL` | Update to the real 11-argument public Win64 signature and assert `E_INVALIDARG` on unregistered `0xDEAD_BEEF` (still verifying slot 76 is distinct from Xbox slot 127 and never dereferences sentinel arguments). |
| `tests/cmdlist_vtable_tests.rs` | lines 373–405, 431–533 (`new_public_void_stubs_do_not_dereference_arguments`) | Treats slots 19 (`ResolveSubresource`), 49 (`ClearUnorderedAccessViewUint`), and 50 (`ClearUnorderedAccessViewFloat`) as void stubs | Move slots 19, 49, 50 out of `new_public_void_stubs_do_not_dereference_arguments` into `representative_existing_handlers_on_null_and_minimal_args` (matching slots 15–17, 47–48) with null/unregistered/sentinel safe-call checks. |
| `tests/cmdlist_ext_slots_tests.rs` | lines 136, 166, 167 | Field-offset checks only (`assert_public_field!`) | **No change required.** |
| `tests/device_133_tests.rs` | — | No assertions on target slots | **No change required.** |

---

## 5. File-Touch Matrix

| File | Action | Purpose |
|---|---|---|
| `crates/nyxia-d3d12/src/device_stubs.rs` | Edit | Implement `dev_make_resident` (34) and `dev_evict` (35) via `validate_residency_batch`; remove `hresult_notimpl_stub!` for slots 54, 69, 70, 76, 77. |
| `crates/nyxia-d3d12/src/device.rs` | Edit | Update `ID3D12DeviceVtbl` signatures for slots 34, 35, 54, 69, 70, 76, 77; implement `dev_create_heap1`, `dev_create_committed_resource2`, `dev_create_placed_resource1`, `dev_create_committed_resource3`, `dev_create_placed_resource2`, and shared `read_and_validate_desc1` / `create_committed_resource_public_inner` / `create_placed_resource_public_inner`. |
| `crates/nyxia-d3d12/src/cmdlist.rs` | Edit | Add `Recording::scratch_buffers` cleanup on `Reset`/`Drop`; implement `cmd_resolve_subresource` (19), `cmd_clear_unordered_access_view_uint` (49), `cmd_clear_unordered_access_view_float` (50) and pure packing/clipping helpers; update `CMDLIST_VTBL` and remove old `stub_*` functions. |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Edit | Remove `34, 35, 54, 69, 70, 76, 77` from `notimpl_slots`. |
| `crates/nyxia-d3d12/tests/device_127_tests.rs` | Edit | Update 4 slot-76 stub checks to the 11-arg ABI returning `E_INVALIDARG` on unregistered `this`. |
| `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs` | Edit | Move slots 19, 49, 50 into `representative_existing_handlers_on_null_and_minimal_args`. |
| `crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs` | Create | Comprehensive synthetic test suite for all 10 newly implemented public methods. |

**Explicitly untouched:** `dxil.rs`, `dxgi.rs`, `queue.rs`, `lib.rs`, `types.rs`, `resource.rs`, `heap.rs`, `trace.rs`, `com.rs`, `tests/vk_bridge_e2e.rs`, `tests/dxil_*`.

---

## 6. Test Matrix (`crates/nyxia-d3d12/tests/public_d3d12_gaps_tests.rs`)

1. **`MakeResident` (34) & `Evict` (35):**
   - Unregistered / null `this` -> `E_INVALIDARG` (never dereferences).
   - `num_objects == 0` with null or sentinel `pp_objects` -> `S_OK`.
   - `num_objects > 0` with null or misaligned `pp_objects` -> `E_INVALIDARG`.
   - `num_objects > 0` with `u32::MAX` overflow count -> `E_INVALIDARG`.
   - Array containing any null entry -> `E_INVALIDARG`.
   - Array of valid non-null entries (never dereferenced, e.g. live COM objects or aligned sentinels) -> `S_OK`.
   - Both raw vtable slot dispatch and typed field dispatch match.
2. **`CreateHeap1` (54):**
   - Null/unregistered `this` -> `E_INVALIDARG`; null `p_desc` -> `E_INVALIDARG`.
   - Misaligned `ppv_heap` -> `E_INVALIDARG` without writing.
   - Non-null `p_protected_session` -> `E_NOTIMPL` (and zeros `*ppv_heap`).
   - Capability probe (`ppv_heap == null`) -> `S_FALSE` when `placed_resources == true`, `E_NOTIMPL` when `false`.
   - Valid creation with `p_protected_session == null` delegates to `CreateHeap` (`S_OK`, QI to `ID3D12Heap`, `GetDesc` matches).
3. **`CreateCommittedResource2` (69) & `CreateCommittedResource3` (76):**
   - Non-null `p_protected_session` -> `E_NOTIMPL`.
   - Non-zero `D3D12_RESOURCE_DESC1::sampler_feedback_mip_region` -> `E_NOTIMPL`.
   - Console-only flag bits (`XBOX_CONSOLE_RESOURCE_FLAGS_MASK`) rejected with `E_INVALIDARG` on public slots 69 & 76.
   - Slot 76 castable formats: `num > 0 && p == null` -> `E_INVALIDARG`; `num > 0 && p != null` -> `E_NOTIMPL`.
   - Slot 76 `D3D12_BARRIER_LAYOUT`: buffer with non-`UNDEFINED` -> `E_INVALIDARG`; texture with `UNDEFINED`/`COMMON`/`RENDER_TARGET`/`UNORDERED_ACCESS` -> `S_OK`; `9..=30` -> `E_NOTIMPL`; `31` -> `E_INVALIDARG`.
   - Buffer with non-null `p_optimized_clear_value` -> `E_INVALIDARG`.
   - Capability probe (`ppv_resource == null`) -> `S_FALSE` with no host resource created and no `buffer_addrs` insertion.
   - Valid buffer & 2D texture creation -> `S_OK`, `GetDesc` matches `desc1.prefix()`, `GetHeapProperties` returns caller `heap_flags`, clean release.
4. **`CreatePlacedResource1` (70) & `CreatePlacedResource2` (77):**
   - Null/misaligned `p_heap` or `ppv_resource` -> `E_INVALIDARG`.
   - Non-zero `sampler_feedback_mip_region` -> `E_NOTIMPL`.
   - Slot 77 castable formats validation (`E_INVALIDARG` for null array, `E_NOTIMPL` for non-null).
   - Slot 77 `initial_layout` validation (same matrix as slot 76).
   - `!host.features().placed_resources` -> `E_NOTIMPL`.
   - Capability probe (`ppv_resource == null`) -> `S_FALSE` with no host call.
   - Valid placed buffer & 2D texture creation with recording mock host (`placed_resources: true`) -> verifies `create_placed_buffer`/`create_placed_texture` arguments, `GetDesc`, `GetHeapProperties`, `buffer_addrs` insertion only on `S_OK` (not on `E_NOINTERFACE`).
5. **`ClearUnorderedAccessViewUint` (49) & `ClearUnorderedAccessViewFloat` (50):**
   - Null/unregistered `this`, null/misaligned `p_resource`, null `values`, `num_rects > 0` with null/misaligned `p_rects`, invalid/wrong-heap CPU handle, malformed GPU handle, `COPY` command list, and closed command list -> whole-call no-op (zero host calls).
   - Buffer UAV (`Uint` and `Float`): verifies staging upload buffer creation, exact repeating 4-byte pattern written to `map_buffer`, `UnorderedAccess -> CopyDest` barrier, `copy_buffer` range (full view and rect `[left, right)` subranges), `CopyDest -> UnorderedAccess` barrier, and staging buffer destroyed on `Reset`/`Drop` (not before `Close`!).
   - Buffer UAV larger than `UAV_BUFFER_CLEAR_CHUNK_BYTES` verifies chunked reuse of a single staging buffer.
   - Texture2D UAV (`Uint` and `Float`, non-RT and RT, full and clipped rects): verifies exact packed texel bytes (including `f32_to_f16_bits` and `Uint` > `2^24` precision), `copy_buffer_to_texture` offsets/pitches/extents, empty/out-of-bounds rects skipped, unsupported/BCn/depth formats safely skipped.
   - `Float` full-view clear (`num_rects == 0`) on RT-capable texture verifies `clear_render_target` fast path.
   - Direct unit tests for `pack_uav_clear_texel_uint`, `pack_uav_clear_texel_float`, and `f32_to_f16_bits`.
6. **`ResolveSubresource` (19):**
   - Null/unregistered `this`, null/misaligned src/dst resources, buffer resources, `COPY` command list, closed list, out-of-range subresources, self-resolve (`dst == src && sub == sub`), mismatched dimensions/extents, unknown format -> whole-call no-op (zero `copy_texture` calls).
   - Single-sample (`1 -> 1`) resolve across matching and non-zero mip/array subresources -> emits `copy_texture` with exact `base_mip`, `base_layer`, `aspect`, and mip-scaled `extent`.
   - Multisample (`4 -> 1`) resolve -> does not call `copy_texture` (no `InvalidArgument`), does not poison `cmd_close()` (`S_OK`).

---

## 7. Formal Soundness & Invariants Checklist

- [ ] No public Win64 method dereferences `this` before `is_active_device(this)` or `is_active_cmdlist(this)`.
- [ ] Every caller out-pointer (`ppv_heap`, `ppv_resource`) is alignment-checked before zeroing and zeroed before fallible validation.
- [ ] `read_and_validate_desc1` is used only by public slots 69/70/76/77; Xbox slot 127 keeps `read_resource_desc_prefix` untouched.
- [ ] Public slots 69/70/76/77 pass `D3D12_RESOURCE_FLAG_NONE` as `allowed_console_resource_flags` (never `XBOX_CONSOLE_RESOURCE_FLAGS_MASK`).
- [ ] `MakeResident`/`Evict` never dereference any pointer element of `pp_objects`.
- [ ] `ClearUAV` validates `view_cpu_handle` and `view_gpu_handle` before reading `p_resource` or `values`, and checks `num_rects * size_of::<D3D12_RECT>()` overflow before reading `p_rects`.
- [ ] Every temporary staging `BufferId` created by `ClearUAV` stays alive in `Recording::scratch_buffers` until `Reset`/`Drop` so `VkHost` never invalidates the command buffer.
- [ ] All staging allocations are bounded by `UAV_BUFFER_CLEAR_CHUNK_BYTES` (buffers) and `MAX_UAV_CLEAR_STAGING_BYTES` (textures).
- [ ] `ResolveSubresource` never calls `HostGpu::copy_texture` with mismatched sample counts or identical subresources.
- [ ] No `buffer_addrs` entry is inserted on failed `QueryInterface` or capability-probe calls.
- [ ] Zero title names, raw logs, machine paths, session IDs, or pinned test counts in code, docs, or tests.
- [ ] Verification gate for author slice: `cargo fmt --all -- --check`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo check --workspace --all-targets`, `cargo test --workspace`, smoke test with `--validation`, and `python3 -I tools/privacy_scan.py .` reporting `0 hit(s)`.

---

## 8. Post-Review Addendum (PR #196)

Pullfrog review (`Refs #192` — scoping `ResolveSubresource` to `1 -> 1` single-sample resolves while keeping #192 open for upstream Gantry `HostGpu::resolve_texture`) led to the following tightened invariants:

1. **Scratch buffer GPU lifetime (`cmdlist.rs`):** Both `cmd_reset` and `CommandListState::drop` release the `recording` lock and call `host.wait_idle()` when `closed && !scratch_buffers.is_empty()` before resetting the command list or destroying staging buffers. On `wait_idle()` failure (e.g. device loss), `cmd_reset` leaves `scratch_buffers` intact and returns `E_FAIL`, and `CommandListState::drop` intentionally skips `destroy_buffer` rather than freeing potentially in-flight GPU memory.
2. **Texture `ClearUAV` subresource targeting (`heap.rs`, `device.rs`, `cmdlist.rs`):** Added a sparse `uav_subresources: RwLock<HashMap<u32, UavTextureSubresource>>` side table on `HeapEntry` (preserving `CpuDescriptorSlot::Shader` matches and zero overhead on non-UAV heaps). `dev_create_unordered_access_view` records `(base_mip, base_layer, layer_count)` for `TEXTURE2D` and `TEXTURE2DARRAY`, `write_shader_descriptor` / `dev_create_sampler2` clear it on overwrite, and `copy_shader_descriptor_chunks` copies it. `record_clear_uav` computes mip-scaled `(tex_w, tex_h)`, targets that exact `SubresourceRange` in both fast-path and staging barriers/copies, and fails closed for non-2D or multi-layer views.
3. **Buffer `ClearUAV` typed/raw/structured sizing (`device.rs`, `cmdlist.rs`):** `dev_create_unordered_access_view` populates `BufferView::format` for typed buffer UAVs (`structure_byte_stride == 0 && format != DXGI_FORMAT_UNKNOWN`). `record_clear_uav` scales typed-buffer rects by `fmt.bytes_per_pixel()` with `pack_uav_clear_texel_uint`/`float`, keeps 4-byte `v[0]` repeats for raw buffers, and repeats `v[0]` on full-view structured buffers while failing closed on structured-buffer rects.
4. **Placed probe validation & feature-gate ordering (`device.rs`):** `dev_create_heap1` and `create_placed_resource_public_inner` check `host.features().placed_resources` before desc/layout/memory-class validation (matching slots 28/29). On capability probes (`ppv_resource == null`), `create_placed_resource_public_inner` queries `buffer_memory_requirements` / `texture_memory_requirements` and validates `heap_offset` alignment and bounds before returning `S_FALSE`.
5. **Bounded residency batch (`device_stubs.rs`):** `validate_residency_batch` enforces `MAX_RESIDENCY_BATCH = 65_536`, rejecting oversized counts (e.g. `u32::MAX`) with `E_INVALIDARG` before reading `pp_objects`.
