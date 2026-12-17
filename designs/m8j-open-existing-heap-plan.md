# M8J (#127) plan: `ID3D12Device3::OpenExistingHeapFromAddress` + guest virtual-allocation query bridge

- Issue: #127 — `feat(d3d12): implement ID3D12Device3::OpenExistingHeapFromAddress with guest region query bridge (M8I)`
- Worktree/branch: `feat/127-m8j-open-heap`, base `main` `d5198df`
- Planner role: 0-CPU, read-only. This file is the only artifact written; no build/test/GPU/git-staging command was run.
- Clean-room provenance: public Microsoft Learn pages for `ID3D12Device3::OpenExistingHeapFromAddress` and `D3D12_FEATURE_DATA_EXISTING_HEAPS`; local public Windows SDK 10.0.26100.0 `um/d3d12.h`; the workspace's own code; and the pinned public MIT Gantry sources already consumed by `nyxia-d3d12`/`nyxia-app` (`v0.1.0-alpha.1`, commit `067f3d9`). No third-party emulator/runtime, title/archive name, machine/ROM path, raw live log, or session ID is used or reproduced.

## 1. Context at `d5198df` (verified by reading the worktree)

- Slot 48 `open_existing_heap_from_address` in `crates/nyxia-d3d12/src/device.rs` is typed as the generic stub
  `unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> HRESULT` and wired to the
  `hresult_notimpl_stub!(dev_open_existing_heap_from_address, 48, "OpenExistingHeapFromAddress")` macro in
  `crates/nyxia-d3d12/src/device_stubs.rs` (returns `E_NOTIMPL`, dereferences nothing).
- `ID3D12DeviceVtbl` is the 80-slot public `ID3D12Device11` prefix + 64-slot nyxia discovery region. Slot 48 sits
  at byte offset `48 * 8 = 384`; total vtable size stays `1152`. `ComVtable` only requires `cfg` fn-pointer slots.
- `D3D12RuntimeContext` (`exports.rs`) currently has `host`, `frame_sink`, `event_signaler`, one `new(host,
  frame_sink, event_signaler) -> Arc<Self>` constructor, thread/process context stacks, and `create_runtime_device`
  which builds a device with the host + converted fence signaler.
- `DeviceState` (`device.rs`) carries `host`, caches/registries, `event_signaler`, and private `com_this`. It is
  only constructed in `create_device_with_event_signaler`; `Drop` unregisters `com_this` from the live-device
  registry. `is_active_device(this)` is a pointer-value-only registry query (no dereference).
- `MemoryHeapState` (`heap.rs`) already owns a Gantry `HeapId`, stores a `D3D12_HEAP_DESC`, resolves a
  `MemoryClass`, returns `desc` from `ID3D12Heap::GetDesc`, implements `IID_ID3D12Heap`/`IID_ID3D12OBJECT`/
  `IID_ID3D12DEVICE_CHILD`/`IID_ID3D12PAGEABLE`, and calls `host.destroy_heap(heap_id)` in `Drop`.
  `new_memory_heap(host, heap_id, desc, memory_class)` and `return_com_interface` need no signature change.
- `dev_create_placed_resource` (`device.rs:1973-2051`) takes `heap.state.memory_class`, checks
  `host.features().placed_resources`, builds the Gantry resource desc with that memory class, and calls
  `host.create_placed_buffer/texture(heap.state.heap_id, offset, ...)`. `CreateHeap` (slot 28) checks
  `placed_resources` and maps `GpuError::Unsupported` to `E_NOTIMPL`.
- `KernelContext` (`crates/nyxia-hle/src/kernel.rs`) owns `allocations: Mutex<HashMap<usize, GuestAllocation>>`
  keyed by allocation base. `GuestAllocation` has `region: VirtualRegion` (base + full reserved size),
  `page_count`, `committed_bits`, `page_protections`, `page_size`. `virtual_alloc` rounds the reserve size up
  to `ALLOCATION_GRANULARITY` (64 KiB), optionally commits a page-rounded prefix, and stores the allocation.
  `query_virtual_region(addr)` returns only the contiguous same-commit/same-protection **page run**
  `(region_base, allocation_base, region_size, committed, protection)` — not the full allocation size.
- `nyxia-hle` does not depend on `nyxia-d3d12` and `nyxia-d3d12` does not depend on `nyxia-hle`
  (`nyxia-app` depends on both).
- Gantry pinned sources (public MIT):
  - `HostGpu::create_heap(&MemoryHeapDesc) -> GpuResult<HeapId>` default returns
    `GpuError::Unsupported("placed resources")`; `destroy_heap` default is a no-op; `Features::placed_resources`
    defaults `false`. `MemoryHeapDesc { size, memory, alignment }` with `DEFAULT_ALIGNMENT = 64 KiB`.
  - `MockHost` sets `placed_resources: false` and does **not** override heap/placed methods, so it cannot be
    used for a positive slot-48 test without a wrapper.
  - `VkHost` sets `placed_resources = true`, implements `create_heap` (allocates `VkDeviceMemory` of
    `desc.size`, persistently maps when `memory.is_host_visible()`, maps `ERROR_OUT_OF_DEVICE_MEMORY`/
    `ERROR_OUT_OF_HOST_MEMORY` to `GpuError::OutOfMemory`), `destroy_heap`, `create_placed_buffer` (checks
    `desc.memory == backing.memory_class`, offset alignment/bounds, then binds), and `create_placed_texture`.
    `VkHost::features().max_buffer_bytes` is `min(maxBufferSize, maxMemoryAllocationSize aligned down to 64 KiB)`.

## 2. Decision 1 — cross-crate query API and app wiring

### 2.1 `nyxia-hle` (`kernel.rs` + `lib.rs` re-export)

Add a public Copy data type and one method on `KernelContext`:

```rust
/// Full geometry of the tracked guest `VirtualAlloc` allocation containing an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualAllocationInfo {
    /// Base address returned by the guest `VirtualAlloc` (64 KiB-aligned).
    pub allocation_base: usize,
    /// Full reserved size of that allocation in bytes (64 KiB-aligned).
    pub allocation_size: usize,
    /// Base address of the contiguous same-commit/same-protection run containing the queried address.
    pub region_base: usize,
    /// Size in bytes of that contiguous run.
    pub region_size: usize,
    /// Whether the page containing the queried address is committed.
    pub committed: bool,
    /// Win32 page protection bits of the page containing the queried address.
    pub protection: u32,
}

impl KernelContext {
    /// Query the full tracked `VirtualAlloc` allocation containing `addr`.
    ///
    /// Returns `None` when `addr` is outside every live guest allocation.
    #[must_use]
    pub fn query_virtual_allocation(&self, addr: usize) -> Option<VirtualAllocationInfo> { ... }
}
```

Exact implementation rules:

- Lock `self.allocations` once with `.unwrap_or_else(|e| e.into_inner())`; use the same
  `guard.values().find(|a| a.contains(addr, 1))?` lookup as `query_virtual_region` (do not change
  `query_virtual_region`).
- Compute `page_idx = (addr - base) / alloc.page_size`, `committed = alloc.is_page_committed(page_idx)`,
  `protection = alloc.page_protections[page_idx]`, and scan left/right for the contiguous run with equal
  commit bit and equal protection (same scan as `query_virtual_region`). Return:
  `allocation_base = base`, `allocation_size = alloc.region.size()`, `region_base`, `region_size`,
  `committed`, `protection`.
- The guard is dropped when the method returns; no host/guest callback runs while the lock is held; no
  allocation happens inside; poison-tolerant. Returns `None` for address 0 / `usize::MAX` / freed allocations
  unless actually contained.
- Cost is O(live allocations + pages in the matching run), only on slot 48; acceptable for a rare call.
- `nyxia-hle/src/lib.rs`: add `VirtualAllocationInfo` to the existing `pub use kernel::{...}` line.

### 2.2 `nyxia-d3d12` (`exports.rs`, `device.rs`, `lib.rs`)

Public geometry and callback types in `exports.rs` (scalar data, cross-platform, `Send + Sync`):

```rust
/// Guest virtual-allocation geometry for `ID3D12Device3::OpenExistingHeapFromAddress`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestVirtualAllocation {
    pub allocation_base: usize,
    pub allocation_size: usize,
    pub region_base: usize,
    pub region_size: usize,
    pub committed: bool,
    pub protection: u32,
}

/// Optional query callback resolving a guest virtual address to its tracked allocation.
pub type VirtualAllocationQueryCallback =
    Arc<dyn Fn(usize) -> Option<GuestVirtualAllocation> + Send + Sync>;
```

`D3D12RuntimeContext` changes:

```rust
pub struct D3D12RuntimeContext {
    pub host: Arc<dyn HostGpu>,
    pub frame_sink: Arc<FrameSink>,
    pub event_signaler: Option<EventSignalerCallback>,
    /// Optional guest virtual-allocation query used by `OpenExistingHeapFromAddress`.
    pub virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
}
```

- `D3D12RuntimeContext::new(host, frame_sink, event_signaler)` keeps its exact signature and initializes
  `virtual_allocation_query: None` — zero changes to all existing call sites/tests.
- Add one builder-style setter:

```rust
/// Return a new context sharing this context's host, frame sink, and event signaler
/// with `query` installed. Call before `enter()`.
#[must_use]
pub fn with_virtual_allocation_query(
    self: Arc<Self>,
    query: VirtualAllocationQueryCallback,
) -> Arc<Self> {
    Arc::new(Self {
        host: Arc::clone(&self.host),
        frame_sink: Arc::clone(&self.frame_sink),
        event_signaler: self.event_signaler.clone(),
        virtual_allocation_query: Some(query),
    })
}
```

  Ergonomic use: `D3D12RuntimeContext::new(...).with_virtual_allocation_query(query)`. It never mutates a
  shared context and never panics on `Arc::get_mut`.
- `create_runtime_device(&ctx)` passes `ctx.virtual_allocation_query.clone()` into the device.

`device.rs` changes:

- `DeviceState` gains `pub virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>`
  (consistent with `event_signaler`); only literal is in device.rs.
- Refactor constructors without breaking existing ones:
  - `create_device(host)` -> `create_device_with_callbacks(host, None, None)`.
  - `create_device_with_event_signaler(host, event_signaler)` -> `create_device_with_callbacks(host,
    event_signaler, None)`.
  - New `pub fn create_device_with_callbacks(host: Arc<dyn HostGpu>, event_signaler:
    Option<FenceEventSignaler>, virtual_allocation_query: Option<VirtualAllocationQueryCallback>) ->
    ComPtr<ID3D12Device>` containing the current body (including `com_this` registration).
- `lib.rs`: re-export `GuestVirtualAllocation`, `VirtualAllocationQueryCallback`, and
  `create_device_with_callbacks` alongside existing exports (thin re-export lines only).

### 2.3 App wiring (`nyxia-app`)

In `runtime.rs`, add one shared helper and use it in both runtime construction sites:

```rust
/// Adapt `KernelContext`'s tracked guest virtual allocations to the `nyxia-d3d12` query callback.
pub(crate) fn kernel_virtual_allocation_query(
    kernel: &Arc<KernelContext>,
) -> VirtualAllocationQueryCallback {
    let kernel = Arc::clone(kernel);
    Arc::new(move |addr: usize| {
        kernel
            .query_virtual_allocation(addr)
            .map(|info| GuestVirtualAllocation {
                allocation_base: info.allocation_base,
                allocation_size: info.allocation_size,
                region_base: info.region_base,
                region_size: info.region_size,
                committed: info.committed,
                protection: info.protection,
            })
    })
}
```

- `runtime.rs` around line 720: build the query from the same `kernel` used for guest execution and chain
  `.with_virtual_allocation_query(kernel_virtual_allocation_query(&kernel))` on `D3D12RuntimeContext::new(...)`.
- `boot_cli.rs` `init_d3d12_runtime` (line 564): the worker thread shares the same `Arc<KernelContext>` as
  `ctx` (`boot_cli.rs:400`), so chain
  `.with_virtual_allocation_query(crate::runtime::kernel_virtual_allocation_query(kernel))` on the new context.
- `Arc<KernelContext>` is already captured by the existing `event_signaler` closure with `Send + Sync`, so the
  new callback compiles under the same bounds. No lock is held by the bridge when the callback runs; the
  callback locks `allocations` only inside `query_virtual_allocation` and returns a Copy struct.

### 2.4 Fallback when unavailable

- Device built via `create_device` / `d3d12_create_device` (no runtime context callback) or a context created
  without `with_virtual_allocation_query`: slot 48 returns `E_NOTIMPL` cleanly with `*ppvHeap = null`, no panic,
  no host call.
- Callback returns `None` (unknown address): `E_INVALIDARG`.
- App wiring is the only production source of a callback; tests install synthetic callbacks or use
  `kernel_virtual_allocation_query` with a real `KernelContext`.

## 3. Decision 2 — slot 48 ABI, handler, descriptor, host heap mapping

### 3.1 ABI

Public SDK `d3d12.h` (`ID3D12Device3`, line 11368):

```c
virtual HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress(
    _In_ const void *pAddress, REFIID riid, _COM_Outptr_ void **ppvHeap) = 0;
```

Win64: `rcx = this`, `rdx = pAddress`, `r8 = riid`, `r9 = ppvHeap`, `eax = HRESULT`.

- Change `ID3D12DeviceVtbl.open_existing_heap_from_address` to:
  `unsafe extern "win64" fn(*mut c_void, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT`.
- Remove the `hresult_notimpl_stub!(dev_open_existing_heap_from_address, 48, ...)` macro line and the import in
  `device.rs`; implement `dev_open_existing_heap_from_address` in `device.rs` next to `dev_create_heap` /
  `dev_create_placed_resource` (same module gives access to `return_com_interface`, `new_memory_heap`, host
  fields, and `is_active_device`). Slot offset and vtable size are unchanged; `device_vtable_raw_slot_dispatch`
  must remove `48` from its `notimpl_slots` array (its sentinel `ppvHeap = 0x7FFF...` would otherwise be
  dereferenced by the real handler).
- Outer wrapper copies `riid` once into `let riid_copy: Option<GUID>` when non-null (same single-read discipline
  as `win64_d3d12_xbox_create_device`), calls an inner helper, then emits the slot-48 trace once with the final
  HRESULT and returns it. Pass `riid_copy.as_ref().map_or(null, ...)` to `return_com_interface` so the guest
  pointer is not re-read.

### 3.2 Validation order and handler behavior

Exact order in `open_existing_heap_inner`:

1. `trace_device_slot(48, "OpenExistingHeapFromAddress", this)` (first-hit, env-gated).
2. `ppv_heap.is_null()` -> return `E_POINTER` (never dereference anything else; trace).
3. `unsafe { *ppv_heap = null_mut() }` — output is zero on every path after this point.
4. `p_address.is_null()` -> `E_INVALIDARG`.
5. `!is_active_device(this)` -> `E_INVALIDARG` (pointer-value-only registry check; never dereference an unknown
   `this`). Only after this gate call `ID3D12Device::from_raw(this)`.
6. No `dev.state.virtual_allocation_query` -> `E_NOTIMPL`.
7. Clone callback `Arc` (`as_ref().cloned()`), call `query(p_address as usize)` with no bridge locks held; store
   `trace_alloc = Some(geom)` for the trace line. `None` -> `E_INVALIDARG`.
8. Geometry checks (`E_INVALIDARG`): `!geom.committed`; `geom.allocation_base != p_address as usize` (rejects
   every interior offset); `geom.allocation_size == 0`; `geom.allocation_size % 64 KiB != 0`;
   `geom.allocation_base.checked_add(geom.allocation_size).is_none()`.
9. Size bounds: `u64::try_from(geom.allocation_size)` failure, `size > i64::MAX as u64`, or
   `host.features().max_buffer_bytes != 0 && size > max_buffer_bytes` -> `E_OUTOFMEMORY` before calling the host
   (deterministic guard against absurd backing allocations; no host call).
10. `!host.features().placed_resources` -> `E_NOTIMPL`.
11. Build the descriptor (section 3.3), record `trace_desc = Some(desc)`, build
    `MemoryHeapDesc::new(size, MemoryClass::Upload).with_alignment(64 KiB)` and call
    `host.create_heap(&heap_desc)`.
12. Error mapping:
    - `Err(GpuError::OutOfMemory)` -> `E_OUTOFMEMORY` (public docs: insufficient memory);
    - `Err(GpuError::Unsupported(_))` -> `E_NOTIMPL`;
    - `Err(_)` -> `E_FAIL`;
    - no heap object/id is retained on error.
13. `new_memory_heap(Arc::clone(&dev.state.host), heap_id, desc, MemoryClass::Upload)`, then
    `return_com_interface(heap, riid_copy pointer or null, ppv_heap)`.

`return_com_interface` conventions (unchanged): null `riid` -> writes raw heap pointer, `S_OK` (one ref);
non-null `riid` -> delegates to `ComObject::query_interface` which zeroes output, supports
`IID_ID3D12HEAP`/`IID_IUNKNOWN`/`IID_ID3D12OBJECT`/`IID_ID3D12DEVICE_CHILD`/`IID_ID3D12PAGEABLE`, returns
`E_NOINTERFACE` otherwise and drops the local `ComPtr` (which runs `MemoryHeapState::drop` ->
`host.destroy_heap(heap_id)` exactly once, so no leak). The returned interface owns one ref; final `Release`
destroys the heap object and calls `host.destroy_heap`.

### 3.3 Descriptor / flags / properties (public docs + SDK values)

Provenance:

- Microsoft Learn `ID3D12Device3::OpenExistingHeapFromAddress`: "Creates a special-purpose diagnostic heap in
  system memory from an address", "created in system memory and permits CPU access", "wraps the entire
  VirtualAlloc region", "can be used for placed and reserved resources", `E_OUTOFMEMORY` if insufficient memory.
- Microsoft Learn `D3D12_FEATURE_DATA_EXISTING_HEAPS`: heaps created using this feature "only support
  system-memory heaps with cross-adapter properties".
- Windows SDK `um/d3d12.h`: `D3D12_HEAP_TYPE_CUSTOM = 4` (2978), `D3D12_CPU_PAGE_PROPERTY_UNKNOWN = 0` /
  `NOT_AVAILABLE = 1` / `WRITE_COMBINE = 2` / `WRITE_BACK = 3` (2985-2988), `D3D12_MEMORY_POOL_UNKNOWN = 0` /
  `L0 = 1` / `L1 = 2` (2994-2996), `D3D12_HEAP_FLAG_NONE = 0` / `SHARED = 0x1` (3012) /
  `SHARED_CROSS_ADAPTER = 0x20` (3015), `D3D12_HEAP_DESC { SizeInBytes, Properties, Alignment, Flags }`
  (3031-3037), `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT = 65536` (854),
  `D3D12_FEATURE_EXISTING_HEAPS = 22` (2346), `D3D12_FEATURE_DATA_EXISTING_HEAPS { BOOL Supported; }`
  (2692-2695).

Descriptor constructed for the opened heap (also what `ID3D12Heap::GetDesc` returns):

```rust
let desc = D3D12_HEAP_DESC {
    size_in_bytes: size,                       // full allocation_size (entire VirtualAlloc region)
    properties: D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_CUSTOM,            // system-memory custom properties (not DEFAULT/UPLOAD)
        cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, // CPU-cached system RAM matching guest PAGE_READWRITE
        memory_pool_preference: D3D12_MEMORY_POOL_L0,          // system memory pool
        creation_node_mask: 1,                 // single-node device (GetNodeCount == 1)
        visible_node_mask: 1,
    },
    alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, // 64 KiB (65536)
    flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, // 0x21 cross-adapter system-memory heap
};
```

- `types.rs` additions with `///` docs:
  - `D3D12_CPU_PAGE_PROPERTY_UNKNOWN/NOT_AVAILABLE/WRITE_COMBINE/WRITE_BACK: u32 = 0/1/2/3`.
  - `D3D12_MEMORY_POOL_UNKNOWN/L0/L1: u32 = 0/1/2`.
  - `D3D12_HEAP_FLAG_SHARED: D3D12_HEAP_FLAGS = 0x1`; `D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER = 0x20`.
  - `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 64 * 1024`.
  - `D3D12_FEATURE_EXISTING_HEAPS: D3D12_FEATURE = 22`.
  - `D3D12_FEATURE_DATA_EXISTING_HEAPS { pub supported: i32 }` (`#[repr(C)]`, `Clone, Copy, Debug, Default,
    PartialEq, Eq`; Windows `BOOL` is `i32`, matching existing `D3D12_FEATURE_DATA_*` field style).
- Leave `D3D12_HEAP_PROPERTIES::to_memory_class` unchanged (still only DEFAULT/UPLOAD/READBACK) so
  `CreateHeap`/`CreatePlacedResource` behavior for callers is unchanged; pass `MemoryClass::Upload` explicitly
  to `MemoryHeapDesc::new` and `new_memory_heap`. Gantry `MemoryClass::Upload` is the host-visible, coherent,
  system-memory class (`is_host_visible() == true`, VkHost selects host-visible system memory and persistently
  maps it), matching "system memory, CPU accessible" and placed-resource compatibility.
- Add `D3D12_FEATURE_EXISTING_HEAPS` handling to `dev_check_feature_support` (change `_dev` to `dev`):
  size must equal `size_of::<D3D12_FEATURE_DATA_EXISTING_HEAPS>()` else `E_INVALIDARG`; write
  `supported = i32::from(dev.state.host.features().placed_resources && dev.state.virtual_allocation_query.is_some())`
  and return `S_OK`. (Live app with VkHost + callback -> TRUE; direct device with no callback -> FALSE.)
- Note the semantic boundary: the returned heap is host-side system-memory backing of the same size, not a
  zero-copy alias of guest VA. Zero-copy host-pointer identity is explicitly a follow-up slice per issue out-of-scope.

## 4. Decision 3 — `CreatePlacedResource` compatibility after slot 48

Verified from code, no changes needed:

- `dev_create_placed_resource` (slot 29) takes `memory_class = heap.state.memory_class` (we store `Upload`),
  checks `host.features().placed_resources` (VkHost true), converts the resource desc with
  `d3d12_resource_desc_to_gantry(rd, MemoryClass::Upload, state)` -> `BufferDesc::in_memory(Upload)` /
  `TextureDesc::in_memory(Upload)`, and calls `host.create_placed_buffer/create_placed_texture(heap_id, offset,
  &desc)`.
- VkHost's `create_placed_buffer` checks `desc.memory == backing.memory_class` (Upload == Upload), offset
  alignment against buffer requirements and `buffer_image_granularity`, `offset + req.size <= backing.size`
  (the full allocation size), memory-type bits, then binds. `create_placed_texture` checks the same memory
  class before image creation. `buffer_address`/`GetGPUVirtualAddress` are populated as for any other resource;
  `ID3D12Resource::GetHeapProperties` returns the heap's stored custom properties.
- `new_resource` takes `heap.state.desc.properties` and registers Upload resources in `UploadTracker`; drop
  destroys the placed buffer/texture and the heap backing stays alive via Gantry's `Arc<HeapBacking>`.
- `ID3D12Heap::GetDesc` already returns `MemoryHeapState.desc` (`memory_heap_get_desc`), so no `heap.rs`
  changes. `ID3D12Heap` QI already covers `IID_ID3D12HEAP`/`IID_IUnknown`.
- Residual notes (not required for this slice): `ID3D12Heap1` is not modeled in `com.rs`; `dev_create_heap`
  still rejects custom properties because `to_memory_class()` is unchanged; `resource_get_heap_properties`
  reports `heap_flags = 0`. If the live guest next calls `CreatePlacedResource`, the existing upload-class path
  should succeed; a synthetic test with the test host implements `create_placed_buffer` to prove the call path.

## 5. Decision 4 — trace / diagnostics

Add to `trace.rs` (keeping the disabled path allocation-free and env-gated via `d3d12_trace_enabled()`):

```rust
pub fn format_open_existing_heap_trace(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<GUID>,
    allocation: Option<GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
    hr: HRESULT,
) -> String
```

- Emits one line prefixed `[nyxia-d3d12] OpenExistingHeapFromAddress(this=..., pAddress=..., riid=Name {uuid}
  bytes=..., allocationBase=..., allocationSize=..., regionBase=..., regionSize=..., committed=..., heap={size=...,
  align=..., type=4, cpuPage=3, pool=1, flags=0x21}, ) -> hr=0x... (S_OK)`; missing geometry/desc prints
  `allocation=none` / `heap=none`.
- `trace_open_existing_heap_from_address(...)` checks `d3d12_trace_enabled()` first, then uses a
  `static EMITTED: AtomicU32` cap at 64 lines per process (same bounded pattern as
  `trace_xbox_create_device`), then `eprintln!` the formatted line. No guest memory is read; `pAddress` and
  `this` are opaque pointers formatted with `{:p}`.
- Handler calls design: outer wrapper calls the helper exactly once per slot-48 call; `trace_device_slot(48,
  "OpenExistingHeapFromAddress", this)` remains first-hit only. No lock held across trace.
- Unit-test the pure formatter with synthetic values (`0x2000_0000`, etc.) for full geometry/desc and
  none/none paths; add `E_OUTOFMEMORY` assertion to `format_hr_names_known_codes`. Never commit live addresses
  or raw probe output.

## 6. Decision 5 — synthetic clean-room tests

### 6.1 `nyxia-hle` (`tests/pe_and_kernel_tests.rs`)

New test `virtual_allocation_query_reports_full_geometry` using an empty temp dir + `LooseDirVfs::open` +
`default_memory`/`default_clock` (same setup as existing test at line 335):

- `addr = ctx.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)` -> non-zero.
- `query_virtual_allocation(addr)` -> `Some`: `allocation_base == addr`, `allocation_size == 64 KiB`,
  `region_base == addr`, `region_size == 8192` (only the 2 committed pages share the run; proves full allocation
  size differs from `query_virtual_region`'s run size), `committed == true`, `protection == PAGE_READWRITE`.
- Interior `addr + 4096` -> `Some` with same `allocation_base`/`allocation_size`, `committed == true`.
- Reserved tail `addr + 8192` -> `Some` with same `allocation_base`/`allocation_size`, `committed == false`,
  `protection == PAGE_NOACCESS` (verify constant availability or compare against `query_virtual_region`'s
  protection).
- `query_virtual_allocation(0)` and `query_virtual_allocation(usize::MAX)` -> `None`.
- `query_virtual_region(addr)` still returns its prior tuple (no regression).
- `ctx.virtual_free(addr, 0, MEM_RELEASE)` -> `true`; subsequent `query_virtual_allocation(addr)` -> `None`.
- Optional second allocation of exactly 64 KiB with `MEM_RESERVE | MEM_COMMIT` -> `region_size == 65536`.

### 6.2 `nyxia-d3d12` (`tests/open_existing_heap_tests.rs`, new) + small edits

Test host: `MockHost` cannot create heaps (`placed_resources == false`, default `create_heap` returns
`Unsupported`), and `RecordingHost` only forwards to inner without overrides. Define a test-only
`HeapTestHost` in the new test file that owns a `MockHost` (`inner`), a `Features` copy of
`inner.features()` with `placed_resources = true` (or false for capability test), `created: Mutex<Vec<MemoryHeapDesc>>`,
`created_ids: Mutex<Vec<HeapId>>`, `destroyed: Mutex<Vec<HeapId>>`, `placed_buffers: Mutex<Vec<(HeapId, u64,
BufferDesc)>>`, an optional injected `GpuError` for `create_heap`, and an `AtomicU32` heap id counter. Forward all
other required `HostGpu` methods one-line to `self.inner`; override `features`, `create_heap` (record desc;
if fail mode set return `Err(...)`; else mint `HeapId::new(index, 1)` and record id), `destroy_heap` (record id),
`create_placed_buffer` (assert heap id is live, record `(heap, offset, desc)`, mint `BufferId::new(index, 1)`),
`buffer_address` (synthetic `0x1000_0000 + index * 0x10000`), `destroy_buffer` (no-op/record). This wrapper is
test-only; no gantry changes.

Synthetic query helper: closure over a configurable `Option<GuestVirtualAllocation>` keyed by a synthetic
address (e.g., `REGION = 0x2000_0000usize`, never dereferenced). `D3D12RuntimeContext::new(host, FrameSink,
None).with_virtual_allocation_query(query)` -> `enter()` -> create device via
`win64_d3d12_xbox_create_device(null, null, &guid_bytes(&IID_ID3D12DEVICE11), &mut dev_ptr)` (or
`win64_d3d12_create_device`), then call slot 48 through `((*dev.vtbl).open_existing_heap_from_address)(...)`
(and one raw-slot dispatch via `*vtbl.add(48)` typed fn pointer to prove ABI).

Tests:

1. **Success + GetDesc + QI + Release**: 64 KiB committed synthetic allocation -> `S_OK`, prefilled out pointer
   replaced with non-null heap; `GetDesc` equals expected descriptor (size 65536, align 65536, flags 0x21,
   type CUSTOM=4, cpuPage WRITE_BACK=3, pool L0=1, masks 1/1); `HeapTestHost.created == [MemoryHeapDesc { size:
   65536, memory: Upload, alignment: 65536 }]`; `destroyed` empty while alive; QI `IID_ID3D12HEAP` -> S_OK same
   ptr (refcount 2), Release -> 1; QI `IID_IUNKNOWN` -> S_OK same ptr, Release -> 1; bogus IID ->
   `E_NOINTERFACE`, out null, refcount unchanged; final Release -> 0 and `destroyed` contains created heap id
   exactly once.
2. **Null `riid` convention**: null riid -> `S_OK`, raw heap ptr, GetDesc matches; Release destroys heap.
3. **Unsupported `riid`**: bogus GUID -> `E_NOINTERFACE`, `*ppvHeap` null, `created.len() == destroyed.len()`
   (local heap dropped, no leak).
4. **Interior offset**: callback returns `allocation_base = REGION` while `pAddress = REGION + 0x1000`
   (`committed = true`) -> `E_INVALIDARG`, out null, no `create_heap`, no `destroy_heap`.
5. **Unknown address**: callback returns `None` -> `E_INVALIDARG`, out null, no host calls.
6. **Uncommitted**: callback returns `allocation_base = pAddress`, `committed = false` -> `E_INVALIDARG`, no
   host calls. Also reserved-only via real KernelContext wiring is covered in 6.3.
7. **Null args / invalid device**: null `ppvHeap` -> `E_POINTER`; null `pAddress` with valid out -> `E_INVALIDARG`
   and prefilled out zeroed; null `this` or non-device sentinel `this` (e.g. `0x1000usize as *mut c_void`,
   never dereferenced thanks registry gate) -> `E_INVALIDARG`, out zeroed, no callback/host call.
8. **Missing callback**: context created with `D3D12RuntimeContext::new(...)` (no query) -> device -> slot 48
   -> `E_NOTIMPL`, out null, no host call. Also `create_device(host)` directly -> `E_NOTIMPL`.
9. **Capability gate**: context with plain `MockHost` + synthetic query (no `placed_resources`) -> `E_NOTIMPL`,
   out null, no host call.
10. **Host heap failure**: `HeapTestHost` fail mode `GpuError::OutOfMemory` -> `E_OUTOFMEMORY`; `Unsupported` ->
    `E_NOTIMPL`; `InvalidArgument` -> `E_FAIL`; each: out null, `created` recorded one attempt, `destroyed`
    empty, no heap object registration.
11. **Huge backing cap**: geometry with `allocation_size = host.features().max_buffer_bytes + 64 KiB` (and a
    non-64-KiB-aligned / zero-size variant) -> `E_OUTOFMEMORY` (respectively `E_INVALIDARG`), out null,
    `created` empty (host never called).
12. **Placed resource compatibility**: on success heap, call slot 29 `CreatePlacedResource` with a buffer desc
    (e.g., 256 bytes, offset 0) -> `S_OK`, non-null resource, `HeapTestHost.placed_buffers` has one entry with
    `heap == created heap id`, offset 0, `desc.memory == MemoryClass::Upload`, size 256; `ID3D12Resource::GetDesc`
    round-trips; release resource then heap (`destroyed` once).
13. **CheckFeatureSupport `D3D12_FEATURE_EXISTING_HEAPS`**: with HeapTestHost + callback -> `S_OK`,
    `supported == 1`; with `MockHost` direct device (no callback) -> `S_OK`, `supported == 0`; wrong size ->
    `E_INVALIDARG`.
14. **Existing regression edits**: remove `48` from `notimpl_slots` in
    `tests/xbox_device_tests.rs:818-821`; keep slot offset assertion; existing tests otherwise compile/pass. Add
    numeric parity assertions for new constants (`WRITE_COMBINE == 2`, `WRITE_BACK == 3`, `L0 == 1`,
    `SHARED == 0x1`, `SHARED_CROSS_ADAPTER == 0x20`, `D3D12_FEATURE_EXISTING_HEAPS == 22`,
    `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT == 65536`) either in the new file or `types.rs` tests.
15. **Trace formatter unit tests** in `trace.rs` (synthetic values; assert fields and `S_OK`/`E_INVALIDARG`
    names, and `format_hr(E_OUTOFMEMORY)`).

### 6.3 `nyxia-app` (`runtime.rs` tests)

Add test `kernel_virtual_allocation_query_reports_full_allocation_geometry`:

- `TempDir::new("heap-query")` (existing helper), `LooseDirVfs::open`, `default_memory`/`default_clock`, create
  `KernelContext`, `addr = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)`.
- `let query = kernel_virtual_allocation_query(&kernel);`
- `query(addr)` -> `Some(GuestVirtualAllocation)` with `allocation_base == addr`, `allocation_size == 65536`,
  `region_base == addr`, `region_size == 8192`, `committed == true`, `protection == PAGE_READWRITE` (use
  `nyxia_hle::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE}` constants); `query(addr + 4096)` still has
  `allocation_base == addr` (bridge rejects interior); `query(0)` / `query(usize::MAX)` -> `None`.
- Optionally build `D3D12RuntimeContext::new(MockHost, sink, None).with_virtual_allocation_query(query)` and
  assert `ctx.virtual_allocation_query.is_some()`; the `D3D12RuntimeContext::new` 3-arg path stays covered by
  existing tests.

## 7. Decision 6 — exact file-touch matrix

| File | Action | Notes |
|---|---|---|
| `designs/m8j-open-existing-heap-plan.md` | **Create** | This plan (planner only) |
| `crates/nyxia-hle/src/kernel.rs` | Modify | Add `VirtualAllocationInfo` + `query_virtual_allocation` (poison-tolerant, full allocation geometry + run) |
| `crates/nyxia-hle/src/lib.rs` | Modify | Re-export `VirtualAllocationInfo` in existing `pub use kernel::{...}` |
| `crates/nyxia-hle/tests/pe_and_kernel_tests.rs` | Modify | New allocation-query geometry/free/unknown test |
| `crates/nyxia-d3d12/src/exports.rs` | Modify | `GuestVirtualAllocation`, `VirtualAllocationQueryCallback`, context field/init None, `with_virtual_allocation_query`, pass to device |
| `crates/nyxia-d3d12/src/device.rs` | Modify | Slot 48 vtable field real signature, `DeviceState.virtual_allocation_query`, `create_device_with_callbacks`, slot 48 handler + validation + desc + host heap + feature-support arm |
| `crates/nyxia-d3d12/src/device_stubs.rs` | Modify | Remove slot 48 `hresult_notimpl_stub!` line (and stale doc claim if any); leave other stubs |
| `crates/nyxia-d3d12/src/types.rs` | Modify | Heap CPU page/memory pool/flags/64 KiB alignment + `D3D12_FEATURE_EXISTING_HEAPS`/`D3D12_FEATURE_DATA_EXISTING_HEAPS` constants/type with docs |
| `crates/nyxia-d3d12/src/trace.rs` | Modify | `format_open_existing_heap_trace`, capped `trace_open_existing_heap_from_address`, tests |
| `crates/nyxia-d3d12/src/lib.rs` | Modify | Thin re-export lines: `GuestVirtualAllocation`, `VirtualAllocationQueryCallback`, `create_device_with_callbacks` |
| `crates/nyxia-d3d12/tests/open_existing_heap_tests.rs` | **Create** | Slot 48/callback/heap/placed/feature tests + test-only `HeapTestHost` |
| `crates/nyxia-d3d12/tests/xbox_device_tests.rs` | Modify | Remove `48` from `notimpl_slots`; keep slot offset/layout assertions |
| `crates/nyxia-app/src/runtime.rs` | Modify | `kernel_virtual_allocation_query` helper, chain query on context creation, helper test |
| `crates/nyxia-app/src/boot_cli.rs` | Modify | `init_d3d12_runtime` chains `.with_virtual_allocation_query(crate::runtime::kernel_virtual_allocation_query(kernel))` |
| `crates/nyxia-d3d12/src/heap.rs` | **Untouched** | Existing `new_memory_heap`, `GetDesc`, IIDs, `destroy_heap` sufficient |
| `crates/nyxia-d3d12/src/resource.rs` | **Untouched** | `CreatePlacedResource` path already uses `heap.state.memory_class` |
| `crates/nyxia-d3d12/src/com.rs` | **Untouched** | IIDs/ComObject/query_interface already support `ID3D12Heap`/`IUnknown` |
| `crates/nyxia-d3d12/src/device_registry.rs` | **Untouched** | Reuse existing pointer-only `is_active_device` gate |
| `crates/nyxia-d3d12/src/{allocator,blob,cmdlist,dxbc,dxgi,dxil,fence,pipeline,queue,root_sig,shader,xbox_device}.rs` | **Untouched** | No ABI/layout changes there |
| `crates/nyxia-d3d12/tests/{mock_bridge_tests,dxgi_tests,dxbc_tests,dxil_tests,vk_bridge_e2e}.rs`, `tests/fixtures/**` | **Untouched** | Existing `D3D12RuntimeContext::new` 3-arg calls still compile; CreateHeap E_NOTIMPL expectations unchanged |
| `crates/nyxia-app/src/{bench,demo3d,main,...}.rs` | **Untouched** | Only runtime/boot_cli construct the D3D12 runtime context |
| `crates/nyxia-os/**`, `nyxia-vfs/**`, `nyxia-pack/**` | **Untouched** | No changes needed |
| `Cargo.toml`, `Cargo.lock`, crate `Cargo.toml`s, `THIRD_PARTY.md`, CI | **Untouched** | Std-only, no new deps, no gantry edits |

Implementation order: types/constants; `nyxia-hle` query method + test; `nyxia-d3d12` exports callback API + device constructor/state; slot 48 handler + trace; `nyxia-app` wiring + helper test; `nyxia-d3d12` new tests + `xbox_device_tests` list edit; gates; live scratch probe.

## 8. Invariants, failure/refusal table, formal-soundness checklist

### 8.1 Invariants

- **I1 Pointer safety**: slot 48 never dereferences `pAddress` (only casts to `usize`/callback key), never
  dereferences `this` before `is_active_device(this)` is true, never reads guest memory; `ppvHeap` is written only
  when non-null; `riid` is read once into a local copy when non-null.
- **I2 Output contract**: null `ppvHeap` -> `E_POINTER`; non-null `ppvHeap` is zeroed before any check that can
  fail; success writes once through `return_com_interface`/QI; every failure leaves `*ppvHeap == null`.
- **I3 Full-allocation semantics**: `pAddress` must equal `allocation_base`; interior offsets rejected; heap size
  is the full `allocation_size` (not contiguous `region_size`); reserved-only/uncommitted page rejected;
  allocation base/size checked for overflow and 64 KiB granularity.
- **I4 Lock discipline**: `KernelContext::query_virtual_allocation` holds `allocations` only for its lookup/scan
  and recovers from poison; bridge holds no lock during callback, host `create_heap`/`destroy_heap`, descriptor
  construction, or trace; device callback is cloned before invocation.
- **I5 Host boundary**: heap creation occurs only after all validation; host `placed_resources == false` ->
  `E_NOTIMPL`; `max_buffer_bytes` cap (when nonzero) and `i64::MAX` cap -> `E_OUTOFMEMORY` without host call;
  host `OutOfMemory` -> `E_OUTOFMEMORY`, `Unsupported` -> `E_NOTIMPL`, other -> `E_FAIL`; no heap handle retained
  on error.
- **I6 Descriptor truth**: `HeapTestHost` receives `MemoryHeapDesc { size = allocation_size, memory = Upload,
  alignment = 65536 }`; `GetDesc` returns the exact `D3D12_HEAP_DESC` (size, CUSTOM/WRITE_BACK/L0/masks 1/1,
  alignment 64 KiB, flags 0x21); no mutation of desc after creation.
- **I7 Lifecycle**: each successful call creates exactly one host heap and one COM heap object refcount 1; QI
  adds/removes refs normally; unsupported riid drops local ref -> `destroy_heap` once; final Release ->
  `destroy_heap` once; no global heap registry/leak; error paths never call `destroy_heap`.
- **I8 Compatibility**: vtable slot 48 field type matches Win64 ABI and offset/size (384/1152 unchanged);
  `D3D12RuntimeContext::new` and `create_device`/`create_device_with_event_signaler` signatures unchanged;
  `nyxia-d3d12` has no dependency on `nyxia-hle`; `CreateHeap`/`CreatePlacedResource`/existing tests unchanged in
  behavior.

### 8.2 Failure/refusal table

| Condition | HRESULT | `*ppvHeap` | Host heap | Notes |
|---|---|---|---|---|
| `ppvHeap == null` | `E_POINTER` | n/a | none | no further deref |
| `pAddress == null` | `E_INVALIDARG` | null | none | output zeroed first |
| `this` null / not live registered device | `E_INVALIDARG` | null | none | registry pointer-value gate |
| no query callback on device/context | `E_NOTIMPL` | null | none | direct `create_device`/no-builder context |
| callback `None` (unknown address) | `E_INVALIDARG` | null | none | no host call |
| geometry `committed == false` | `E_INVALIDARG` | null | none | reserved/uncommitted page |
| `pAddress != allocation_base` (interior offset) | `E_INVALIDARG` | null | none | full-region wrap rule |
| size 0 / not 64 KiB multiple / base+size overflow | `E_INVALIDARG` | null | none | malformed callback geometry |
| size > `max_buffer_bytes` (nonzero) or > `i64::MAX` | `E_OUTOFMEMORY` | null | none | absurd backing guard |
| host `placed_resources == false` | `E_NOTIMPL` | null | none | MockHost/unsupported host |
| host `create_heap` `OutOfMemory` / `Unsupported` / other | `E_OUTOFMEMORY` / `E_NOTIMPL` / `E_FAIL` | null | none | no leak |
| `riid` unsupported | `E_NOINTERFACE` | null | created then destroyed | QI convention, no leak |
| `riid` null | `S_OK` | raw heap ptr | created | returns `ID3D12Heap` pointer |
| valid `riid` (`IID_ID3D12HEAP`/`IID_IUnknown` family) | `S_OK` | heap ptr (+1 ref) | created | final Release destroys |
| callback missing on `CheckFeatureSupport(EXISTING_HEAPS)` | `S_OK` | n/a | n/a | `supported = 0`; `1` when host+callback |

### 8.3 Formal-soundness checklist

- [ ] Slot 48 field type is real `(this, pAddress, riid, ppvHeap)` `extern "win64"`; slot offset 384 / vtable size 1152 / `ComVtable` compile; remove `48` from generic `notimpl_slots` sentinel test.
- [ ] `riid` copied once; null/unsupported handled via `return_com_interface` + QI; null output path returns `E_POINTER` before any deref; non-null output zeroed on every non-success path.
- [ ] `this` validated via pointer-only `is_active_device` before `from_raw`; unknown/sentinel `this` never dereferenced; `pAddress` never dereferenced.
- [ ] Callback clone + invocation happens with no bridge lock; `KernelContext::query_virtual_allocation` locks only `allocations`, uses `unwrap_or_else(|e| e.into_inner())`, returns full `allocation_base/allocation_size` plus contiguous `region_base/region_size`/`committed`/`protection`, and drops lock before return.
- [ ] Interior offset (`pAddress != allocation_base`), unknown address, and uncommitted geometry all return `E_INVALIDARG` with no host call; full allocation size (not run size) is used for the heap.
- [ ] Size guard (`max_buffer_bytes`, `i64::MAX`, 64 KiB granularity, overflow) returns `E_OUTOFMEMORY`/`E_INVALIDARG` before host call; host errors map to `E_OUTOFMEMORY`/`E_NOTIMPL`/`E_FAIL`; no heap id retained on error.
- [ ] Descriptor matches public docs/SDK values (`size_in_bytes`, alignment 65536, CUSTOM, WRITE_BACK, L0, node masks 1/1, flags SHARED|SHARED_CROSS_ADAPTER=0x21); `GetDesc` returns it; `new_memory_heap` uses `MemoryClass::Upload`; `to_memory_class`/`CreateHeap`/`CreatePlacedResource` behavior unchanged.
- [ ] Success test asserts `MemoryHeapDesc` exactly (`size`, Upload, alignment), GetDesc fields, QI `ID3D12Heap`/`IUnknown`, refcounts, and `destroy_heap` exactly once on final Release; unsupported-riid and failure tests assert no leak.
- [ ] Existing `CreatePlacedResource` path verified by synthetic placed-buffer test (Upload class matches, offset/bounds forwarded to `create_placed_buffer`), and `CheckFeatureSupport(EXISTING_HEAPS)` size-checked TRUE/FALSE behavior covered.
- [ ] `nyxia-app` `runtime.rs` and `boot_cli.rs` both install `kernel_virtual_allocation_query` on their `D3D12RuntimeContext`; helper test proves full allocation geometry vs region run, interior base, and `None` outside allocations; existing 3-arg `D3D12RuntimeContext::new` tests compile unchanged.
- [ ] Trace helper gated by `NYXIA_TRACE_D3D12` (OnceLock), capped at 64, no formatting when disabled, no guest memory read; pure formatter tests use synthetic values only; no raw probe logs/addresses/title names/paths/session IDs committed.
- [ ] `python -I tools/privacy_scan.py .` -> `0 hit(s)`; all local gates pass; live scratch probe shows slot 48 `S_OK`, trace with pAddress/region base+size/heap desc/hr, zero `[nyxia-veh]` host/external faults and no guest `ACCESS_VIOLATION`, then next public slot boundary or timeout (summary only in PR).

### 8.4 Local gates (author, under workstation locks)

From repo root on `feat/127-m8j-open-heap` (`cpu-heavy.lock` around cargo commands, `heavy.lock` around GPU smoke/probe; never commit logs):

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace --locked
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
cargo run --release -p nyxia-app -- --smoke --device 0 --validation
```

`privacy_scan.py .` must report `0 hit(s)`. No visual-regression contract applies (no rendering/GUI code changed).
Note: per workspace guidance use `cargo fmt --all` only for formatting touched files as needed; verify `cargo fmt
--all -- --check` passes.

### 8.5 Live scratch probe expectation (scratch-only logs; privacy-safe summary in PR)

Build release and run `--boot-probe <local.szvd> --stage entry --timeout-ms 15000 --trace-hle` with
`NYXIA_TRACE_D3D12=1`, redirecting logs outside the repo under `heavy.lock`. Report only the privacy-safe
sequence in the PR.

- Prior sequence still observed through `D3D12XboxCreateDevice(..., IID_ID3D12Device11) -> S_OK`, QI -> `S_OK`,
  slot 26 `GetCustomHeapProperties`, slot 8 `CreateCommandQueue`, slot 36 `CreateFence`, queue/fence QIs.
- New: `ID3D12Device.slot[48] OpenExistingHeapFromAddress` and `[nyxia-d3d12] OpenExistingHeapFromAddress(...)
  -> hr=0x00000000 (S_OK)` with pAddress, allocationBase/Size, regionBase/Size, committed, heap desc summary
  (size, align 65536, type 4, cpuPage 3, pool 1, flags 0x21).
- Then observe heap `GetDesc`/next D3D12 device slot trace (e.g., slot 28/29 or another public slot name) and the
  next guest breakpoint or flushed timeout; do not paste raw logs/addresses/title names into the PR.
- Zero `[nyxia-veh]` host/external fault lines and no guest `ACCESS_VIOLATION`.

## 9. Pitfalls found in code

1. **Slot 48 sentinel test would crash**: `tests/xbox_device_tests.rs:816-834` passes `usize::MAX`/`0x7FFF...` as
   all four args to every `notimpl_slots` entry. Removing 48 from that list is mandatory; the new handler
   dereferences `ppvHeap` only when non-null, and tests must pass a valid out pointer.
2. **`MockHost` cannot prove success**: `MockHost` has `placed_resources == false` and only inherits the default
   `create_heap` `Unsupported("placed resources")`; a test wrapper (`HeapTestHost`) that overrides
   `features`/`create_heap`/`destroy_heap`/`create_placed_buffer`/`buffer_address`/`destroy_buffer` and forwards
   the remaining `HostGpu` methods to `MockHost` is required. Do not edit Gantry or add a dependency.
3. **`query_virtual_region` is a run, not the allocation**: it returns `region_size` (e.g., 8192 for an 8 KiB
   commit inside a 64 KiB reservation), so slot 48 must use the new `query_virtual_allocation` full
   `allocation_size` and reject `pAddress != allocation_base`; otherwise the heap would be undersized or accept
   interior pointers.
4. **`D3D12_HEAP_TYPE_CUSTOM` is not mapped by `to_memory_class`**: `dev_create_heap` would reject our
   descriptor (`None` -> `E_INVALIDARG`) if slot 48 reused it. Pass `MemoryClass::Upload` directly to
   `MemoryHeapDesc::new` and `new_memory_heap`; keep `to_memory_class` unchanged for existing CreateHeap behavior.
5. **`D3D12RuntimeContext::new` must stay 3-arg**: `boot_cli.rs`, `runtime.rs`, `xbox_device_tests.rs`,
   `mock_bridge_tests.rs`, and `dxgi_tests.rs` all call it; add a field initialized to `None` and a chaining
   builder instead of changing `new`. `with_virtual_allocation_query` returns a new `Arc` and must be called
   before `enter()`.
6. **Single `riid` read / null riid convention**: `return_com_interface` treats null `riid` as "return raw
   pointer with `S_OK`", not an error; preserve that convention. Unsupported riid must drop the newly created heap
   so `MemoryHeapState::drop` calls `destroy_heap` (no leaked host heap).
7. **Query callback lifetime/send**: clone the `Arc` callback out of `DeviceState` before invoking; closure
   captures `Arc<KernelContext>` and must remain `Send + Sync`; do not call the callback while holding the
   `allocations` lock (the method itself locks/scans and returns a Copy struct).
8. **Huge backing allocation guard**: a reserved-only guest region can be many GiB; `VkHost::create_heap` maps
   `desc.size` with `vkAllocateMemory` and persistently maps Upload memory. Reject sizes over
   `host.features().max_buffer_bytes` (when nonzero) / `i64::MAX` with `E_OUTOFMEMORY` before calling the host;
   this also makes the OOM path deterministic and testable with `HeapTestHost` without real allocations.
9. **Trace formatting**: keep the disabled path free of formatting/allocation; cap emissions at 64; format
   `pAddress`/`this` as opaque pointers; never dereference guest-provided pointers; use copied `GUID` bytes in
   the trace; keep test addresses synthetic.
10. **`CheckFeatureSupport` currently binds `_dev`**: change to `dev` before using
    `dev.state.virtual_allocation_query`/host features in the new `D3D12_FEATURE_EXISTING_HEAPS` arm; existing
    feature arms and sizes stay unchanged.
11. **Privacy/Clean-room**: no probe logs, real addresses, title/archive names, machine paths, session IDs, or
    third-party/emulator content in code/plan/PR; only public docs/SDK constants and local MIT Gantry semantics
    are cited.

## 10. Follow-up addendum: device origin discriminator and Xbox-origin slot 48

- Live clean-room observation on a device created through `D3D12XboxCreateDevice`: slot 48 is called with
  `(this, desc_ptr, IID_ID3D12CommandQueue, ppv_queue)`, and the first 16 bytes at `desc_ptr` follow the
  standard `D3D12_COMMAND_QUEUE_DESC` field order (`Type`, `Priority`, `Flags`, `NodeMask`). The console
  slot-48 method is the command-queue creation extension (`CreateCommandQueueX`, listed in the public Xbox
  D3D12 API surface) and maps identity-wise onto the 16-byte public descriptor consumed by `new_command_queue`.
- `DeviceState` carries `DeviceOrigin { Windows, Xbox }`. Existing constructors (`create_device`,
  `create_device_with_event_signaler`, `create_device_with_callbacks`) and `D3D12CreateDevice` create
  Windows-origin devices on the public 80-slot vtable; `D3D12XboxCreateDevice` creates Xbox-origin devices on
  a vtable whose slot 48 is the console `CreateCommandQueueX` handler. All other public slots and the 64-slot
  discovery region are shared.
- Sections 2-6 of this plan (slot-48 `OpenExistingHeapFromAddress`, the `CheckFeatureSupport(EXISTING_HEAPS)`
  result and the 14 synthetic slot-48 tests) remain Windows-origin only. `CheckFeatureSupport(EXISTING_HEAPS)`
  reports `TRUE` only for Windows-origin devices with `placed_resources` and an installed allocation query.
- Xbox slot 48 validation: null `ppv_queue` -> `E_POINTER`; non-null `*ppv_queue` zeroed once; null `desc_ptr`
  -> `E_INVALIDARG`; live-device registry and Xbox-origin gate -> `E_INVALIDARG`; unaligned bounded 16-byte
  `D3D12_COMMAND_QUEUE_DESC` read; `new_command_queue` + `return_com_interface` (null `riid` raw pointer,
  unsupported `riid` `E_NOINTERFACE`, queue dropped on refusal, no heap handler). Trace is a gated, capped
  `CreateCommandQueueX` line with the parsed descriptor summary and HRESULT.
- `ResourceInner`/`new_resource` carry `heap_flags`; placed resources report the bound heap's `desc.flags`
  through `ID3D12Resource::GetHeapProperties` (the diagnostic heap's `0x21`), while committed and swapchain
  resources keep `0`.
- Clean-room provenance for this addendum: public Microsoft docs/SDK metadata, repo code, and live guest
  argument observation only; no raw observed values or addresses are committed.
