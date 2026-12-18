# XMem Allocation Hooks and Guest-Backed Committed Resources Plan (issue #183)

## 1. Scope, provenance, and verified baseline

Base: `fix/183-xmem-allocation-hooks` at `0f6ca51` (`main`). This 0-CPU Planner read only
repository source, the pinned public MIT Gantry crate interfaces, public Win32/Win64 and Xbox GDK
documentation facts summarized below, and the privacy-safe issue #183 contract. No builds, tests,
GPU runs, locks, commits, pushes, or writes outside this plan were performed.

The fix is generic GDK contract behavior, not a title-specific workaround: titles that export the
public allocation-hook table get their title routines invoked by `XMemAlloc`/`XMemFree`, and
committed D3D12 resources request their memory through the same guest allocator so the title's
memory accounting remains coherent. Titles without hooks keep the existing behavior.

### 1.1 Public and privacy-safe observed contract

- Public GDK XMem: `XMemAlloc(size, attributes)` and `XMemFree(address, attributes)` call the title
  routines exported through the data symbol `__XMemAllocationHooks__` (set with
  `XMEM_SET_ALLOCATION_HOOKS(AllocRoutine, FreeRoutine)`), as two routine pointers in macro
  argument order: `alloc(size, attributes) -> void*` and `free(address, attributes) -> void`.
  Both hooks should be provided. `XMemAllocDefault`/`XMemFreeDefault` are system default allocators
  and never call title hooks; titles may call them from inside their hooks.
- Public `XALLOC_ALLOCATOR_IDS`: `eXALLOCAllocatorId_D3D = 128`; allocator id occupies attribute
  bits 16..23 (`(attributes >> 16) & 0xff`).
- Privacy-safe observed guest behavior: the exported alloc hook reads the title hook table per
  call, dispatches by allocator id, walks matching callbacks, and chains unmatched entries to a
  bare jump to the default import. The free side chains to the default free path or its table.
  The title pool hook is registered at allocator id 128 and requires
  `(attributes & 0xc000) == 0x8000` for its handling branch (2 MiB page class; class 1 is 64 KiB,
  `0x4000`). On its first matching request it reserves a 64 MiB pool (82 MiB on some hardware)
  through the underlying default allocation and bump-allocates resource requests rounded to
  64 KiB (`(size + 0xffff) & ~0xffff`). Back-buffer creation then asserts that less than 2 MiB of
  the 64 MiB pool remains.
- After issue #182, two back-buffer slot-127 `CreateCommittedResource3` calls succeed and
  `CreateRenderTargetView` runs, but the pool counter never moves because the hook table is never
  read or invoked by HLE and committed resources never request memory through the title
  allocator.

### 1.2 Verified repository baseline

- `crates/nyxia-hle/src/gamecore.rs`: `win64_xmem_alloc`/`win64_xmem_free` back all four exports
  (`XMemAlloc`/`XMemAllocDefault` and `XMemFree`/`XMemFreeDefault` alias the same thunks around
  `xmem_alloc_inner`/`XMEM_STATE`). `xmem_alloc_inner` uses `alloc_zeroed` with
  `XMEM_ALIGNMENT = 64`; `XMEM_STATE` tracks `allocs: HashMap<usize, usize>`,
  `allocated_virtual_bytes`, and peak; `allocs` is also queried by `XMemVirtualQuery`/statistics.
  Physical-page/map helpers are separate and stay unchanged.
- `crates/nyxia-hle/src/modules.rs`, `kernel.rs`, `tls_bridge.rs`: `ModuleManager` owns loaded
  images (`pe().exports` with `ExportSymbol { name, rva, forwarder }`, `image_size()`, `load_order`,
  `primary_module`), with no guest data-export resolver yet. `KernelContext` owns private
  `Arc<dyn HostMemory>`, modules, TLS; guest callbacks from host thunks enter guest TLS with
  `GuestTlsExecScope::enter()` (RAII Drop restores host TLS, including nesting), as in
  `gdk.rs`/`user32.rs`.
- `crates/nyxia-d3d12/src/exports.rs`: `D3D12RuntimeContext` has host/frame sink/event signaler/
  optional `VirtualAllocationQueryCallback` and `with_virtual_allocation_query`;
  `create_runtime_device` threads callbacks into `create_device_with_callbacks_and_origin`.
- `crates/nyxia-d3d12/src/device.rs`: `DeviceState` holds callbacks/registries.
  `dev_create_committed_resource` (slot 27) and `xbox_create_committed_resource3_inner` (slot 127)
  create only host `create_buffer`/`create_texture` backing. Slot 127 validates shape/layouts/
  console flags, returns `S_FALSE` on capability probe (`ppvResource == null`) before host work,
  reads `riidResource` once, maps host errors via `map_resource_host_error`, and inserts
  `buffer_addrs` only on `S_OK`. Slot 27 maps any host create error to `E_FAIL`, inserts buffer
  addresses before `new_resource`, and calls `return_com_interface`. Slot 25
  `dev_get_resource_allocation_info` returns host `*_memory_requirements`; slot 38
  `dev_get_copyable_footprints` implements public pitch/placement math. Placed/reserved handlers
  (slots 75/76/77/78/133) are separate.
- `crates/nyxia-d3d12/src/resource.rs`: `ResourceInner` owns host handle, desc, heap properties,
  memory class, GPU address, reserved flag, and `shadow: Mutex<Option<ShadowBuffer>>` for
  host-visible `Map`/`Unmap`. `UploadTracker` keeps `Weak` entries and flushes mapped Upload shadow
  before submit. `Drop` immediately calls host `destroy_buffer`/`destroy_texture`; `new_resource`
  has a fixed signature shared by committed, placed, reserved, and DXGI paths.
- `crates/nyxia-app/src/runtime.rs` and `boot_cli.rs` both create `D3D12RuntimeContext` before
  `load_module` and install only `with_virtual_allocation_query`. The live entry probe uses
  `boot_cli.rs` (`init_d3d12_runtime`, worker entry launch); both paths must be wired.
- Pinned public Gantry `HostGpu`: `host_memory_import_alignment() -> Option<u64>` defaults `None`;
  `unsafe fn import_host_buffer(desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId>`
  requires a committed, alignment-matching, non-overlapping host range that stays valid until
  after `destroy_buffer` returns **and** all GPU submissions that could access it complete, with
  external synchronization. VkHost uses `VK_EXT_external_memory_host`, requires host pointer and
  `desc.size` multiples of the import alignment, records the host pointer as the buffer mapping,
  and binds a `VkBuffer` to that host memory with no fresh device allocation. VkHost
  `destroy_buffer` destroys immediately when not mapped; `HostGpu` requires callers to have waited
  for submissions using the buffer. `wait_idle` calls `vkDeviceWaitIdle` and advances deferred
  releases. `HostMemory` backends commit zero pages lazily (Windows `VirtualAlloc(MEM_COMMIT)`,
  Linux anonymous mapping + `mprotect`) without touching physical pages.

## 2. HLE XMem hook contract

### 2.1 Split the four exports

| Export | Behavior |
|---|---|
| `XMemAlloc` | If a complete title hook pair is resolved and per-thread hook depth is 0, invoke title `alloc(size, attributes)`. Null result returns null (no silent default fallback; the hook was authoritative). If hooks are absent/incomplete, no active `KernelContext`, or depth > 0, route to the host default allocator. |
| `XMemAllocDefault` | Always host default allocator; never reads or invokes title hooks; preserves tracked default allocation behavior. |
| `XMemFree` | Null address is a no-op (do not invoke a hook). If complete hooks are resolved and depth is 0, invoke title `free(address, attributes)` (including for pointers HLE did not allocate; the title routes/chains them). If hooks are absent/incomplete, no active `KernelContext`, or depth > 0, route to host default free. |
| `XMemFreeDefault` | Always host default free; never reads or invokes title hooks. |

A partial table (one entry zero) is treated as absent for **both** operations so allocations and
frees always stay on one paired allocator; no cross-routing between title and default. Both entries
are freshly loaded per call, so a title may install or rewrite the pair after load. `alloc` hook
failure (null) never causes a default allocation and never produces a free call for the failed
pointer.

### 2.2 Resolving and reading the guest hook table

Add a `ModuleManager` helper (roughly `guest_export_table_pair(symbol: &str) -> Option<(u64, u64)>`)
that, under its existing state lock:
1. Checks the primary executable module first, then loaded guest modules in deterministic
   `load_order` (skipping duplicates), for an exported symbol named `__XMemAllocationHooks__` with
   `forwarder.is_none()` and `rva != 0`.
2. Validates that the export RVA plus 16 bytes lies inside `image_size()` (checked arithmetic), then
   reads the two `u64` entries with unaligned reads from the mapped image while the image is pinned
   by the module record.
3. Releases the lock and returns the pair. No guest code runs while the lock is held. If the symbol
   is missing, forwarded, out of bounds, or either entry is zero, hook dispatch treats it as
   absent/incomplete.

No cached pointer or `nyxia-app`-supplied hook-table address is needed: HLE resolves from the
loaded modules at call time, which also covers hooks called during `load_module` init and dynamic
table rewrites. HLE reads only the two public routine slots; it never inspects private guest
fields.

### 2.3 ABI, TLS, depth guard, and lock discipline

- Alloc hook type: `unsafe extern "win64" fn(size: usize, attributes: u64) -> *mut c_void`.
  Free hook type: `unsafe extern "win64" fn(address: *mut c_void, attributes: u64)`. Call only
  when the function pointer is non-null; check the returned pointer before use.
- Per-thread hook-depth guard: a `thread_local! Cell<u32>` with an RAII `HookDepthGuard`. Before
  invoking a title hook, if depth > 0 route directly to the default path instead; otherwise
  increment depth, invoke the hook, and decrement on Drop. If TLS access is unavailable, treat
  depth as > 0 and route default. The same guard covers both alloc and free hooks, so an alloc hook
  that calls `XMemFree`/`XMemAlloc` (or a free hook that allocates) routes nested calls to the
  default allocator and cannot recurse into title hooks. Different threads have independent depth
  (title hooks on another thread may run normally; HLE holds no global hook lock).
- TLS transition: at depth 0, create `let _depth = HookDepthGuard::enter(); let _exec =
  crate::tls_bridge::GuestTlsExecScope::enter();` immediately before calling guest code. Drop order
  restores host TLS before decrementing depth. Do not enter a guest TLS scope for default allocator
  host code. On nested guest hook -> HLE -> guest hook chains, existing bridge/scope nesting
  restores host/guest TLS on every return; RAII guards also restore state on host unwinding and
  error paths. No `catch_unwind` or ABI-unwinding behavior is added.
- No HLE lock (`XMEM_STATE`, `ModuleManager` state, TlsManager, handles, etc.), device/registry/COM
  lock, or host lock is held across a title hook call. The table pair is copied and the lock is
  released before entering guest code. The default allocator locks `XMEM_STATE` only to insert or
  remove a map entry; backing reserve/commit/release happens outside the lock.

### 2.4 Attribute policy and default allocator backing

- Public/observed attributes only: allocator id `128` in bits 16..23 (`128u64 << 16`), observed
  page-size class bits 14..15 (`0x4000` class 1 = 64 KiB, `0x8000` class 2 = 2 MiB), all other
  bits zero; no private cache/protection fields. D3D helper: `(128u64 << 16) | if size >=
  2 * 1024 * 1024 { 0x8000 } else { 0x4000 }` with Section 3.2 footprint. Guest `XMemAlloc`
  attributes pass unchanged to title hooks; HLE default uses only page-class bits for alignment
  and ignores allocator id.
- Default allocator alignment/backing: class 2 -> 2 MiB; class 1 -> 64 KiB; otherwise 64 bytes
  for small legacy calls, but >= 64 KiB size or `HostMemory` use takes at least 64 KiB alignment
  (power of two) so title pool bases/guest pointers meet 64 KiB/2 MiB page-class expectations and
  typical `VK_EXT_external_memory_host` alignments. With an active `KernelContext` supplying
  `HostMemory` and alignment or size >= 64 KiB, reserve a `VirtualRegion` (`HostMemory::reserve`,
  size rounded to at least one 64 KiB granule, chosen power-of-two alignment `>= 64 KiB`) and
  `commit(.., ReadWrite)` the whole region. Commit makes memory genuinely usable and zero-filled
  via OS demand-zero pages; no `memset`/write loop/prefault touch. Reserve/commit failure releases
  any partial reservation and returns null (no fake usable-memory claim). Small calls or no active
  context fall back to `alloc_zeroed` with the computed layout.
- Tracking: change `XMEM_STATE.allocs` values from raw size to a backing record (requested size,
  alignment, and `VirtualRegion`/`Arc<dyn HostMemory>` or global layout). Insert only on
  successful non-null allocation; increment `allocated_virtual_bytes`/peak once. `XMemFreeDefault`
  removes the exact entry under lock, updates accounting once, releases lock, then frees the
  recorded backing (`HostMemory::free`/matching `dealloc`) exactly once. Unknown/null/repeated
  frees are safe no-ops with no OS free. Adapt `XMemVirtualQuery`/statistics lookups to the record
  while preserving existing public results; non-context `XMemVirtualAlloc` fallback keeps the
  global-allocation path/tracking. `XMemAllocDefault` honors usable memory: no uncommitted/
  PROT_NONE pages; committed regions are CPU-accessible and satisfy `import_host_buffer`'s
  "already-committed" requirement.

### 2.5 Public HLE API for app/D3D wiring

Keep crate boundaries unchanged (`nyxia-hle` has no D3D dependency; `nyxia-d3d12` has no HLE
dependency; `nyxia-app` depends on both). In `gamecore.rs` expose:

- `pub enum XMemTitleHookAllocOutcome { Absent, Allocated(usize), Failed }` and
  `pub fn xmem_alloc_through_title_hooks(kernel: &KernelContext, size: usize, attributes: u64)
  -> XMemTitleHookAllocOutcome`: returns `Absent` without allocating when no complete hook pair
  exists; at depth > 0 routes to the default allocator and returns `Allocated(ptr)`/`Failed`;
  otherwise invokes the title alloc hook once (null -> `Failed`, non-null -> `Allocated`).
- `pub fn xmem_alloc_guest(kernel: &KernelContext, size: usize, attributes: u64) -> *mut c_void`
  and `pub fn xmem_free_guest(kernel: &KernelContext, address: *mut c_void, attributes: u64)`:
  the full public routed semantics used by the export thunks and by the D3D free callback.
- Export thunks use `KernelContext::current()` when present; with no active context they take the
  default path only (`win64_xmem_alloc`/free default fallback). `XMemAllocDefault`/
  `XMemFreeDefault` bypass all hook resolution.

Trace: use the capped `HleTraceCategory::Xmem` emitter with privacy-safe scalar fields only, e.g.
`XMemAlloc(size=..., attrs=0x..., route=hook|default|nested|absent|no_context) -> ok|null`,
`XMemFree(attrs=0x..., route=...) -> ok|ignored`, with the D3D committed-resource helper
reporting `route=absent -> skipped` (a non-failure skip, not a null allocation) when no complete
title hook pair exists, and optional `XMemHookTable(symbol, state=...)` with
no raw hook addresses, guest pointers, module names, or guest dump content. Keep trace disabled/cap
behavior unchanged.

## 3. `nyxia-d3d12` guest allocator and committed resources

### 3.1 Registered allocator interface and app wiring

In `exports.rs` (or a small re-exported public section) define:

- `pub enum GuestAllocationOutcome { Skipped, Allocated(usize), Failed }` where `Skipped` means no
  title hook pair is active, so the resource retains no guest memory and existing behavior is
  unchanged; `Allocated(address)` has a non-zero address; `Failed` maps to `E_OUTOFMEMORY`.
- `pub trait GuestResourceAllocator: Send + Sync { fn allocate(&self, size: usize, attributes:
  u64) -> GuestAllocationOutcome; fn free(&self, address: usize, attributes: u64); }` - a single
  object owns both directions, preventing partial wiring.
- Add `resource_allocator: Option<Arc<dyn GuestResourceAllocator>>` to `D3D12RuntimeContext`,
  `DeviceState`, and the internal device-creation parameters; add
  `D3D12RuntimeContext::with_guest_resource_allocator(...)` alongside
  `with_virtual_allocation_query` (each builder clones all other fields). Preserve the existing
  public constructors (`create_device`, `create_device_with_event_signaler`,
  `create_device_with_callbacks`) by defaulting the allocator to `None`; `create_runtime_device`
  passes the context allocator through.

In `crates/nyxia-app/src/runtime.rs` and `boot_cli.rs` (the live probe's `init_d3d12_runtime`),
create a small adapter capturing `Arc<KernelContext>` that maps
`xmem_alloc_through_title_hooks` outcomes to `GuestAllocationOutcome` and calls
`xmem_free_guest` on free, then install it with `with_guest_resource_allocator` on every runtime
D3D context (including existing runtime test contexts if they create resources). With no title
hooks, every allocation returns `Skipped` and no guest state is touched; no load-order change is
needed because hooks are resolved per call.

### 3.2 Deterministic D3D allocation footprint and attributes

Add a pure public helper in `types.rs` (near the format/pitch/alignment constants), e.g.
`d3d12_committed_resource_footprint(desc: &D3D12_RESOURCE_DESC) -> Option<u64>`, returning the
64 KiB-aligned logical allocation footprint. Use it only for guest committed-resource accounting;
do not change slot-25 `GetResourceAllocationInfo` (which deliberately reports backend
`*_memory_requirements`, can vary by driver/metadata, and is pinned by existing tests) or slot-38
`GetCopyableFootprints`.

Formula (checked/saturating arithmetic; `None` on unsupported format or overflow):

- Constants: pitch `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT = 256`, resource/placement alignment
  `D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT = 64 KiB`.
- Buffer: `align_up(desc.width.max(1), 64 KiB)` (width 0 guarded defensively).
- Texture 1D/2D/3D: `(block_dim, block_bytes) = dxgi_format_block_info(desc.format)`; audit every
  format accepted by `dxgi_to_format` and cover locally any missing single-plane formats (e.g. A8
  UNORM / R9G9B9E5 SHAREDEXP) without changing `GetCopyableFootprints`. `mip_count` = full chain
  `floor(log2(max(width,height,depth))) + 1` if `mip_levels == 0`, else `mip_levels` (small
  checked loop); `array` = 1 for 3D else `max(depth_or_array_size,1)`; `base_d` = 3D depth else 1;
  `samples = max(sample_desc.count,1)`. For each array slice and mip `m`: `w/h/d = max(dim >> m,
  1)`; `blocks_w = ceil(w / block_dim)`, `rows = ceil(h / block_dim)`;
  `row_size = blocks_w * block_bytes`; `row_pitch = align_up(row_size, 256)`;
  `slice_bytes = rows * row_pitch * d * samples`. Align `total` to 64 KiB before adding each
  slice/mip; return `align_up(total, 64 KiB)`. Buffers ignore format/mips/samples; 3D depth is one
  subresource; BC uses 4x4 blocks with ceil counts; MSAA scales by sample count; checked
  arithmetic returns `None` on overflow/unsupported format.
- Guest alignment is implicit in the title pool's 64 KiB bump/chunk rounding and HLE default
  alignment; XMem hooks have no separate alignment argument. `rd.alignment` 0 or 64 KiB both map
  to 64 KiB footprint alignment.
- Attributes helper returns `(128u64 << 16) | class_bits` with `0x8000` for footprint >= 2 MiB,
  else `0x4000`.

### 3.3 Back-buffer accounting check

Two observed 3840x2160 `R8G8B8A8_UNORM` committed textures, single mip/array/sample: `row_size =
3840 * 4 = 15360` (already 256-aligned), `bytes = 2160 * 15360 = 33,177,600`, aligned footprint =
`align_up(33,177,600, 65,536) = 33,226,752` bytes (507 x 64 KiB; already 2 MiB-class since >= 2
MiB). Two allocations = `66,453,504`; pool = `67,108,864` (64 MiB); remainder = `655,360` bytes
(640 KiB) `< 2,097,152` (2 MiB). The title pool's own 64 KiB rounding is a no-op on the aligned
requests, so the `< 2 MiB` remainder assertion is met deterministically independent of host driver
memory requirements. (The 4K pair leaves 640 KiB; the 64 MiB pool boundary math is pinned in
tests.)

### 3.4 Slot 27 and slot 127 committed-resource flow and rollback

Apply to `dev_create_committed_resource` (slot 27) and
`xbox_create_committed_resource3_inner` (slot 127), all committed buffers/textures and all
DEFAULT/UPLOAD/READBACK heap classes. Existing validation, console-origin checks, capability
probe, single `riid` read, and host semantics remain. Compute footprint after gantry descriptor
conversion succeeds; `None`/overflow maps to `E_OUTOFMEMORY` before host/guest allocation.

- Buffer flow when allocator is `Some`: call `allocate(footprint, attributes)` once. `Skipped` ->
  existing host `create_buffer(&buf_desc)` with no guest record. `Failed` -> `E_OUTOFMEMORY`, no
  host create/registry. `Allocated(addr)` -> tentatively retain `(addr, attrs, allocator)`; attempt
  zero-copy import (Section 3.5). Import success uses that imported `BufferId`; import `Err`
  (unsupported/misalignment/host refusal; VkHost cleans up internally) falls back to
  `host.create_buffer(&buf_desc)`. If fallback host create fails, call `allocator.free(addr,
  attributes)` exactly once and return existing host-error mapping (slot 27 `E_FAIL`, slot 127
  `map_resource_host_error`) with no registry insert.
- Texture flow when allocator is `Some`: compute footprint and create host texture first; host
  failure returns existing mapped error without calling guest allocator. Then call guest
  `allocate(footprint, attributes)` once: `Skipped` -> resource without guest record; `Failed` ->
  `destroy_texture` once and return `E_OUTOFMEMORY`, no `ResourceInner`/registry; `Allocated(addr)`
  -> retain record; textures never import.
- Construct `ResourceInner` via a new constructor taking `Option<GuestAllocation>` (existing
  `new_resource`/`new_reserved_resource` callers pass `None`). `return_com_interface` owns the
  `ComPtr`; QI failure drops it, so Drop destroys host handle and frees guest allocation once.
  Insert buffer-address registry entries only when `return_com_interface` returns `S_OK` (adjust
  slot 27's pre-QI insert). Slot 127 validation/probe failure never allocates/frees. Placed paths
  (75/76/77/133), reserved paths (78 and public), DXGI paths, `GetResourceAllocationInfo`, and
  `GetCopyableFootprints` stay untouched with no guest allocator calls.

### 3.5 Ownership, import/fallback, Map/UploadTracker, and Drop ordering

- Ownership: `ResourceInner` owns the host handle and an `Option<GuestAllocation>` record
  `{ allocator, address, attributes, imported: bool }`, constructed only for non-zero successful
  allocations, non-`Clone`, and freed only in `ResourceInner::drop` (exactly once). Raw COM output
  pointers are guest-owned; final refcount release drops `ResourceState` -> `Arc<ResourceInner>`
  -> Drop. `UploadTracker` keeps only `Weak<ResourceInner>` (no lifetime extension/resurrection);
  `Map`/`Unmap` state lives in `ResourceInner`.
- Zero-copy committed-buffer import (preferred only for CPU-visible heaps): eligible only when the
  committed buffer is on a CPU-visible heap where host memory is semantically expected
  (`BufferDesc::memory.is_host_visible()`, i.e. `D3D12_HEAP_TYPE_UPLOAD` or
  `D3D12_HEAP_TYPE_READBACK`), `host.host_memory_import_alignment()` is `Some(align)` with
  `align != 0`, the guest address and aligned footprint are multiples of `align` (`footprint >=
  buf_desc.size`), and allocator returned `Allocated(addr)`. `D3D12_HEAP_TYPE_DEFAULT` /
  device-local committed buffers (including any heap class not unambiguously Upload/Readback)
  never attempt import and always use the normal host device-local `create_buffer(&buf_desc)`
  allocation, retaining the guest allocation record for title accounting/lifetime: VkHost
  `import_host_buffer` backs the buffer with host-visible/upload memory rather than device-local
  VRAM, so importing DEFAULT-heap buffers would trade GPU locality and bandwidth for no semantic
  benefit. Use a copy of `buf_desc` with `size = footprint` (same usage/memory/initial
  state) so arbitrary logical widths import within the guaranteed guest range; D3D `GetDesc` and
  buffer-address registry sizes remain logical `rd.width`. Call `unsafe {
  host.import_host_buffer(&import_desc, addr) }` once with a SAFETY comment covering committed
  range, disjointness, alignment, external synchronization, and CPU-visible heap eligibility. On
  success set `imported = true` and call neither `create_buffer` nor any device allocation. For
  imported host-visible Upload/Readback buffers `ResourceInner::map` returns the direct `address`
  pointer and tracks a map count; `unmap` decrements only; no `ShadowBuffer` is allocated, no
  `host.map_buffer`/`unmap_buffer` window is held, and `UploadTracker::flush_upload_if_mapped` is a
  no-op (writes are coherent). Non-host-visible/Device-class resources keep `Map` ->
  `E_INVALIDARG` and are never imported. Fallback when alignment is `None`, alignment mismatches,
  or import returns `Err`: call `host.create_buffer(&buf_desc)` once and keep existing shadow
  `Map`/`Unmap`/flush behavior; guest allocation is retained as logical/accounting ownership only.
  Never hold imported and fallback host buffers together (import fails before fallback creation
  and VkHost cleans up on error); fallback creation failure rolls back guest free once. Textures
  are never imported: exactly one host `create_texture` allocation and no CPU texture copy/shadow;
  title allocation is placement/accounting/host address pool only and causes no second GPU texture
  allocation.
- `Drop for ResourceInner` (no locks held; guest free hook may re-enter guest):
  1. Imported buffer: call `host.wait_idle()` to quiesce all GPU submissions that could access the
     imported memory (no host `MappedRange` is ever held across calls). If `Ok`, call
     `host.destroy_buffer(id)` (VkHost destroys `VkBuffer`/imported `VkDeviceMemory` without
     touching/freeing the caller's host pointer), then `guest_allocation.free(address, attributes)`
     once. If `wait_idle` returns `Err`, conservatively skip destroy and free (leak host+guest
     rather than violate the host contract/UAF); optional privacy-safe trace category only.
  2. Other resources (fallback buffers, textures): `host.destroy_buffer`/`destroy_texture` first,
     then free guest allocation once. Guest memory is not GPU backing here; no shadow/map window is
     live at Drop; existing D3D12 caller wait-for-in-flight contract is preserved.
  3. After title unload, `xmem_free_guest` finds no hook pair and routes to default free (safe
     no-op for title pointers, never calls stale code). During entry/detach the guest free hook
     runs under `GuestTlsExecScope`; loaded module records pin code.
- Lifetime/performance: waiting for full device idle before releasing an imported buffer is the
  safe conservative policy for this slice (VkHost destroys imported buffers immediately; host
  memory must survive destroy plus all submissions). It costs one device-wide sync per imported
  buffer final release; tests assert `wait_idle -> destroy_buffer -> guest free`. A future slice
  could defer retired imported buffers behind device timeline/fence retirement if profiling shows
  stalls.

### 3.6 Memory consumption and performance accounting

- 4K back-buffer case (two 3840x2160 R8G8B8A8_UNORM committed textures): guest footprint
  33,226,752 bytes each; pool usage 66,453,504 of 67,108,864, remainder 655,360. Default pool
  backing is a 64 MiB committed virtual region with lazy OS zero pages and no explicit
  memset/touch (avoiding eager physical commitment of ~64 MiB; Windows commit charge/Linux
  anonymous mapping may account virtual commits, untouched pages stay non-resident). Host allocates
  exactly two Vulkan optimal-tiled images (~33.18 MiB logical each; driver image requirements may
  add alignment/tiling metadata) and no CPU texture shadow/copies; title allocation is
  placement/accounting only for textures.
- Buffer case: guest footprint = aligned `rd.width` (e.g., 64 KiB for a 16 KiB buffer).
  `D3D12_HEAP_TYPE_DEFAULT`/device-local committed buffers always use one normal host
  device-local `create_buffer` (never `import_host_buffer`) so GPU VRAM locality/bandwidth is
  preserved; they still request guest allocation through the title allocator for accounting and
  lifetime, and the lazy/default backing avoids eager physical resident host memory where
  possible. For CPU-visible Upload/Readback buffers with successful import, VkHost binds one
  `VkBuffer` directly to the guest host range with zero extra device allocation; Upload/Readback
  `Map` is direct (no shadow) and submit needs no flush copy. On fallback for Upload/Readback
  (host reports `None`, mock/lavapipe-style unsupported, or alignment mismatch/import refusal), the
  host creates one normal buffer of logical size plus existing on-`Map` shadow staging; guest
  pool memory remains logical/accounting host memory, so fallback duplicates guest-range +
  host-buffer memory and copy cost. Never allocate both for one resource.
- `XMemAllocDefault` large-pool backing uses `HostMemory::reserve`+`commit` lazy zero pages; small
  legacy calls keep `alloc_zeroed`. Default allocator stays usable (CPU-writable, zeroed) and
  tracked; no fake placeholder backing.

## 4. Allocation symmetry, reentrancy, and lock-ordering analysis

### 4.1 Exactly-one matching free matrix

Every successful guest hook allocation is either a D3D `GuestAllocation` record or belongs to the
guest title directly; HLE never frees a title-hook pointer through default, and paired pointer/
attributes are retained verbatim for the free callback.

| Path | Host resource | Guest allocation | Free behavior |
|---|---|---|---|
| Slot 27/127 buffer, import success | imported `BufferId` owned by `ResourceInner` | `Allocated(addr)` record, `imported=true` | On final COM release/QI failure drop: `wait_idle` -> `destroy_buffer` -> one free with same addr/attrs |
| Slot 27/127 buffer, fallback success | normal `BufferId` owned by `ResourceInner` | `Allocated(addr)` record, `imported=false` | Drop: `destroy_buffer` -> one free; rollback if host create failed occurs immediately after failed create |
| Slot 27/127 buffer, import error then fallback host error | none created (import cleaned internally) | `Allocated(addr)` | one immediate free, return mapped host error; no registry entry |
| Slot 27/127 texture, host create fails | none | allocator not called | no free (no allocation) |
| Slot 27/127 texture, host create succeeds then guest `Failed` | host texture created | none (null) | immediate `destroy_texture` once; no free; `E_OUTOFMEMORY` |
| Slot 27/127 texture, QI failure after success | host texture owned by temporary `ComPtr` | `Allocated(addr)` record | `return_com_interface` drops `ComPtr` -> Drop destroys texture once then frees once; no registry insert |
| Probe/validation/invalid args | none | none | no host/guest calls |
| Allocator `Skipped` (no hooks) | existing host resource | none | existing lifecycle unchanged |
| `XMemAllocDefault`/`XMemFreeDefault` | n/a | tracked default map entry | matching default free removes entry/releases backing once; null/unknown/double free no-op; failed alloc never inserted |
| Guest `XMemAlloc` hooks active | n/a | title hook returns pointer (HLE does not track) | guest `XMemFree` routes title hook; null alloc returns null and is never freed |
| Nested `XMemAlloc`/`XMemFree` (depth > 0) or nested D3D create inside hook | normal host resource | default allocator pointer tracked in `XMEM_STATE` (or `Skipped` only when no hook pair for D3D wrapper at depth 0) | depth-guarded default free removes default entry once; later depth-0 free routes title hook which may chain default |

Rollback ordering rule: guest free follows host-backing destruction (or a failure that leaves no
host handle); buffers allocate guest first (needed for import), so host creation failure rolls back
with exactly one guest free before returning. Textures create host first, so host failure calls no
guest allocator and guest failure destroys the host texture once before returning. `new_resource`
construction is infallible; all fallible host work precedes `ResourceInner` ownership transfer.

### 4.2 Reentrancy analysis

- Per-thread depth guard wraps every title hook invocation (alloc/free) in RAII. At depth > 0,
  exported `XMemAlloc`/`XMemFree` take default; `xmem_alloc_through_title_hooks` routes to default
  (`Allocated`/`Failed`) so a hook that reenters D3D creation gets a paired default allocation and
  never reenters title hooks. Later release at depth 0 follows public `XMemFree` routing (title
  free hook may chain default pointer).
- A title hook may call `XMemAllocDefault`/`XMemFreeDefault`, other HLE APIs, or reenter D3D12
  creation: no HLE/device/COM/registry/host lock is held while it runs; nested HLE calls use the
  existing Win64 bridge/TLS swap as independent calls. Reentrant free-during-alloc or
  alloc-during-free uses separate frames and the same per-thread depth; outer RAII restores depth
  and TLS on return.
- TLS nesting: nested `GuestTlsExecScope::enter()` behaves like existing user32/GDK callbacks; Drop
  restores `in_guest`/`gs:[0x58]`. Host panic unwinding through our RAII restores scope/depth; no
  host unwinding crosses an `extern "win64"` guest frame (existing ABI contract).

### 4.3 Lock ordering and deadlock avoidance

| Operation | Locks held | Guest code / host work |
|---|---|---|
| Resolve hook table | `ModuleManager` state mutex only while finding export/reading 16 bytes | No guest code, no host allocation; released before hook invocation |
| Invoke alloc/free hook | None | `GuestTlsExecScope` + guest code; RAII depth guard only |
| Default alloc/free | `XMEM_STATE` lock only for map insert/remove/accounting | HostMemory reserve/commit/free/global alloc/dealloc outside lock |
| D3D slot 27/127 | None during allocator callback (host create/import completed before/after; no registry/upload/COM lock held) | Allocator callback may reenter HLE/guest/D3D; registry insert and `ResourceInner` creation after allocation without holding locks across callback |
| `ResourceInner` Drop | No device/upload/shadow/COM locks; shadow not locked; `UploadTracker` not locked | `wait_idle` (host internal lock released before returning), host destroy, guest free hook |
| `UploadTracker::flush_all_mapped` | Upload tracker lock while upgrading `Weak`; no destruction of last strong resource occurs there | Host map/unmap only, no guest hooks |

Device/COM registries (`device_registry`, `buffer_addrs`) use brief locks only for membership/
insertion; `is_active_device`/`ID3D12Device::from_raw` complete before handler work. Allocator
callback never runs under those locks. `host.wait_idle()` is called outside any nyxia lock and
outside guest TLS scope; it may take host submission locks internally only after returning to host.
No lock cycle exists between HLE locks, D3D12 registries, and Gantry host locks because no HLE or
D3D12 lock is held across calls into the other domain or into guest code.

## 5. File-touch matrix and no-touch list

| File | Planned change |
|---|---|
| `crates/nyxia-hle/src/modules.rs` | Add guest-export pair lookup helper for `__XMemAllocationHooks__` (primary-first/load-order, non-forwarded bounds check, pair read under lock, no guest call under lock). |
| `crates/nyxia-hle/src/gamecore.rs` | Split four XMem exports; add hook table dispatch, per-thread depth guard, TLS scope calls, public `XMemHook*`/`xmem_alloc_guest`/`xmem_free_guest` API, HostMemory-backed lazy default backing + backing record tracking in `XMEM_STATE`, alignment/attribute policy, privacy-safe capped traces, nested/default symmetry, `XMEM_STATE` query updates. |
| `crates/nyxia-hle/src/kernel.rs` | Add `pub(crate) fn host_memory(&self) -> Arc<dyn HostMemory>` (or equivalent accessor) for default `XMemAllocDefault` backing; no behavior changes to kernel/virtual memory. |
| `crates/nyxia-hle/src/lib.rs` | Re-export the new public HLE XMem outcome/helper API if desired (thin re-exports only). |
| `crates/nyxia-d3d12/src/types.rs` | Add `d3d12_committed_resource_footprint` pure helper (and/or guest allocator attribute constants) using existing format/pitch/alignment constants; audit format coverage without changing `GetCopyableFootprints`. |
| `crates/nyxia-d3d12/src/exports.rs` | Add `GuestAllocationOutcome`, `GuestResourceAllocator` trait, `D3D12RuntimeContext.resource_allocator`, `with_guest_resource_allocator` builder, pass through `create_runtime_device`; preserve existing constructors/builder semantics. |
| `crates/nyxia-d3d12/src/device.rs` | Add allocator field to `DeviceState`/creation internals; slot 27 + slot 127 committed buffer/texture allocation orchestration, zero-copy import/fallback eligibility, rollback, deferred buffer registry insert on `S_OK`, error mappings preserved; keep probe/validation ordering; leave placed/reserved/GetResourceAllocationInfo/GetCopyableFootprints untouched. |
| `crates/nyxia-d3d12/src/resource.rs` | Add `GuestAllocation` record and `new_resource_with_guest_allocation` (existing `new_resource`/reserved wrappers pass `None`); imported-buffer direct `Map`/`Unmap`, no shadow for imported; skip UploadTracker flush for imported; `Drop` ordering (`wait_idle`/destroy for imported, destroy then guest free otherwise); exactly-once free. |
| `crates/nyxia-d3d12/src/lib.rs` | Re-export new public allocator/footprint API/types as needed. |
| `crates/nyxia-app/src/runtime.rs` | Add HLE-backed `GuestResourceAllocator` adapter closure; install via `with_guest_resource_allocator` in runtime context creation (and tests). |
| `crates/nyxia-app/src/boot_cli.rs` | Install same adapter in `init_d3d12_runtime` used by the live entry probe; no probe output/privacy format changes. |
| `crates/nyxia-hle/tests/xmem_hooks_tests.rs` (new, or additions to existing HLE test files) | Synthetic PE/data-export and direct host hook tests for routing, default aliases, table read each call/incomplete fallback, depth recursion, TLS restoration, allocation failure, default tracking/alignment/lazy backing, privacy-safe traces. |
| `crates/nyxia-d3d12/tests/xmem_allocation_tests.rs` (new) + small updates to `device_127_tests.rs` if helpers need reuse | Synthetic recording allocator/import host tests for slots 27/127, buffer/texture, import success/fallback/misalignment, exactly-once free, rollback/QI/probe/host errors, reentrant allocator callback, map lifetime, footprint/back-buffer math, slot 133/reserved unaffected. |
| `crates/nyxia-app` tests (inline unit tests in `runtime.rs`/`boot_cli.rs` or new integration test) | Verify HLE hook outcome -> d3d12 allocator outcome adapter mapping (`Absent`->`Skipped`, `Allocated`->`Allocated`, `Failed`->`Failed`, free calls routed) and context builder ordering. |
| `designs/xmem-allocation-hooks-plan.md` | This plan only; Author may append a privacy-safe implementation addendum (gate/probe categories only, no raw logs/addresses/module names/title identifiers/pinned test counts). |

No-touch list: `Cargo.toml`/`Cargo.lock` (no new dependencies), pinned Gantry crates,
`crates/nyxia-hle/src/tls_bridge.rs`/`tls.rs` (use existing TLS scope only),
`crates/nyxia-hle/src/gamecore.rs` physical-page/map helpers other than `XMEM_STATE` record access
compatibility, `crates/nyxia-d3d12/src/dxgi.rs`, placed/reserved handlers (slots 75/76/77/78/133),
`dev_get_resource_allocation_info`, `dev_get_copyable_footprints`, `tools/`, and existing privacy
docs. Format only changed Rust files; never run a workspace-wide formatter rewrite.

## 6. Test plan (synthetic, deterministic, privacy-safe)

### 6.1 HLE tests (`crates/nyxia-hle/tests/xmem_hooks_tests.rs` or existing HLE suites)

- Build a minimal synthetic PE64 in memory/VFS with data export `__XMemAllocationHooks__` pointing
  at a 16-byte table in a mapped section; entries are synthetic host `extern "win64"` test routines
  recording `(size, attrs)`/`(address, attrs)` and returning scripted pointers or null (no title
  data/real guest code). Rewrite table entries between calls to prove per-call reads, including
  alloc-only/free-only zero entries -> paired default fallback.
- Verify: routed `XMemAlloc`/`XMemFree` pass attributes and exact pointer/attrs to hooks;
  `XMemAllocDefault`/`XMemFreeDefault` never invoke hooks; hook null -> alloc null/no free; hooks
  absent/incomplete -> default both; hooks installed later observed next call; nested hook calling
  `XMemAllocDefault`, `XMemAlloc`, `XMemFreeDefault`, `XMemFree`, or reentrant HLE exports routes
  nested calls to default without recursion (one outer hook call recorded); depth/TLS restored
  after normal/error/null returns; two threads have independent depth; default tracking symmetry
  (insert/remove, double/unknown/null free no-op, failed alloc no entry, stats/query reflect backing
  record); large default allocations use lazy HostMemory commitment/usability/zeroing and
  page-class 64 KiB/2 MiB alignment while small fallback still works; trace lines are capped,
  privacy-safe, no raw pointer addresses.
- Synthetic unload test: guest free routing with no active module/hook pair falls back to default
  safely without stale guest calls. Export-resolution tests cover missing/forwarded/out-of-bounds/
  duplicate-symbol primary priority.

### 6.2 D3D12 tests (`crates/nyxia-d3d12/tests/xmem_allocation_tests.rs`)

- Extend/create a recording `HostGpu` (MockHost wrapper) plus recording `GuestResourceAllocator`
  logging calls, retaining pointer values, failing on demand. For import tests, a host wrapper
  overrides `host_memory_import_alignment`/`import_host_buffer` to record `host_ptr`/desc and mint
  an imported `BufferId`; include a real aligned test buffer when testing direct Map reads/writes,
  and ensure fake handles destroy/map consistently with no test leaks.
- Slots 27/127 with allocator: committed buffer and texture create allocate expected
  footprint/attributes (`id 128` in bits 16..23, `0x8000` >= 2 MiB else `0x4000`); `Skipped` -> no
  allocation/existing host path; `Allocated` -> record retained through QI/refcount; final release
  drops host then frees once with matching pointer/attrs; QI failure frees once and inserts no
  buffer registry entry; `Failed` -> `E_OUTOFMEMORY`, no host create/registry, no free of failed
  pointer; buffer fallback host create failure after guest alloc frees once and returns existing
  mapped error; texture host failure calls allocator zero times; texture guest failure destroys
  host texture once, returns `E_OUTOFMEMORY`; probe (`ppvResource == null` slot 127)/validation
  failures make zero host/allocator calls; invalid args/non-active device unchanged.
- Buffer import tests: `D3D12_HEAP_TYPE_DEFAULT`/device-local aligned buffers must never call
  `import_host_buffer` and must call one host `create_buffer` of logical size while retaining the
  guest allocation record and freeing/destroying once; CPU-visible Upload/Readback buffers with
  `Some(align)` matching address/size -> one `import_host_buffer` call with `desc.size = footprint`
  and guest address, zero `create_buffer` calls, no shadow; Upload/Readback `Map` returns direct
  guest address and increments map count, Unmap copies nothing, submit flush is no-op,
  Device-class/non-host-visible `Map` still rejects; import failure
  (`Unsupported`/`InvalidArgument`) or alignment mismatch on Upload/Readback -> one fallback
  `create_buffer(&buf_desc)` with existing shadow behavior and guest allocation freed once on drop
  (including readback fallback); no allocator -> no allocation/import and unchanged host path.
  Host mock event logs verify import-vs-fallback call sequences. Ordering: dropped imported
  resource calls `wait_idle` -> `destroy_buffer` -> guest free; synthetic `wait_idle` failure
  conservatively skips destroy/free; default/fallback buffers destroy host then free without
  `wait_idle`; no double destroy/free. Reentrancy: allocator callback reentering a second slot
  27/127 create (and/or host ops) completes without deadlock with independent records/frees; guest
  free hook during Drop can reenter HLE-style callback without deadlock.
- Texture tests: guest allocation requested but exactly one host `create_texture`, no
  import/shadow/copy calls; QI/refcount lifecycle frees texture once then guest allocation once.
- Footprint/accounting: buffer width alignment/zero/overflow; textures 1D/2D/3D, arrays, mips (`0`
  full chain and explicit), BC formats, MSAA samples, non-256-multiple row pitch, every format
  accepted by `dxgi_to_format` (including locally added block-info formats), overflow -> `None`;
  two 3840x2160 R8G8B8A8_UNORM committed textures yield footprints 33,226,752 each with attrs
  `(128<<16)|0x8000`, leaving 655,360 bytes (< 2 MiB) in a 64 MiB pool model.
- Regression boundaries: slot 133 placed, public reserved/slot 78, slots 27/127 without allocator,
  `GetResourceAllocationInfo`, `GetCopyableFootprints`, and existing Mock/Vk bridge suites stay
  green; slot 127 origin/console flags unchanged.

### 6.3 App wiring/export tests

- In `nyxia-app` unit/integration tests, verify `with_guest_resource_allocator` and
  `with_virtual_allocation_query` compose in either order and preserve both callbacks through
  device creation; verify adapter maps HLE `Absent`/`Allocated`/`Failed` to d3d12 outcomes and
  forwards free with matching pointer/attributes. Use a synthetic HLE hook table (via the same
  minimal synthetic PE helper or a test context) to prove created committed resources actually
  call the title hook pair through the app adapter and that titles without hooks take the
  `Skipped`/existing path. Include both `runtime.rs` and `boot_cli.rs` context wiring (unit-test
  helper functions without GPU where possible; GPU smoke remains in Section 8).

### 6.4 Existing gate/regression expectations

Run the full workspace format/doc/check/test suite plus existing privacy scans; no test-count
pinning anywhere. Existing HLE/GameCore, slot 127/133/78/79, open-existing-heap, mock_bridge, and
Vk bridge suites stay green; known pre-existing parallel flakes (if observed) should be re-run
serial under the machine lock and reported only as flake categories, never by pinning counts.

## 7. Invariants, failure modes, and formal-soundness checklist

- **Ownership/refcounts/symmetry:** `ResourceInner` uniquely owns host handle + optional guest
  allocation record; final COM release drops once; `UploadTracker` `Weak` never resurrects;
  QI failure drops once; host destroy precedes guest release; imported buffer waits for `wait_idle`
  before host destroy and guest free; no `MappedRange` held across calls; every `Allocated(ptr)`
  record with exact attributes is freed exactly once via same paired trait object; default
  allocator insert/remove matches one-for-one; title pointers are never passed to default free by
  HLE; nested/default allocations stay tracked; no null/failed free or double free/destroy/leak on
  probe, invalid, host-error, import-error, QI-error, or post-unload paths.
- **Reentrancy/TLS:** per-thread depth guard wraps all title hook calls; nested `XMemAlloc`/
  `XMemFree`/D3D creation routes to default at depth > 0; no HLE/device/registry/COM/host lock held
  across guest callbacks; TLS nesting/RAII restoration verified; no lock-order cycle; `wait_idle`
  outside locks/TLS.
- **ABI/attributes:** hook pointers are two `u64` slots from a validated non-forwarded PE data
  export inside image bounds, both non-null required; `extern "win64"` two-arg signatures;
  allocator id 128 in bits 16..23, observed class bits 14..15 only (`0x4000`/`0x8000`), other D3D
  request bits zero; guest attributes unchanged; no invented private bitfields.
- **Validation/public semantics:** slot 127 probe returns `S_FALSE` before allocation;
  validation/origin errors precede host/allocator work; slot 27 host error stays `E_FAIL`, slot 127
  keeps existing map; allocator failure maps `E_OUTOFMEMORY`; buffer registry inserts only on
  `S_OK`; placed/reserved/GetResourceAllocationInfo/GetCopyableFootprints unchanged; no new GPU-VA
  semantics claimed.
- **Memory/import/cross-platform:** import only for committed aligned non-overlapping range on
  CPU-visible Upload/Readback heaps valid through destroy + GPU idle; DEFAULT/device-local
  committed buffers always use a host device-local `create_buffer` (never host-memory import) and
  retain guest allocation accounting/lifetime; fallback never coexists with imported buffer;
  textures have one host allocation/no CPU copy; imported Upload/Readback Map uses direct coherent
  pointer/no shadow; default backing is usable/zeroed, lazily committed without explicit touch,
  alignment-correct, tracked/free-balanced; no Windows-only APIs in production paths;
  non-x86_64 TLS scope remains existing no-op; synthetic hook tests use existing `extern "win64"`
  target assumptions.
- **Clean-room/privacy:** derived only from public Win32/Win64/GDK documentation, this repository,
  pinned public Gantry interfaces, and the privacy-safe #183 contract. No copied private/external
  code/structs/comments/constants, title names/identifiers, module names, raw addresses/RVAs,
  machine paths, session IDs, raw logs, or guest dumps; synthetic fixtures only; traces contain
  scalar attributes/sizes/routes/results only; no pinned test counts in tracked docs/plan.
- **Checklist (Author):** [x] table bounds/priority/null-pair tests; [x] export split/default
  aliases; [x] depth/TLS/reentrancy; [x] default allocator symmetry/lazy backing; [x] footprint/
  format/back-buffer arithmetic; [x] slots 27+127 allocation/rollback/QI/probe; [x] zero-copy
  import/fallback/misalignment/wait-idle ordering/Map; [x] slot 133/reserved/slot 25/slot 38
  regressions; [x] runtime + boot-probe adapter/wiring tests; [x] full gate + privacy scans; [x]
  Planner performed no builds/tests/GPU/locks and only this plan file was untracked before Author
  implementation began.

## 8. Implementation order and verification expectations

Suggested order: (1) HLE table lookup + export split/default backing/API/tests; (2) D3D12
allocator interface, footprint helper, `ResourceInner` allocation/import/map/drop/registration;
(3) slot 27/127 orchestration and rollback/import tests; (4) `nyxia-app` runtime and boot-probe
adapter wiring + tests; (5) docs/addendum and full gate.

Verification (Author, under repository atomic lock protocol; Planner performs none): acquire the
CPU lock before any local `cargo fmt`, `cargo doc`, `cargo check`, `cargo test`, or build and
release in `finally`; acquire the GPU lock before the release smoke run. Run from the worktree:
`cargo fmt --all -- --check` (only changed files formatted; never rewrite untouched files);
`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; `cargo check --workspace
--all-targets`; `cargo test --workspace` (if known pre-existing parallel flakes appear, re-run
serial test-thread mode under the lock and report only flake categories, no pinned counts);
`cargo run --release -p nyxia-app -- --smoke --device 0 --validation` expecting
`validation_errors=0` (set `VK_LOADER_LAYERS_DISABLE=~implicit~` on Windows if implicit layers
interfere); `python3 -I tools/privacy_scan.py --self-test` and `python3 -I
tools/privacy_scan.py .` expecting `0 hit(s)` / `RESULT PASS` with no raw logs/addresses/title
data committed.

Expected outcome: titles with the public hook table see `XMemAlloc`/`XMemFree` dispatch to title
routines; D3D committed resources request footprint-sized allocations with allocator id 128 and
observed page-class bits so the 4K back-buffer pair leaves 640 KiB (< 2 MiB) in the 64 MiB pool;
imported committed buffers use one zero-copy host allocation where supported with safe
wait/destroy/free ordering and clean fallback elsewhere; behavior without hooks and on
placed/reserved paths is unchanged.

## 9. Author implementation addendum (issue #183)

Privacy-safe summary of the implementation and deviations; no fixtures, addresses, paths, logs,
or test counts are recorded here.

- **HLE table lookup and exports:** `ModuleManager::guest_export_table_pair` resolves a
  non-forwarded, in-bounds 16-byte data table from the primary module first and then loaded modules
  in load order; the first module defining the symbol determines the result (forwarded, zero-RVA,
  or out-of-bounds definitions are absent). The state lock is released before any hook runs.
  `XMemAlloc`/`XMemFree` route through the paired title hooks when resolved, while
  `XMemAllocDefault`/`XMemFreeDefault` always use the default allocator. Partial pairs route both
  directions to default. `KernelContext::host_memory` exposes the private shared `HostMemory`
  backend to the default allocator.
- **Depth/TLS/default backing:** a per-thread depth guard wraps every title alloc/free hook
  invocation inside `GuestTlsExecScope`; nested calls and TLS-unavailable threads route to the
  default allocator. Default allocations use page-class alignment (64 KiB/2 MiB) and, with an
  active kernel context for alignment or size at least 64 KiB, reserve and commit a rounded
  `VirtualRegion` once with no fill/touch; small or context-free calls use `alloc_zeroed` with the
  computed layout. Tracked record removal and backing release are outside the state lock, and
  failed reserve/commit releases any partial reservation without inserting a record.
  `XMemVirtualQuery` and working-set statistics use the tracked record. New alloc/free traces are
  scalar-only and use the capped `Xmem` category; no-complete-pair routing uses the scalar route
  label `absent` (the D3D committed-resource helper reports `route=absent -> skipped`, not a false
  null allocation, while direct default-backed alloc/free results stay `ok`/`ignored`/`null` as
  appropriate), and null-address free uses the extra scalar route label `null`. The virtual-memory
  trace forms and physical-page helpers are unchanged.
- **D3D12 footprint and allocation:** `d3d12_committed_resource_footprint` implements the checked
  64 KiB-aligned buffer/texture arithmetic (full mip expansion, arrays, 3D, MSAA, BC blocks, row
  pitch) and locally covers the single-plane formats accepted by `dxgi_to_format` but absent from
  `dxgi_format_block_info`; `GetResourceAllocationInfo`, `GetCopyableFootprints`, placed, and
  reserved paths are untouched. `d3d12_guest_committed_resource_attributes` builds
  `(128 << 16) | class`. `D3D12RuntimeContext`/`DeviceState` carry an optional
  `GuestResourceAllocator`; committed slots 27 and 127 allocate guest footprint memory through it.
  Zero-copy `import_host_buffer` (using a footprint-sized import descriptor) is attempted only for
  CPU-visible Upload/Readback committed buffers, where host-backed memory is semantically expected.
  `D3D12_HEAP_TYPE_DEFAULT`/device-local buffers never import because host import binds
  host-visible/upload memory rather than device-local VRAM, hurting GPU locality/latency; they use
  one normal host device-local `create_buffer` while retaining the guest allocation record for
  title accounting/lifetime, with lazy/default backing avoiding eager resident commit where
  possible. Upload/Readback imports that are unsupported/misaligned/refused fall back to one host
  `create_buffer`; fallback host failure rolls back with exactly one guest free. Textures create
  one host texture first, then request guest allocation, destroying the host texture once if the
  guest allocator fails. Slot 127 capability probes, validation/origin failures, and footprint
  overflow perform no host or guest allocation; buffer registry entries insert only after
  `return_com_interface` returns `S_OK`. For slot 127 the footprint is computed after the existing
  probe and single `riidResource` read so probe ordering is preserved.
- **Ownership/import/Map/Drop:** `ResourceInner` retains the optional guest allocation record
  verbatim (address, attributes, paired allocator, imported flag) and frees it exactly once in
  `Drop`. Imported Upload/Readback buffers return the direct guest pointer from `Map`, track map
  count with `Unmap` decrement only, hold no host map window, and make Upload flush a no-op;
  non-host-visible/Device-class resources never import and reject `Map` with `E_INVALIDARG`.
  Imported-buffer `Drop` waits for host idle, then destroys the host buffer, then frees guest
  memory; an idle-wait failure conservatively skips both. Fallback buffers/textures destroy the
  host handle first, then free guest memory. Imported and fallback host buffers are never held
  together.
- **Review follow-up:** no-complete-hook-pair alloc/free traces now use the truthful scalar route
  label `absent`; the D3D committed-resource helper records `route=absent -> skipped` rather than
  a false null allocation while direct XMemAlloc/XMemFree fallback results remain `ok`/`null`/
  `ignored`. Host-memory import is restricted to CPU-visible Upload/Readback committed buffers;
  DEFAULT/device-local buffers stay on normal host device-local allocations with unchanged guest
  accounting, fallback, rollback, and Drop symmetry.
- **App wiring:** `nyxia-app` provides an HLE-backed `GuestResourceAllocator` adapter mapping
  `Absent -> Skipped`, `Allocated -> Allocated`, `Failed -> Failed`, and routing free through
  `xmem_free_guest`. Shared runtime/boot-probe context construction installs both the
  virtual-allocation query and guest resource allocator, preserving the existing event signaler.
- **Tests:** synthetic PE hook-table, default-allocator recording-memory, trace (including absent
  route/skipped assertions), recording-host, recording-allocator, footprint,
  ownership/rollback/QI/import/fallback/default-heap exclusion/readback/wait-idle/reentrancy, and
  app adapter/wiring tests cover the plan matrix using synthetic fixtures only.
- **Known pre-existing gate flake categories:** serial single-test-thread execution is used for
  the full workspace suite to avoid documented unrelated parallel flakes; no unrelated tests were
  modified and no test counts are pinned here.
- **Author gate:** formatting check, rustdoc with warnings denied, workspace check and serial
  workspace tests, release app build, release smoke validation (`validation_errors=0`), and both
  privacy scans passed under the repository lock protocol. The live title scratch probe was not
  run by the Author and remains for coordinator post-merge verification.
