# M8T Plan - Extended descriptor-heap placement backing for guest memory (issue #172)

## 1. Context and privacy-safe observed contract

Base: `fix/172-heap-placement` at `3d8d605` (`main` after #169/#164; #170/#166 and
#168/#167 already merged; #171 is unrelated M8S hardening). This slice implements the
observed extended descriptor-heap placement contract in Nyxia so guest memory can back a
descriptor heap's CPU descriptor range.

The privacy-safe observation in issue #172 (no raw logs, addresses, module names, or
title identifiers) records:

- After #164/#169, the clean live scratch `--boot-probe` reaches descriptor-heap setup and
  then stops at guest `BREAKPOINT` (`0x80000003`) immediately after
  `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart`.
- The guest writes a 16-byte `D3D12_DESCRIPTOR_HEAP_DESC` on its stack and immediately
  after it writes a 16-byte extended placement pair `{ address: u64, size: u64 }`.
- Observed large shader-visible `CBV_SRV_UAV` heap: `NumDescriptors = 1,245,184`,
  `SHADER_VISIBLE`, `NodeMask = 1`; placement `size = count * increment = 1,245,184 * 32 =
  0x2600000`; placement `address` is non-zero and guest-owned.
- After `CreateDescriptorHeap`, the guest calls `GetCPUDescriptorHandleForHeapStart` and
  requires the returned CPU handle to equal the placement address; a mismatch executes
  `INT3` (the residual breakpoint).
- Current Nyxia reads only the first 16 bytes, ignores the placement pair, allocates its
  own 32-byte-slot `CpuDescriptorSlotStorage`, and returns that host pointer, so the guest
  assertion fires. The clean trace shows zero host/external VEH faults and zero guest
  `ACCESS_VIOLATION`.
- The privacy-safe summary in #172 records that the owner-authorized reference behavior
  uses the guest placement address as the heap CPU descriptor start when the placement is
  valid (`address != 0`, `size == required`).

The extended placement pair is not part of the public Win32 D3D12
`D3D12_DESCRIPTOR_HEAP_DESC` layout; it is an Xbox-origin descriptor-heap extension
observed from the guest call shape and summarized privacy-safely in #172. Public D3D12
documentation defines the descriptor, heap, handle, increment, and method contracts that
this slice preserves. No driver descriptor bytes, private runtime code/structures, title
data, disassembly, or undocumented layouts are copied or emulated.

Current source gaps verified at `3d8d605`:

- `device.rs:1357-1482`: `create_descriptor_heap_inner` validates desc, creates the
  optional host heap, and always allocates `CpuDescriptorSlotStorage` + mirror via
  `try_alloc_descriptor_heap_storage_or_release`; it never reads/validates a placement
  extension and always returns a host-owned base.
- `heap.rs:48-57,62-80,170-188`: `CpuDescriptorSlotStorage` is 32-byte aligned/sized;
  `HeapEntry` always owns `Box<[CpuDescriptorSlotStorage]>`; `cpu_base()` returns its
  pointer. There is no placed backing variant, no local mirror-only allocation path, and
  no placement validation/range-uniqueness check.
- `heap.rs:202-320,513-549`: `DescriptorRegistry` maps numeric heap IDs to entries and
  resolves CPU handles by pointer arithmetic over `entry.cpu_base()`; it does not reject
  overlapping live CPU ranges or expose placement-aware insertion/error results.
- `heap.rs:362-388,512-589`: drop unregisters/removes the heap and destroys host heap/views;
  heap methods use `cpu_base()` and existing GPU encoding.
- Consumers already resolve CPU handles through `DescriptorRegistry::resolve_cpu_handle`
  and GPU handles through `decode_gpu_handle`: `device.rs` view/copy/sampler paths,
  `cmdlist.rs` `OMSetRenderTargets`/clears; `SetDescriptorHeaps` and root tables use COM
  heap-pointer/GPU-handle resolution. They should work once placed ranges are backed and
  registered, provided no consumer assumes host-owned `CpuDescriptorSlotStorage` or places
  another pointer interpretation.
- `trace.rs:843-1007`: bounded per-family trace formatters/emitters already gate on
  `NYXIA_TRACE_D3D12` and cap lines; `CreateDescriptorHeap` takes a static `backing` label
  (no address is printed).

### 1.1 Scope and non-goals

In scope:

1. Safely detect/validate the optional 16-byte placement pair after the copied descriptor
   without faulting plain callers; validate full shape/alignment/range/overflow/live
   overlap; define zero/mismatch/unreadable behavior.
2. Back a placed heap with the guest placement address as its CPU descriptor start,
   without allocating/replacing it with `CpuDescriptorSlotStorage` and without Nyxia ever
   reading, writing, reinterpreting, or freeing guest placement memory.
3. Make registry resolution, views, copies, root tables/descriptors, command-list consumers,
   GPU-handle/increment arithmetic, and lifecycle work for placed heaps while preserving
   host-owned unplaced behavior and every existing public contract.
4. Add synthetic tests on all targets plus Windows x64-gated probe/FFI tests, keep builds/
   docs/tests green, no new dependencies or Gantry changes, and privacy-safe trace/docs.
5. After merge, run the clean privacy-safe live scratch probe and report the resulting
   boundary/next public API honestly; clearing the guest CPU-handle assertion is the goal,
   and advancement beyond the next boundary is not assumed.

Explicitly out of scope / deferred:

- Emulating driver-specific descriptor bytes or treating placement CPU memory as host
  metadata. The placement bytes remain guest-owned opaque storage; Nyxia keeps its local
  mirror and Gantry host heap semantics.
- Changing the public `D3D12_DESCRIPTOR_HEAP_DESC`, `D3D12_CPU_DESCRIPTOR_HANDLE`, or
  `D3D12_GPU_DESCRIPTOR_HANDLE` layouts; changing GPU-handle encoding, increment 32, heap
  caps, node validation, host feature negotiation, or Gantry APIs.
- General SEH/VEH-based memory probing. The bounded public Win32 probe in Section 4.1 is
  used instead; a concurrent-unmap race limitation is documented there.
- Changes to `nyxia-hle` guest-facing memory APIs (`VirtualQueryEx`/`VirtualProtect`
  bookkeeping), command-list stubs (`ClearUnorderedAccessView*`,
  `CreateSamplerFeedbackUnorderedAccessView`), `record_root_descriptor` address/size
  policy, `OpenExistingHeapFromAddress`, or other unrelated follow-ups. If the post-merge
  probe reaches one of these as the next boundary, record it as the next slice rather than
  expanding this PR.
- Any title-specific behavior, title/hash detection, raw-log inspection, disassembly, or
  claim that #158's residual boundary is cleared beyond the #172 acceptance.

## 2. Clean-room sources and provenance

Only public Microsoft documentation, public Windows SDK headers/ABI definitions, public
MIT-licensed Gantry crates at the workspace-pinned revision
(`v0.1.0-alpha.2` / pinned git revision), and this repository are used. No external
emulators, private runtime code/structures, title data, raw logs, live addresses, module
names/RVAs, machine paths, session IDs, or saved local image data are used or committed.
All test values are synthetic.

Public contract sources:

- Microsoft Learn / Windows SDK `d3d12.h`:
  - `D3D12_DESCRIPTOR_HEAP_DESC` (`Type`, `NumDescriptors`, `Flags`, `NodeMask`; 16-byte
    `#[repr(C)]` layout), `D3D12_DESCRIPTOR_HEAP_TYPE` (CBV_SRV_UAV=0, SAMPLER=1, RTV=2,
    DSV=3), `D3D12_DESCRIPTOR_HEAP_FLAGS` (`NONE=0`, `SHADER_VISIBLE=1`).
  - `D3D12_CPU_DESCRIPTOR_HANDLE` (`ptr` is the address of the descriptor; handles are
    opaque hardware-specific values applications must not dereference/analyze and are not
    refcounted; invalid after heap destruction), `D3D12_GPU_DESCRIPTOR_HANDLE` (opaque GPU
    token; null for non-shader-visible/RTV/DSV heaps), descriptor heaps overview/creating/
    copying/setting/populating, CPU-manipulable heaps, increment arithmetic
    `base + index * increment`.
  - `ID3D12Device::CreateDescriptorHeap` (null `ppvHeap` capability test returns `S_FALSE`
    for valid desc without creating an object; null desc / invalid args; allocation
    failure), `GetDescriptorHandleIncrementSize`, `ID3D12DescriptorHeap` methods
    (`GetDesc`, `GetCPUDescriptorHandleForHeapStart`,
    `GetGPUDescriptorHandleForHeapStart`), view creation (`CreateConstantBufferView`,
    `CreateShaderResourceView`, `CreateUnorderedAccessView`, `CreateRenderTargetView`,
    `CreateDepthStencilView`, `CreateSampler`, `CreateSampler2`),
    `CopyDescriptors`/`CopyDescriptorsSimple`, `SetDescriptorHeaps`, root
    descriptor/table setters, `OMSetRenderTargets`, `ClearRenderTargetView`,
    `ClearDepthStencilView`.
  - Public DirectX-Specs resource-binding signatures including null copy-size arrays
    meaning size 1 and total source/destination count matching.
- Public Win32 / x64 ABI documentation and Windows SDK headers (`winnt.h`, `memoryapi.h`,
  `processthreadsapi.h`):
  - Win64 x64 calling convention, `#[repr(C)]` layout alignment of PODs, little-endian
    multi-byte fields, and the 16-byte public descriptor + 16-byte observed placement
    layout.
  - `VirtualQuery` (`LPCVOID`, `PMEMORY_BASIC_INFORMATION`, `SIZE_T`), x64
    `MEMORY_BASIC_INFORMATION` 48-byte layout (`BaseAddress`, `AllocationBase`,
    `AllocationProtect`, `PartitionId`/padding, `RegionSize`, `State`, `Protect`, `Type`);
    `MEM_COMMIT`/`MEM_RESERVE`/`MEM_FREE`; page protections `PAGE_NOACCESS`,
    `PAGE_READONLY`, `PAGE_READWRITE`, `PAGE_WRITECOPY`, `PAGE_EXECUTE`,
    `PAGE_EXECUTE_READ`, `PAGE_EXECUTE_READWRITE`, `PAGE_EXECUTE_WRITECOPY`, `PAGE_GUARD`,
    `PAGE_NOCACHE`, `PAGE_WRITECOMBINE`.
  - `ReadProcessMemory` (`HANDLE`, `LPCVOID`, `LPVOID`, `SIZE_T`, `SIZE_T*`) and
    `GetCurrentProcess` pseudo-handle contract: bounded copy of the current process'
    readable memory returns failure/partial count instead of faulting the caller.
  - `VirtualAlloc`/`VirtualProtect`/`VirtualFree` only for Windows-gated synthetic test
    page setup/teardown.
- Public MIT Gantry crate APIs at the pinned revision: `DescriptorHeapDesc`,
  `DescriptorKind`, `Descriptor`, `DescriptorRange`, `DescriptorCopy`,
  `HostGpu::{create_descriptor_heap, destroy_descriptor_heap, write_descriptors,
  copy_descriptors, descriptors_written}`, `Features::{max_descriptor_heap_size,
  descriptor_heap_roots}`, `GpuError`/`GpuResult`, `MockHost`.
- Nyxia repository sources: `AGENTS.md`, `designs/m8o-desc-heap-cpu-handle-plan.md`,
  `designs/m8q-descriptor-heap-hardening-plan.md`,
  `designs/m8r-commandlist-validation-plan.md`, `designs/m8p-residual-breakpoint-plan.md`,
  `designs/m8m-xmem-placeholder-plan.md`, `designs/guest-exception-dispatch-plan.md`,
  `crates/nyxia-d3d12/src/{heap,device,cmdlist,trace,types,lib}.rs`,
  `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` and related tests,
  `crates/nyxia-hle/src/{kernel,gamecore,win32_extra,tls}.rs` (existing `VirtualQuery`
  safe-probe pattern and HLE guest-memory model), and Cargo manifests (workspace already
  has `windows-sys` for `nyxia-os`/`nyxia-app`; `nyxia-d3d12` has only `std`, Gantry,
  `thiserror`, and dev-dependency `gantry-host`; direct `kernel32` FFI is already used
  elsewhere in the repository without adding a Cargo dependency).

## 3. Public and observed contract anchors

### 3.1 Preserved public descriptor-heap contract

- `D3D12_DESCRIPTOR_HEAP_DESC`: `ty` in `0..=3`; `num_descriptors == 0` is
  `E_INVALIDARG`; `num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS` (`1 << 21`) is
  `E_OUTOFMEMORY`; unknown flag bits are `E_INVALIDARG`; `SHADER_VISIBLE` on RTV/DSV is
  `E_INVALIDARG`; `node_mask` is `0` or exactly one valid node bit within the device node
  count (single-node device accepts `0`/`1`; `0x5` etc. rejected); accepted descriptor is
  preserved verbatim by `GetDesc`.
- `CreateDescriptorHeap`:
  - Null `pDesc` -> `E_INVALIDARG`.
  - `ppvHeap == NULL` -> capability test: validate descriptor; valid returns `S_FALSE` and
    creates no object, reads no `riid`/extension, calls no host, and allocates no storage.
  - Non-null `ppvHeap`: pointer output aligned, cleared to null first; invalid/misaligned
    returns `E_INVALIDARG`; host `GpuError::OutOfMemory` -> `E_OUTOFMEMORY`, other host
    failures -> `E_FAIL`; invalid `riid` / QI failure returns `E_NOINTERFACE`, output null,
    and cleans up created heap/host heap/views exactly once; `riid == NULL` returns the
    direct COM pointer.
  - Heap object implements `IUnknown`, `ID3D12Object`, `ID3D12DeviceChild`,
    `ID3D12Pageable`, `ID3D12DescriptorHeap` with existing QI/AddRef/Release/refcount/drop
    semantics.
- `ID3D12DescriptorHeap`:
  - `GetDesc` returns stored descriptor verbatim.
  - `GetCPUDescriptorHandleForHeapStart` returns an address-like CPU handle whose `ptr` is
    the start of the heap's CPU descriptor backing; null for forged/null/destroyed heap
    `this`.
  - `GetGPUDescriptorHandleForHeapStart` returns `0` for non-shader-visible heaps and for
    RTV/DSV heaps, and a non-zero opaque encoded token only for shader-visible
    CBV_SRV_UAV/SAMPLER heaps.
  - `GetDescriptorHandleIncrementSize(type)` remains `32` for all valid types
    (`DESCRIPTOR_HANDLE_INCREMENT`), so CPU and GPU slot arithmetic uses the verified
    32-byte stride; `base + slot * 32` addresses slot `slot`.
  - CPU handles are not refcounted/generational and must not be used after heap drop;
    handles from different live heaps are unique. Address-value resolution is
    pointer-value-only and never dereferences `handle.ptr`.
- Views/copies/command lists:
  - View creation validates destination handle resolves to a live heap of the matching
    type and in-range slot before host/descriptor work, writes to the host heap/mirror on
    success, and leaves mirror/views untouched on invalid input/host failure.
  - `CopyDescriptors`/`CopyDescriptorsSimple`: CPU-timeline copies; total counts match;
    source heaps must be non-shader-visible; destination may be any CPU-visible heap;
    ranges may span heaps of the matching type; source and destination must match
    `heaps_type`; checked bounds/caps; invalid inputs are safe no-ops; host copy batches and
    mirrors flush consistently; RTV/DSV copies create distinct owned views and destroy
    overwritten views exactly once.
  - `SetDescriptorHeaps` accepts at most one shader-visible CBV_SRV_UAV and one
    shader-visible SAMPLER heap with host heaps; zero count clears; invalid entries reject
    the whole call without state mutation.
  - Root descriptor-table bindings validate GPU handle encoding, live shader-visible host
    heap, matching range kinds, and checked slot-range bounds before mutation/host call.
  - `OMSetRenderTargets` accepts up to eight RTV handles/array (alignment checked for
    arrays) and a DSV pointer; clears/updates only on fully valid input. Clears validate
    the RTV/DSV handle and color pointer before pass/host work.

### 3.2 Observed extended placement contract

The observed extension is a 16-byte pair immediately following the 16-byte descriptor at
`pDescriptorHeapDesc + 16`:

```text
{ address: u64, size: u64 }   // little-endian x64 layout; synthetic shape only
```

Recognition/behavior rules chosen by this plan:

1. **Probe only on real creation**: probe the extension only after `pDescriptorHeapDesc`
   has been read and validated and only when `ppvHeap != NULL`. The capability probe
   (`ppvHeap == NULL`) never touches bytes after the descriptor.
2. **Safe read**: read the 16 extension bytes only when a bounded public Win32 probe
   confirms the entire `[desc + 16, desc + 32)` range is committed/readable/non-guard; use
   a bounded copy API rather than a raw dereference (Section 4.1). An unreadable/unmapped/
   guard/cross-region-unreadable extension is treated as absent (no placement), never a
   fault.
3. **Shape**: compute `required = count * 32` with checked arithmetic (using
   `DESCRIPTOR_HANDLE_INCREMENT`; `count <= MAX_DESCRIPTOR_HEAP_DESCRIPTORS` bounds this to
   at most 64 MiB). Only a pair with `address != 0 && size == required` is an explicit
   placement request. Zero, `address == 0`, `size == 0`, or `size != required` ("gap"/plain
   caller/zero/mismatch) is ignored and the heap is created with normal host-owned backing.
4. **Explicit-placement safety validation**: for a shape-valid request, require:
   - `address` is 32-byte aligned (`% DESCRIPTOR_HANDLE_INCREMENT == 0`);
   - `address` converts to a non-zero `usize`, `address.checked_add(required_bytes)` does
     not overflow;
   - the full `[address, address + required_bytes)` range is committed and CPU-writable
     (Win32 probe on Windows x64; injected validator in neutral tests);
   - the range does not overlap or duplicate any live descriptor heap CPU range (host-owned
     or placed); checked under the registry write lock at insertion with a preflight check
     before host heap creation;
   - the declared backing protection matches public CPU-manipulable descriptor-heap use:
     committed, no guard/no-access, CPU-writable (and hence readable) pages
     (`PAGE_READWRITE`, `PAGE_WRITECOPY`, `PAGE_EXECUTE_READWRITE`,
     `PAGE_EXECUTE_WRITECOPY`, allowing cache/write-combine modifiers).
   Any failure of explicit-placement validation returns `E_INVALIDARG` before host heap
   creation/local allocation, with no live heap/range registered and guest memory untouched.
5. **Placed backing**: on success, the heap's CPU base is the guest `address`; Nyxia does
   not allocate `CpuDescriptorSlotStorage` for it and returns `D3D12_CPU_DESCRIPTOR_HANDLE
   { ptr: address }` from `GetCPUDescriptorHandleForHeapStart`. Host heap creation/teardown
   for CBV_SRV_UAV/SAMPLER is unchanged; RTV/DSV remain host-heap-less; GPU handles remain
   `0` unless shader-visible CBV_SRV_UAV/SAMPLER, in which case existing encoded GPU tokens
   are returned. Nyxia never frees or reads/writes guest placement bytes, including at
   heap drop; the local `Vec<CpuDescriptorSlot>` mirror is still allocated fallibly because
   consumers use it for descriptor/view state.
6. **Placement scope**: apply the same placement backing contract symmetrically to every
   validated heap type (CBV_SRV_UAV, SAMPLER, RTV, DSV) with the unified 32-byte increment;
   the observed path is shader-visible CBV_SRV_UAV. GPU-handle null/encoding rules are
   unchanged per type.
7. **Plain caller safety**: a plain caller with a 16-byte descriptor and readable arbitrary
   following bytes remains host-owned unless those 16 bytes happen to exactly satisfy the
   full shape+alignment+range+uniqueness predicate. That residual accidental-collision
   possibility is inherent to an undocumented, unmarked extension and is documented; zero/
   mismatch/unreadable/gap cases are explicitly ignored, and no extra heuristic/title
   marker is invented.

## 4. Concrete design

### 4.1 New private `placement` module (`crates/nyxia-d3d12/src/placement.rs`)

Add a private module (`mod placement;` in `crates/nyxia-d3d12/src/lib.rs`, keeping
`lib.rs` thin) containing all platform-neutral validation and the Windows x64 probe. No
new dependency or Gantry change is needed; direct `kernel32` FFI uses the existing
repository pattern (`#[link(name = "kernel32")] unsafe extern "system"` already used by
`nyxia-hle` TLS code).

Types/constants (all compile on every target):

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorPlacementExtension {
    pub address: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlacementBacking {
    pub address: usize,
    pub byte_len: usize,
}
```

Compile-time layout assertions (all targets, public x64 PODs):

- `size_of::<D3D12_DESCRIPTOR_HEAP_DESC>() == 16`;
- `size_of::<DescriptorPlacementExtension>() == 16`;
- Windows-only `MemoryBasicInformation` size `48` and documented field offsets
  (`BaseAddress` 0, `AllocationBase` 8, `AllocationProtect`/`PartitionId` at 16/20,
  `RegionSize` 24, `State` 32, `Protect` 36, `Type` 40; struct padded to 48).

Platform-neutral region walker:

- `RegionInfo { base: usize, size: usize, state: u32, protect: u32 }`.
- `enum ProbeAccess { Read, ReadWrite }`.
- Protection predicates (public WinNT.h constants):
  - readable base values: `PAGE_READONLY`, `PAGE_READWRITE`, `PAGE_WRITECOPY`,
    `PAGE_EXECUTE_READ`, `PAGE_EXECUTE_READWRITE`, `PAGE_EXECUTE_WRITECOPY` (explicitly
    reject `PAGE_NOACCESS`/`PAGE_EXECUTE`-only/unknown base, and reject any
    `PAGE_GUARD`);
  - CPU-writable base values: `PAGE_READWRITE`, `PAGE_WRITECOPY`,
    `PAGE_EXECUTE_READWRITE`, `PAGE_EXECUTE_WRITECOPY` with no `PAGE_GUARD`/`PAGE_NOACCESS`.
- `fn range_has_access(start: usize, len: usize, access: ProbeAccess, mut query: impl
  FnMut(usize) -> Option<RegionInfo>) -> bool`:
  - reject `start == 0 || len == 0`; `let Some(end) = start.checked_add(len) else {
    return false; }`;
  - loop while `cursor < end` with a fixed iteration cap (e.g. `1 << 16`, enough for a
    64 MiB range at 4 KiB pages) and require every step to advance:
    - `query(cursor)` must return `Some(region)`;
    - `region.state == MEM_COMMIT`;
    - protected base value allowed for `access`, no `PAGE_GUARD`;
    - `region.size > 0`, `region.base <= cursor`, checked `region.base +
      region.size > cursor`;
    - advance `cursor = min(region_end, end)`;
  - returns `true` only after every byte of the range is validated; any failure/overflow/
    no-progress returns `false`.
- Unit tests exercise this walker on all targets with synthetic queries (single region,
  page-boundary crossing, multiple regions, uncommitted/reserved/free, no-access,
  execute-only, guard, read-only vs ReadWrite, cache/write-combine modifiers, overflow,
  zero start/len, query failure, non-advancing/foreign region).

Windows x64 probe (`#[cfg(all(windows, target_arch = "x86_64"))]`):

```rust
#[repr(C)]
struct MemoryBasicInformation { /* public 48-byte x64 layout */ }

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualQuery(addr: *const c_void, out: *mut MemoryBasicInformation, len: usize) -> usize;
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(process: *mut c_void, base: *const c_void, out: *mut c_void,
                         size: usize, read: *mut usize) -> i32;
}
```

- `query_region(addr)`: zero-initialized local MBI; call `VirtualQuery` with
  `size_of::<MemoryBasicInformation>()`; return `None` if `queried < size_of`; otherwise
  map to `RegionInfo`.
- `read_placement_extension(desc: *const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<
  DescriptorPlacementExtension>`:
  1. compute `ext_addr = (desc as usize).checked_add(size_of::<D3D12_DESCRIPTOR_HEAP_DESC>())?`;
  2. reject if `!range_has_access(ext_addr, 16, ProbeAccess::Read, query_region)` — this
     handles descriptors near a page/region end whose following page is unmapped/no-access/
     guard without reading it;
  3. copy the 16 bytes into a local `[u8; 16]` with `ReadProcessMemory(GetCurrentProcess(),
     ext_addr as *const c_void, local.as_mut_ptr().cast(), 16, &mut read)`; require
     non-zero return and `read == 16`; this bounded OS copy also avoids faulting/UB on a
     concurrent unmap between query and copy;
  4. decode two little-endian `u64`s into `DescriptorPlacementExtension` and return
     `Some`. Any failure returns `None` (treated as no extension/unplaced).
- `validate_placement_range(address, byte_len) -> bool`: `address != 0 && byte_len > 0 &&
  range_has_access(address, byte_len, ProbeAccess::ReadWrite, query_region)`.
- Non-Windows/non-x86_64 stub: `read_placement_extension` returns `None`;
  `validate_placement_range` returns `false`; no FFI declarations exist on those targets.
  Production behavior off Windows x64 is therefore always host-owned unplaced; all
  placement logic remains platform-neutral and testable via injected hooks.

Classifier (all targets):

```rust
fn required_placement_bytes(desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Option<u64> {
    // Desc validated (count in 1..=cap); checked multiplication by 32.
    u64::from(desc.num_descriptors).checked_mul(DESCRIPTOR_HANDLE_INCREMENT as u64)
}

fn classify_placement_extension(
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    ext: Option<DescriptorPlacementExtension>,
    validate_range: impl FnOnce(usize, usize) -> bool,
) -> Result<Option<PlacementBacking>, HRESULT>
```

Rules in order:

1. `None` -> `Ok(None)`.
2. Compute `required` checked; if `None` -> `Ok(None)` (defensive; valid desc never
   overflows this multiplication).
3. If `ext.address == 0 || ext.size == 0 || ext.size != required` -> `Ok(None)`:
   zero/gap/mismatch is ignored and the heap stays unplaced (protects plain callers and
   older callers that leave arbitrary adjacent words).
4. Otherwise this is an explicit placement request (`address != 0 && size == required`):
   - reject `ext.address % DESCRIPTOR_HANDLE_INCREMENT as u64 != 0` -> `Err(E_INVALIDARG)`;
   - `usize::try_from(ext.address)` and `usize::try_from(ext.size)`; reject failure/
     zero/aligned-check failure;
   - require `address.checked_add(byte_len).is_some()` else `Err(E_INVALIDARG)`;
   - require `validate_range(address, byte_len)` else `Err(E_INVALIDARG)`;
   - return `Ok(Some(PlacementBacking { address, byte_len }))`.
   The registry overlap/uniqueness check is separate (Section 4.4) because it depends on
   live entries and is rechecked atomically at insertion.

Tests for probe/classifier:

- All targets: pure classifications with synthetic extension values (no extension, zero,
  address-only, size-only, wrong size, misaligned address, overflow, range-validator
  false/true, expected not-invoked/called counts) and region walker tests; no unreadable
  memory is actually dereferenced on non-Windows.
- Windows x64-gated: real `VirtualQuery`/`ReadProcessMemory` probes on stack/heap buffers;
  descriptor at end of a committed page followed by a `PAGE_NOACCESS` page returns `None`
  and does not fault; placement range on `PAGE_NOACCESS`/`PAGE_READONLY`/`PAGE_GUARD` pages
  returns `false`; `VirtualAlloc`/`VirtualProtect`/`VirtualFree` test allocations are
  restored/freed via RAII guards; no direct read of inaccessible pages.

### 4.2 `CreateDescriptorHeap` ordering, validation, allocation, and cleanup (`device.rs`)

Preserve the current outer behavior and validation order, inserting placement handling
only after a valid descriptor is known and only for real creation:

1. `is_active_device(this)` first; invalid/null `this` returns `E_INVALIDARG` (clearing
   aligned non-null `ppvHeap` as today) without probing/reading extension.
2. `ppvHeap == NULL` capability path (unchanged): null `pDesc` -> `E_INVALIDARG`;
   otherwise read/copy descriptor with `read_unaligned`, validate -> validation HRESULT or
   `S_FALSE`; never read `riid`, extension, host, or storage.
3. `ppvHeap != NULL`: check output alignment -> `E_INVALIDARG`; clear `*ppvHeap = null`;
   read/copy descriptor (null -> `E_INVALIDARG`) and validate; copy non-null `riid` once
   into local `Option<GUID>`.
4. **Placement probe/validation** (new), using the original `pDescriptorHeapDesc` pointer:
   - call `placement::read_placement_extension(desc)` (production Windows x64) or injected
     hook in tests; unreadable/absent -> `None`;
   - call `placement::classify_placement_extension(&d, ext, validate_range)`; `Ok(None)`
     -> unplaced path; `Ok(Some(backing))` -> placed path; `Err(hr)` -> return `(hr,
     "none")` before any host call/storage;
   - preflight registry range availability for `backing` (`address, byte_len`) via a
     read-lock check; if overlapping/duplicate with any live heap range -> return
     `E_INVALIDARG` before host call/storage. This preflight is advisory for race
     behavior; insertion remains authoritative under the write lock.
5. **Host heap creation** unchanged: for CBV_SRV_UAV create
   `DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, count)` with
   `shader_visible`; for SAMPLER use `DescriptorKind::Sampler`; map
   `GpuError::OutOfMemory` -> `E_OUTOFMEMORY`, other errors -> `E_FAIL`; for RTV/DSV no
   host heap (`host_heap = None`). Host-first ordering is preserved for both placed and
   unplaced paths so a host refusal does not trigger eager local allocation.
6. **Local allocation** with single cleanup path:
   - Factor a generic helper in `heap.rs` (for example
     `try_alloc_descriptor_heap_backing_or_release(host_heap, allocate, release_host_heap)
     -> Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>), HRESULT>`), where `allocate` is a
     fallible closure and `release_host_heap` destroys `host_heap` exactly once on `Err`
     only when `Some`.
   - Placed: allocate **only** the mirror via new
     `try_alloc_descriptor_heap_mirror(count)` (cap-checked, `try_reserve_exact` +
     `resize`, error `E_OUTOFMEMORY`), then build `HeapCpuBacking::Placed(backing)`. No
     `CpuDescriptorSlotStorage` allocation occurs.
   - Unplaced: allocate storage + mirror via existing
     `try_alloc_descriptor_heap_storage(count)` (preserving its signature/behavior and
     `E_OUTOFMEMORY` mapping), build `HeapCpuBacking::Owned(storage)`.
   - On local allocation `Err(hr)`: cleanup helper destroys the host heap once if one was
     created; return `(hr, "none")`; no registry entry/heap is created; any placement
     memory remains guest-owned/untouched.
   - Keep `try_alloc_descriptor_heap_storage_or_release` API/behavior for existing callers/
     tests, delegating to the generic helper (tests continue to prove `Some`/`None`/
     success cleanup).
7. **`new_descriptor_heap` / registry insertion**:
   - Construct `HeapEntry` with `desc`, `host_heap`, mirror `slots`, and
     `cpu_backing: HeapCpuBacking` (Section 4.3).
   - Insert into `DescriptorRegistry` with authoritative range validity/overlap check and
     wrap-safe ID allocation under the registry write lock (Section 4.4). On failure,
     destroy the host heap exactly once if created (outside the registry lock), drop the
     local entry/backing (placed backing drop is a no-op for guest memory; owned storage
     drops its Box), and map `E_INVALIDARG` for range conflict vs `E_OUTOFMEMORY` for ID
     exhaustion/allocation as appropriate.
8. **COM interface return**: existing `return_com_interface` behavior; bad `riid` QI
   failure drops the heap COM object, whose `Drop` removes registry entry, unregisters
   live heap object, destroys views/host heap once; placed guest memory is never freed.
   Success returns the heap object/refcount ownership unchanged.
9. **Result/backing trace categories**: on success report static category strings
   (`placed-cbv-srv-uav`, `placed-sampler`, `placed-cpu-only` for placed backing;
   existing `host-cbv-srv-uav`, `host-sampler`, `cpu-only` unchanged for unplaced);
   early/error returns keep `none`/existing patterns. No placement address or raw pointer
   is added to trace output.

Testability seam: implement the inner creation body as a private generic/hook helper
(for example `create_descriptor_heap_inner_with_probe(..., read_extension, validate_range)`)
so unit tests on every target can inject synthetic extension bytes, backing-range
success/failure, and failure ordering without touching real unreadable memory or Windows
FFI. Production calls it with the `placement` platform functions.

HRESULT summary (deterministic):

- `E_INVALIDARG`: invalid/null descriptor, invalid flags/type/node mask, misaligned
  `ppvHeap`, invalid explicit placement (alignment/overflow/range/overlap/duplicate).
- `E_OUTOFMEMORY`: count above safety cap, local storage/mirror allocation failure, ID
  exhaustion; host `OutOfMemory` also maps here.
- `E_FAIL`: other host heap creation failures.
- `S_FALSE`: valid descriptor capability probe with `ppvHeap == NULL`.
- `E_NOINTERFACE`: failed QI for requested `riid`; output null and heap cleaned up.
- `S_OK`: created heap returned (or direct COM pointer when `riid == NULL`).

### 4.3 HeapEntry backing representation, mirror, caps, and drop (`heap.rs`)

Represent the two mutually exclusive CPU backings with an enum stored in `HeapEntry`:

```rust
pub(crate) enum HeapCpuBacking {
    Owned(Box<[CpuDescriptorSlotStorage]>),
    Placed(PlacementBacking), // address: usize, byte_len: usize
}
```

- `HeapEntry` keeps existing public fields `desc`, `host_heap`, `slots: RwLock<Vec<
  CpuDescriptorSlot>>`; replace private `cpu_storage: Box<[...]>` with private
  `cpu_backing: HeapCpuBacking`. Constructors/invariants:
  - Owned: storage length == count, 32-byte aligned/sized, zero-initialized; `byte_len =
    storage.len() * 32`; `cpu_base = storage.as_ptr() as usize`.
  - Placed: `byte_len == count * 32` (checked), `address != 0`, `address % 32 == 0`,
    `address + byte_len` representable; no owned allocation exists.
  - Every heap has exactly one backing variant; no `CpuDescriptorSlotStorage` is allocated
    for placed heaps; storage Box stays alive via `Arc<HeapEntry>` for owned heaps.
- Accessors:
  - `pub fn cpu_base(&self) -> usize` returns owned storage pointer or placement address;
    placed base is the guest address.
  - `pub(crate) fn cpu_range(&self) -> (usize, usize)` (or `cpu_byte_len`) returns
    `(base, byte_len)` with checked consistency; invalid invariant fails closed in
    resolver/registry (never panics across FFI).
  - `pub(crate) fn is_placed(&self) -> bool` if useful for unit tests/diagnostics (no
    public API requirement).
- New/refactored allocation helpers:
  - `try_alloc_descriptor_heap_mirror(count) -> Result<Vec<CpuDescriptorSlot>, HRESULT>`:
    cap reject `E_OUTOFMEMORY`; `Vec::new()` + `try_reserve_exact(count)`; `resize(count,
    CpuDescriptorSlot::Empty)`; map allocation failure to `E_OUTOFMEMORY`.
  - `try_alloc_descriptor_heap_storage(count) -> Result<(Box<[CpuDescriptorSlotStorage]>,
    Vec<CpuDescriptorSlot>), HRESULT>` preserved for unplaced behavior (may reuse the
    mirror helper after allocating storage, keeping storage-first/mirror-failure cleanup
    and error mapping unchanged).
  - Generic cleanup helper as in Section 4.2; existing
    `try_alloc_descriptor_heap_storage_or_release` preserved as a wrapper so existing
    unit tests (`storage_cleanup_helper_releases_host_heap_only_on_failure`) keep passing,
    plus new helper tests for mirror allocations on `Some`/`None`/success/failure.
- Cap docs update:
  - `MAX_DESCRIPTOR_HEAP_DESCRIPTORS = 1 << 21` and
    `MAX_DESCRIPTOR_GPU_HANDLE_SLOTS = 1 << 27` are unchanged (observed 1,245,184 fits;
    cap+1/`u32::MAX` still `E_OUTOFMEMORY`; GPU slot encoding limit unchanged).
  - Document actual memory: unplaced eager backing is `count * (32 +
    size_of::<CpuDescriptorSlot>())` bytes (32-byte storage = 64 MiB at cap plus mirror);
    placed local backing is only the mirror `count * size_of::<CpuDescriptorSlot>()` bytes
    because guest memory owns the `32 * count` descriptor bytes. Remove any inaccurate
    "tens of MiB" combined wording.
- `new_descriptor_heap` accepts `cpu_backing: HeapCpuBacking` plus mirror `Vec`, and
  returns `Result<ComPtr<ID3D12DescriptorHeap>, InsertError>`/HRESULT-like error so
  overlap vs OOM can be mapped. Registry insertion failure releases host heap once; entry
  drops owned storage/place marker without touching guest placement.
- `DescriptorHeapState::drop` ordering preserved: unregister live heap COM pointer, remove
  registry entry (unregisters CPU range), snapshot/destroy every owned RTV/DSV view exactly
  once, destroy host heap if `Some`; placed guest backing is neither freed nor
  dereferenced; final `Arc<HeapEntry>` drop frees only owned storage/private mirror state.

### 4.4 DescriptorRegistry resolution, uniqueness, and APIs (`heap.rs`)

Current public surface (`new`, `insert -> Option<u32>`, `get`, `resolve_cpu_handle`,
`resolve_heap_object`, `remove`) is retained to keep existing tests/consumers compiling.
Add internal range-aware insertion and error detail:

- **Resolution (`resolve_cpu_handle`)**:
  - Still pointer-value arithmetic only; never dereferences `handle.ptr` or placement
    memory.
  - Reject `handle.ptr == 0`; take registry read lock (poison recovery `into_inner`);
    iterate live entries; for each entry compute `(base, byte_len) = entry.cpu_range()`;
    `offset = handle.ptr.checked_sub(base)?`; require `offset % 32 == 0`, `offset <
    byte_len`, and `slot = offset / 32 < desc.num_descriptors`; return
    `ResolvedCpuDescriptor { heap_id, slot: slot as u32, entry: Arc::clone(entry) }`.
  - A handle is accepted only if its value lies in a live registered heap's CPU range
    (owned or placed) at an aligned in-range slot. Null/misaligned/out-of-range/foreign/
    forged/stale/destroyed-heap handles resolve `None`. No arbitrary pointer/range is
    accepted outside live registered entries.
  - Documents: CPU handles are raw addresses, not generational; after heap removal its
    range is unregistered and stale handles resolve `None`; if the guest/allocator later
    reuses the same address for a new live heap/placement, old handle values alias the new
    heap (address ABA), inherent to address handles and prohibited for use by public docs;
    deterministic unit tests model reuse without relying on allocator behavior.
- **Range uniqueness/overlap**:
  - `DescriptorRegistry::cpu_range_available(base, byte_len) -> bool`: validate
    `base != 0`, `byte_len > 0`, checked end; under read lock, ensure no live entry's
    `[entry_base, entry_base + entry_len)` intersects `[base, base + byte_len)` (half-open
    interval test with checked ends). This covers duplicate placement address, partial
    overlap in either direction, overlap with another placed heap, and overlap with a
    live host-owned heap's boxed storage.
  - `try_insert(entry) -> Result<u32, RegistryInsertError>` (or equivalent internal
    enum `{ RangeConflict, IdExhausted }`):
    - acquire registry write lock (poison recovery); validate candidate range and reject
      any overlap against existing live entries;
    - allocate next ID using existing wrap-safe CAS loop (never 0; reject `0`/`u32::MAX`
      exhaustion) while preserving numeric ID semantics;
    - insert `Arc<HeapEntry>`; return ID/error without holding the lock across host calls.
  - Existing `pub fn insert(&self, entry) -> Option<u32>` delegates to `try_insert(...).ok()`
    preserving tests and public behavior; `new_descriptor_heap` uses `try_insert` to map
    overlap -> `E_INVALIDARG` and ID exhaustion -> `E_OUTOFMEMORY`.
  - `remove(id)` unchanged (write lock poison-tolerant); removal unregisters the range so
    a later heap may reuse the address. `resolve_heap_object(this)` unchanged pointer-value
    live COM lookup.
  - Concurrency: preflight read check is optional early fail; authoritative check is under
    the insertion write lock, so concurrent duplicate/overlapping placements cannot both
    succeed; loser destroys any host heap once and registers nothing. No lock held across
    host destroy/QI/trace.

### 4.5 Handles, GPU/increment arithmetic, and consumer mapping

- **CPU handles**:
  - Owned heap: `GetCPUDescriptorHandleForHeapStart` returns owned storage base as today.
  - Placed heap: returns `{ ptr: placement.address }`; `GetDesc` is unchanged; every slot
    handle is `address + slot * 32`; the guest equality check
    (`returned_ptr == placement.address`) succeeds.
  - `GetCPUDescriptorHandleForHeapStart` uses live-heap COM registry pointer validation as
    today (forged/null/destroyed `this` -> zero handle) and does not dereference placement
    memory.
- **GPU handles and increment**:
  - `GetDescriptorHandleIncrementSize` remains `32` for all valid types (existing uniform
    stride); no per-type/backing-dependent change.
  - `encode_gpu_handle(heap_id, slot) = (heap_id << 32) | (slot * 32)`;
    `decode_gpu_handle` retains zero-id/misalignment rejection. `GetGPUDescriptorHandleForHeapStart`
    returns encoded base only for shader-visible CBV_SRV_UAV/SAMPLER heaps and `{ptr: 0}`
    for non-shader-visible/RTV/DSV heaps, independent of CPU backing kind.
  - GPU handle arithmetic and guest offset use: `gpu_base + (slot * 32)` decodes to the
    same `(heap_id, slot)` for placed and unplaced heaps; a guest computing a slot delta
    from CPU handles (`cpu_slot - cpu_base == slot * 32`) and adding that delta to the GPU
    base gets the corresponding GPU slot token. GPU tokens are opaque encodings and are
    not derived from/related to the placement virtual address; no public contract requires
    `gpu_handle - cpu_handle` to be meaningful. If the live probe later shows a guest
    requiring GPU handles to be placement-relative virtual addresses, stop and escalate
    rather than guessing.
- **Consumer enumeration** (all sites found by repository search; none other under
  `crates/nyxia-d3d12/src`/`tests`):
  - `device.rs:1762-1775` `resolve_descriptor_destination`: resolves CPU handle and
    validates heap type/slot bounds; consumed by:
    - `CreateConstantBufferView` (`1777-1802`) — CBV_SRV_UAV type;
    - `CreateShaderResourceView` (`1804-1882`) — CBV_SRV_UAV; texture view creation only
      after destination validated; view destroyed if write fails;
    - `CreateUnorderedAccessView` (`1884-1958`) — CBV_SRV_UAV;
    - `CreateRenderTargetView` (`1960-2031`) — RTV type; mirror recipe stored;
    - `CreateDepthStencilView` (`2033-2102`) — DSV type; mirror recipe stored;
    - `CreateSampler` (`2104-2130`) — SAMPLER type;
    - `sampler2_inner` (`2722-2820`) — SAMPLER type; validates handle/host heap/mirror slot
      before reading desc; trace unchanged aside from destination resolution.
  - `device.rs:2132-2155` `write_shader_descriptor`: checks host heap/slot, calls
    `host.write_descriptors` + `descriptors_written`, updates mirror only on success; no
    storage bytes touched.
  - `device.rs:2162-2263` `MAX_DESCRIPTOR_COPY_RANGES`/`MAX_DESCRIPTOR_COPY_TOTAL`,
    `parse_copy_ranges`: resolves every destination/source CPU handle, validates heap
    type/heap flags (`is_source` must be non-shader-visible)/checked slot counts against
    `desc.num_descriptors`; placed heap ranges go through the same resolver.
  - `device.rs:2353-2692`: `copy_host_descriptor_chunks` (host copy + mirror snapshot/
    commit), `copy_cpu_view_descriptor_chunks` (RTV/DSV recreate views/destroy old once),
    `dev_copy_descriptors` (slot 23) and `dev_copy_descriptors_simple` (slot 24). All
    require host heaps for CBV/SRV/UAV/SAMPLER copies; placed heaps still have host heaps
    and mirrors, so copied ranges/flushes work unchanged; RTV/DSV placed heaps use mirror
    view recipe and host texture-view calls unchanged.
  - `cmdlist.rs:1594-1671` `cmd_set_descriptor_heaps`: resolves COM heap objects by
    pointer value, requires shader-visible flag + host heap + CBV_SRV_UAV/SAMPLER type; a
    placed heap has the same desc/host heap metadata, so valid placed shader-visible heaps
    bind their host heap IDs; non-shader-visible/RTV/DSV placed heaps remain rejected; all
    validation before mutation unchanged.
  - `cmdlist.rs:1730-1813` `record_root_table`: decodes GPU handle, looks up heap by
    numeric ID, validates shader-visible/host heap/type/range kinds/checked bounds before
    state mutation/host call; placed shader-visible heaps decode identically.
  - `cmdlist.rs:2345-2453` `cmd_om_set_render_targets`: resolves single-range/array RTV
    CPU handles and optional DSV handle via `resolve_cpu_handle`, checks RTV/DSV types,
    bounds/arrays, mirror view IDs; whole-call no-op on invalid input; placed RTV/DSV
    handles work through mirror.
  - `cmdlist.rs:2455-2512` `cmd_clear_depth_stencil_view`: resolves DSV handle/type/slot/
    mirror view before pass handling/host clear.
  - `cmdlist.rs:2514-2560` `cmd_clear_render_target_view`: null color early no-op; resolves
    RTV handle/type/slot/mirror view before reading color and host clear.
  - `cmdlist.rs:2638-2652` `ClearUnorderedAccessView*` stubs remain unchanged (no-op, out
    of scope); no other CPU/GPU descriptor consumption exists in `resource.rs`,
    `root_sig.rs`, `queue.rs`, etc. (verified by search).
- View handlers/copies/command lists must not assume `CpuDescriptorSlotStorage` exists;
  they access only `HeapEntry::slots` mirror, `host_heap`, `desc`, and resolver results.
  No consumer reads/writes placement bytes.

### 4.6 Cap math, host IDs, and lifecycle invariants

- `MAX_DESCRIPTOR_HEAP_DESCRIPTORS`/`MAX_DESCRIPTOR_GPU_HANDLE_SLOTS` unchanged; count
  1,245,184 accepted, cap+1/`u32::MAX` rejected `E_OUTOFMEMORY` before probe/host/
  allocation where applicable (descriptor validation precedes placement probe).
- Numeric heap IDs: allocation/CAS wrap-safety preserved; IDs start at 1 and are never 0;
  overlap/range failure does not register an entry/range; ID exhaustion maps to
  `E_OUTOFMEMORY` and cleans up host heap once. Node mask/flags/types preserved in entry
  `desc`; placement is not exposed in `GetDesc`.
- Guest placement ownership: Nyxia never calls `VirtualFree`/`free`/drop on placement
  address. Drop unregisters the range and removes the registry entry; guest memory stays
  allocated/owned by guest and can be reused later. Mirror (`Vec<CpuDescriptorSlot>`) is
  local host state and drops normally.
- Duplicate/overlap: same placement address or overlapping byte range with any live heap
  (owned or placed) rejects `E_INVALIDARG`; adjacent non-overlapping ranges allowed.
  After drop, reusing the same placement address for a new heap is allowed; old handles
  then exhibit the documented ABA address alias limitation (deterministic unit test).
- Stale/forged pointers: handles outside live ranges or misaligned/out-of-range return
  `None`; stale placement handshakes after drop resolve `None` until reuse; forged COM
  `this` pointers remain rejected by live-heap object registry; poisoned registry/slot/
  live-heap locks recover with `into_inner`.
- Failure cleanup matrix:
  - invalid desc/placement/range/overlap before host creation -> no host heap/storage/
    registry entry; guest untouched;
  - host create error -> mapped HRESULT, no local allocation/registry;
  - local allocation failure (owned storage/mirror or placed mirror) -> host heap
    destroyed once if created, error returned, no registry entry, guest untouched;
  - registry insertion failure after host creation (race overlap/ID exhaustion) -> host
    heap destroyed once outside lock, entry dropped (owned storage freed; placed marker
    no-op), no registration;
  - QI failure -> state drop unregisters/removes, destroys views/host heap once, placement
    untouched.

### 4.7 Trace, gating, caps, and privacy

- Existing trace gating (`NYXIA_TRACE_D3D12` / `--trace-d3d12`) and per-family caps are
  preserved; disabled paths return before formatting/atomics/allocation. No raw address,
  path, module/title name, or guest memory contents are printed; `CreateDescriptorHeap`
  continues to print only descriptor fields, `ppHeap` null/present, `riid` name, static
  backing category, HRESULT. Add only static placed backing categories (no address) and
  tests for formatter determinism/gating/caps if needed; existing unplaced trace strings
  remain unchanged so current trace tests stay green. Heap accessor traces continue to
  print handle numeric values as before (privacy-safe category; no placement bytes).
- Any scratch instrumentation for Phase 0 remains temporary, outside final diff, and raw
  logs never enter the repository/PR/issue. Only final code, docs, and synthetic tests are
  committed.

### 4.8 Cross-platform gating and dependencies

- `placement.rs` FFI and `MemoryBasicInformation`/probe implementation are
  `#[cfg(all(windows, target_arch = "x86_64"))]`; all other targets use no-op platform
  stubs returning `None`/`false`. Pure layout/classification/region-walker tests and
  injected-hook device/heap tests compile and run on all targets.
- `nyxia-d3d12/Cargo.toml`, workspace `Cargo.toml`, `Cargo.lock`, Gantry checkouts, and
  `nyxia-hle`/`nyxia-app`/`nyxia-os`/`nyxia-vfs` are untouched; direct `kernel32` FFI links
  existing Windows system import libraries under `cfg(windows)` using the repository's
  existing pattern, adding no crate dependency.
- Windows smoke/validation and Linux check/test floors stay green; no Gantry edits.

## 5. File-touch matrix

| File | Changes |
|---|---|
| `designs/m8t-heap-placement-plan.md` | This plan; Author appends a privacy-safe post-implementation addendum (gate/probe result categories, no raw logs/addresses/title names/pinned test counts). |
| `crates/nyxia-d3d12/src/placement.rs` (new, private) | Observed extension pair + `PlacementBacking` types/layout assertions; checked required-size math; pure `RegionInfo`/protection/`range_has_access` walker; Windows x64-gated `VirtualQuery`/`ReadProcessMemory`/`GetCurrentProcess` FFI and bounded extension read/range validator; non-Windows stubs; `classify_placement_extension`; all-target pure unit tests + Windows x64 real page/probe tests. |
| `crates/nyxia-d3d12/src/lib.rs` | Add private `mod placement;` only (thin module declaration, no public API). |
| `crates/nyxia-d3d12/src/heap.rs` | Add `PlacementBacking`/`HeapCpuBacking` enum, update `HeapEntry` fields/accessors/invariants; add `try_alloc_descriptor_heap_mirror` and generic backing/cleanup helper preserving existing storage/cleanup APIs; update cap math docs; update `new_descriptor_heap` to accept backing and return typed insertion errors; add range-aware `try_insert`/conflict-aware error while preserving `insert`/`get`/`remove`/`resolve_cpu_handle`/`resolve_heap_object` signatures; tighten `resolve_cpu_handle` over `(base, byte_len)` live ranges without dereference; preserve drop host/view cleanup (never free placed backing); add all-target unit tests (backing/mirror/cleanup/range overlap/ABA/forged/stale/poison/cap). |
| `crates/nyxia-d3d12/src/device.rs` | Wire placement probe/classifier into `create_descriptor_heap_inner` with internal injectable probe/validator seam; preserve capability-probe/validation/riid/host-first/error-mapping/QI ordering; preflight + authoritative registry conflict handling; placed path allocates mirror only; unplaced path preserved; add static placed backing trace categories; add all-target unit tests with injected extensions/validators/failures (including large-count geometry and host/cleanup ordering) alongside existing `validate_descriptor_heap_desc_boundaries`. |
| `crates/nyxia-d3d12/src/types.rs` | Documentation-only update for CPU descriptor handle docs (owned host storage or guest-owned placement address; host never dereferences/reinterprets placed bytes; opaque address/ABA lifetime) and GPU handle/increment docs remain `0`/encoded/32 semantics. |
| `crates/nyxia-d3d12/src/trace.rs` | No format/gating/cap behavior change expected; add placed static-category formatter test if helpful and keep existing descriptor-heap trace tests/gating/cap expectations unchanged. |
| `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` | Add all-target plain/gap/mismatch/capability tests and Windows x64-gated full public placed-heap tests (large 1,245,184-slot placement + handle equality/GPU arithmetic/resolution/cleanup, smaller placed heaps for views/copies/root tables/command-list consumers, duplicate/overlap/misaligned/unreadable/guard/read-only rejection, placement bytes untouched, drop/reuse/ABA, host failure cleanup, trace/gating regressions); keep all existing unplaced tests green. Use synthetic aligned buffers and test FFI only under Windows gate. |
| `crates/nyxia-d3d12/tests/{device_78_79_tests.rs,mock_bridge_tests.rs,cmdlist_vtable_tests.rs,xbox_device_tests.rs,open_existing_heap_tests.rs,cmdlist_ext_slots_tests.rs,queue_*_tests.rs}` | No expected behavior change; verify all existing unplaced heap/view/copy/root/command-list tests remain green. Edit only if compile/assertion requires it, and do not weaken contract checks. |
| `crates/nyxia-d3d12/Cargo.toml`, workspace `Cargo.toml`, `Cargo.lock`, Gantry checkouts, `crates/nyxia-hle`, `crates/nyxia-app`, `crates/nyxia-os`, `crates/nyxia-vfs`, unrelated `designs/*` | Untouched. No new dependencies, no Gantry edits, no title data/paths/logs/session IDs. |

No scratch code or temporary raw logs are committed. Only `designs/m8t-heap-placement-plan.md`
is added by the Planner; Author implements code/tests and stages/tracks all new files before
the final privacy scan.

## 6. Invariants and failure modes

- **I1 - Safe extension probe:** `CreateDescriptorHeap` never reads `desc + 16` unless the
  descriptor is valid and `ppvHeap != NULL`; Windows x64 validates the full 16-byte extension
  range via `VirtualQuery` (committed/readable/non-guard across region boundaries) before a
  bounded `ReadProcessMemory` copy, treating any failure/short read/overflow as no
  extension. Non-Windows never reads extension bytes. Plain callers with unmapped/guard/
  unreadable following memory never fault; zero/gap/mismatch extension pairs are ignored
  and stay unplaced.
- **I2 - Placement validation/atomicity:** A shape-valid placement (`address != 0 &&
  size == count * 32`) requires 32-byte alignment, checked nonzero `usize`/range overflow,
  committed CPU-writable full range, and no live overlap/duplicate; invalid explicit
  placement returns `E_INVALIDARG` before host heap creation/local allocation with no
  registry entry/host call/leak and guest memory untouched. Cap+1/`u32::MAX` still rejected
  `E_OUTOFMEMORY`; zero count invalid.
- **I3 - Backing exclusivity and ownership:** Every `HeapEntry` has exactly one
  `HeapCpuBacking`; placed entries allocate no `CpuDescriptorSlotStorage`; owned entries
  allocate zero-initialized 32-byte slots as before; placed backing is guest-owned and never
  read/written/reinterpreted/freed by Nyxia; mirror `Vec<CpuDescriptorSlot>` is local,
  fallibly allocated, and drops with the heap; storage Boxes stay alive while `Arc<HeapEntry>`
  resolves.
- **I4 - Resolution authenticity/uniqueness:** `resolve_cpu_handle` is pointer-value
  arithmetic only over live registered ranges `(base, byte_len)` with aligned in-range
  slot checks; null/misaligned/out-of-range/foreign/forged/stale/destroyed handles resolve
  `None` while live; live ranges are unique/non-overlapping (owned and placed) enforced at
  insertion under write lock; drop unregisters range; address-reuse ABA is documented and
  tested deterministically. `resolve_heap_object` and live COM `this` validation unchanged.
- **I5 - Handle/consumer preservation:** Placed CPU start equals placement address;
  owned start remains owned storage pointer; `GetDesc` verbatim; increment 32 and GPU encoded
  semantics unchanged (zero for non-shader-visible/RTV/DSV; non-zero encoded for shader-
  visible CBV_SRV_UAV/SAMPLER); decode rejects zero/misaligned; views, copies, mirrors,
  root tables, `SetDescriptorHeaps`, `OMSetRenderTargets`, clears all validate type/bounds/
  ranges and resolve placed/owned handles through the same registry; invalid inputs remain
  whole-call no-ops preserving state/host logs; no consumer dereferences placement bytes.
- **I6 - Cleanup/refcount:** Host heap creation/teardown for CBV_SRV_UAV/SAMPLER unchanged;
  host-first creation ordering; any local allocation/registry/QI failure destroys host
  heap once, destroys no untracked views, loops/stale entries absent; final release removes
  registry/range, destroys each RTV/DSV view once, host heap once, and never frees guest
  placement backing; QI/AddRef/Release/refcount behavior unchanged; poisoned locks recover.
- **I7 - FFI/concurrency/portability:** No `unwrap`/panic across FFI on guest inputs; checked
  arithmetic for sizes/offsets/ends/IDs; `read_unaligned` where scalar copies apply; no
  typed slice from invalid guest arrays (existing checks preserved); registry/live-heap/
  slot locks poison-tolerant and never held across host calls or conflicting orders;
  Windows x64 FFI/probe gated; Linux/non-Windows builds/tests use neutral stubs/hooks and
  remain green; no new dependencies/Gantry changes.
- **I8 - Trace/privacy/scope:** Traces gated/capped/no raw addresses or guest memory
  contents; permanent changes only, scratch edits removed; no title names/hashes/raw logs/
  addresses/module names/machine paths/session IDs/pinned test counts in tracked files/PR;
  no title-specific workarounds; no #158 boundary-overclaim; stop/escalate honestly if
  observation/contract cannot justify a step.

## 7. Formal soundness checklist (Author verifies after implementation)

- [x] Compile-time layout assertions prove `D3D12_DESCRIPTOR_HEAP_DESC` 16 bytes,
  extension pair 16 bytes, x64 `MEMORY_BASIC_INFORMATION` 48 bytes/field offsets;
  little-endian decode matches public x64 ABI. (Verified in `placement.rs` compile-time
  assertions and layout tests.)
- [x] Probe soundness: descriptor invalid/capability paths never probe; Windows x64
  `VirtualQuery`-verified 16-byte range + bounded `ReadProcessMemory` copy; page/region
  boundary, unmapped, no-access, guard, short-read, overflow, and non-Windows cases return
  no placement without fault; pure walker tests cover all synthetic region/protection
  cases; zero/gap/mismatch ignored; only exact shape+valid range enters placed path.
  (Verified by pure walker/classifier tests, injected device tests, and real Windows x64
  page/FFI probe tests.)
- [x] Explicit placement validation rejects misaligned, zero, size-mismatch-derived,
  overflow, unreadable/read-only/guard, duplicate, and overlapping live ranges with
  `E_INVALIDARG` before host creation/local allocation; adjacent ranges and post-drop reuse
  work; registry write-lock check prevents concurrent duplicate/overlap. (Verified by
  classifier/injected/registry/real-page tests and atomic duplicate-insert test.)
- [x] Backing proof: enum exclusivity; placed heap has no `CpuDescriptorSlotStorage`
  allocation; owned heap behavior/memory formula unchanged; placed mirror fallible and
  cleanup helper destroys host heap once on `Some` failure and never on `None`/success;
  cap+1/`u32::MAX` rejected before allocation; cap wording states both formulas;
  `HeapEntry::cpu_base`/`cpu_range` invariants hold. (Verified by heap/device tests and
  allocation-event ordering assertions.)
- [x] Resolution proof: pointer-value-only live-range resolution (base/offset alignment/
  byte length/slot bounds); forged/null/misaligned/out-of-range/stale handles `None`;
  destroyed placement range unregisters; deterministic address-reuse alias test; poisoned
  locks recover; no handle-pointer or guest-memory dereference. (Verified by registry,
  placed-range, ABA, poison, and public COM tests.)
- [x] Handle/consumer proof: placed `GetCPUDescriptorHandleForHeapStart` equals placement
  address; owned base unchanged; GPU encoding/null/increment 32 unchanged; GPU/CPU delta
  arithmetic test; all enumerated view/copy/sampler/root-table/SetDescriptorHeaps/
  OMSetRenderTargets/clear consumers operate on placed handles with type/bounds validation
  and mirror/host consistency; existing unplaced regression suites green. (Verified by
  placed large-heap and all-type/consumer Windows tests plus existing regression suites.)
- [x] Lifecycle/failure proof: host create/teardown unchanged; invalid desc/placement/host
  create error/local allocation failure/registry conflict/ID exhaustion/QI failure leave
  no live registry entry/host heap/view leak; placement backing unchanged/alive after heap
  drop and never freed by Nyxia; duplicate view destruction impossible; refcount/QI intact.
  (Verified by failure/cleanup, event-order, QI/refcount, view-destroy uniqueness, and
  placement-pattern-preservation tests.)
- [x] Cross-platform/deps proof: FFI only under `cfg(all(windows, target_arch =
  "x86_64"))`; non-Windows stub behavior tested; neutral pure/injected tests pass on all
  targets; no Cargo/Gantry/other-crate changes; formatting/docs/check/tests green.
  (Verified by cfg-gated platform code, non-Windows stub tests, and workspace gates; Cargo
  manifests, lockfile, Gantry, and other crates untouched.)
- [x] Gate/privacy proof: local gate commands pass under atomic locks (fmt/doc/check/test/
  release build/release smoke `--device 0 --validation` with `validation_errors=0`); privacy
  self-test passes and scan reports `RESULT PASS`/`0 hit(s)`; no pinned counts/title
  data/paths/raw addresses/session IDs; scratch edits absent; post-merge live probe summary
  privacy-safe and honest about the resulting boundary. (Author-local gate verified; the
  post-merge clean live probe is intentionally left to the orchestrator/coordinator after
  merge and no live advancement is claimed in this slice.)

## 8. Synthetic test matrix (synthetic values only)

1. **Probe/region-walker pure tests (all targets, `placement.rs`):** layout/offset
   assertions; readable/writable protection matrix including NOACCESS, READONLY, READWRITE,
   WRITECOPY, EXECUTE-only, EXECUTE_READ, EXECUTE_READWRITE, EXECUTE_WRITECOPY, GUARD,
   NOCACHE/WRITECOMBINE modifiers; single/multiple synthetic regions crossing page/region
   boundaries; uncommitted/free/reserved; query failure; zero start/length; start+len
   overflow; non-progress/zero-size/foreign region; iteration cap; `Read` vs `ReadWrite`.
2. **Extension classification and injection ordering (all targets, device unit tests):**
   no extension/`None` -> unplaced; `{0,0}`, `{nonzero, 0}`, `{0, required}`, wrong size
   -> unplaced; valid nonzero aligned exact size + validator true -> placed; misaligned
   address, address conversion/overflow failure, validator false -> `E_INVALIDARG`; validator
   not called for ignored pairs; probe not called for invalid descriptor/capability probe;
   invalid desc returns its validation error before probe/host; host call count unchanged
   on all rejections; valid path host creation before local allocation ordering recorded.
3. **Windows x64 real probe tests (gated):** readable stack/heap extension read succeeds;
   descriptor at last 16 bytes of committed page with next page `PAGE_NOACCESS` returns no
   placement and `CreateDescriptorHeap` succeeds unplaced with no fault; placement target on
   `PAGE_NOACCESS`, `PAGE_READONLY`, and `PAGE_GUARD` pages rejected `E_INVALIDARG` with no
   host call; test allocations restored/freed safely via guards; no direct access to
   inaccessible pages in test code.
4. **Large placed heap (`1,245,184` slots, 32-byte increment, size `0x2600000`):**
   on Windows x64 through public COM using synthetic `DescWithPlacement` plus 32-byte-
   aligned synthetic guest-owned placement buffer (`#[repr(C)]` offset assertions) and
   lightweight synthetic host (no per-slot host vector): `S_OK`, non-null output, exact
   `GetDesc` round-trip, host `create_descriptor_heap` got `DescriptorKind::ShaderResourceView`,
   exact count, `shader_visible = true`; `GetCPUDescriptorHandleForHeapStart.ptr ==
   placement.address` and is 32-byte aligned; slot 0 and last slot (`count - 1`) resolve
   to expected heap ID/slot; slot `count`, misaligned offset, forged/out-of-range handles
   resolve `None`; GPU base non-zero, `decode_gpu_handle` slot 0 and last slot; GPU/CPU
   delta arithmetic (`gpu_base + (cpu_slot - cpu_base)`) yields matching slot; placement
   bytes stay untouched/readable after create/use/drop and test frees them itself; release
   destroys host heap exactly once and stale handle resolves `None`. All-target pure
   geometry tests cover the same count/size/overflow/last-slot arithmetic without large
   allocation.
5. **Placed heaps for all valid types and consumers (Windows x64 public flow; smaller
   synthetic counts):** create placed CBV_SRV_UAV shader-visible, SAMPLER shader-visible,
   RTV, DSV heaps (matching `node_mask`/flags); verify host heap calls/kinds and GPU handle
   non-zero/null rules (`0` for non-shader-visible/RTV/DSV); view writes at slot 0 and last
   slot via placed-derived CPU handles (`CreateConstantBufferView`, SRV/UAV, Sampler,
   Sampler2, RTV, DSV) reach host/mirror and placement bytes remain untouched; wrong-type/
   out-of-range/misaligned/stale handles no-op without host/mirror mutation; RTV/DSV copy
   (`CopyDescriptorsSimple` and multi-range `CopyDescriptors`) creates distinct owned views
   and destroys old views once; CBV/SRV/UAV placed staging (non-shader-visible) ->
   placed shader-visible copy and sampler copy exercise host batches/flushes/mirrors;
   root table binding via placed shader-visible heap GPU handle resolves range/bounds and
   rejects wrong heap type/non-shader-visible/out-of-range; `SetDescriptorHeaps` accepts
   placed shader-visible CBV_SRV_UAV/SAMPLER COM pointers and rejects placed non-shader-
   visible/RTV/DSV; `OMSetRenderTargets` (single-range and array) and both clears consume
   placed RTV/DSV handles; all invalid calls remain whole-call no-ops preserving prior
   bindings/host calls.
6. **Plain/unplaced caller preservation (all targets plus Windows):** descriptor followed
   by readable zero/mismatch/gap words creates normal host-owned heap (`cpu` handle
   non-null/aligned, not equal extension words, host heap created/destroyed once, owned
   backing available); descriptor near page end/unreadable extension same; capability probe
   with adjacent valid-looking/zero extension returns `S_FALSE` with no host heap/storage
   and no placement registration; `riid == NULL`, QI failure cleanup, invalid desc errors,
   host failure mapping, cap boundaries, node masks/flags/type validation all unchanged.
7. **Placement safety/lifecycle failure paths:** duplicate live placement same address and
   partial overlaps (higher/lower/adjacent slots) rejected `E_INVALIDARG` before host
   call; adjacent non-overlapping placement allowed; overlap with a live host-owned heap's
   CPU range rejected; misaligned placement rejected; explicit placement range validator
   false rejected; host create error/local mirror allocation failure (helper with failing
   closure + recording host-release closure) destroys host heap once and leaves no registry
   entry/placement freed; registry ID exhaustion/conflict after host creation cleanup once;
   bogus `riid` QI failure drops heap and destroys host heap/views once; heap drop unregisters
   range and leaves guest placement allocated/untouched; reusing dropped placement address
   succeeds and old handle aliases new heap per documented ABA (deterministic helper test
   plus integration reuse test not assuming allocator reuse); poisoned registry/live-heap/
   slot locks recover; concurrent create/duplicate/drop threads cannot register overlapping
   live ranges or double-free host heaps.
8. **Registry pointer-value/resolution tests (all targets):** owned/placed entries:
   base resolves slot 0, `base + slot*32` resolves expected slot, last slot accepted,
   slot `count`/byte_len boundary/misaligned/unaligned/zero/forged/stale rejected;
   resolved entry Arc identity/ID; drop removes range; ABA deterministic alias test;
   `insert` old API returns `None` on overlap/exhaustion without panic; poisoned locks.
9. **Trace/gating regressions:** existing descriptor-heap trace formatter/gating/cap tests
   remain unchanged for unplaced labels; placed static labels format deterministically and
   contain no address/raw pointer; disabled `NYXIA_TRACE_D3D12` child emits no lines; enabled
   caps remain bounded; no raw logs/paths/title identifiers in test output/repo.
10. **Cross-platform/regression:** all existing `descriptor_heap_tests`,
    `device_78_79_tests`, `mock_bridge_tests`, `cmdlist_vtable_tests`, `xbox_device_tests`,
    `cmdlist_ext_slots_tests`, `open_existing_heap_tests`, queue tests, and workspace tests
    remain green on Windows and Linux; non-Windows tests compile with stubs/no FFI and
    assert extension is ignored (unplaced) while neutral injected tests still exercise
    placement logic; no new dependencies/Gantry changes.

## 9. Local verification gate and machine-lock protocol (Windows PowerShell 5.1)

The 0-CPU Planner runs no builds/tests/GPU probes and acquires no locks. The Author runs
the full gate locally on the final head under the repository lock protocol:

- Acquire `cpu-heavy.lock` atomically (`mkdir`/exclusive creation) before any local
  `cargo fmt`, `cargo doc`, `cargo check`, `cargo test`, or `cargo build` and release it in
  a `finally` block.
- Acquire `heavy.lock` atomically before the GPU release smoke run (and any live probe),
  one GPU process at a time, releasing in `finally`; hold both when a cargo command itself
  launches the GPU process, or run the built executable under `heavy.lock`.
- Use the MSVC Rust toolchain only; prepend the MSVC toolchain `bin` and Vulkan SDK `bin`
  directories to `PATH` as needed; point `CARGO_TARGET_DIR` at the shared Nyxia Cargo
  target cache (not a new multi-GiB per-worktree `target/`). If the shared target hides
  stale artifacts, refresh affected package artifacts or clean only the touched package
  targets under the lock, never formatting/rewriting untouched files (do not run
  `cargo fmt --all` on imported files; `cargo fmt --all -- --check` is the gate; format only
  changed Rust files if needed).
- PowerShell 5.1 has no `&&`/`||`: run one command per line, check `$LASTEXITCODE`/`$?`,
  and fail inside `try { ... } finally { release lock }` rather than chaining commands.
- On Windows set `VK_LOADER_LAYERS_DISABLE=~implicit~` during validation/smoke if implicit
  Vulkan layers interfere with `VK_LAYER_KHRONOS_validation`.

Commands (under `cpu-heavy.lock`; smoke additionally under `heavy.lock`):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock if invoking cargo), with
# VK_LOADER_LAYERS_DISABLE=~implicit~ as needed:
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected results: every command exits 0; fmt/doc/check/tests green; release smoke with
`--device 0 --validation` reports `validation_errors=0`; privacy self-test passes and the
repository scan reports `RESULT PASS` / `0 hit(s)`. `privacy_scan.py` scans tracked files:
ensure this plan and all new/modified files are staged/tracked before the final scan (or
otherwise covered) while leaving no unintended/scratch files. Never pin exact test counts
in `AGENTS.md`, `README.md`, code comments, or this plan; record live test counts only in
the PR description/release notes. No machine paths, raw logs, addresses, module names,
title identifiers, or session IDs enter tracked files or PR/issue text.

## 10. Post-merge clean live scratch probe plan (privacy-safe)

After merge of this slice:

1. Update a clean checkout of `main` and build `nyxia-app` debug on the merged head under
   `cpu-heavy.lock` (MSVC toolchain, shared `CARGO_TARGET_DIR`; no scratch instrumentation
   in the committed tree).
2. Acquire `heavy.lock` atomically (one GPU process at a time; `VK_LOADER_LAYERS_DISABLE=
   ~implicit~` if implicit layers interfere), launch through the existing scratch probe
   CLI with the local user-supplied scratch image only:
   `--boot-probe <local-scratch-image> --stage entry --timeout-ms 15000 --trace-hle
   --trace-d3d12 --verbose`. Use redirected stdout/stderr and no console window (for example
   .NET `ProcessStartInfo` with `CreateNoWindow=True`). Raw logs stay only in fresh OS temp
   files with the `nyxia-` scratch prefix and never enter the repo, issue, commit message,
   or PR body. Release `heavy.lock` in `finally`.
3. Read only privacy-safe facts from the raw logs:
   - exit code/status and elapsed timeout (15 s budget);
   - whether the prior guest `BREAKPOINT` immediately after
     `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` is cleared or still hit;
   - if cleared: the next public API/HLE boundary category (public method/slot names,
     HRESULT/result categories, descriptor-heap creation `placed-*` vs unplaced backing
     category), whether the next stop is a guest breakpoint/exception or timeout;
   - host/external VEH fault counts and guest `ACCESS_VIOLATION` counts (expected zero
     host/external faults and zero guest AV if no new regression);
   - no raw addresses, pointers, module names/RVAs, raw log lines, title/archive names,
     machine paths, session IDs, or descriptor contents.
4. Report the resulting boundary honestly as a privacy-safe summary in the PR/plan addendum
   or follow-up issue. Clearing the CPU-handle assertion is the goal; advancement beyond
   the next boundary is not assumed. If the guest still stops at the handle assertion or a
   new boundary, record the public API/slot/result category and take the stop/escalation
   branch without disassembly/title guesswork.

## 11. Stop/escalation branch

Stop and escalate to the orchestrator without silently weakening validation or expanding
scope if any of the following occurs:

- Implementing placement would require guessing an undocumented layout, marker, handle bit
  pattern, GPU/handle relation, or driver descriptor byte layout beyond the observed
  `{ address: u64, size: u64 }` pair and public contracts.
- The safe readable-memory/range probe cannot be implemented from public Win32/D3D12
  contracts without unsafe dereference or disallowed dependencies, or normal callers can
  fault (for example if `VirtualQuery`/`ReadProcessMemory` tests show a fault/AV path that
  cannot be bounded safely).
- An existing valid caller/test relies on a mismatched/zero/read-only placement extension
  being accepted differently, or live evidence requires placement with CPU protection
  semantics contradicting Section 3.2; record exact privacy-safe categories and ask for an
  owner scope/contract decision rather than guessing.
- Any change would require a new dependency, Gantry modification, `nyxia-hle`/app scope
  expansion, title-specific workaround, raw-log/disassembly access, or touching unrelated
  issue #158/#164/#166/#171 work.
- The post-merge probe still stops at the CPU-handle assertion despite valid placed backing
  and correct handle equality, hits a host/external fault or guest `ACCESS_VIOLATION`, or
  reaches a new unrelated public API boundary: record only privacy-safe categories, keep
  only public-contract-grounded tested code, and escalate honestly with no assumed
  advancement.

### 11.1 Post-implementation addendum (Author, privacy-safe)

Implemented all in-scope items from Sections 3-6:

- New private `crates/nyxia-d3d12/src/placement.rs`: platform-neutral
  `DescriptorPlacementExtension`/`PlacementBacking`/`RegionInfo`/`ProbeAccess` types,
  compile-time public layout/offset assertions, checked `count * 32` required-size math,
  pure protection predicates and bounded region walker, extension classifier, Windows x64
  `VirtualQuery` readable-range gate plus bounded `ReadProcessMemory` copy of the 16-byte
  extension (no raw dereference), and non-Windows/absent-false stubs. No new Cargo
  dependencies or Gantry changes.
- `device.rs`: capability probe (`ppvHeap == NULL`) still validates only the descriptor and
  never probes extension bytes, reads `riid`, calls the host, or allocates. Real creation
  probes the extension only after a valid descriptor, recognizes only
  `{ address != 0, size == count * 32 }` as explicit placement, ignores zero/gap/mismatch/
  unreadable extensions as host-owned unplaced, and rejects invalid explicit placements
  (alignment/usize/overflow/committed CPU-writable range/preflight duplicate-overlap) with
  `E_INVALIDARG` before host creation or local allocation. Host-first ordering and single
  host-heap cleanup on local-allocation/registry/QI failure are preserved; placed backing
  allocates only the fallible local mirror; static placed backing trace labels added with no
  placement address or guest bytes.
- `heap.rs`: mutually exclusive `HeapCpuBacking::{Owned, Placed}`; placed entries allocate no
  `CpuDescriptorSlotStorage`; guest placement memory is registered by value and never
  read/written/reinterpreted/freed by Nyxia (patterns verified unchanged across create, use,
  and drop); `resolve_cpu_handle` is pointer-value-only over live `(base, byte_len)` ranges
  with aligned in-range checks; authoritative overlap/duplicate range validation under the
  registry write lock; typed insertion errors map conflicts to `E_INVALIDARG` and ID
  exhaustion to `E_OUTOFMEMORY`; drop unregisters the range and preserves view/host cleanup
  once; deterministic ABA alias behavior documented and tested; cap math wording updated
  for both unplaced and placed formulas.
- `types.rs`/`trace.rs` documentation and static placed-category formatter checks updated;
  GPU encoding/null/increment-32 semantics unchanged.

Synthetic test matrix outcome: Sections 8.1-8.10 are covered by all-target pure/injected
unit tests and Windows x64-gated real page/FFI/public-COM integration tests (large observed
count `1,245,184` / required size `0x2600000` handle equality and GPU offset arithmetic,
all heap-type view writes, host-copy and RTV/DSV copy paths, command-list root-table/
`SetDescriptorHeaps`/`OMSetRenderTargets`/clear consumers, zero/gap/mismatch/plain callers,
overlap/misaligned/protected/unreadable placement rejection, host/registry/QI/cleanup
failure paths, ABA, locked-poison recovery, and existing unplaced regression suites).
Values and fixtures are synthetic; no title data, raw logs, live addresses, module names,
machine paths, or session IDs are included.

Local gate results on the final implementation head (under the atomic machine-lock
protocol, MSVC toolchain, shared Nyxia target cache):

- `cargo fmt --all -- --check`: passed.
- `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked`: passed.
- `cargo check --workspace --all-targets --locked`: passed.
- `cargo test --workspace --locked` (with `RUST_TEST_THREADS=2` to avoid the documented
  pre-existing parallel-test races): passed; all non-ignored tests green, ignored set
  unchanged (Vulkan-ICD-gated `vk_bridge_e2e` tests only). Live counts recorded in the PR
  body rather than pinned here.
- `cargo build --release -p nyxia-app --locked`: passed.
- Release `nyxia-app.exe --smoke --device 0 --validation` under `heavy.lock` with
  `VK_LOADER_LAYERS_DISABLE=~implicit~`, redirected stdout/stderr and no console window:
  exit code `0`, `validation_errors=0`.
- `python -I tools/privacy_scan.py --self-test`: passed.
- `python -I tools/privacy_scan.py .` after staging plan/code/tests: `RESULT PASS`,
  `0 hit(s)`.

No stop/escalation branch was triggered. This Author slice did not run a live title scratch
probe; the post-merge clean privacy-safe `--boot-probe --stage entry` check remains for the
orchestrator/coordinator after merge. No #158 boundary advancement is claimed.

## 12. Privacy-safe PR evidence lines and addendum placeholder

PR body on completion will include `Closes #172` and the repository evidence lines:

- `Demo:` post-merge or author-local privacy-safe scratch `--boot-probe --stage entry`
  summary (status/exit code, handle assertion cleared/remaining category, next public API
  boundary category, fault counts; no raw logs/addresses/title names)
- `Visual:` N/A (no rendering/GUI changes; release smoke `--device 0 --validation` still run)
- `Reuses:` existing public D3D12 descriptor-heap/handle/view/copy/command-list contracts,
  Gantry `HostGpu` descriptor heap APIs, existing `DescriptorRegistry` pointer-value
  resolution/live-heap registry, and synthetic test harness
- `Removes:` no requirements

No title/studio/archive names, raw logs, live addresses, module names, machine paths, or
session IDs appear in the plan, code, tests, commit message, or PR body.

**Post-implementation addendum (Author, privacy-safe):** recorded in Section 11.1 above
(implemented changes, test-matrix outcomes, local gate results without pinned test counts,
privacy scan result, and the pending post-merge clean-probe note). No live boundary
advancement is claimed beyond the observed result.
