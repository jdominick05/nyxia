# M8Q Plan - Descriptor-heap and command-list invalid-input hardening (issue #160)

## 1. Context and verified findings

Scope: hardening only for deferred P2 findings from the M8O review (#157), tracked by #160. This
slice does not advance or claim advancement of the residual live guest boundary; #158 is closed and
the remaining follow-up tracking (#164) is out of scope. No live probe, scratch instrumentation,
title-specific behavior, or fabricated console behavior is part of this slice.

Base verified: `main` at `7a4a575` (`docs(d3d12): diagnose residual guest BREAKPOINT after descriptor
handle (M8P) (#163)`), branch `fix/160-descriptor-heap-hardening`, clean worktree before this plan.

Each issue finding was re-checked against the current source. None of the findings is already fixed,
though some partial implementations exist:

| Finding | Current source evidence | Status at `7a4a575` |
|---|---|---|
| 1a. Root constants invalid-param path mutates/calls host | `crates/nyxia-d3d12/src/cmdlist.rs:1793-1847`: `record_root_constants` matches `phase.params.get(param_index)`; wrong type / missing / out-of-range falls into `_ => needed` (`1813-1822`) where `needed = dest_offset as usize + words.len()`. That value sizes `phase.constants.entry(param_index).or_insert_with(|| vec![0u32; expected_len])` (`1823-1826`), copies words (`1830`), and calls `host.set_root_constants` when the active segment matches (`1837-1845`). | Reproduces. A wrong-type or missing parameter with a large guest `dest_offset` can also try to allocate a shadow sized from the guest offset before calling host. |
| 1a-related. Root-constants array wrapper typed slice before validation | `cmdlist.rs:1875-1913`: `cmd_set_compute_root_32bit_constants` / `cmd_set_graphics_root_32bit_constants` build `std::slice::from_raw_parts(src_data as *const u32, num_32bit_values)` at `1890-1891` and `1910-1911` with only null/zero checks; no alignment or count bound before typed access. | Reproduces; same invalid-input/typed-slice class as the requested misalignment hardening. Fixed in this slice together with `record_root_constants`. |
| 1b. `SetDescriptorHeaps(num>0, heaps==NULL)` treated as clear | `cmdlist.rs:1585-1654`: `if num_heaps == 0 || heaps.is_null()` (`1597`) clears `rec.descriptor_heaps` and calls `host.set_descriptor_heaps(seg.id, &[])` (`1598-1607`). | Reproduces. Also `num_heaps > 2 && heaps == NULL` clears because the null test precedes the count check (`1609-1611`). Valid duplicate/non-shader-visible/null-entry rejection does already happen before mutation (`1617-1644`). |
| 1c. Misaligned non-null pointer arrays reach `from_raw_parts` | `cmdlist.rs:1613` (`heaps` array in `SetDescriptorHeaps`) and `cmdlist.rs:2161` (`rtv_descriptors` array form in `OMSetRenderTargets`) call `std::slice::from_raw_parts` without checking pointer alignment first. The single-range RTV base and DSV scalar pointers already use `read_unaligned` (`cmdlist.rs:2135`, `2186`). | Reproduces for both pointer arrays. |
| 2a. Root-table wrong-heap-type test exits before type validation | `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs:1577-1686`: `wrong_type_gpu` is derived from the RTV heap (`1648-1656`, used `1675`). RTV heaps have `host_heap: None`; `record_root_table` exits at `cmdlist.rs:1704-1706` (`let Some(host_heap) = heap.host_heap else { return; }`) before the shader-visible/shader-heap check (`1707-1712`). Additionally `record_root_table` never validates that `TableRange.kind` matches the bound heap type. | Reproduces. The current test cannot exercise shader-heap type validation, and a shader-visible SAMPLER heap bound to a CBV/SRV/UAV table would currently be accepted. |
| 2b. Missing boundary/cleanup coverage; inaccurate cap wording | `descriptor_heap_tests.rs:1478-1574` tests a 70,000-slot heap, cap+1/`u32::MAX` rejection (`1537-1557`), and host refusal at 1,000,000 slots (`1560-1574`), but not successful creation at the observed 1,245,184-slot count or exact-cap acceptance, and not local `try_alloc_descriptor_heap_storage` failure cleanup. Production cleanup does exist at `crates/nyxia-d3d12/src/device.rs:1458-1466`, and `new_descriptor_heap` cleans host heap on registry insert failure at `heap.rs:498-502`. `heap.rs:32-38` claims the cap bounds storage plus mirror to "tens of MiB", while storage alone is 32 bytes/slot = 64 MiB at the 2,097,152-slot cap and the mirror adds `size_of::<CpuDescriptorSlot>()` per slot. | Reproduces: tests absent, wording inaccurate. |
| 2c. ABA/address-reuse test asserts `saw_reuse` | `descriptor_heap_tests.rs:2982-3058` loops 64 create/release cycles and `assert!(saw_reuse, ...)` at `3054-3057`; debug/ASAN/quarantine allocators may never reuse the freed backing address, making the test flaky. | Reproduces. |

No finding in the issue body is obsolete. The root-table wrong-type test, boundary/cleanup tests, and
ABA determinism all still need the changes below.

## 2. Clean-room sources

Only public specifications, public SDK headers, public MIT Gantry crates at the workspace-pinned
`v0.1.0-alpha.2` revision, and this repository are used:

- Microsoft Learn / public Windows SDK headers:
  - `D3D12_CPU_DESCRIPTOR_HANDLE`, `D3D12_GPU_DESCRIPTOR_HANDLE`, descriptor heap overview and
    descriptor-handle lifetime/opaque-use rules (unchanged context from M8O).
  - `ID3D12GraphicsCommandList::SetDescriptorHeaps`: `NumDescriptorHeaps == 0` clears bound heaps;
    positive counts require a valid array pointer with at most one shader-visible CBV/SRV/UAV heap
    and one shader-visible sampler heap; a null pointer with a positive count is invalid.
  - `ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant(s)` /
    `SetComputeRoot32BitConstant(s)`: valid only for a 32-bit-constants root parameter; the written
    dword range must lie within the declared dword count; D3D12 inline root constants are bounded by
    the public maximum (64 DWORDs) and the host feature `max_root_constants_dwords`; invalid input is
    a no-op in this bridge, not a mutation or host call.
  - `ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable` /
    `SetComputeRootDescriptorTable`: valid only for a descriptor-table parameter and a GPU handle
    into a shader-visible heap of the matching class (CBV/SRV/UAV view ranges come from a
    CBV/SRV/UAV heap; sampler ranges come from a sampler heap), with the whole table range fitting
    in that heap.
  - `ID3D12GraphicsCommandList::OMSetRenderTargets`: public maximum of eight RTVs; positive RTV count
    requires a valid RTV handle array (or a single contiguous start handle when the single-range flag
    is non-zero); null DSV pointer clears the DSV; every required handle must resolve to a live
    RTV/DSV heap slot; invalid inputs are whole-call no-ops.
  - Win64 x64 ABI/aligned-type rules for pointer-to-array parameters (`*const *mut c_void`,
    `*const D3D12_CPU_DESCRIPTOR_HANDLE`), and Rust `slice::from_raw_parts` alignment preconditions:
    a non-null aligned pointer is required before creating a typed slice; null or misaligned invalid
    pointer arrays are rejected without dereference.
  - Public Gantry APIs at the pinned revision: `HostGpu::{set_root_constants, set_descriptor_table,
    set_descriptor_heaps, create_descriptor_heap, destroy_descriptor_heap}`,
    `Features::{max_root_constants_dwords, max_descriptor_heap_size, descriptor_heap_roots}`,
    `DescriptorHeapDesc`, `DescriptorRange`, `TableRange` (`kind`, `count`), and the non-exhaustive
    public `DescriptorKind` variants (`ConstantBufferView`, `ShaderResourceView`,
    `UnorderedAccessView`, `Sampler`).
- Nyxia sources: `crates/nyxia-d3d12/src/{cmdlist,heap,device,root_sig,types,trace}.rs`,
  `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`, and related synthetic tests.

No external emulator, private runtime, title data, disassembly, raw logs, or local title-image
contents are used. All test values are synthetic.

## 3. Public contract anchors for this slice

### 3.1 Root constants and root tables

- A 32-bit-root-constant call is valid only when the root signature is set and `param_index` names a
  `RootParamMeta::Constants` parameter, `dest_offset + num_values` fits in that parameter's declared
  `dword_count` using checked arithmetic, and the source array (for the plural API) is non-null,
  aligned for `u32`, and its count fits both the root parameter and `max_root_constants_dwords`.
- The recorded shadow is sized from the validated root parameter's `dword_count` only. The guest's
  `dest_offset` selects a slice of that shadow; it never determines shadow allocation size.
- A descriptor-table call is valid only when `param_index` names a `RootParamMeta::Table`, the GPU
  handle decodes to a live registered shader-visible heap with a host heap, every `TableRange.kind`
  is compatible with that heap's type, and the checked sum of all range counts fits from the start
  slot to the heap's `num_descriptors`.
  - Heap type `CBV_SRV_UAV` accepts `ConstantBufferView`, `ShaderResourceView`, and
    `UnorderedAccessView` ranges and rejects `Sampler` (and any unknown future kind).
  - Heap type `SAMPLER` accepts only `Sampler` ranges.
  - A table mixing sampler and view ranges matches no D3D12 heap type and is rejected.
- All of the above are validated before any recording-state insertion/mutation or host call; invalid
  calls leave prior root constants, tables, bindings, and host call logs unchanged.

### 3.2 `SetDescriptorHeaps`

- `num_heaps == 0`: clear bound descriptor heaps and notify the active segment with an empty slice;
  the pointer argument is ignored (null allowed) and is not dereferenced.
- `num_heaps > 0`: reject the whole call as a no-op if the count exceeds two (public maximum: one
  CBV/SRV/UAV and one sampler heap), `heaps` is null, `heaps` is not aligned for `*mut c_void`, or
  any entry is not a live heap object, lacks `SHADER_VISIBLE`, lacks a host heap, has an unsupported
  heap type, or duplicates the other entry of the same type.
- Only a valid call replaces `rec.descriptor_heaps` and calls `host.set_descriptor_heaps` on an active
  segment. An invalid call must not clear or otherwise alter the prior binding.

### 3.3 `OMSetRenderTargets`

- `num_rtvs > 8`: invalid, whole-call no-op.
- `num_rtvs == 0`: clear RTV bindings; the RTV descriptor pointer is ignored. A non-null
  `dsv_descriptor` is resolved and set; a null one clears the DSV.
- `num_rtvs > 0`: `rtv_descriptors` must be non-null. In single-range mode
  (`rts_single_handle_to_descriptor_range != 0`) it is a pointer to one handle, read with
  `read_unaligned` as today. In array mode it is a pointer to `num_rtvs` handles and must be aligned
  for `D3D12_CPU_DESCRIPTOR_HANDLE`; a misaligned non-null array is rejected before any typed slice is
  created. Every RTV handle must resolve to a live RTV heap slot; a non-null `dsv_descriptor` is read
  with `read_unaligned` and must resolve to a live DSV heap slot.
- All handle validation completes before the recording lock is taken for mutation; invalid calls
  preserve prior `bound_rtvs`/`bound_dsv` and cause no host calls/render-pass changes.

### 3.4 Heap counts, storage, and CPU-handle lifetime

- `MAX_DESCRIPTOR_HEAP_DESCRIPTORS = 1 << 21` is an implementation safety cap above the observed
  large live shader-visible heap count (`1,245,184`) and below `MAX_DESCRIPTOR_GPU_HANDLE_SLOTS`.
- CPU slot storage is exactly 32 bytes/slot (`CpuDescriptorSlotStorage` const assertion), i.e.
  64 MiB for 2,097,152 slots. The CPU mirror adds one `CpuDescriptorSlot` per slot
  (`count * size_of::<CpuDescriptorSlot>()`), so combined eager local backing is
  `count * (32 + size_of::<CpuDescriptorSlot>())` — over 64 MiB at the cap, not merely "tens of MiB".
  Wording must state the formula/components rather than an inaccurate combined figure.
- `num_descriptors == 0` is `E_INVALIDARG`; counts above the cap are `E_OUTOFMEMORY` before host
  creation or allocation; the host heap is created before local storage; local storage allocation
  failure destroys the host heap exactly once and returns the allocation HRESULT.
- CPU handles remain raw address values resolved against live registry entries; destroyed handles do
  not resolve absent documented allocator address reuse (ABA).

## 4. Concrete implementation design

### 4.1 Finding 1 - root constants and root tables (whole-call no-op validation)

#### `record_root_constants` (`crates/nyxia-d3d12/src/cmdlist.rs:1793-1847`)

Replace the `_ => needed` fallback and guest-offset-sized allocation with strict validation before
mutation:

1. **Array wrapper pointer validation before typed access (`1875-1913`).** Keep the existing
   `num_32bit_values == 0 || src_data.is_null()` early return. Add an alignment check for `u32`
   (`(src_data as usize).is_multiple_of(align_of::<u32>())`) before any read; do not construct a
   `from_raw_parts` slice yet. Pass the raw pointer and count to the common root-constant helper (or
   to a shared validation/read helper) so the array is read only after the root-parameter metadata
   and count/offset bounds are validated. The singular 32-bit constant wrappers (`1849-1873`) pass an
   owned one-word slice/value and need no pointer check.
2. **Parameter metadata lookup and bounds (inside the recording lock, before any mutation):**
   - Select `phase` as compute or graphics as today.
   - Match `phase.params.get(param_index as usize)`; accept only
     `Some(RootParamMeta::Constants { dword_count, .. })`. Any missing index, out-of-range index,
     table, CBV, SRV, UAV, `ResourceHeap`, or `SamplerHeap` returns immediately without creating a
     `phase.constants` entry, resizing anything, or calling the host.
   - Compute `expected = *dword_count as usize`; compute
     `needed = (dest_offset as usize).checked_add(num_words)` and return on overflow; require
     `num_words > 0` (or at least non-empty write) and `needed <= expected`, otherwise return before
     any allocation/mutation.
   - Defensively guard that `expected` is bounded by the host's declared
     `features().max_root_constants_dwords` (the public D3D12 maximum is 64 DWORDs); the root
     signature was already created with the host, so this is a bound check, not a new feature.
3. **Read source words only after validation.** For the plural API, read `num_words` words from the
   validated aligned/non-null pointer (bounded by `expected`/host maximum) into a small local/temporary
   buffer or directly into the validated shadow range; never dereference the guest pointer for a
   wrong-type/missing/out-of-bounds destination. Use checked conversions and no slice indexing that
   can panic.
4. **Shadow mutation from validated metadata only.** Create the shadow with
   `phase.constants.entry(param_index).or_insert_with(|| vec![0u32; expected])` (or resize an existing
   entry defensively up to `expected`), copy the validated words into
   `shadow[dest_offset..needed]`, clone, and call `host.set_root_constants` only when a matching
   non-ended active segment exists, recording host errors as today. Valid partial writes retain
   other dwords; full writes still send the full validated block as before.
5. Invalid calls must leave `phase.constants` empty/unchanged even when no active segment matches
   (for example, when the current segment is Compute and a Graphics root-constant call fails); a
   later segment switch replays only genuinely recorded state. Add tests that prove this through
   replay, not only through immediate host-call counts.

#### `record_root_table` (`cmdlist.rs:1692-1767`)

Keep the existing pre-lock GPU-handle/heap/shader-visible checks and add table-range compatibility
validation before any state insertion or host call:

1. Decode GPU handle; reject null/misaligned/zero-heap-id handles as today.
2. Resolve the heap entry; require `host_heap.is_some()`, `SHADER_VISIBLE`, and heap type in
   `{CBV_SRV_UAV, SAMPLER}`. (RTV/DSV heaps have no host heap and fail here safely; they are also not
   shader heaps.)
3. Under the recording lock, require `RootParamMeta::Table { ranges, .. }` at `param_index`; wrong
   type/missing/out-of-range returns before mutation.
4. Validate every range's `kind` against `heap.desc.ty` using explicit matches over public
   `DescriptorKind` variants (with a wildcard rejection for future unknown variants):
   - `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV`: accept `ConstantBufferView`,
     `ShaderResourceView`, `UnorderedAccessView`; reject `Sampler`.
   - `D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER`: accept only `Sampler`.
   - Any other heap type: reject.
   This catches a shader-visible SAMPLER heap passed to a CBV/SRV/UAV table, a CBV/SRV/UAV heap
   passed to a sampler table, and mixed sampler/view range tables.
5. Keep checked total-count and `start_slot + total <= heap.desc.num_descriptors` validation (with no
   overflow) and reject empty/zero-total invalid ranges if encountered; perform all checks before
   `phase.tables.insert(param_index, ...)` and before `host.set_descriptor_table`. On invalid input
   the prior table entry and host call log stay unchanged.
6. Valid behavior is unchanged: CBV/SRV/UAV heaps serve CBV/SRV/UAV table ranges; SAMPLER heaps serve
   sampler table ranges; valid ranges map to contiguous `DescriptorRange`s at the same start slot.

### 4.2 Finding 1 - `SetDescriptorHeaps` null/alignment semantics (`cmdlist.rs:1585-1654`)

Restructure validation order so only count zero is a clear:

1. Resolve the active command-list object; if `descriptor_heap_roots` is unsupported, return as
   today (no behavior change for hosts without the feature).
2. If `num_heaps == 0`: lock recording, clear `rec.descriptor_heaps`, and if an active segment exists
   call `host.set_descriptor_heaps(seg.id, &[])` as today. Ignore `heaps` (null or non-null) and do
   not dereference it.
3. For `num_heaps > 0`, reject as whole-call no-op before any lock/mutation/host call if:
   - `num_heaps > 2` (at most one CBV/SRV/UAV and one sampler heap);
   - `heaps.is_null()`;
   - `(heaps as usize) % align_of::<*mut c_void>() != 0`.
   Only after these checks create/read the one- or two-element slice (or bounded element reads) and
   validate every entry exactly as today: live heap object via `resolve_heap_object`, `host_heap`
   present, `SHADER_VISIBLE`, type `CBV_SRV_UAV` or `SAMPLER`, no duplicate type. Any invalid entry
   returns before the lock, preserving prior bindings and making no host call.
4. On a fully valid call: lock, replace `rec.descriptor_heaps = ids`, and if an active segment exists
   call `host.set_descriptor_heaps(seg.id, &ids)`. The existing valid zero-heap clear behavior and
   valid two-heap binding behavior remain unchanged.

Add tests for: null array with positive count (including `u32::MAX` and count 3) leaving prior
bindings and host call log unchanged (including a later segment-switch replay), misaligned non-null
array with valid-looking pointer words at offset 1 byte rejected without dereference, and valid
zero-count clear still clearing and notifying host.

### 4.3 Finding 1 - `OMSetRenderTargets` alignment/array validation (`cmdlist.rs:2114-2212`)

1. Keep `num_rtvs > 8` rejection and `num_rtvs == 0` clear behavior.
2. For `num_rtvs > 0`, require non-null `rtv_descriptors`. Keep the single-range branch reading one
   handle with `read_unaligned` and validating contiguous RTV slots with `checked_add` and bounds as
   today. In the array branch (`rts_single_handle_to_descriptor_range == 0`), reject before any slice
   creation when `(rtv_descriptors as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>() != 0`;
   then read the bounded 1..=8 handles and resolve each to a live RTV slot. This eliminates the
   unaligned `from_raw_parts` precondition violation while keeping misaligned scalar handle pointers
   in single-range and DSV modes safely handled by `read_unaligned`.
3. Keep all validation in local `rtvs`/`dsv` values before taking the recording lock; only the final
   valid call mutates `bound_rtvs`/`bound_dsv` (after `end_pass_if_active`). Invalid calls remain
   whole-call no-ops preserving prior bindings and causing no host calls until the next draw.
4. Add sentinel tests with a misaligned guard-buffer pointer to valid handles, and verify prior
   render-pass bindings survive and are observed on the next draw.

### 4.4 Finding 2 - root-table test fidelity (`descriptor_heap_tests.rs:1577-1686`)

- Keep the successful CBV/SRV/UAV table binding and all existing invalid GPU-handle cases (misaligned
  GPU handle, out-of-range start/count, unknown heap ID, staging non-shader-visible heap).
- Replace reliance on the RTV heap as the "wrong heap type" case with a shader-visible SAMPLER heap
  whose `host_heap` is `Some` and flags include `SHADER_VISIBLE`, bound to the SRV-range table. It
  passes the early host-heap/shader-visible checks and reaches the new heap-type-vs-range-kind
  validation, which rejects it because a SAMPLER heap does not support CBV/SRV/UAV ranges; assert
  host `set_descriptor_table` calls and recording state are unchanged (including replay after a
  segment switch).
- Add the symmetric sampler-table case: construct a root signature with a `Table` whose range kind
  is `DescriptorKind::Sampler`; verify a CBV/SRV/UAV heap GPU handle is rejected as wrong heap type
  with no host call/state mutation, while the shader-visible SAMPLER heap is accepted and produces
  the expected host `DescriptorRange`.
- Keep an RTV encoded handle as a separate rejected case (no host heap) so both early and later
  rejection paths remain covered, and add missing/wrong-parameter table calls asserting no host call
  and state preservation via replay.

### 4.5 Finding 2 - boundary/cleanup tests, cap wording, and ABA determinism

#### Observed large count and exact cap boundary

- Add a synthetic large-heap test using `const OBSERVED_LARGE_HEAP_DESCRIPTORS: u32 = 1_245_184`
  (the observed count recorded by M8O/#160; values are synthetic). To keep the test memory-bounded,
  extend the test `RecordingHost` with an option that records descriptor heap creation/destruction
  and descriptors **without** allocating a host-side per-slot `Vec` (the slot-storage-enabled mode
  remains the default and unchanged for all existing tests). Create a shader-visible `CBV_SRV_UAV`
  heap at that count and verify:
  - `S_OK` and non-null output; `GetDesc` round-trips the exact type/count/flags/node mask; host
    creation received `DescriptorKind::ShaderResourceView`, count, and `shader_visible = true`;
  - CPU base is non-null, 32-byte aligned, resolves slot 0 and the last slot (`count - 1`), rejects
    slot `count` and misaligned offsets;
  - GPU base is non-zero and encodes the heap ID; slot `count - 1` offset arithmetic fits and decodes
    correctly;
  - release removes registry entry, stale handle resolves `None`, and host `destroy_descriptor_heap`
    is called exactly once.
- Add a cheap exact-cap public acceptance check: a capability probe (`ppvHeap == NULL`) with
  `num_descriptors == MAX_DESCRIPTOR_HEAP_DESCRIPTORS` returns `S_FALSE` with no host call/storage;
  `MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1` and `u32::MAX` return `E_OUTOFMEMORY` as in the existing test.
- Add a private unit test for `validate_descriptor_heap_desc` (`device.rs`) covering exact cap `S_OK`,
  cap+1/`u32::MAX` `E_OUTOFMEMORY`, and zero-count `E_INVALIDARG` without allocating. Add a `heap.rs`
  unit test that `try_alloc_descriptor_heap_storage(MAX + 1)` and `u32::MAX` return
  `Err(E_OUTOFMEMORY)` before allocation.

#### Local `try_alloc_descriptor_heap_storage` failure cleanup

- Factor the post-host-heap allocation/failure-cleanup sequence into a small `pub(crate)` helper in
  `heap.rs` (for example `try_alloc_descriptor_heap_storage_or_release(count, host_heap, allocate,
  release_host_heap)`): on `allocate` success return the allocation without calling release; on
  `Err(hr)` call `release_host_heap(id)` exactly once when `host_heap` is `Some(id)` and return
  `Err(hr)`; when `None`, return `Err(hr)` without calling release.
- `create_descriptor_heap_inner` in `device.rs` calls this helper with
  `try_alloc_descriptor_heap_storage` and `|id| dev.state.host.destroy_descriptor_heap(id)`, preserving
  the host-first creation order and `E_OUTOFMEMORY` propagation. Keep the existing `new_descriptor_heap`
  registry-insert failure cleanup (`heap.rs:498-502`) unchanged.
- Unit-test the helper deterministically in `heap.rs` with a failing allocation closure and a
  recording release closure: `Some(id)` failure releases that ID exactly once and returns the HRESULT;
  `None` failure releases nothing; success allocates small storage and releases nothing. This avoids
  depending on real allocator failure for a huge count while exercising the exact production cleanup
  path.

#### Cap wording

- Update the `MAX_DESCRIPTOR_HEAP_DESCRIPTORS` documentation in `heap.rs:32-38` (and test comments)
  to state the actual math: storage is 32 bytes/slot = 64 MiB at 2,097,152 slots; the mirror is
  `count * size_of::<CpuDescriptorSlot>()` additional memory; combined eager local backing is
  `count * (32 + size_of::<CpuDescriptorSlot>())` (well above 64 MiB at the cap but bounded far below
  multi-GiB eager allocations for `u32` sizes). Do not claim the combined allocation is "tens of MiB".
  Do not invent a hard-coded mirror byte count in prose; use the formula or a measured
  `size_of::<CpuDescriptorSlot>()` value if stated.

#### ABA/address-reuse determinism

- Update the integration test `cpu_handle_aba_address_reuse_is_a_documented_lifetime_limitation`
  (`descriptor_heap_tests.rs:2982-3058`) to accept allocator non-reuse: preserve every per-iteration
  invariant (IDs differ; stale handle resolves `None` after release; if the new base equals the old
  base the stale handle aliases the new heap ID/slot 0, otherwise it resolves `None`; after releasing
  the second heap its handle resolves `None`), but remove the final `assert!(saw_reuse, ...)`. Keep
  the loop bounded and document that debug/ASAN/quarantine allocators may not reuse a freed block.
- Add a deterministic unit test in `heap.rs` that models address reuse without relying on the OS
  allocator: insert a `HeapEntry` under ID 1 and capture a slot handle; remove ID 1 and assert the
  handle resolves `None`; insert the same `Arc<HeapEntry>` backing under a new ID 2 (representing
  allocator reuse of that address) and assert the old handle now resolves to heap ID 2 with the same
  slot. This proves the generation-free pointer-value alias semantics deterministically.

## 5. File-touch matrix

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/cmdlist.rs` | `record_root_constants` strict parameter/type/range validation before mutation/host call, metadata-sized shadow only, pointer-safe root-constant array reading (alignment/non-null/count checks before typed access); `record_root_table` heap-type vs table-range-kind validation before mutation/host call; `SetDescriptorHeaps` null/misaligned/count validation order with zero-count clear preserved; `OMSetRenderTargets` array alignment validation before slice/read. Comments document whole-call no-op semantics. |
| `crates/nyxia-d3d12/src/heap.rs` | Correct cap memory wording; add `pub(crate)` storage-allocation-with-host-cleanup helper used by `device.rs`; unit tests for over-cap storage rejection, cleanup helper `Some`/`None`/success, and deterministic registry ABA alias. Existing public API and pointer resolution semantics unchanged. |
| `crates/nyxia-d3d12/src/device.rs` | Route `try_alloc_descriptor_heap_storage` failure cleanup through the shared helper (host-first order and behavior unchanged); add private unit test for `validate_descriptor_heap_desc` exact cap/cap+1/zero boundaries if not covered by public probe only. No new public behavior. |
| `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` | Add lightweight host option for large-count test without host per-slot mirror; observed 1,245,184 count test; root-constants wrong-type/missing/out-of-range/large-dest-offset/misaligned/huge-count/state-replay tests; root-table shader-visible SAMPLER wrong-type and sampler-table symmetric tests with replay state assertions; `SetDescriptorHeaps` null/misaligned/state tests; `OMSetRenderTargets` misaligned-array/state tests; ABA integration test accepts non-reuse; cap-wording comments accurate. |
| `crates/nyxia-d3d12/tests/{cmdlist_vtable_tests.rs,mock_bridge_tests.rs,vk_bridge_e2e.rs,device_78_79_tests.rs,...}` | No expected behavior changes; edit only if compile/assertion requires it. Existing valid root constants/tables, sentinel null-`this` calls, and vtable order checks must remain green. |
| `designs/m8q-descriptor-heap-hardening-plan.md` | This plan plus Author's privacy-safe post-implementation addendum (findings resolved, gate results; no live boundary claim). |

Explicitly untouched: `types.rs` and `trace.rs` behavior/formatters (no new trace or format changes
are required by #160), `nyxia-app`, other crates, Gantry checkouts, title data, and the historical
M8O plan (unless a wording-only addendum is desired, which is not required for code acceptance).
No scratch instrumentation is added.

## 6. Out-of-scope observations (record for follow-up, do not expand this slice)

- `record_root_descriptor` (`cmdlist.rs:1915-1957`, root CBV/SRV/UAV setters) still does not validate
  `param_index`/root-parameter type against the active root signature; wrong-type/missing parameters
  can insert into `phase.descriptors` and call `host.set_root_descriptor`. This is the same
  invalid-input class as root constants but is not one of the #160 findings; track as a follow-up.
- Other command-list pointer-array consumers still create typed slices without alignment checks:
  `RSSetViewports` (`cmdlist.rs:1343`), `RSSetScissorRects` (`1383`), `ResourceBarrier` (`1494`),
  and `IASetVertexBuffers` (`2085`). `ClearRenderTargetView` also reads `*color_rgba` directly
  (`2288`). These are outside the #160 findings; consider a shared FFI alignment/validation helper
  in a follow-up slice.
- Live guest boundary advancement and any title-specific behavior remain outside this slice; no
  live probe is planned or promised here.

## 7. Invariants and failure modes

- **I1 - Whole-call invalid-input atomicity:** every API in this slice validates all arguments,
  pointer presence/alignment, root-signature metadata, heap type/range compatibility, and bounds
  before any recording-state mutation, guest-size allocation, or host call. Invalid calls return
  without changing prior constants/tables/heaps/render-target bindings or host call history.
- **I2 - Root constants:** accepted only for an existing `RootParamMeta::Constants`; checked
  `dest_offset + num_words <= dword_count`; source array non-null, `u32`-aligned, and bounded by
  validated metadata/host maximum before typed reads. Shadow size comes only from validated
  `dword_count`, never from guest `dest_offset`; valid partial writes preserve untouched dwords and
  host receives the full shadow block; compute/graphics phases stay independent.
- **I3 - Root tables:** accepted only for an existing `RootParamMeta::Table` and a live
  shader-visible host-backed heap whose type matches every range kind; checked total and start bounds
  fit the heap; invalid calls do not overwrite/insert `phase.tables` or call host; valid
  CBV/SRV/UAV and SAMPLER table paths remain unchanged.
- **I4 - `SetDescriptorHeaps`:** only `num_heaps == 0` clears; positive counts require non-null,
  aligned pointer arrays of at most two fully valid, unique, shader-visible, host-backed
  CBV/SRV/UAV/SAMPLER heaps; null/misaligned arrays with positive counts never clear or mutate
  state; zero-count clears still notify the active segment.
- **I5 - `OMSetRenderTargets` and clears:** `num_rtvs > 8`, null required arrays, misaligned array
  pointers, and invalid/stale/wrong-type/out-of-range handles reject the whole call preserving prior
  bindings and causing no host calls; scalar handle pointers use safe unaligned reads; valid
  single-range, array, DSV, and clear paths keep existing behavior.
- **I6 - Heap bounds/allocation/cleanup:** zero/over-cap descriptors and over-cap storage helper
  counts fail closed without host creation/allocation; exact cap and observed 1,245,184 count are
  accepted and work; host heap creation precedes local storage; local allocation failure destroys the
  host heap exactly once; registry insert failure still cleans host heap; cap documentation matches
  `32 bytes + size_of::<CpuDescriptorSlot>()` per slot math.
- **I7 - FFI/no-panic/portability:** no new unwrap/expect/slice-index panics on guest inputs; no
  typed slice creation from null/misaligned/oversized guest arrays; checked arithmetic for offsets,
  counts, and totals; poison-tolerant lock recovery preserved; no lock held in new conflicting
  orders; Windows and Linux x86_64 compilation/tests remain green; no new dependencies or Gantry
  edits.
- **I8 - CPU-handle lifetime/ABA:** pointer-value resolution never dereferences guest handles;
  destroyed handles resolve `None` while their address is not reused; allocator reuse may alias a
  new live heap as documented. Tests are deterministic and do not assume allocator reuse; the
  deterministic registry test models reuse without flakiness.
- **I9 - Privacy/scope:** only documented public behavior for #160 findings; all tests synthetic;
  no title data, machine paths, raw logs, session IDs, or pinned test counts in tracked files/PR;
  no live-probe result or boundary advancement claimed; privacy scan reports 0 hits.

## 8. Formal soundness checklist (Author update after implementation)

- [x] Root constants: only `Constants` parameters accepted; missing/wrong-type/out-of-range and
      offset/count overflows return before any shadow insertion/allocation/host call; raw array
      alignment/non-null/count checked before typed reads; large wrong-type `dest_offset` sentinel
      does not allocate; replay tests prove no hidden shadow mutation; valid partial/full writes
      unchanged.
- [x] Root tables: `TableRange.kind` vs heap type checked for all ranges (including mixed ranges and
      unknown kinds) before mutation/host call; bound shader-visible SAMPLER heap against an SRV
      table rejected; sampler table against CBV/SRV/UAV heap rejected; valid both-direction cases
      accepted; replay preserves prior table.
- [x] `SetDescriptorHeaps`: zero count only clears; positive null/misaligned/>2 arrays and invalid
      entries are whole-call no-ops preserving state/host log; zero-count clear still calls host;
      misalignment sentinel does not dereference.
- [x] `OMSetRenderTargets`: misaligned non-null handle array rejected before slice/read; scalar
      pointers remain unaligned-safe; invalid calls preserve prior bindings via draw observation;
      valid single/array/DSV/zero-RTV paths pass.
- [x] Heap boundary/cleanup: observed `1,245,184` count creation succeeds with correct CPU/GPU
      resolution and single host destroy; exact cap capability probe succeeds; cap+1/`u32::MAX`
      reject; unit validation and storage over-cap reject; cleanup helper releases host heap exactly
      once on `Some` failure, never on `None`/success; cap doc wording matches memory formula.
- [x] ABA: integration test no longer asserts allocator reuse and passes under debug/ASAN-style
      behavior; deterministic unit test proves address-reuse alias semantics; stale handles resolve
      `None` absent reuse.
- [x] Full local gate and privacy scans pass under documented locks; release smoke
      `--device 0 --validation` reports zero validation errors; no machine paths/title data/raw logs/
      pinned test counts enter repo docs; live counts are recorded only in the PR body; out-of-scope
      items remain documented only.
- [x] Author's post-implementation addendum added with privacy-safe verified results and no claim of
      live boundary advancement.

## 9. Synthetic test matrix (synthetic values only)

1. **Root constants invalid inputs and state preservation:** mixed root signature (`Constants`
   parameter plus `Table` parameter); wrong-type parameter (table index), missing/out-of-range
   parameter, offset + count overrun, and huge `dest_offset` (including `u32::MAX`) for singular and
   plural setters on both graphics and compute roots; assert no host call, no panic/AV, no shadow
   entry on segment-switch replay. Misaligned `src_data` pointer, null pointer, zero count, and huge
   `num_32bit_values` sentinel return without host call/AV. Valid full/partial constants still
   produce expected full-block host calls and journal replay; valid later writes preserve earlier
   dwords.
2. **Root table validation and fidelity:** valid CBV/SRV/UAV table on shader-visible CBV/SRV/UAV
   heap; valid sampler table on shader-visible SAMPLER heap; shader-visible SAMPLER heap on
   CBV/SRV/UAV table rejected; CBV/SRV/UAV heap on sampler table rejected; mixed/unknown range kinds
   rejected; RTV encoded handle, staging non-shader-visible, misaligned GPU handle, unknown heap ID,
   out-of-range slot/count, wrong/missing parameter all no-op with host call log and replay state
   unchanged.
3. **`SetDescriptorHeaps` null/misaligned/state:** valid one/two heaps and mixed order; invalid
   duplicate, non-shader-visible, unknown/null entry; null array with counts 1, 2, 3, and `u32::MAX`
   no clear/host call; misaligned non-null array containing valid pointer words at offset 1 byte
   rejected without dereference; force segment switch after invalid calls and observe prior valid
   binding replayed; valid zero-count clear (null and ignored non-null pointer) notifies host with
   empty slice.
4. **`OMSetRenderTargets` alignment/state:** existing single contiguous range, cross-heap array,
   DSV, invalid wrong-type/out-of-range/partial/stale/null/9-RTV cases preserved; misaligned array
   pointer to valid handles at offset 1 byte rejected without crash/host call and prior bindings
   observed on next draw; misaligned single-handle/DSV scalar pointer reads safely (unaligned
   sentinel); zero-RTV clear with/without DSV behaves as before.
5. **Heap count boundaries:** synthetic observed count `1,245,184` shader-visible CBV/SRV/UAV heap
   created with lightweight host (no host per-slot allocation): `S_OK`, exact `GetDesc`, non-null
   aligned CPU base, first/last slot resolve, slot `count` rejects, GPU base/slot arithmetic,
   release destroys host heap once and stale handle resolves `None`; exact-cap capability probe
   returns `S_FALSE` with no host call; cap+1/`u32::MAX` return `E_OUTOFMEMORY`; unit validation and
   storage over-cap boundary tests reject without allocation.
6. **Local storage allocation cleanup:** helper unit tests with injected failure and recording
   release closure: `host_heap = Some(id)` destroys `id` exactly once and returns error; `None`
   destroys nothing; success returns small storage and destroys nothing; production device path uses
   the helper while host-first ordering and `E_OUTOFMEMORY` mapping stay verified.
7. **Cap wording arithmetic:** doc/test wording states 32-byte storage (64 MiB at cap) plus mirror
   `count * size_of::<CpuDescriptorSlot>()`; no "tens of MiB" combined claim; optional unit check of
   the arithmetic formula at the cap without allocating.
8. **ABA/lifetime:** integration loop accepts reuse or non-reuse per iteration and never requires
   `saw_reuse`; if addresses match it asserts aliasing to the new heap ID/same slot, otherwise stale
   handle resolves `None`; after release both handles resolve `None`; deterministic `heap.rs` unit
   test removes an entry and reinserts the same backing under a new ID, proving None then new-ID
   alias without allocator dependence.
9. **Regressions:** existing descriptor-heap creation/QI/view/copy/command-list/trace tests remain
   green; `cmdlist_vtable_tests` null-`this` sentinel calls stay safe; mock-bridge valid root/table
   and vtable order tests unchanged; `xbox_device_tests` and other suites unaffected; no existing
   valid root-constant/table/heap behavior regresses; workspace builds/tests on Windows and Linux.

## 10. Verification gate and machine lock protocol (Windows PowerShell 5.1)

The 0-CPU Planner does not run any builds/tests/GPU probes. The Author runs the gate locally under
the workstation locks described in `AGENTS.md`:

- Acquire `cpu-heavy.lock` atomically (exclusive creation/`mkdir`) before any local `cargo build`,
  `cargo check`, `cargo test`, `cargo doc`, or `cargo fmt` invocation and release it in a `finally`
  block.
- Acquire `heavy.lock` atomically before the GPU smoke validation run and release it in a `finally`
  block; run only one GPU process at a time.
- Use the MSVC Rust toolchain only and the shared Nyxia Cargo target cache (`CARGO_TARGET_DIR`) rather
  than letting the worktree create a separate multi-gigabyte `target/`; add the MSVC and Vulkan SDK
  `bin` directories to `PATH` if needed. On Windows, set `VK_LOADER_LAYERS_DISABLE=~implicit~` during
  validation if implicit Vulkan layers interfere with `VK_LAYER_KHRONOS_validation`.
- PowerShell 5.1 has no `&&`/`||`: execute one command per line, check `$LASTEXITCODE`, and fail
  inside a `try { ... } finally { release lock }` block rather than chaining commands.

Commands (run under `cpu-heavy.lock`; smoke command additionally under `heavy.lock`):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
# Under heavy.lock, with VK_LOADER_LAYERS_DISABLE=~implicit~ set for the validation run:
nyxia-app.exe --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected results: every command exits 0; release smoke with `--device 0 --validation` reports
`validation_errors=0`; privacy self-test passes and repository scan reports `RESULT PASS` / `0 hit(s)`.
Because `privacy_scan.py` scans tracked files, ensure the plan file and all new/modified files are
staged/tracked before the final privacy scan (or otherwise scanned) so the new plan is covered.
Record live test counts only in PR descriptions/release notes, never in `AGENTS.md`, `README.md`, or
this plan. No live title probe or scratch instrumentation is required for this hardening slice.

### Privacy-safe PR evidence lines

- `Closes #160`
- `Demo:` N/A for live boundary (hardening only; synthetic invalid-input tests and release smoke
  `--device 0 --validation` validation; no live boundary advancement claimed)
- `Visual:` N/A (no rendering/GUI changes; release smoke validation still run)
- `Reuses:` existing Gantry `HostGpu` descriptor/root/command-list APIs, existing `DescriptorRegistry`
  pointer resolution, and synthetic D3D12 test harness
- `Removes:` guest-`dest_offset` shadow sizing for invalid root-constant parameters, null-array-as-
  clear heuristic in `SetDescriptorHeaps`, unaligned typed slice construction in command-list pointer
  arrays, and the allocator-dependent `saw_reuse` test assertion

No title/studio/archive names, raw logs, raw live addresses, machine paths, or session IDs appear in
the plan, code, tests, commit message, or PR body.

## 11. Post-implementation addendum (Author, privacy-safe)

Implemented all in-scope #160 findings in `crates/nyxia-d3d12/src/{cmdlist.rs,heap.rs,device.rs}`
and `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`; the plan is committed with the change.
No out-of-scope consumer or public API was expanded.

Resolved findings:

- `record_root_constants` and both plural wrappers now validate root-parameter metadata, host/public
  dword bounds, checked destination range, and source pointer null/alignment/count before any typed
  read, shadow allocation/mutation, or host call. Shadows are sized only from validated `dword_count`
  metadata; wrong-type/missing/huge-offset calls are whole-call no-ops proven through segment-switch
  replay (including calls made while the other segment kind is active).
- `record_root_table` validates the parameter's `Table` metadata and every range kind against the
  bound shader-visible heap type (CBV/SRV/UAV vs SAMPLER, wildcard-rejecting unknown kinds and mixed
  ranges) with checked total/start bounds before table insertion or host notification. Both valid
  table directions, wrong-heap-type rejection, mixed-range rejection, and replay state preservation
  are covered.
- `SetDescriptorHeaps` only treats zero count as clear; positive counts reject null, misaligned,
  >2, and invalid/duplicate/non-visible/wrong-type entries as whole-call no-ops preserving prior
  bindings and replay; zero-count clears with null or ignored non-null pointers still notify the
  active segment.
- `OMSetRenderTargets` rejects misaligned non-null array pointers before reading handles while
  keeping scalar RTV/DSV pointers unaligned-safe; invalid calls preserve prior bindings (observed via
  next draw), valid single/array/DSV/zero-RTV paths pass, and the misaligned sentinel array is not
  dereferenced.
- Heap boundary/cleanup coverage added: synthetic observed `1,245,184`-slot shader-visible heap
  succeeds with exact `GetDesc`, CPU/GPU handle resolution and single host destroy using a
  lightweight host; exact-cap capability probe returns `S_FALSE` with no host creation/storage;
  cap+1/`u32::MAX` reject with `E_OUTOFMEMORY`; private validation and storage over-cap unit tests
  pass; the shared `try_alloc_descriptor_heap_storage_or_release` helper is unit-tested for
  `Some`/`None`/success host-heap cleanup and used by device heap creation; cap documentation states
  32-byte slot storage (64 MiB at cap) plus `count * size_of::<CpuDescriptorSlot>()` mirror math.
- ABA integration test no longer asserts `saw_reuse` and checks per-iteration lifetime invariants
  for reuse/non-reuse; deterministic registry unit test models reused address aliasing a new heap ID.

Verification performed locally under the documented workstation locks (privacy-safe summary; live
counts only in the PR body):

- `cargo fmt --all -- --check`, `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps
  --locked`, `cargo check --workspace --all-targets --locked`: passed.
- `cargo test --workspace --locked` with reduced runtime test threads (`RUST_TEST_THREADS=2` to
  avoid known local parallel-environment races): all executed workspace tests passed with 0 failed;
  the GPU-marked `vk_bridge_e2e` integration tests remained ignored as designed.
- `cargo build --release -p nyxia-app --locked`: passed.
- Release `nyxia-app.exe --smoke --device 0 --validation` (with `VK_LOADER_LAYERS_DISABLE=~implicit~`
  under `heavy.lock`): exit code 0 and `validation_errors=0`.
- `privacy_scan.py --self-test` passed; repository scan reported `RESULT PASS` with `0 hit(s)`.
- Out-of-scope `record_root_descriptor` and other command-list pointer-array consumers from §6
  remain documented for orchestrator follow-up and were not changed.

This slice is hardening only: it does not advance, probe, or make any claim about the live guest
boundary.
