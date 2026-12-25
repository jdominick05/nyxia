# Plan: Refuse Nonzero `D3D12_RESOURCE_DESC1` Sampler-Feedback Tails for Xbox Slot 127 (issue #176)

## 1. Context & Caller-Shape Confirmation

PR #175 (issue #174 / M8U) implemented Xbox-origin device discovery slot 127 (`vtable +0x3f8`, 11-word Win64 ABI) following the public `ID3D12Device10::CreateCommittedResource3` contract, while temporarily reading only the common 52-byte descriptor prefix (`0..52`, through `Flags`) and deferring bytes `52..64` (`D3D12_MIP_REGION SamplerFeedbackMipRegion`) to this follow-up issue.

### Public Contract & Caller-Shape Anchors

- `ID3D12Device10::CreateCommittedResource3` (public Windows SDK `um/d3d12.h`, lines 23487-23497; Microsoft Learn `nf-d3d12-id3d12device10-createcommittedresource3`):
  - Exact 10-argument signature (`this` + `pHeapProperties`, `HeapFlags`, `pDesc`, `InitialLayout`, `pOptimizedClearValue`, `pProtectedSession`, `NumCastableFormats`, `pCastableFormats`, `riidResource`, `ppvResource`).
  - `pDesc` is strictly `const D3D12_RESOURCE_DESC1*` (64 bytes, align 8): bytes `0..52` are the common fields matching `D3D12_RESOURCE_DESC`, and bytes `52..64` are `D3D12_MIP_REGION SamplerFeedbackMipRegion` (`width: u32` at `+52`, `height: u32` at `+56`, `depth: u32` at `+60`).
  - No `CreateCommittedResource3` overload in public D3D12 accepts a 56-byte `D3D12_RESOURCE_DESC`. `D3D12_RESOURCE_DESC1` was introduced with `ID3D12Device8::CreateCommittedResource2` (slot 69) and carried forward into `ID3D12Device10::CreateCommittedResource3` (public slot 76 / Xbox slot 127).
- Feature reporting parity (`crates/nyxia-d3d12/src/device/mod.rs`):
  - `D3D12_FEATURE_DATA_D3D12_OPTIONS7::sampler_feedback_tier` is reported as `0` (unsupported).
  - Public `ResourceDesc1` slots 69, 70, 76, and 77 (`read_and_validate_desc1` in `crates/nyxia-d3d12/src/device/resources.rs`) already refuse any nonzero `SamplerFeedbackMipRegion` field with `E_NOTIMPL` immediately after reading `pDesc`.
- Why readability is **not** used to guess 56-byte vs 64-byte callers:
  - A 56-byte descriptor on a committed stack/heap page still has readable adjacent bytes at `52..64`, so readability cannot distinguish struct types. Under the confirmed 64-byte `D3D12_RESOURCE_DESC1` ABI, bytes `52..64` are always part of the descriptor; readability probing on Windows x86-64 exists purely to prevent an access-violation fault on an unmapped, reserved, no-access, or guard page instead of doing a raw dereference.

## 2. Exact `E_INVALIDARG` vs `E_NOTIMPL` Split

| Tail probe outcome (`[p_desc + 52, p_desc + 64)`) | Classification | `HRESULT` | Failure diag stage | Host / registry side effects |
|---|---|---|---|---|
| All three `u32` fields zero (`width == 0 && height == 0 && depth == 0`) | `Desc1SamplerFeedbackTail::Zero` | Proceeds normally | None | Normal creation or `S_FALSE` probe |
| Any field nonzero (`width != 0 \|\| height != 0 \|\| depth != 0`) | `Desc1SamplerFeedbackTail::NonZero` | `E_NOTIMPL` | `"sampler_feedback_tail_notimpl"` | Zero host calls, zero registry mutation, `*ppvResource = null` |
| Range unreadable / overflow / non-committed / guard / short read | `Desc1SamplerFeedbackTail::Unreadable` | `E_INVALIDARG` | `"unreadable_desc1_tail"` | Zero host calls, zero registry mutation, `*ppvResource = null` |

This matches:
- `E_NOTIMPL` for documented-but-unsupported features across slot 127 (refused heap flags, unsupported resource flags, protected sessions, nonzero castable format counts) and public slots 69/70/76/77 (`read_and_validate_desc1`) and `sampler_feedback_tier == 0`.
- `E_INVALIDARG` for ABI/pointer violations (null `pDesc`, misaligned `ppvResource`, unreadable tail range).

## 3. Validation Order Relative to Output Zeroing & Capability Probe

In `xbox_create_committed_resource3_inner`:

1. Validate `ppv_resource` alignment if non-null (`E_INVALIDARG` without writing if misaligned) and zero `*ppv_resource = null` before any fallible check.
2. Validate active registered device and `DeviceOrigin::Xbox` (`E_INVALIDARG`).
3. Validate `p_heap_properties` and `p_desc` are non-null (`E_INVALIDARG`).
4. Copy `hp` (`read_unaligned`) and common 52-byte descriptor prefix `rd` (`read_resource_desc_prefix`), populating `trace` and `diag`.
5. **Bounded tail read & classification** (`read_desc1_sampler_feedback_tail` + `classify_desc1_sampler_feedback_tail_status`):
   - Runs immediately after prefix copy (matching public `create_committed_resource_public_inner` / `read_and_validate_desc1`), before heap/shape validation, capability-probe `S_FALSE` return, `riid` read, footprint sizing, host creation, or registry insertion.
   - Consequently:
     - Capability probes (`ppv_resource == null`) with a nonzero tail return `E_NOTIMPL` (never `S_FALSE`) and with an unreadable tail return `E_INVALIDARG` (never `S_FALSE`).
     - Real sampler-feedback descriptors (e.g. `DXGI_FORMAT_SAMPLER_FEEDBACK_*` with nonzero `SamplerFeedbackMipRegion`) consistently return `E_NOTIMPL` rather than `E_INVALIDARG`.
     - Non-null aligned `*ppv_resource` is already zeroed on either failure.
6. Existing validation continues unchanged: heap properties, heap flags, resource shape (with Xbox console flags), barrier layout, buffer clear-value null check, protected session, castable formats, Gantry conversion, capability probe `S_FALSE`, `riid` read, footprint, host creation, VA registration, and COM QI.

## 4. Modularity, Cross-Platform Portability & Privacy

- **Pure classification & decoding** in `crates/nyxia-d3d12/src/placement.rs`:
  - `Desc1SamplerFeedbackTail` enum (`Zero`, `NonZero`, `Unreadable`).
  - `decode_desc1_sampler_feedback_tail([u8; 12]) -> D3D12_MIP_REGION`.
  - `classify_desc1_sampler_feedback_tail_status(Option<D3D12_MIP_REGION>) -> Desc1SamplerFeedbackTail`.
  - `classify_desc1_sampler_feedback_tail(Option<D3D12_MIP_REGION>) -> Result<(), HRESULT>`.
  - Compile-time layout assertions pinning `D3D12_MIP_REGION` (12 bytes, offsets 0/4/8) and `D3D12_RESOURCE_DESC1::sampler_feedback_mip_region` (offset 52, total size 64).
- **Platform read**:
  - `#[cfg(all(windows, target_arch = "x86_64"))]`: `read_readable_bytes::<12>` uses `range_has_access(tail_addr, 12, ProbeAccess::Read, query_region)` (`VirtualQuery` region walk covering page-straddling tails and rejecting `MEM_RESERVE`/`MEM_FREE`/`PAGE_NOACCESS`/`PAGE_EXECUTE`/`PAGE_GUARD`) followed by `ReadProcessMemory` into local stack storage (zero raw dereferences).
  - `#[cfg(not(all(windows, target_arch = "x86_64")))]`: overflow-checked `read_unaligned` of the 12-byte tail under the confirmed 64-byte `D3D12_RESOURCE_DESC1` contract so Linux verification runs the full zero/nonzero/probe test matrix while pure unit tests cover `None -> E_INVALIDARG`.
- **Trace & privacy**:
  - `format_xbox_create_committed_resource3_trace` continues to emit no tail bytes, no `mipRegion` values, and no guest descriptor pointer addresses.
  - `CreateResourceFailureDiag` records only the static stage tokens `"unreadable_desc1_tail"` and `"sampler_feedback_tail_notimpl"` plus the `HRESULT`, with zero tail values or raw addresses.

## 5. File-Touch Matrix

| File | Action | Purpose |
|---|---|---|
| `designs/n176-slot127-sampler-feedback-tail-plan.md` | Add | Record caller-shape anchor, `E_INVALIDARG`/`E_NOTIMPL` split, validation order, and soundness checklist |
| `crates/nyxia-d3d12/src/types/resource.rs` | Edit | Add `D3D12_RESOURCE_DESC1::from_prefix`, update stale prefix-only doc comments |
| `crates/nyxia-d3d12/src/placement.rs` | Edit | Add `read_readable_bytes`, `read_desc1_sampler_feedback_tail`, pure decode/classify helpers, layout asserts, and cross-platform + Win64 unit tests |
| `crates/nyxia-d3d12/src/device/xbox_slots.rs` | Edit | Wire tail read + classification into `xbox_create_committed_resource3_inner` after prefix copy; update doc comment |
| `crates/nyxia-d3d12/src/device/resources.rs` | Edit | Update doc comments on `read_resource_desc_prefix` and `read_and_validate_desc1` |
| `crates/nyxia-d3d12/src/device/tests/mod.rs` | Edit | Pass 64-byte `D3D12_RESOURCE_DESC1` in existing slot-127 failure-diag test and verify `"sampler_feedback_tail_notimpl"` / `"unreadable_desc1_tail"` privacy |
| `crates/nyxia-d3d12/tests/xmem_allocation_tests.rs` | Edit | Wrap slot-127 synthetic descriptors in 64-byte `D3D12_RESOURCE_DESC1::from_prefix` |
| `crates/nyxia-d3d12/tests/device_127_tests.rs` | Edit | Wrap slot-127 helpers in 64-byte `D3D12_RESOURCE_DESC1` and add full zero/nonzero/probe/unreadable/straddling/privacy matrix |

## 6. Soundness Checklist

- [ ] No raw dereference of bytes `52..64` on Windows x86-64; range walk + `ReadProcessMemory` only.
- [ ] Checked arithmetic on `p_desc + 52` and `(p_desc + 52) + 12` before probing or reading.
- [ ] `*ppv_resource` zeroed before tail read/validation when non-null and aligned; misaligned `*ppv_resource` untouched.
- [ ] Zero host creation, zero allocator calls, and zero VA/registry mutations on unreadable or nonzero tails.
- [ ] Capability probe (`ppv_resource == null`) returns `E_NOTIMPL` for nonzero tail and `E_INVALIDARG` for unreadable tail.
- [ ] No tail bytes, numeric field values, or raw descriptor addresses appear in trace lines or failure diagnostics.
- [ ] All sibling Wave 1 protected files remain untouched.
