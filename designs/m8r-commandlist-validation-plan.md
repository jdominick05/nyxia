# M8R Plan - `record_root_descriptor` parameter validation and remaining command-list pointer-array hardening (issue #166)

## 1. Context and verified findings

Scope: hardening only for the two deferred invalid-input findings recorded in
`designs/m8q-descriptor-heap-hardening-plan.md` section 6 and tracked by issue #166. This slice does
not advance or claim advancement of the residual live guest boundary. It does not add live probing,
scratch instrumentation, title-specific behavior, or fabricated console behavior. The separate active
HLE exception-dispatch slice (#164) and its files are out of scope and untouched.

Base verified: branch `fix/166-commandlist-validation`, clean worktree at `b19abe5` (`docs: add
clean-room development principles to AGENTS.md (#168)`), following `74ada62` (`fix(d3d12): harden
descriptor-heap and command-list invalid-input edge cases (M8Q) (#165)`). The M8Q plan's section 6
line references predate #165; the current lines below are authoritative for this base.

Both deferred findings reproduce on current source:

| Finding | Current source evidence at `b19abe5` | Status |
|---|---|---|
| 1. `record_root_descriptor` does not validate `param_index`/root-parameter type | `crates/nyxia-d3d12/src/cmdlist.rs:2042-2084` resolves a size (`2048-2053`), takes the recording lock (`2054-2058`), selects compute or graphics `PhaseRootState` (`2059-2063`), unconditionally inserts `(gpu_va, size)` into `phase.descriptors` (`2064`), and can call `host.set_root_descriptor` on a matching active segment (`2065-2083`). The six public wrappers (`2086-2156`) all delegate without passing the API's descriptor kind. `PhaseRootState` (`384-419`) stores `RootParamMeta` parameters and descriptor maps; `PhaseRootState::replay` (`400-418`) re-sends every stored entry after a segment switch. Missing, out-of-range, wrong-kind, and compute/graphics-crossed calls therefore mutate recorded state and may reach the host instead of being whole-call no-ops. | Reproduces. Also note the helper loses the distinction among CBV, SRV, and UAV setters because `HostGpu::set_root_descriptor(RootDescriptor)` carries only `parameter`/`address`/`size`. |
| 2. Remaining command-list pointer-array consumers | `RSSetViewports`: `cmdlist.rs:1331-1369` checks `num_viewports == 0 || viewports.is_null()` (`1340-1342`) then constructs `std::slice::from_raw_parts(viewports, num_viewports as usize)` (`1344`) with no public count bound (`16`) and no alignment check. `RSSetScissorRects`: `1371-1407`, early return `1380-1382`, unaligned/unbounded slice at `1384`. `ResourceBarrier`: `1482-1584`, early return `1491-1493`, slice at `1495` after only null/zero checks, then `Vec::with_capacity(slice.len())` (`1496`). `IASetVertexBuffers`: `2198-2239`, early return `2208-2210`, slice at `2212` after only null/zero checks. `ClearRenderTargetView`: `2408-2453`, null check `2419-2421`, then direct `*color_rgba` read at `2423` (requires alignment in Rust even if a caller passes a safe-but-misaligned readable pointer), before RTV handle resolution (`2424-2440`) and render-pass ending/host call (`2441-2452`). | Reproduces. No shared FFI pointer/alignment/range helper exists yet; M8Q introduced `record_root_constants` metadata validation (`1877-1944`) and pointer-safe root-constant reading (`1832-1869`, `1984-2040`), plus alignment handling in `SetDescriptorHeaps` (`1612-1626`) and `OMSetRenderTargets` (`2288-2313`), which are the direct style/pattern anchors for this slice. |

No part of either deferred finding is already fixed or obsolete. M8Q's addendum
(`designs/m8q-descriptor-heap-hardening-plan.md:583-584`) explicitly records both as out of scope
and unchanged.

## 2. Clean-room sources

Only public Microsoft Learn D3D12/Win32 documentation, public Windows SDK headers (`d3d12.h` from
the public Windows SDK installed on the build host), the public MIT Gantry crates pinned at the
workspace dependency tag (`v0.1.0-alpha.2`), and this repository are used:

- Microsoft Learn / public Windows SDK `um/d3d12.h`:
  - `D3D12_ROOT_PARAMETER_TYPE` (`DESCRIPTOR_TABLE = 0`, `32BIT_CONSTANTS`, `CBV`, `SRV`, `UAV`):
    each root signature slot has one type; `D3D12_ROOT_PARAMETER` selects it.
  - `ID3D12GraphicsCommandList::Set{Graphics,Compute}RootConstantBufferView`,
    `Set{Graphics,Compute}RootShaderResourceView`,
    `Set{Graphics,Compute}RootUnorderedAccessView`: take a `RootParameterIndex` slot and a
    `D3D12_GPU_VIRTUAL_ADDRESS`; the CBV/SRV/UAV method family corresponds to the matching root
    parameter type (root SRV addresses are buffer addresses, textures unsupported). Public methods
    return `void`.
  - `ID3D12GraphicsCommandList::RSSetViewports`: `pViewports` is `const D3D12_VIEWPORT*` with
    `_In_reads_(NumViewports)`; `NumViewports` is annotated `_In_range_(0,
    D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE)` and the public header defines that
    constant as `16`. Learn states all viewports are set atomically as one operation and viewports
    not defined by the call are disabled.
  - `ID3D12GraphicsCommandList::RSSetScissorRects`: `pRects` is `const D3D12_RECT*` with
    `_In_reads_(NumRects)`; `NumRects` has the same `_In_range_(0, 16)` annotation; Learn states all
    scissor rectangles are set atomically and each corresponds to a viewport entry.
  - `ID3D12GraphicsCommandList::ResourceBarrier`: `NumBarriers` count and
    `_In_reads_(NumBarriers) const D3D12_RESOURCE_BARRIER* pBarriers`; Learn defines the three
    barrier descriptions (transition, aliasing, UAV), says an array behaves as N calls in order, and
    lists runtime validation failures that make `Close` return `E_INVALIDARG`. No public per-call
    `NumBarriers` maximum is documented.
  - `ID3D12GraphicsCommandList::IASetVertexBuffers`: `StartSlot` zero-based array index, `NumViews`
    count, `_In_reads_opt_(NumViews) const D3D12_VERTEX_BUFFER_VIEW* pViews`. Public header defines
    `D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT = 32`; Gantry exposes the host's supported slot cap
    as `Features::max_vertex_buffers`.
  - `ID3D12GraphicsCommandList::ClearRenderTargetView`: `RenderTargetView` CPU descriptor handle by
    value, `_In_ const FLOAT ColorRGBA[4]` fixed 4-component color pointer, `NumRects`/`pRects`
    (`NULL` rects clears the whole view; rect handling is unchanged and out of scope here). Learn
    documents runtime validation and debug-layer state checks (render target state).
  - Win64 x64 ABI/type layouts for `D3D12_VIEWPORT` (six `f32`, `#[repr(C)]`), `D3D12_RECT`
    (Win32 `RECT`, four `i32`), `D3D12_RESOURCE_BARRIER` (`Type`, `Flags`, union of transition
    pointer+indices/states, aliasing pair, UAV pointer; pointer/`u64` alignment), and
    `D3D12_VERTEX_BUFFER_VIEW` (`u64` `BufferLocation`, two `u32`s), plus Rust typed-slice
    preconditions (`slice::from_raw_parts` requires non-null, aligned, initialized storage and total
    byte length `<= isize::MAX`; `read_unaligned` has no alignment precondition). Invalid/malformed
    pointers are rejected before any read; a valid FFI call still relies on the caller supplying
    readable storage for the validated count.
- Public Gantry APIs at the pinned revision: `HostGpu::{set_root_descriptor, set_viewports,
  set_scissors, barriers, set_vertex_buffers, clear_render_target}`, `RootDescriptor { parameter,
  address, size }`, `Features::{max_root_constants_dwords, max_vertex_buffers,
  descriptor_heap_roots}`, and command/barrier/view structs used by the existing bridge. The
  test `MockHost` default preset reports a finite `max_vertex_buffers` (synthetic test host), while
  production hosts report their own limit; Nyxia must honor both the public 32-slot maximum and the
  host feature.
- Nyxia sources: `crates/nyxia-d3d12/src/{cmdlist,root_sig,types,trace}.rs`,
  `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`, `crates/nyxia-d3d12/tests/cmdlist_vtable_tests.rs`,
  `crates/nyxia-d3d12/tests/mock_bridge_tests.rs`, and existing valid callers in `nyxia-app`.

No external emulator, private runtime, title data, raw logs, disassembly, or local title-image
contents are used. All test values and handles are synthetic.

## 3. Public contract anchors and bridge semantics

### 3.1 Root descriptor setters (`Set{Graphics,Compute}Root{ConstantBuffer,ShaderResource,UnorderedAccess}View`)

- A root descriptor call is valid only when the root signature currently set for the matching
  phase (graphics or compute) contains a parameter at `param_index` whose `RootParamMeta` variant
  **exactly matches the called setter kind**:
  - `Set*RootConstantBufferView` requires `RootParamMeta::Cbv { .. }`;
  - `Set*RootShaderResourceView` requires `RootParamMeta::Srv { .. }`;
  - `Set*RootUnorderedAccessView` requires `RootParamMeta::Uav { .. }`.
- Missing indices, out-of-range indices (including a phase with no root signature set yet),
  `Constants`, `Table`, `ResourceHeap`, `SamplerHeap`, and cross-kind descriptor variants are
  invalid. The host `RootDescriptor` binding has no kind field, so the FFI bridge is the place that
  must enforce the setter/parameter-kind match.
- Public setter calls return `void`; consistent with M8Q's root-constant/root-table hardening and
  the issue acceptance, an invalid call is a **whole-call no-op**: no `phase.descriptors`
  insertion/overwrite, no host `set_root_descriptor` call, and therefore no hidden state replayed
  after a later segment switch. Matching valid calls preserve the bridge's existing size mapping
  (`buffer_addrs.resolve(gpu_va)` remaining bytes, otherwise the existing fallback `256`), insert
  `(gpu_va, size)` under `param_index`, and call/replay the unchanged `RootDescriptor { parameter,
  address, size }` only on a matching active, non-ended segment.
- No new GPU-address, zero-address, buffer-registration, or descriptor-size validation is added in
  this slice. Existing valid calls (including compute SRV/UAV callers in
  `mock_bridge_tests`/`vk_bridge_e2e`, and the DXIL SM 6.6 CBV page in `nyxia-app` bench) continue
  to work because their root signatures declare the matching parameter variants.

### 3.2 `RSSetViewports`

- Public contract: `NumViewports` is valid in `0..=16` per the SDK annotation and
  `D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`; `pViewports` points to
  `NumViewports` `D3D12_VIEWPORT` structures. A positive count requires a non-null, naturally
  aligned (`align_of::<D3D12_VIEWPORT>()`) pointer whose full array byte length fits a Rust slice;
  zero count requires no read and the pointer is ignored.
- Bridge behavior: zero count is a no-op (it does not clear stored viewports) and a null zero-count
  pointer is accepted; positive count with null/misaligned pointer, or count above the public bound
  of 16, is a whole-call no-op before any typed read, recording mutation, lock, or host call.
- Valid behavior: for `1..=16` valid viewports, map each field unchanged to
  `gantry_host_api::command::Viewport`, replace `rec.viewports`, and notify
  `host.set_viewports` on an active graphics segment as today; preserve the existing replay in
  `ensure_segment_kind` (`cmdlist.rs:540-543`) and re-application when opening a render pass in
  `ensure_pass_open` (`cmdlist.rs:616-620`). Host-side content validation/error recording (for
  example non-positive width/height) is unchanged.

### 3.3 `RSSetScissorRects`

- Public contract: `NumRects` shares the `0..=16` bound exactly as `RSSetViewports`; `pRects`
  points to `NumRects` `D3D12_RECT` structures (`RECT` four signed 32-bit edges). Positive counts
  require a non-null, naturally aligned (`align_of::<D3D12_RECT>()`) pointer whose full array byte
  length fits a slice; zero count reads nothing and ignores the pointer.
- Bridge behavior: identical whole-call no-op validation for null/misaligned positive arrays and
  counts above 16, before reads/lock/mutation/host call.
- Valid behavior: unchanged field mapping (`left`/`top` to `x`/`y`, `right - left` and
  `bottom - top` via the existing saturating subtraction clamped at zero), replacement of
  `rec.scissors`, active-graphics host notification, replay in `ensure_segment_kind`
  (`cmdlist.rs:544-547`), and render-pass re-application in `ensure_pass_open`
  (`cmdlist.rs:621-624`).

### 3.4 `ResourceBarrier`

- Public contract: `NumBarriers` is a `u32` count of `D3D12_RESOURCE_BARRIER` structures at
  `pBarriers`; arrays are processed as ordered batches. No public upper bound on `NumBarriers` is
  documented. A positive count requires a non-null, aligned (`align_of::<D3D12_RESOURCE_BARRIER>()`)
  pointer, and the count multiplied by `size_of::<D3D12_RESOURCE_BARRIER>()` must be representable
  in `usize` and `<= isize::MAX` before constructing a typed slice. Zero count is a no-op and the
  pointer is ignored; null or misaligned positive-count arrays are whole-call no-ops before any
  element read, translation, lock, render-pass ending, or host barrier call.
- Bridge behavior preserved: the existing translation subset and skip semantics remain untouched
  (transition type 0 and UAV type 2 handled; aliasing/unknown types skipped; unresolved/null
  resource pointers and equal before/after transitions skipped; `translated.is_empty()` returns
  before taking the lock / ending a render pass / calling the host; non-empty translations call
  `rec.end_pass_if_active`, then `host.barriers` on the active segment and `record_err`). Resource
  content/state validation is out of scope.
- Count handling: the helper performs checked byte-layout validation and the translation vector is
  not pre-sized from an unvalidated guest count (avoid `Vec::with_capacity(num_barriers as usize)`
  blind allocation; use bounded/incremental growth or a checked reservation that fails closed as a
  whole-call no-op). Because D3D12 publishes no smaller barrier-count maximum, the slice-layout
  check plus the readable-array caller contract is the honest boundary; a hard arbitrary barrier
  count cap is not invented here (see escalation branch).

### 3.5 `IASetVertexBuffers`

- Public contract: `StartSlot` is a zero-based slot index; `NumViews` is the count of
  `D3D12_VERTEX_BUFFER_VIEW` elements at optional `pViews`. Public slot count is
  `D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT = 32`, and the host reports its supported cap in
  `features().max_vertex_buffers`. Local D3D12 structural validity uses the public 32-slot bound:
  positive `NumViews` requires:
  - non-null `pViews` aligned for `D3D12_VERTEX_BUFFER_VIEW`,
  - checked `start_slot + num_views` without overflow and ending at or before `32`,
  - array byte length representable and `<= isize::MAX`.
  Any failure is a whole-call no-op before any typed read, address resolution, lock, recording
  mutation, or host call. A D3D12-valid-shaped request (`end_slot <= 32`) above a smaller host
  `features().max_vertex_buffers` is not dropped locally: resolved/mapped views still follow the
  existing recording and active-graphics host call path so the host's existing `OutOfRange` error
  is recorded through `record_err` and `Close` observes it exactly as before.
- Zero views remains an early no-op (it does not clear vertex-buffer bindings) and ignores the
  pointer as today. Unresolved `buffer_location` handling remains all-or-nothing before the lock:
  if any view cannot resolve to a registered buffer, the call returns without mutation/host call
  as today.
- Valid behavior: mapped `VertexBufferView`s, `rec.vertex_buffers.retain(|(s, _)| *s != start_slot)`
  plus push of `(start_slot, mapped)`, active-graphics `host.set_vertex_buffers` call, replay in
  `ensure_segment_kind` (`cmdlist.rs:548-557`), and `record_err` remain byte-for-byte equivalent for
  valid inputs. Content validation (stride 0, range, buffer usage, host slot cap) stays with the
  host/error path.

### 3.6 `ClearRenderTargetView`

- Public contract: `RenderTargetView` is a CPU descriptor handle passed by value; `ColorRGBA` is a
  non-optional fixed `FLOAT[4]` pointer (no guest count). `pRects`/`NumRects` handling is currently
  ignored and is out of scope.
- Bridge behavior: a null `color_rgba` pointer is invalid and must be a whole-call no-op before
  handle resolution, lock, render-pass ending, or host clear (already narrowed at
  `cmdlist.rs:2419-2421`, now explicitly preserved and tested). A non-null `color_rgba` is a
  fixed-size scalar value pointer with no count; it is read once with `std::ptr::read_unaligned`
  after the RTV handle/type/slot is validated and before taking the lock, so a misaligned but
  readable 4-float pointer is handled without Rust UB and applies the exact values (matching M8Q's
  scalar-handle-pointer convention and preserving current valid-value behavior). The valid RTV
  handle must still resolve to a live RTV heap slot; stale/wrong-type/misaligned-slot handles stay
  whole-call no-ops preserving any active render pass.
- Valid behavior: resolve RTV handle/type/slot, end an active render pass, call
  `host.clear_render_target(cmd, view, color)`, and `record_err` as today.

### 3.7 Shared FFI validation boundary

- Typed counted arrays (`RSSetViewports`, `RSSetScissorRects`, `IASetVertexBuffers`,
  `ResourceBarrier`) must not reach `std::slice::from_raw_parts` until validation confirms:
  count nonzero, count within the method's validated bound, pointer non-null, pointer aligned for
  the element type, and `count * size_of::<T>()` checked without overflow and `<= isize::MAX`.
  Validation performs no dereference, so a misaligned/null sentinel pointer is never read.
- Fixed scalar value pointers (`color_rgba`, CPU/GPU handles passed by value or read through
  existing scalar `read_unaligned` sites) have no guest count; null is rejected and alignment is
  removed as a precondition with `read_unaligned` where the existing bridge accepts scalar
  pointers. This distinction (counted arrays reject misalignment; fixed scalar values use
  unaligned reads) is the consistent contract for this slice.
- Caller readability of `count` valid elements remains the FFI caller contract after all
  argument/metadata checks pass, exactly as in C D3D12. The bridge never trusts guest count for
  allocation sizing before validation.

## 4. Concrete implementation design

### 4.1 Shared FFI pointer/alignment/range helper (`crates/nyxia-d3d12/src/cmdlist.rs`)

Add private helpers and constants near the existing root-constant limit constant
(`cmdlist.rs:1829-1830`), with doc comments:

- `const MAX_VIEWPORTS_PER_PIPELINE: u32 = 16;` documented as the public
  `D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE` bound.
- `const MAX_VERTEX_BUFFER_SLOTS: u32 = 32;` documented as the public
  `D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT` bound.
- `fn checked_ffi_slice_len<T>(count: usize) -> Option<usize>`: returns `None` for zero, uses
  `count.checked_mul(size_of::<T>())` so overflow is rejected, rejects byte length greater than
  `isize::MAX as usize`, and returns `Some(count)` otherwise; never touches memory. This private
  function lets unit tests exercise the arithmetic overflow branch directly with `usize::MAX`
  without forming a huge public FFI call.
- `unsafe fn ffi_array<'a, T>(ptr: *const T, count: u32, max_count: u32) -> Option<&'a [T]>`:
  validates in order without dereferencing: `count == 0` or `count > max_count` reject;
  `ptr.is_null()` rejects; `(ptr as usize) % align_of::<T>() != 0` (use the repository's
  `is_multiple_of` style) rejects; `checked_ffi_slice_len::<T>(count as usize)` rejects
  zero/overflow/`isize::MAX` violations; only then creates the slice with
  `std::slice::from_raw_parts(ptr, count as usize)`. Safety documentation states that the caller
  guarantees `ptr` is readable for `count` initialized `T` values when the helper returns `Some`.
  Because the helper returns `None` before any read on invalid input, null/misaligned/oversized
  sentinel pointers never fault or invoke UB.
- Alternative fallback if a generic lifetime helper is undesirable during implementation: keep the
  same validation function returning the validated `usize` count and construct the slice in each
  method after `Some(count)`; the checks, order, and tests remain identical. Do not use
  `read_unaligned` per element for the counted struct arrays; those are aligned-array contracts
  and reject misaligned arrays.

Apply the helper at the top of each consumer, before any mapping/translation, `from_raw_parts`,
lock, mutation, or host call:

- `cmd_rs_set_viewports` (`cmdlist.rs:1331-1369`): replace the combined
  `num_viewports == 0 || viewports.is_null()` return with
  `let Some(slice) = ffi_array(viewports, num_viewports, MAX_VIEWPORTS_PER_PIPELINE) else { return; };`.
  This preserves zero-count no-op, rejects null positive counts, rejects counts above 16
  (including huge sentinel counts) before reading, and rejects misaligned non-null pointers. Keep
  the existing `slice.iter().map(...).collect()` into a small bounded `Vec<Viewport>` (or preallocate
  at most the validated slice length) before taking `recording.lock()`. Assigned `rec.viewports`,
  active-graphics host call, and `record_err` unchanged.
- `cmd_rs_set_scissor_rects` (`cmdlist.rs:1371-1407`): identical replacement using
  `ffi_array(rects, num_rects, MAX_VIEWPORTS_PER_PIPELINE)` and existing mapping; ordering before
  lock/mutation/host unchanged.
- `cmd_resource_barrier` (`cmdlist.rs:1482-1584`): replace the early zero/null return and
  `from_raw_parts` with `ffi_array(barriers, num_barriers, u32::MAX).or...` semantics: null/zero/
  misaligned pointers and slice-layout overflow return immediately; no public count ceiling is
  invented, so pass `u32::MAX` as `max_count`. Do not pre-size `translated` from guest
  `num_barriers` (use `Vec::new()` and incremental growth, or a checked reservation that returns on
  allocation failure); preserve the exact loop over the validated slice, skip conditions,
  `translated.is_empty()` early return, lock/end-pass/host call, and `record_err`.
- `cmd_ia_set_vertex_buffers` (`cmdlist.rs:2198-2239`): keep an explicit `if num_views == 0 {
  return; }` so zero views remains a no-op that ignores the pointer. Require
  `start_slot.checked_add(num_views)` to be `Some(end_slot)` with
  `end_slot <= MAX_VERTEX_BUFFER_SLOTS` (the public 32-slot bound; do not cap local validity by
  `features().max_vertex_buffers`); otherwise return. Then obtain the validated slice with
  `ffi_array(views, num_views, MAX_VERTEX_BUFFER_SLOTS)`. Map views using the existing
  `buffer_addrs.resolve` loop with all-or-nothing early return on unresolved location, then take the
  recording lock, retain/push `rec.vertex_buffers`, call host on active graphics segment, and
  `record_err` exactly as today. A D3D12-valid-shaped request whose end exceeds a smaller host
  `features().max_vertex_buffers` therefore still reaches the host and records its existing
  `OutOfRange` error (observed by `Close`) instead of becoming a silent local no-op. Validation and
  mapping stay before the lock; no content validation is added.

### 4.2 `record_root_descriptor` whole-call validation (`cmdlist.rs:2042-2084`, wrappers `2086-2156`)

Add a private enum representing the called setter kind:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootDescriptorKind {
    Cbv,
    Srv,
    Uav,
}

impl RootDescriptorKind {
    fn matches(self, meta: &RootParamMeta) -> bool {
        matches!(
            (self, meta),
            (RootDescriptorKind::Cbv, RootParamMeta::Cbv { .. })
                | (RootDescriptorKind::Srv, RootParamMeta::Srv { .. })
                | (RootDescriptorKind::Uav, RootParamMeta::Uav { .. })
        )
    }
}
```

Change `record_root_descriptor` to take `kind: RootDescriptorKind` and update all six wrappers:

- `cmd_set_compute_root_constant_buffer_view` / `cmd_set_graphics_root_constant_buffer_view`:
  `RootDescriptorKind::Cbv`.
- `cmd_set_compute_root_shader_resource_view` / `cmd_set_graphics_root_shader_resource_view`:
  `RootDescriptorKind::Srv`.
- `cmd_set_compute_root_unordered_access_view` / `cmd_set_graphics_root_unordered_access_view`:
  `RootDescriptorKind::Uav`.

Implementation order inside `record_root_descriptor`:

1. Keep the existing null-`this` wrapper behavior (each wrapper already returns via
   `ID3D12GraphicsCommandList::from_raw` before calling the helper).
2. Keep the existing internal size derivation (`buffer_addrs.resolve(gpu_va).map(|(_, _, rem)|
   rem).unwrap_or(256)`) as a read-only lookup. It does not dereference guest memory, mutate state,
   or call the host; leaving it outside the recording lock preserves the existing lock order and
   avoids introducing nested recording-lock/`buffer_addrs` lock acquisition. (If the Author prefers
   to move it after metadata validation, it must not change lock nesting; the observable whole-call
   no-op contract is unchanged either way.)
3. Take the recording lock and select the compute/graphics `PhaseRootState` as today. Before any
   insertion, look up `phase.params.get(param_index as usize)` with a safe `.get` and require
   `kind.matches(meta)`. Any missing/out-of-range index, empty params (no root signature set), or
   mismatched variant (`Constants`, `Table`, `ResourceHeap`, `SamplerHeap`, or wrong CBV/SRV/UAV
   variant) returns immediately.
4. Only after the match succeeds, perform the existing
   `phase.descriptors.insert(param_index, (gpu_va, size))`, then preserve the existing
   matching-active-segment condition (`seg.kind == wanted_kind && !seg.ended`), call
   `host.set_root_descriptor` with the unchanged `RootDescriptor { parameter: param_index,
   address: gpu_va, size }`, and `rec.record_err(r)`. Valid calls while the other segment kind is
   active still record state for later replay as today; invalid calls do neither.

No changes to `PhaseRootState::replay`, root signature metadata types, root constants/root tables,
root descriptor address/size policy, or closed-list lifecycle behavior are made.

### 4.3 `ClearRenderTargetView` scalar color read and ordering (`cmdlist.rs:2408-2453`)

1. Keep the null-`this` wrapper check.
2. Check `color_rgba.is_null()` first and return immediately (existing whole-call no-op; no resolve,
   lock, pass end, or host call).
3. Resolve and validate the RTV CPU handle (`resolve_cpu_handle`, heap type
   `D3D12_DESCRIPTOR_HEAP_TYPE_RTV`, live slot `CpuDescriptorSlot::Rtv { view, .. }`) before reading
   the color pointer; any invalid/stale/wrong-type/slot failure returns as a whole-call no-op
   without dereferencing `color_rgba` and without ending an active pass.
4. Read the fixed 4-float color with `unsafe { std::ptr::read_unaligned(color_rgba) }` (no
   alignment precondition; no guest length). Take the recording lock, call
   `rec.end_pass_if_active(&*obj.state.host)`, look up the active segment, call
   `host.clear_render_target(cmd, view, color)`, and `rec.record_err(r)` exactly as today. Only
   valid calls end a render pass or reach the host.

### 4.4 Test-host observation extensions (`crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`)

The existing `RecordingHost` (`descriptor_heap_tests.rs:88-246`) has explicit `clear_render_target`
override (`688-696`) that discards color, an `end_render_pass` override (`716-718`) that only
returns `Ok(())`, and forwards `barriers`, `set_viewports`, `set_scissors`, `set_root_descriptor`,
and `set_vertex_buffers` through the local `forward_hostgpu_rest!` macro (`248-499`). Extend the test
double without changing production behavior:

- Add call-log fields/accessors: root descriptor calls (`RootDescriptor` values with parameter,
  address, size), viewport slices, scissor slices, vertex-buffer calls (`(first_slot,
  Vec<VertexBufferView>)`), barrier calls (`Vec<Barrier>` or per-call slices), render-target clear
  colors (`(TextureViewId, [f32; 4])`), and a render-pass-end counter/list in addition to existing
  `clears` and `render_passes` (keep existing accessors and fields intact so all existing tests
  compile and retain their assertions). Logs should clone owned/copy payloads and forward to the
  inner `MockHost` exactly as the current forwarding implementations do so host-side validation and
  existing op recording are preserved.
- Remove only those five methods from the local `forward_hostgpu_rest!` macro expansion and add
  explicit forwarding overrides in `impl HostGpu for RecordingHost` that push to the new logs before
  delegating to `self.inner`. Keep `clear_render_target`/`end_render_pass` explicit overrides
  logging then returning their current success (or forwarding as before); preserve existing
  `clears` tuples `(0/1, view)` expected by current tests, adding RT color in a separate log field.
- Add an import line for the additional public D3D12 POD types used by tests (`D3D12_VIEWPORT`,
  `D3D12_RECT`, `D3D12_VERTEX_BUFFER_VIEW`, `D3D12_RESOURCE_BARRIER`,
  `D3D12_RESOURCE_STATE_*`, etc.) as needed.
- Reuse existing helpers: `create_root_signature_from_params` (`1029-1052`), `create_command_list`
  (`940-965`), `cmdlist_vtbl` (`968-972`), `create_buffer_resource` (`913-932`) for registered
  GPU VA/size and vertex buffer resolution, `create_texture_resource` and RTV heap/view creation
  patterns from `command_list_cpu_consumers_and_descriptor_heap_binding` (`3119-3380`) for render
  pass and clear state tests. Add a small helper building a root signature with
  `Constants`, `Table`, `Cbv`, `Srv`, and `Uav` parameters (or extend the existing mixed helper)
  for root descriptor tests.
- Add unit tests for the private FFI helper in `cmdlist.rs`'s existing `#[cfg(test)] mod tests`
  (`3187+`) covering validated slice, zero/null/misaligned/count-above-bound rejection and
  `checked_ffi_slice_len` overflow/`isize::MAX` rejection without reading memory.

### 4.5 Trace and behavior preservation

- No new trace emission, formatting, env reads, or atomics are added. `trace.rs` and existing
  `NYXIA_TRACE_D3D12` emitters remain untouched and keep their bounded/disabled-pure behavior.
  Invalid calls produce no trace and no host call; valid calls produce the same host payloads and
  recorded state as before, so existing mock/vtable/trace/replay expectations are unchanged.
- No new public API is added (`types.rs`, `root_sig.rs`, `trace.rs`, `heap.rs`, `device.rs`,
  `resource.rs` untouched). Private helper constants and enum stay inside `cmdlist.rs`.

## 5. File-touch matrix

| File | Changes |
|---|---|
| `crates/nyxia-d3d12/src/cmdlist.rs` | Add private `RootDescriptorKind` enum and `record_root_descriptor` metadata validation before `phase.descriptors.insert`/host call; pass exact kind from all six root-descriptor wrappers and document whole-call no-op. Add private FFI validation helper/constants (`checked_ffi_slice_len`, `ffi_array`, 16/32 public bounds) and apply to `RSSetViewports`, `RSSetScissorRects`, `ResourceBarrier`, `IASetVertexBuffers` before reads/lock/mutation/host calls, including checked public 32-slot arithmetic that keeps above-host-cap valid-shaped vertex-buffer calls on the host error path and avoiding guest-count-sized preallocation for barriers. Update `ClearRenderTargetView` to validate RTV handle before reading fixed scalar color with `read_unaligned` after null check. Add unit tests for helper layout/null/alignment/count/overflow behavior in existing `#[cfg(test)] mod tests`. |
| `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` | Extend `RecordingHost` with forwarding call logs/accessors (root descriptors, viewports, scissors, vertex buffers, barriers, RT clear colors, render-pass end observation), preserving all existing logs/assertions; add synthetic tests for root descriptor invalid parameters/state preservation/replay, viewport/scissor null/misaligned/over-bound/state/replay/pass re-application, barrier invalid pointers/state/pass preservation, vertex buffer invalid pointer/count/overflow/state/replay, and clear-render-target null/misaligned color/state preservation plus valid call regressions. |
| `designs/m8r-commandlist-validation-plan.md` | This plan, plus Author's privacy-safe post-implementation addendum (resolved findings, gate/privacy results; no live boundary claim). |

Explicitly untouched: `crates/nyxia-d3d12/src/{types,root_sig,trace,heap,device,resource}.rs`,
`nyxia-app` and other crates, Gantry checkouts/dependencies, `designs/m8q-descriptor-heap-hardening-plan.md`
(historical M8Q plan), issue #164's worktree/files, title data, and any live probe/scratch
instrumentation. Existing test suites (`cmdlist_vtable_tests`, `cmdlist_ext_slots_tests`,
`mock_bridge_tests`, GPU-marked `vk_bridge_e2e`, etc.) need no expected-behavior edits and must
remain green; touch them only if a compile/assertion issue is uncovered, and escalate rather than
relaxing contract checks.

## 6. Out-of-scope observations and deferrals

The following are noted only so they are not silently bundled into #166; this slice does not
implement or test them:

- `record_root_descriptor` GPU address/size policy stays as-is (registered buffer remaining size
  else fallback 256; no new rejection for unregistered/zero GPU VAs), because issue #166 only
  requires root-parameter index/type validation and changing address policy could alter valid
  callers.
- `ClearRenderTargetView`/`ClearDepthStencilView` currently ignore `NumRects`/`pRects` (`_num_rects`,
  `_rects`); rect-array validation/translation is not part of issue #166.
- Other scalar direct-pointer sites outside the five named consumers remain unchanged (for example
  `OMSetBlendFactor`'s blend-factor pointer, `IASetIndexBuffer`'s single view pointer, and other
  copy/texture-region pointer reads); they are separate follow-ups unless later tracked.
- `ResourceBarrier` translation/content semantics (aliasing/unknown barrier types skipped, null
  resource pointers skipped, equal before/after skipped, no state tracking) are preserved and not
  expanded; no arbitrary per-call barrier count cap is introduced absent a public contract anchor.
- Live guest boundary advancement, live probes, title-specific behavior, and anything related to
  #164 are out of scope; this is hardening only and makes no live-boundary claim.

## 7. Invariants and failure modes

- **I1 - Whole-call invalid-input atomicity:** Every method in this slice validates all pointer
  null/alignment/layout and count/slot/parameter conditions before any recording-state mutation,
  guest-sized allocation, render-pass transition, lock acquisition where validation is pre-lock, or
  host call. Invalid calls leave prior root descriptors, viewports, scissors, vertex buffers,
  barriers, bound state, render-pass open/closed status, host call logs, and recorded error state
  unchanged.
- **I2 - Root descriptors:** `record_root_descriptor` accepts only an existing
  `RootParamMeta::Cbv`/`Srv`/`Uav` matching the exact called setter family; missing/out-of-range,
  `Constants`/`Table`/heap roots, and cross-kind variants return before
  `phase.descriptors.insert`/host call. Valid calls preserve the existing `(gpu_va, size)` mapping
  and `RootDescriptor` payload; compute and graphics phases remain independent and only genuinely
  recorded state replays after segment switches.
- **I3 - Counted pointer arrays:** `RSSetViewports` and `RSSetScissorRects` reject zero-read
  violations (null/misaligned positive pointers), counts above the public 16 bound, and slice-layout
  overflow before `from_raw_parts`; `IASetVertexBuffers` rejects null/misaligned positive pointers,
  checked slot-end overflow, end above the public 32-slot bound, and layout overflow;
  `ResourceBarrier` rejects null/misaligned positive pointers and checked slice-layout overflow
  without inventing an undocumented count ceiling. Zero-count calls remain no-ops that ignore the
  pointer. A D3D12-valid-shaped vertex-buffer call above a smaller host
  `features().max_vertex_buffers` is not rejected locally; it reaches the host so its existing
  `OutOfRange` error is recorded.
- **I4 - Valid behavior preservation:** Valid root descriptor, viewport, scissor, barrier,
  vertex-buffer, and clear paths keep the same recorded payloads, replay/render-pass ordering,
  host call payloads, and `record_err` behavior; host content errors (for example viewport/scissor
  geometry, vertex buffer range/usage/host slot cap, barrier target checks) still reach the host
  and record errors through the existing lifecycle instead of being converted to local no-ops.
- **I5 - Clear scalar color:** Null `color_rgba` is a whole-call no-op before handle resolution,
  pass end, or host call. Non-null color is read once with `read_unaligned` only after the RTV
  handle/type/slot is valid and before the lock, so misaligned readable pointers are UB-free and
  preserve exact values; invalid/stale/wrong-type handles never read color or end an active pass.
- **I6 - Lock and ordering discipline:** Pointer/layout/count validation and mapping/translation
  happen before taking `recording`. Root descriptor metadata is validated under the existing
  recording lock before mutation/host call, with no new conflicting lock order (the read-only
  `buffer_addrs` lookup keeps its existing outside-lock placement or equivalent non-nested order).
  Poison-tolerant lock recovery (`unwrap_or_else(|p| p.into_inner())`) is preserved.
- **I7 - FFI/no-panic/portability:** No new `unwrap`/`expect`/out-of-bounds slice indexing panics on
  guest inputs; no typed slice construction from null/misaligned/overflowing guest arrays; checked
  arithmetic for counts, sums, and byte lengths; alignment uses `align_of::<T>()`; no new
  dependencies or Gantry edits; Windows and Linux x86_64 builds/tests remain green.
- **I8 - Trace/test isolation:** No production trace format/emission changes; trace tests remain
  green; tests use only synthetic handles/values/pointers and do not assume allocator address
  reuse; test host extensions preserve all existing recorded fields and assertions.
- **I9 - Privacy/scope:** Only documented public behavior for the two #166 findings is implemented;
  all tests are synthetic; no title data, title names, machine paths, session IDs, raw logs, live
  addresses, module names/RVAs, or pinned test counts enter tracked files or PR; no live probe or
  boundary advancement is claimed; privacy scan reports 0 hits.

## 8. Formal soundness checklist (Author updates after implementation)

- [x] Root descriptors: all six wrappers pass the exact CBV/SRV/UAV kind; missing/out-of-range,
      `Constants`/`Table`/heap-root, and cross-kind calls return before `phase.descriptors` insert
      and host call; valid graphics/compute calls, replay after segment switch, and cross-segment
      invalid calls preserving retained state are covered; no address/size policy change.
      Verified by the synthetic root-descriptor state/replay test and the `RootDescriptorKind::matches`
      unit test covering every `RootParamMeta` variant.
- [x] Shared FFI helper: rejects zero/null/misaligned/count-above-bound/collection-layout overflow
      before `from_raw_parts`; `checked_ffi_slice_len` rejects `usize` multiplication overflow and
      values above `isize::MAX`; helper unit tests prove no dereference on rejected inputs; helper
      applied consistently to all four counted-array consumers.
      Verified by `ffi_array_validates_pointer_count_and_layout_without_dereference` and all four
      consumer tests.
- [x] `RSSetViewports` / `RSSetScissorRects`: zero-count no-op ignores pointer; positive null,
      misaligned, and >16 counts are whole-call no-ops preserving prior viewports/scissors, replay,
      and render-pass re-application; valid 1..=16 mapped host payloads unchanged.
      Verified by the symmetric synthetic viewport/scissor tests including the 16-entry boundary.
- [x] `ResourceBarrier`: zero-count no-op ignores pointer; null/misaligned positive pointers and
      overflow-layout counts reject before translation; no guest-count-sized preallocation; valid
      ordered translation, empty-batch early return, pass-ending, host call, and error recording
      unchanged; invalid calls preserve active pass state and host log.
      Verified by the synthetic barrier test and helper layout-overflow unit test.
- [x] `IASetVertexBuffers`: zero views no-op ignores pointer; null/misaligned positive pointers,
      `start_slot + num_views` overflow, end above the public 32-slot bound, and layout overflow
      are whole-call no-ops before typed reads; unresolved view remains all-or-nothing; valid
      retain/push, host call, replay, and error path unchanged. D3D12-valid-shaped calls above a
      smaller host `features().max_vertex_buffers` still reach the host and record its existing
      `OutOfRange` error (observed by `Close`) rather than becoming silent local no-ops.
      Verified by the synthetic vertex-buffer test (public 32-slot boundary, default smaller host
      cap, above-host-cap host error forwarding, and unchanged state preservation) and helper unit
      test.
- [x] `ClearRenderTargetView`: null color returns before handle resolve/lock/pass end/host; valid
      RTV handle validation precedes `read_unaligned` color read; misaligned readable color applies
      exact values; stale/wrong-type handle and null color preserve active pass and host log; valid
      clear still ends pass and clears expected view/color.
      Verified by the synthetic clear state/color test.
- [x] Test-host logs: new forwarding overrides log root descriptors/viewports/scissors/vertex
      buffers/barriers/RT clear colors/pass ends without changing existing logs or MockHost
      validation; focused synthetic tests cover null/misaligned/count overflow/state preservation/
      replay/valid regressions; existing vtable, mock-bridge, descriptor-heap, and bench behavior
      tests pass unchanged.
      Verified by the extended `RecordingHost` and unchanged workspace test suites.
- [x] Full local gate and privacy scans pass under documented locks; release smoke
      `--device 0 --validation` reports zero validation errors; no machine paths/title data/raw
      logs/live addresses/session IDs/pinned test counts enter tracked files or PR; out-of-scope
      items remain documented only.
      Verified locally under the documented workstation locks; see the addendum below.
- [x] Author's post-implementation addendum added with privacy-safe verified results and no claim of
      live boundary advancement.

## 9. Synthetic test matrix (synthetic values only; no title data)

1. **FFI helper unit tests (`cmdlist.rs` `#[cfg(test)]`):** aligned non-null pointer with count in
   `1..=max` yields slice of requested length and readable synthetic values; count `0` with
   non-null aligned pointer returns `None`; null pointer with positive count returns `None`;
   misaligned pointer at byte offset 1 in a guard buffer returns `None` without dereference;
   count `max + 1` and `u32::MAX` with a small valid-pointer buffer return `None` before read;
   `checked_ffi_slice_len::<D3D12_RESOURCE_BARRIER>(usize::MAX)` and a count whose bytes exceed
   `isize::MAX` return `None`, while a representative normal count returns `Some`.
2. **Root descriptor invalid inputs and state preservation:** synthetic root signature with
   `Constants`, `Table`, `Cbv`, `Srv`, and `Uav` parameters. Valid graphics CBV/SRV/UAV calls on
   their matching slots (including one registered-buffer VA to verify remaining-size mapping and one
   unregistered synthetic VA to verify the preserved fallback size) reach the host with unchanged
   `RootDescriptor { parameter, address, size }` payloads. Calling any setter on a missing index
   (`99`, `u32::MAX`), before a root signature is set, on `Constants`/`Table`, or on a different
   CBV/SRV/UAV slot is a no-op: no host call, no panic, no state overwrite; a valid prior binding
   for the same parameter survives a later wrong-setter call and replay. Compute phase is
   independent: valid compute calls record/replay only on compute segments; invalid graphics calls
   made while Compute is active do not corrupt retained graphics state (observed after switching
   back via draw), and invalid compute calls while Graphics is active do not leave hidden compute
   entries (observed after switching to compute via dispatch). `Close` remains `S_OK` when no host
   error was recorded.
3. **`RSSetViewports` invalid arrays, replay, and pass re-application:** valid count-1 viewport with
   distinct coordinates/depth maps to exact host `Viewport` payload and is replayed/applied as
   before. Invalid calls on an active Graphics segment: null pointer counts 1/2/`u32::MAX`,
   misaligned non-null pointer at byte offset 1 with counts 1/2 containing valid-looking viewport
   bytes, count 17 with a 17-element synthetic array, and `u32::MAX` with a single-element aligned
   buffer; each produces no host call, no panic, no mutation. Zero count with null and non-null
   pointers is a no-op and does not clear stored viewports. After switching to Compute, issue
   invalid viewports and return to Graphics via draw plus a bound-RTV draw that opens a render
   pass; assert host viewport calls observed on segment replay and pass re-application still equal
   only the prior valid viewport (proving `rec.viewports` was never replaced by invalid calls).
4. **`RSSetScissorRects` invalid arrays, replay, and pass re-application:** symmetric coverage for
   count-1 valid scissor field mapping, null/misaligned/over-16/`u32::MAX` sentinel rejection with
   no host call/panic, zero-count no-op ignoring pointer, and state preservation across Compute ->
   Graphics replay and render-pass re-application (host scissor calls remain only the prior valid
   mapping).
5. **`ResourceBarrier` invalid pointers and pass/state preservation:** create a synthetic buffer/
   texture resource handle; valid transition barrier batch (`NumBarriers = 1` and a multi-element
   array) translates and reaches the host in order, and with a render pass open ends that pass as
   today. Invalid calls: null pointer with counts 1/2/`u32::MAX`, misaligned non-null pointer at
   byte offset 1 containing a valid transition barrier (count 1 and `u32::MAX`, proving alignment
   rejection without dereference), and zero count with null/misaligned pointer (ignored no-op).
   Assert no host barrier call, no render-pass end count increase, no host error/state mutation,
   and the active render pass stays open so the next draw does not begin a new pass; add a
   regression check that a valid barrier with equal before/after states still returns early before
   pass end/host call as before.
6. **`IASetVertexBuffers` invalid pointers/counts, state preservation, and host-cap error
   forwarding:** create a synthetic vertex-capable buffer resource and valid view; valid slot-0
   call maps to exact `VertexBufferView` payload and host call; repeating a valid baselines state.
   Derive the smaller synthetic `host_cap = host.features().max_vertex_buffers` (the default test
   host reports a cap below the public 32-slot bound) and use the public 32-slot bound for local
   validity. D3D12-invalid local calls: null pointer counts 1/2/`u32::MAX`; misaligned non-null
   pointer at byte offset 1 containing valid view bytes (counts 1 and 2); aligned pointer with
   `num_views = u32::MAX`; `start_slot = u32::MAX, num_views = 1` checked-add overflow;
   `start_slot = 32, num_views = 1`; `start_slot = 31, num_views = 2`; and `start_slot = 0,
   num_views = 33` exceeding the public bound. Each returns with no host call, no panic, no
   mutation of prior slot-0 binding. Zero views with null and non-null pointers is a no-op. A
   two-element array whose second view has an unregistered synthetic GPU VA remains an
   all-or-nothing no-op before lock/host. Switch Graphics -> Compute -> Graphics and assert replay
   contains only the prior valid vertex-buffer entry/payload (invalid calls made while Compute
   active did not add or overwrite entries), and invalid calls made while Graphics active before
   replay likewise do not alter replayed state. Separately verify a valid replacement at the same
   slot replaces the retained entry, and host content validation (zero stride) still reaches the
   host and records its error. Finally, on a clean list, issue D3D12-valid-shaped calls above the
   smaller host cap but within the public 32-slot bound (`start_slot = 31, num_views = 1`,
   `start_slot = host_cap, num_views = 1`, and `start_slot = 0, num_views = host_cap + 1`): each
   resolves and reaches `host.set_vertex_buffers` with the mapped payload, records the host's
   existing `OutOfRange` error, and makes `Close` fail as before #170.
7. **`ClearRenderTargetView` color and state validation:** with a valid RTV slot/view, a valid clear
   with distinct synthetic float components applies the exact `[f32; 4]` to the host clear log and
   (when a draw opened a pass) ends the pass; null `color_rgba` with valid RTV and with an open
   pass is a whole-call no-op (no host clear, no pass end, next draw reuses existing pass); a
   misaligned non-null color pointer at byte offset 1 in a guard buffer holding four readable
   floats clears with the exact values without panic/UB; an invalid/stale/wrong-heap RTV handle
   (with valid or misaligned color pointer) is a whole-call no-op preserving prior pass and host
   log; a later valid clear still works. Optionally verify a host-rejected valid-shaped clear
   continues to record its host error as before rather than being pre-empted by FFI validation.
8. **Regression/state contracts:** existing `descriptor_heap_tests` (root constants/tables,
   descriptor heaps, OMSetRenderTargets, resource/view lifecycle, trace tests),
   `cmdlist_vtable_tests` (null-`this` calls including zero-count/null pointer calls at
   `cmdlist_vtable_tests.rs:807-813`, vtbl field layout), `mock_bridge_tests` (valid compute root
   SRV/UAV, barriers, viewports/scissors, vertex buffers, clear color), `cmdlist_ext_slots_tests`,
   and workspace-app build paths remain green; no valid caller is rejected by exact root-kind
   matching, public slot bounds, host-cap error forwarding, or scalar color handling.
9. **Formatting/doc/privacy fixtures:** new private helpers/constants have doc comments; no
   machine-specific test paths/raw logs/live addresses/title names are introduced; privacy scan
   self-test and repository scan pass with 0 hits.

## 10. Verification gate and machine lock protocol (Windows PowerShell 5.1)

The 0-CPU Planner does not run builds, tests, probes, or locks. The Author runs the full local gate
under the workstation lock protocol in `AGENTS.md`:

- Acquire `cpu-heavy.lock` atomically (exclusive creation or `mkdir`) before any local `cargo fmt`,
  `cargo build`, `cargo check`, `cargo test`, or `cargo doc` invocation and release it in a
  `finally` block.
- Acquire `heavy.lock` atomically before the GPU smoke validation run and release it in a
  `finally` block; run only one GPU process at a time.
- Use the MSVC Rust toolchain only; reuse the shared Nyxia Cargo target cache (`CARGO_TARGET_DIR`)
  rather than letting the worktree create a separate multi-gigabyte `target/`; add the MSVC and
  Vulkan SDK `bin` directories to `PATH` if needed. On Windows, set
  `VK_LOADER_LAYERS_DISABLE=~implicit~` during validation if implicit Vulkan layers interfere with
  `VK_LAYER_KHRONOS_validation`.
- PowerShell 5.1 has no `&&`/`||`: execute one command per line, check `$LASTEXITCODE`, and fail
  inside a `try { ... } finally { release lock }` block rather than chaining commands.

Commands (under `cpu-heavy.lock`; smoke additionally under `heavy.lock`):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps --locked
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
cargo build --release -p nyxia-app --locked
# Under heavy.lock (and cpu-heavy.lock because cargo is invoked), with
# VK_LOADER_LAYERS_DISABLE=~implicit~ set for the validation run:
cargo run --release -p nyxia-app --locked -- --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected results: every command exits 0; release smoke with `--device 0 --validation` reports
`validation_errors=0`; privacy self-test passes and repository scan reports `RESULT PASS` / `0
hit(s)`. Because `privacy_scan.py` scans tracked files, ensure this plan and all new/modified files
are staged/tracked before the final scan (or otherwise scanned) so new content is covered. Record
live test counts only in PR descriptions/release notes, never in `AGENTS.md`, `README.md`, or this
plan. No live title probe or scratch instrumentation is required for this hardening slice. No
claimed live boundary advancement is made.

### Privacy-safe PR evidence lines

- `Closes #166`
- `Demo:` N/A for live boundary (hardening only; synthetic invalid-input tests and release smoke
  `--device 0 --validation` validation; no live boundary advancement claimed)
- `Visual:` N/A (no rendering/GUI changes; release smoke validation still run)
- `Reuses:` existing Gantry `HostGpu` root/viewport/scissor/barrier/vertex-buffer/clear APIs,
  existing Nyxia root-parameter metadata and descriptor registries, and the synthetic D3D12 test
  harness
- `Removes:` unvalidated `record_root_descriptor` parameter insertion/host call for missing or
  wrong-kind root parameters, unaligned/unbounded typed-slice construction in the four remaining
  command-list pointer-array consumers, and direct possibly-misaligned `*color_rgba` dereference in
  `ClearRenderTargetView`

No title/studio/archive names, raw logs, live addresses, machine paths, or session IDs appear in
the plan, code, tests, commit message, or PR body.

## 11. Stop/escalation branch

The Author must stop and escalate to the orchestrator (without silently weakening validation or
expanding scope) if any of the following occurs:

- Any existing valid caller or test turns out to rely on accepting a mismatched root descriptor
  setter kind, missing parameter, or wrong-parameter insertion; do not drop exact-kind validation
  without an explicit scope decision.
- A legitimate caller relies on `IASetVertexBuffers` slot ends above the public 32-slot D3D12
  bound and expects a host error rather than a local no-op, or a host reports a
  `max_vertex_buffers` value that conflicts with the public 32-slot D3D12 contract (above-host-cap
  but public-valid-shaped calls are forwarded to the host error path per section 3.5).
- A request arrives to impose a hard `ResourceBarrier` per-call count ceiling beyond slice-layout
  validation and null/alignment checks: no public D3D12 maximum is documented, so choosing a
  cap is a policy decision outside this plan's public-anchor scope.
- The fix appears to require changing lock order, adding a new dependency or Gantry edit, touching
  issue #164 files/worktree or unrelated lifecycle behavior, or changing host/content validation
  contracts, rather than staying inside the private validation paths described above.
- Privacy scan or review finds any machine path, title name/data, raw log, live address, session
  ID, or pinned test count in tracked content, or any change would claim live boundary advancement.

## 12. Post-implementation addendum (Author, privacy-safe)

Resolved findings:

- `record_root_descriptor` now receives the exact `RootDescriptorKind` (`Cbv`, `Srv`, `Uav`) from
  all six public setter wrappers and validates it against the active phase root parameter metadata
  under the recording lock before any `phase.descriptors` insertion or host call. Missing,
  out-of-range, `Constants`/`Table`/heap-root, and cross-kind calls are whole-call no-ops that
  preserve prior recorded state and replay; valid calls keep the existing registered-buffer
  remaining-size or fallback-256 mapping and unchanged `RootDescriptor` payload/replay semantics.
- Added private shared FFI validation (`checked_ffi_slice_len`, `ffi_array`) and public-bound
  constants (`MAX_VIEWPORTS_PER_PIPELINE = 16`, `MAX_VERTEX_BUFFER_SLOTS = 32`). Counted arrays now
  validate count bounds, non-null, natural alignment, checked `count * size_of::<T>()` overflow, and
  `isize::MAX` before any `from_raw_parts` or read; zero counts remain pointer-ignoring no-ops.
- `RSSetViewports` and `RSSetScissorRects` reject null/misaligned/over-16/oversized arrays before
  reads, lock, mutation, or host calls while preserving valid mapping, replay, and render-pass
  re-application.
- `ResourceBarrier` rejects null/misaligned positive pointers and layout overflow without inventing
  a public count cap, and no longer pre-sizes its translation vector from the guest count; ordered
  translation, skipped/empty batches, pass ending, host calls, and error recording are unchanged.
- `IASetVertexBuffers` rejects null/misaligned pointers, `start_slot + num_views` overflow, slot ends
  above the public 32-slot bound, and layout overflow before reads, plus preserves zero-view no-op,
  all-or-nothing resolution, valid retain/push/host/replay, and host error paths. Review follow-up:
  local validity uses only the public 32-slot bound, so D3D12-valid-shaped calls above a smaller
  host `features().max_vertex_buffers` still reach the host and record its existing `OutOfRange`
  error (observed by `Close`) instead of becoming silent local no-ops; the synthetic test covers
  both above-host-cap forwarding and public-bound rejection.
- `ClearRenderTargetView` rejects null color before handle resolution, validates the RTV
  handle/type/slot before reading the fixed scalar color once with `read_unaligned`, and preserves
  active render passes and host logs on invalid handles while keeping valid clear behavior.
- Extended the synthetic `RecordingHost` in `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`
  with forwarding call logs for root descriptors, viewports, scissors, vertex buffers, barriers,
  render-target clear colors, and render-pass ends while preserving existing logs and assertions;
  added focused synthetic state-preservation, misaligned-sentinel, replay, and valid-regression
  tests. Added private helper unit tests in `crates/nyxia-d3d12/src/cmdlist.rs`.

Files changed:

- `crates/nyxia-d3d12/src/cmdlist.rs`
- `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs`
- `designs/m8r-commandlist-validation-plan.md`

Verification performed locally under the documented workstation locks (privacy-safe summary; live
test counts only in the PR body):

- `cargo fmt --all -- --check`, `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps
  --locked`, `cargo check --workspace --all-targets --locked`: passed.
- `cargo test --workspace --locked` with reduced runtime test threads (`RUST_TEST_THREADS=2`):
  all executed workspace tests passed with 0 failed; GPU-marked integration tests remained ignored
  as designed.
- `cargo build --release -p nyxia-app --locked`: passed.
- Release `nyxia-app.exe --smoke --device 0 --validation` (with `VK_LOADER_LAYERS_DISABLE=~implicit~`
  under `heavy.lock`, redirected output under OS temp): exit code 0 and `validation_errors=0`.
- `privacy_scan.py --self-test` passed; repository scan (after staging) reported `RESULT PASS` with
  `0 hit(s)`.

Out-of-scope observations from section 6 (root descriptor address/size policy, `Clear*View`
rect-array handling, other scalar direct-pointer sites such as `OMSetBlendFactor`/`IASetIndexBuffer`
and copy/texture-region pointers, barrier content/aliasing semantics, and the separate active
exception-dispatch work) remain documented for orchestrator follow-up and were not changed.

This slice is hardening only: it does not advance, probe, or make any claim about the live guest
boundary.
