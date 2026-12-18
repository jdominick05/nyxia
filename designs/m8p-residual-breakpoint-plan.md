# M8P Plan - Residual guest BREAKPOINT after `GetCPUDescriptorHandleForHeapStart` (issue #158)

## 1. Context and privacy-safe observed boundary

After M8O merged (`#157`, base commit `4518652`), the clean-room live scratch probe
(`--boot-probe --stage entry --timeout-ms 15000 --trace-hle --trace-d3d12 --verbose`)
on the clean `main` head observes:

- Five-argument `XMemVirtualAlloc`, placeholder splits/replacements, physical-page
  allocation/mapping, and Xbox-origin device slot 133 `CreatePlacedResourceX` succeed.
- Device slot 14 `CreateDescriptorHeap` succeeds (`S_OK`) for a large shader-visible
  `CBV_SRV_UAV` heap.
- `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` returns a non-null,
  32-byte-aligned CPU-addressable pointer handle.
- The guest immediately executes its own `BREAKPOINT` (`0x80000003`), with zero
  host/external VEH faults and zero guest `ACCESS_VIOLATION`.
- No later *traced* public D3D12 or HLE call is seen in the bounded clean trace.

What is known is therefore only a **host-side and trace-side** boundary: a descriptor
heap exists, its CPU backing is addressable, and the guest stops at a breakpoint shortly
after. The cause is not known. In particular:

- A host-side log showing that the handler computed a non-null, aligned handle does not
  itself prove that the guest received that handle in the register/result location it
  read. The reviewer note on #158 raises a concrete return-path hypothesis: the heap
  accessors are single-argument return-by-value handlers, whereas the live guest has
  already shown hidden-result-first behavior on aggregate-returning device slots
  `25/26/56/68`. That hypothesis must be classified, not assumed.
- The existing probe summary is lossy (trace caps, first-hit bits, untraced vtables and
  HLE thunks, stop of the guest thread at the breakpoint). The Phase 0 diagnostics below
  must re-capture the relevant classification explicitly rather than relying on the
  previous summary line.

Candidate causes to distinguish (no ordering claim beyond starting with the cheapest
observable classification):

1. **Return-path / argument-role mismatch on heap vtable slots 8/9/10** (`GetDesc`,
   `GetCPUDescriptorHandleForHeapStart`, `GetGPUDescriptorHandleForHeapStart`): guest
   uses hidden-result-first, host expects `this` in the first word, or vice versa; guest
   reads an unwritten/zero result buffer and fails its own invariant.
2. **An untraced or repeated public call** after handle retrieval: a repeated device slot
   (first-hit trace already spent), another descriptor-heap method, QI/AddRef/Release,
   a resource/command-list/queue/fence/allocator/root-signature/PSO/shader-cache/DXGI
   method, an Xbox extension slot, or an untraced HLE thunk (for example memory query,
   protection, heap, last-error, exception-handler registration, or loader APIs).
3. **Guest-side handle validation or backing access**: guest reads/writes the CPU
   descriptor backing, checks its address alignment/range/protection/addressability
   directly (or through HLE memory APIs such as `VirtualProtect`/`VirtualQueryEx`), and
   fails. This can be either a documented public-contract mismatch in our implementation
   or a check on behavior outside public documentation.
4. **A documented contract gap in an adjacent public method** reached on the failure or
   validation path (for example `ID3D12DeviceChild::GetDevice`, descriptor-handle
   consumers, or an HLE memory/exception API).
5. **A guest exception-dispatch expectation**: the guest may have registered a guest
   vectored exception handler or unhandled-exception filter and expects its own
   `BREAKPOINT` to be delivered there; Nyxia's HLE records guest VEH registrations but
   only dispatches them from its synthetic `RaiseException` path, not from real OS
   exceptions. This is a clean-room Win32 contract candidate only if observation shows
   such a registration.
6. **An undocumented guest-side check** that produces no observable host API interaction
   and contradicts no public documented contract.

### 1.1 Why "no later traced API" does not rule out untraced calls

The clean trace is bounded and partial in several independent ways:

- **Device public slots 0..=79** use a first-hit bitmask (`trace_device_slot`): repeated
  calls to an already-seen slot (for example a second `CreateDescriptorHeap` at slot 14,
  a repeated `GetDescriptorHandleIncrementSize` at slot 15, a repeated root/PSO/view
  call, or a repeat Xbox slot 133) emit nothing. Some slots have per-call formatters,
  but not all, and Xbox discovery slots 80..=143 are first-hit only.
- **`ID3D12DescriptorHeap`** traces `GetDesc`/CPU/GPU accessors with per-method caps, but
  `GetDevice`, `GetPrivateData`, `SetPrivateData*`, `SetName`, and `AddRef`/`Release` are
  untraced; `QueryInterface` skips successful `IUnknown` queries.
- **Other live COM vtables are largely untraced or first-hit-only**: `ID3D12Resource`
  (`Map`, `Unmap`, `GetDesc`, `GetGPUVirtualAddress`, `GetHeapProperties`,
  `WriteToSubresource`, `ReadFromSubresource`), `ID3D12GraphicsCommandList` public
  slots `0..=59` and discovery tail `60..=139`, `ID3D12CommandQueue` public slots
  `0..=18` (and discovery tail `19..=50`), `ID3D12Fence`, `ID3D12CommandAllocator`,
  `ID3D12RootSignature` and deserializers, `ID3D12PipelineState`,
  `ID3D12ShaderCacheSession`, `ID3D12Heap`, `ID3DBlob`, DXGI adapter/factory/swapchain
  methods, and DirectStorage/XAudio2/GameInput COM objects.
- **HLE trace is opt-in per thunk**: many memory/error/exception/loader APIs emit no HLE
  line (for example `VirtualProtect`, `VirtualQueryEx`, `GetLastError`/`SetLastError`,
  `GetProcessHeap`, `HeapFree`/`HeapReAlloc`/`HeapSize`, `IsDebuggerPresent`,
  `FlushInstructionCache`, `RemoveVectoredExceptionHandler`,
  `RtlCaptureStackBackTrace`, `RtlPcToFileHeader`, and numerous loader/thread/HLE
  exports). Several traced thunks are capped (high-frequency, XMem, exception, sync
  waits), and the HLE ring retains only the last 256 entries.
- **Public export thunks** that are untraced include `D3D12GetDebugInterface` (currently
  returns `E_NOINTERFACE` without a trace) and various DirectX/DXGI/DirectStorage/GDK
  exports, plus guest callbacks submitted through XTaskQueue/XAsync, threadpool work,
  DirectStorage status callbacks, and module/TLS teardown paths. "No later traced call"
  does not exclude a call into one of these, nor a host-to-guest callback path.
- **The stop itself truncates observation**: when the guest thread raises an unhandled
  breakpoint, later calls cannot exist, and a diagnostic output written only after the
  worker returns may lose events if the process stops at the exception. The VEH snapshot
  must therefore capture pre-registered diagnostics at exception time.

This slice is diagnostic-first. It adds no title-specific behavior, no guessed handle
bits, no driver-descriptor byte layout, and no undocumented console semantics.

## 2. Clean-room sources and public contract anchors

Only public Microsoft documentation/specifications, public Windows SDK headers, public
MIT Gantry crates at the pinned revision, and this repository are used:

- Microsoft Learn / Windows SDK headers:
  - `D3D12_CPU_DESCRIPTOR_HANDLE` (`ptr` is the address of the descriptor for API use;
    handles are opaque and applications must not dereference or analyze bits),
    `D3D12_GPU_DESCRIPTOR_HANDLE`, Descriptor Heaps Overview/Creating/Copying descriptors,
    `D3D12_DESCRIPTOR_HEAP_DESC`, `D3D12_DESCRIPTOR_HEAP_TYPE`, `D3D12_DESCRIPTOR_HEAP_FLAGS`.
  - `ID3D12DescriptorHeap` (`GetDesc`, `GetCPUDescriptorHandleForHeapStart`,
    `GetGPUDescriptorHandleForHeapStart`), `ID3D12DeviceChild::GetDevice`,
    `ID3D12Object` private-data/name methods, `IUnknown`.
  - `ID3D12Device::CreateDescriptorHeap` (including null-`ppvHeap` capability probe),
    `GetDescriptorHandleIncrementSize`, view-creation and
    `CopyDescriptors`/`CopyDescriptorsSimple` contracts, command-list descriptor-heap
    and CPU/GPU handle consumers.
  - `ID3D12Resource`, `ID3D12GraphicsCommandList`, `ID3D12CommandQueue`,
    `ID3D12Fence`, `ID3D12CommandAllocator`, `ID3D12RootSignature`,
    `ID3D12PipelineState`, `ID3D12ShaderCacheSession`, DXGI COM interfaces, and public
    `d3d12.h` vtable ordering used by this repository.
  - Win32 x64 calling convention and aggregate-return rules (public MSVC/Windows x64 ABI
    documentation): 1/2/4/8-byte aggregates in `RAX`; larger aggregates through a
    caller-provided hidden result pointer passed before `this`. The guest has shown
    hidden-result-first behavior for the larger aggregate-returning device slots; the
    actual guest convention for the 8-byte handle returns (`GetCPU...`/`GetGPU...`) and
    16-byte `GetDesc` must be classified empirically, not assumed.
  - Win32 memory and exception APIs: `VirtualQuery`, `VirtualQueryEx`,
    `VirtualProtect`, `MEMORY_BASIC_INFORMATION` (`BaseAddress`, `AllocationBase`,
    `RegionSize`, `State`, `Protect`, `Type`), `GetLastError`/`SetLastError`,
    `AddVectoredExceptionHandler`/`RemoveVectoredExceptionHandler`, `RaiseException`,
    `SetUnhandledExceptionFilter`, `DebugBreak`, `EXCEPTION_POINTERS`,
    `EXCEPTION_RECORD`, `CONTEXT` (x64 register/stack layout), `EXCEPTION_BREAKPOINT`.
- Public Microsoft DirectX-Specs (resource binding/copy signatures where relevant).
- Public MIT Gantry crate interfaces (`HostGpu`, descriptor heap/descriptor/copy types,
  errors) at the workspace-pinned revision.
- Nyxia source: `crates/nyxia-d3d12/src/{heap,device,device_registry,device_stubs,com,resource,cmdlist,queue,fence,allocator,root_sig,pipeline,shader_cache,dxgi,blob,exports,trace,types}.rs`,
  `crates/nyxia-hle/src/{kernel,win32_extra,gamecore,gdk,dstorage,modules,tls_bridge,seh,trace}.rs`,
  `crates/nyxia-app/src/{boot_cli,boot_summary}.rs`, and existing synthetic tests.

No disassembly, code-byte inspection, title data, external emulators, private runtimes,
or private layouts are used. The local title image may only be passed to the existing
scratch probe CLI by the Author; all committed evidence is privacy-safe.

## 3. Diagnostic strategy (Phase 0, bounded, scratch-only)

### 3.1 Instrumentation principles and gating

All Phase 0 instrumentation is temporary and scratch-only. It is applied behind the
existing trace gates (`NYXIA_TRACE_D3D12`/`--trace-d3d12`, `--trace-hle`, or a
scratch-only environment flag checked once) and follows these rules:

- Disabled path does no formatting, allocation, lock taking, or atomics.
- Enabled path uses fixed per-family/per-method atomic caps and sticky first-hit bits,
  so no input can produce unbounded output.
- Logging observes only scalar argument words, pointer presence/null/alignment, live
  registry membership by pointer-value comparison, and `VirtualQuery` category queries.
  It never dereferences an opaque guest pointer that has not already been validated by
  the handler, never reads guest instruction bytes, never disassembles, and never prints
  title data, module names, or raw logs into tracked files.
- Instrumentation never changes return values, output writes, host calls, allocation
  order, error codes, locking order, or guest-visible behavior. The only exception is a
  branch fix that is first proven by observation and then implemented with tests (Section
  4), not a speculative behavior toggle.
- All scratch edits are removed and verified by `git diff` before the final commit.

### 3.2 D3D12/DXGI COM vtable coverage and scratch instrumentation

Add a compact, bounded entry trace (method family + slot + numeric `this` role +
argument-presence/handle-resolution summary + result category where applicable) across
the live vtables likely reachable in the window. Use a bitmask/sticky first hit per
object family plus a capped per-call ring (for example 64 lines per family and a small
global ring) so repeated calls to already-seen slots remain visible. Where an object's
handler currently dereferences `this` without a registry check, the logger must compare
the pointer value against known live object values (recorded at creation) rather than
dereferencing it.

| Object / vtable | Existing trace coverage | Scratch Phase 0 instrumentation |
|---|---|---|
| `ID3D12Device` public slots `0..=79` | First-hit per slot; dedicated per-call formatters for slots 14, 48, 73, 78, 79, Xbox slots; most slots log only entry once | Per-call capped trace for all public slots, especially repeated slot 14/15 and view/copy/handle slots `16..=24`, 78/79, 133; record scalar args/handle resolution/result category. |
| `ID3D12Device` discovery slots `80..=143` | First-hit only; slot 133 has dedicated trace; other stubs return `E_NOTIMPL` | Sticky first hit plus capped repeat count; log first few raw scalar argument words only (no deref). |
| `ID3D12DescriptorHeap` slots 8/9/10 | `GetDesc`/CPU/GPU capped per method | **Raw-word argument-role probe** (Section 3.2.1) for slots 8/9/10; record returned/result-buffer value categories and compare against CPU backing base. |
| `ID3D12DescriptorHeap` other methods + `IUnknown` | `QueryInterface` logs except successful `IUnknown`; `GetDevice`/private-data/`AddRef`/`Release` untraced | Trace `GetDevice` result category, private-data/presence, `AddRef`/`Release` sticky first + capped counts; record if guest VEH/refcount activity surrounds the breakpoint. |
| `ID3D12Resource` | Untraced (only `QueryInterface`) | Sticky/capped entry for `Map`, `Unmap`, `GetDesc`, `GetGPUVirtualAddress`, `GetHeapProperties`, `WriteToSubresource`, `ReadFromSubresource`, `GetDevice`, private data; copy scalar args/handle values only. |
| `ID3D12GraphicsCommandList` public `0..=59` + discovery `60..=139` | Discovery slots first-hit; slots 131/132 observed handlers have trace; public methods untraced | Sticky/capped per method; for descriptor handle args log resolution category (live slot/foreign/misaligned); record non-void results. |
| `ID3D12CommandQueue` public `0..=18` + discovery `19..=50` | Discovery slots first-hit (`trace_ext_slot`); public methods untraced | Sticky/capped per method; log queue `ExecuteCommandLists` count/pointer presence, `Signal`/`Wait` fence/value summary, `GetDesc`. |
| `ID3D12Fence`, `ID3D12CommandAllocator`, `ID3D12RootSignature` and deserializers, `ID3D12PipelineState`, `ID3D12ShaderCacheSession`, `ID3D12Heap`, `ID3DBlob` | Mostly untraced (shader cache slot 11 has dual-convention handler) | Sticky/capped per method; scalar/presence/result categories only. |
| DXGI adapter/factory/swapchain and DirectStorage/XAudio2/GameInput COM objects | Creation/present/DStorage calls partially traced under HLE trace | Sticky/capped per untraced method; mark guest callback invocations (status/event/task queues) separately from API entries. |
| Public export thunks (`D3D12GetDebugInterface`, `D3D12Serialize*`, factory creation, `DStorageGetFactory`, etc.) | Some gated trace, `D3D12GetDebugInterface` untraced | Sticky/capped entry + result category for every exported thunk reached after the descriptor heap is created, or at least all untraced ones. |

#### 3.2.1 Heap accessor argument-role classification (raw-word probe)

Temporary scratch vtable entries for slots 8 (`GetDesc`), 9
(`GetCPUDescriptorHandleForHeapStart`), and 10
(`GetGPUDescriptorHandleForHeapStart`) capture raw Win64 argument words before the
existing behavior is invoked:

- Classify `arg1` and `arg2` by pointer-value membership in the live descriptor-heap
  registry (same pointer-only checks as `resolve_heap_object`; never dereference an
  unregistered word): `live_heap`, `null`, `non_heap_aligned`, `non_heap_unaligned`, and
  whether a non-heap word is (by `VirtualQuery` only) committed/readable/writable and
  large enough for the relevant result struct.
- For slots 9/10 (8-byte result), log whether the current handler's `this` word was the
  live heap, which word the guest likely expects as result, whether the returned
  handle is null or non-null/aligned, and whether the result equals the heap CPU base.
  Preserve existing behavior: invoke the existing handler path with the same word it
  already treats as `this`; do not redirect writes to a guest result buffer in the probe.
- For slot 8 (16-byte aggregate), log the same role categories plus whether the
  handler's produced descriptor was nonzero/valid; preserve the existing hidden-return
  convention. The probe must not write through an unvalidated pointer.
- At the guest breakpoint, classify whether any GPR or scanned stack word equals the
  CPU base, equals a heap object pointer, equals the device pointer, or matches an
  interior slot/range category. This distinguishes "guest received the handle and still
  broke" from "guest never held the handle value".

### 3.3 HLE call coverage and scratch instrumentation

Add bounded trace entries (or sticky counters plus a small capped ring) to untraced or
partially traced thunks plausible immediately after heap setup. Where a thunk already
calls `record_hle_call`, verify it appears in the raw temp log before adding anything.

- **Memory / addressability probes:** `VirtualProtect` (record addr/size/newProtect/old
  result and whether addr lies in a live descriptor backing range; record error), and
  `VirtualQueryEx` (record queried address category, returned state/protect/type/region
  category; remember it currently fabricates a page result for any address). Also trace
  `VirtualQuery` export resolution if present, and `XMemVirtualQuery` (already traced;
  verify it was not called after the handle).
- **Error state:** `GetLastError`/`SetLastError` reads/writes are untraced; add sticky
  counters and record the last error code before/after the handle window without
  spamming every call. Do not read Rust thread-local state from the VEH handler; if
  needed, mirror the last error into a lock-free scratch atomic from `SetLastError` /
  failing thunks.
- **Heap / debug / instruction-cache probes:** `GetProcessHeap`, `HeapFree`,
  `HeapReAlloc`, `HeapSize`, `HeapDestroy`, `IsDebuggerPresent` (currently returns 0),
  `FlushInstructionCache`, `DebugBreak` (currently a no-op HLE thunk), and
  `RtlCaptureStackBackTrace`/`RtlPcToFileHeader`.
- **Exception registration / dispatch:** `AddVectoredExceptionHandler` (already emits a
  trace when called with a nonzero handler; verify early raw trace) and
  `RemoveVectoredExceptionHandler`, `SetUnhandledExceptionFilter` (stored in
  `KernelContext::unhandled_exception_filter` and traced via `record_hle_call` under
  the HLE trace gate; a separate scratch snapshot captured presence for the VEH
  report), and `RaiseException`/`RaiseFailFastException` (already capped traced).
  Snapshot the number/presence of stored guest VEH handlers and whether an unhandled
  exception filter is set, so the VEH output can state whether the guest expected its
  breakpoint to be delivered to its own handler.
- **Loader / resolver / runtime callbacks:** `GetProcAddress`, `GetModuleHandle*`,
  `LoadLibrary*`, `FreeLibrary`, `GetCurrentThreadId`, `TlsGetValue`/`TlsSetValue`,
  threadpool/task-queue callback dispatch, DirectStorage status/error callbacks,
  `D3D12GetDebugInterface`/export thunks, and XGameRuntime initialization/async
  completions. Mark callbacks separately from top-level API entries.
- **Generic export-entry fallback (scratch only, only if targeted tracing is silent):**
  temporarily record the most recent HLE export entry via a bounded per-export index
  mechanism in the export/trampoline path (preserving all argument registers, flags,
  stack alignment, and return values; no logging inside the stub; only a lock-free
  atomic store of an export index). This is higher risk than per-thunk instrumentation;
  use only if the targeted table above leaves the breakpoint unexplained, keep it
  bounded and disabled by default, and revert it before any commit. Never let a
  trampoline fault or alter `gs:[0x58]`/return state.

### 3.4 CPU descriptor backing observation

Observe whether the guest touches the returned backing storage without trusting or
dereferencing guest pointers:

1. **Host-side snapshot/diff (primary, non-invasive):** at `GetCPUDescriptorHandleForHeapStart`
   record the live heap backing base, slot count, byte length, and that host code never
   writes the storage (initial state is all bytes zero). At the guest breakpoint (and
   from the probe process if the worker survives), classify the storage using bounded,
   `VirtualQuery`-validated sampling: first slot, last slot, and up to a fixed stride
   sample of slots. Report only categories: `unchanged_zero`, `modified_nonzero` with
   changed-byte count bucket and slot offset bucket; never write descriptor/guest bytes
   into the repo or PR. Since host code never writes backing bytes, any nonzero byte is
   evidence of guest-side modification (or instrumentation corruption, which must be
   ruled out).
2. **`VirtualQuery` category of the handle value:** for the returned CPU handle and its
   backing base, record only Win32 categories (committed/reserved/free, readable,
   writable, guarded/no-access, private/image/mapped, region covers full heap vs one
   page). Also classify whether a `VirtualProtect` call on the handle/backing returned
   success or `ERROR_INVALID_ADDRESS` under HLE.
3. **Optional second-stage page protection/write-watch (fallback/confirmation only):**
   if snapshot/diff and HLE call traces cannot distinguish a read-only probe from no
   access, and the Author needs direct evidence of guest access, use a scratch-only
   isolated page-aligned backing allocation (never guard a page shared with allocator
   metadata or other host objects), apply `PAGE_GUARD`/read-only protection only through
   a scratch hook, and handle the resulting exception in the scratch VEH by recording
   the access kind (`read`/`write`/execute category), RIP category (guest module/host),
   and immediately restoring original protection. Re-arm at most once or use bounded
   sampled slots; disable on any secondary fault, host destabilization, or behavior
   change. If OS page protection is too invasive (guard-page side effects, shared-page
   constraints, debugger/OS interactions, guest `VirtualProtect` interference), drop it
   and rely on snapshot/diff plus HLE traces as the fallback; never ship this hook.

### 3.5 VEH snapshot enhancement (Phase 0, temporary or reusable if justified)

The existing Windows x64 diagnostic VEH in `boot_cli.rs` already logs guest/host fault
counters, RIP module base/RVA, GPRs, TLS atomics, and a 32-qword stack scan restricted
to module addrs. Enhance it scratch-only with privacy-safe observable context, using
stack buffers and lock-free static atomics only (no allocation, no panics, no unwinding,
no mutexes, no guest-pointer dereferences, no code-byte reads):

- **Pre-registration:** D3D12/HLE scratch trace/handlers publish lock-free values:
  last D3D12 event token (family/method/slot/result category + monotonic sequence),
  last HLE event token, CPU handle base/size/slot count, live heap COM object pointer,
  device pointer, handle-return thread token, and counts of trace events seen after the
  CPU handle was returned. Clear the range on heap drop so a destroyed backing is never
  read.
- **Register classification:** for each GPR, map by value only to categories: null,
  exact CPU handle base, interior aligned slot offset (slot bucket), unaligned interior,
  heap COM pointer, device pointer, guest module + RVA, host image + RVA, stack, other
  readable/execute category. Print categories (and raw values only in the scratch log
  under the OS temp directory, never in committed text).
- **Stack/return context:** extend the bounded stack scan (for example 64 qwords, every
  read pre-validated by `VirtualQuery` as committed/readable/non-guard) to print only
  qwords classified as guest-module code pointers (base/RVA), CPU-handle/backing
  matches, heap/device matches, or host-image pointers; keep raw stack values out of
  committed evidence.
- **TLS / thread state:** existing host TLS slot 0, guest TLS index and block plus
  `thread_id`/same-thread-as-handle-return category; do not dump TLS contents.
- **Exception state:** exception code/name, `ExceptionAddress` category (already),
  exception flags/information categories, whether the guest VEH handler table is
  non-empty or an unhandled filter is installed, and whether the breakpoint is the
  first guest breakpoint in the run.
- **Backing state:** bounded snapshot/diff summary from Section 3.4 and protection
  category; whether `VirtualProtect` ever succeeded/failed on the backing range; the
  last D3D12/HLE event token category.
- **Behavior preservation:** continue return `EXCEPTION_CONTINUE_SEARCH` unchanged,
  never modify the guest `CONTEXT` or registers, never emit code bytes or disassembly,
  keep the existing caps on host-fault log lines, and keep the enhancement
  Windows-x86_64-gated with zero change to normal/Linux behavior. If kept as a reusable
  permanent improvement, it must be reduced to pure tested category helpers and
  privacy-safe summary fields; otherwise revert the scratch edits before commit.

### 3.6 Decision table

Phase 0 must map every observation to a bounded action:

| Observation | Interpretation | Next action |
|---|---|---|
| Heap slot 9/10 probe shows `arg1` is the live heap (and `GetDesc`/CPU call trace shows valid desc/handle), and breakpoint GPR/stack contains the returned CPU base or handle | Guest received the handle via the ordinary this-first/RAX path; return-path hypothesis ruled out | Proceed to backing/addressability, HLE trace, and untraced-API rows below. |
| Heap slot 9/10 probe shows `arg2` is the live heap and `arg1` is a non-heap aligned writable result buffer; breakpoint guest state does **not** contain the CPU base (or contains zero/unwritten buffer) | Guest uses hidden-result-first for the accessor return; current `this`-first handler returns zero/did not fill the guest result buffer | Branch A (Section 4.1): implement dual-convention handlers for heap slots 8/9/10 with synthetic tests, validate with probe; do not change handle encoding or guess bits. |
| Both `arg1` and `arg2` are live heaps, or result buffer is null/misaligned | Ambiguous/refused ABI call | Refuse result write safely; record category; continue classification rather than writing through an untrusted/aliased pointer. |
| An untraced/repeated D3D12 or DXGI method appears before the breakpoint | Missing or repeated public method/return value is the next boundary | Identify the public contract from docs/SDK; if the observed call is part of the documented descriptor-heap or immediately required path, implement minimal documented behavior with synthetic tests (Section 4.3) and rerun probe; otherwise record exact public API/slot/result category as the next slice boundary and stop this slice's implementation scope. |
| An untraced HLE thunk appears, especially `VirtualProtect`/`VirtualQueryEx`/memory/heap/error APIs, or `RemoveVectoredExceptionHandler`/`SetUnhandledExceptionFilter` | HLE contract gap or missing export/result is driving the guest decision | Inspect the exact public Win32 contract and returned values. If a documented mismatch is proven (for example `VirtualProtect` failing on a valid live CPU descriptor backing range, `VirtualQueryEx` reporting inconsistent state/protection/size, missing documented entry point, or guest VEH handler not dispatched), implement Branch B (Section 4.2) with synthetic tests; if unrelated or out of scope, record exact public API/result category and stop/follow-up. |
| Snapshot/diff shows CPU backing bytes modified by guest, or optional guard/watch shows guest read/write of backing | Guest directly accesses descriptor storage | Classify access kind and whether it is a documented addressability/protection check or a read/write of descriptor bytes. If the only issue is host memory API coherence, use Branch B; if guest requires driver-specific descriptor bytes or undocumented bit layout, record as outside public contract and take stop branch (no emulation/guessing). |
| HLE memory APIs were called on the handle range and returned plausible values; no other observable interaction; guest still breakpoints | Could be a guest-side value/protection/range check whose expectation is not publicly documented, or an unobservable in-guest condition | Check public docs for any remaining documented mismatch. If none, stop branch: unresolved undocumented guest-side check; document evidence categories and escalate for owner decision. |
| No HLE/D3D12 call, no backing modification, no protection call, guest-held value matches handle or is not present, zero faults | No observable host-side interaction | Stop branch: do not disassemble title code or guess handle bits/descriptor bytes/console semantics; record privacy-safe evidence and escalate. |
| New guest `ACCESS_VIOLATION`, host/external VEH fault, or instrumentation-only fault | Regression or unsafe instrumentation | Stop diagnosis, remove/fix the offending scratch instrumentation first, verify backing lifetime/registry/pointer validation, rerun with zero faults before drawing conclusions. Never ship with faults. |

### 3.7 Phase 0 procedure

1. Author applies only the scratch instrumentation above in the worktree; builds
   `nyxia-app` debug (compile-only under `cpu-heavy.lock`) with the shared Nyxia Cargo
   target cache.
2. Under `heavy.lock`, run the existing scratch probe with the same public flags
   (`--boot-probe --stage entry --timeout-ms 15000 --trace-hle --trace-d3d12 --verbose`),
   redirecting stdout/stderr to a fresh OS temp file with the `nyxia-` scratch prefix
   and no console window; raw logs stay in the OS temp directory only.
3. Read only privacy-safe categories from the raw log: public API/slot names, argument
   role categories, handle null/alignment/base-match categories, backing
   unchanged/modified category, HLE thunk presence/result category, VEH fault counts and
   category summary. Do not paste raw log lines into tracked files, issues, or PR text.
4. If the first run is ambiguous, adjust only the scratch probes and repeat at most a
   small bounded number of runs. Do not change public behavior to "see if it fixes it";
   implement a fix only after Phase 0 proves the specific public-contract mismatch.
5. Remove every scratch edit before the final build/gate (or retain only explicitly
   justified reusable bounded diagnostics with synthetic tests, Section 8), then rerun
   the normal probe to record the final head's privacy-safe result.

## 4. Concrete fix designs if a public contract gap is proven

### 4.1 Branch A - dual-convention heap handlers for slots 8/9/10

Only if Phase 0 confirms hidden-result-first accessor calls (`arg2` live heap, `arg1`
non-heap result buffer) or otherwise proves the return-path mismatch:

- Replace the single-argument heap accessor vtable witnesses with raw Win64
  argument-shape handlers analogous to `resolve_session_sret` (`shader_cache.rs`) and
  `resolve_sret_call` (`device_registry.rs`), using a pointer-value-only live-heap
  registry resolver. Never dereference a candidate `this` or result pointer before
  membership/alignment validation.
- **Resolution rules:**
  - `arg1` live heap and `arg2` not live heap: this-first/member convention. For 8-byte
    handle returns (`GetCPU...`/`GetGPU...`), return the handle in `RAX` and **do not
    write through `arg2`** (for an ordinary 8-byte-return caller, `RDX`/`arg2` is an
    unspecified scratch register and may be garbage/misaligned/non-writable). For the
    16-byte `GetDesc`, treat `arg2` as the result buffer only when non-null, aligned,
    and not a registered heap/device pointer; otherwise return null/refuse.
  - `arg2` live heap and `arg1` not live heap: guest hidden-result-first convention.
    Validate `arg1` non-null, aligned for the result type, and not a registered
    heap/device pointer; write the result only there and return the result pointer
    (for `GetDesc`/handles) as established by the existing sret helpers. For
    `GetDesc`, write the exact stored descriptor; for handles, write the base handle.
  - Both words are live heaps: refuse the write and return null/zero (no aliasing).
  - Neither word is a live heap / null or result invalid: return default/null safely
    without dereferencing untrusted pointers; preserve existing forged-handle behavior
    and trace category.
- Keep `GetGPUDescriptorHandleForHeapStart` null for non-shader-visible/RTV/DSV heaps
  and keep the encoded GPU token semantics unchanged unless Phase 0 shows a different
  documented gap.
- Update bounded heap trace formatters to accept convention/result categories and add
  synthetic tests covering both conventions, garbage second register in the this-first
  8-byte path (must not be written), null/misaligned result refusal, both-registered
  refusal, stale/forged `this`, descriptor round-trip, and handle alignment/identity.

### 4.2 Branch B - documented HLE memory/addressability/exception contract

Only if Phase 0 observes a corresponding public call and proves the mismatch:

- **Live descriptor backing ranges for memory APIs:** live CPU descriptor backing is a
  real host pointer outside the guest `XMemVirtualAlloc`/`VirtualAlloc` bookkeeping.
  Under current HLE, `VirtualQueryEx` fabricates a page-sized `MEM_COMMIT`/`PAGE_READWRITE`
  result for any address, while `VirtualProtect` searches only guest allocations and
  fails (`ERROR_INVALID_ADDRESS`) for a valid host-backed descriptor handle. If the guest
  relies on the documented Win32 behavior for its valid handle memory, register live
  descriptor backing ranges as guest-visible committed, readable/writable private ranges
  and make `VirtualQueryEx`/`VirtualProtect` (and any observed missing query alias)
  report coherent base/size/state/protection, return the previous protection, and apply
  a coherent protection overlay without exposing arbitrary host addresses or weakening
  protection on unrelated host memory. Wire range registration through existing
  app-level dependency injection (as with the runtime's virtual-allocation query) with
  no dependency cycle between `nyxia-hle` and `nyxia-d3d12`; unregister on heap drop;
  keep Linux/cross-platform builds compiling with a neutral registry/trait.
- **Guest VEH/unhandled-filter dispatch:** if Phase 0 shows a guest vectored-handler
  registration or unhandled filter plus a guest `BREAKPOINT` that is expected to be
  handled, treat HLE-only synthetic `RaiseException` dispatch as a documented Win32
  exception-dispatch gap. Scope a minimal, documented path for delivering the real
  exception record/context to registered guest handlers with TLS-switch safety and
  correct `EXCEPTION_CONTINUE_EXECUTION`/`CONTINUE_SEARCH` handling, with synthetic
  Windows-x64 tests; if the required dispatcher/context bridge is too large for this
  issue, record the proven gap, stop without guessing guest semantics, and escalate as
  the next slice/owner decision.
- **Loader/error/export gaps observed:** add only the documented missing export or
  last-error/return-value behavior evidenced by Phase 0, with synthetic tests.
- All HLE changes stay behind documented Win32 public contracts, preserve existing
  Windows/Linux tests, and add synthetic tests for the observed call shapes and
  refusal/failure paths.

### 4.3 Branch C - other documented public D3D12/DXGI gap

If Phase 0 shows a concrete public API call whose behavior contradicts the public
contract (for example a descriptor-heap method such as `GetDevice` or a repeated
`CreateDescriptorHeap` capability probe, a view/copy/handle consumer, or an immediately
required D3D12/DXGI method), implement the minimal documented behavior needed to clear
that call with synthetic tests, keeping existing lifecycle/QI/refcount/error contracts.
If the newly observed call is unrelated to the residual boundary or requires an
outsized feature, record its public method/slot/result category as the next boundary
and stop this PR's implementation scope rather than expanding into a new feature slice.

### 4.4 Stop branch - unresolved undocumented guest-side behavior

If Phase 0 finds no observable host-side interaction that contradicts a public
documented contract, stop. Do not disassemble or inspect title code, do not read title
data as an implementation source, do not emulate driver-specific descriptor bytes, and
do not guess handle bits or undocumented console behavior. Complete the plan addendum
with privacy-safe category evidence, the explicit decision branch, and the owner
decision requested. It is acceptable and expected for this issue to end in this stop
branch if the evidence points to an undocumented guest-side check; do not promise
advancement.

## 5. File-touch matrix

| File | Permanent changes (branch-dependent) | Scratch-only Phase 0 edits (must be reverted) |
|---|---|---|
| `designs/m8p-residual-breakpoint-plan.md` | This plan + privacy-safe post-diagnosis addendum (classification, branch, evidence categories, next boundary/owner decision) | — |
| `crates/nyxia-d3d12/src/heap.rs` | If Branch A: dual-convention raw handlers/resolver for slots 8/9/10, trace status updates, handle/live registry helpers; if Branch B: backing-range registration hook/lifecycle if needed | Raw-word slot 8/9/10 role probes, backing registration/modified-byte category, per-method heap trace counters, guest VEH/refcount probes |
| `crates/nyxia-d3d12/src/device_registry.rs` | Shared sret resolution helper only if reused cleanly; otherwise no change | Argument-role probe helpers/counters |
| `crates/nyxia-d3d12/src/trace.rs` | Bounded trace formatter/emitter additions needed by a proven fix, with formatter/gating/cap tests | Temporary per-call/capped emit helpers, event-token atomics for VEH, category formatters |
| `crates/nyxia-d3d12/src/{com,resource,cmdlist,queue,fence,allocator,root_sig,pipeline,shader_cache,dxgi,blob,device,device_stubs,xbox_device,exports}.rs` | Only device/heap changes required by a proven Branch A/C fix | Sticky/capped per-method entry/result traces across all live vtables and export thunks; callback markers |
| `crates/nyxia-d3d12/tests/descriptor_heap_tests.rs` | If Branch A/B/C: synthetic dual-convention/backing/memory/trace tests; update existing heap trace expectations only as required | Not built during scratch probe; final tests updated only with permanent changes |
| `crates/nyxia-d3d12/tests/{xbox_device_tests.rs,device_133_tests.rs,device_78_79_tests.rs,...}` | Only if signatures/assertions change for a proven fix | — |
| `crates/nyxia-hle/src/{kernel,win32_extra,gamecore,gdk,dstorage,modules,tls_bridge,trace}.rs` | If Branch B: documented memory/range/query/protect/exception/loader contract fix + bounded trace if kept; if Branch A/C only and no HLE call observed: no permanent HLE change | Scratch trace/sticky probes for untraced memory/error/heap/debug/exception/loader/runtime APIs; last-error atomic mirror; optional generic export-entry ring fallback |
| `crates/nyxia-hle/tests/{pe_and_kernel_tests.rs,win32_tail_tests.rs,ucrt_and_gamecore_tests.rs,gdk_tests.rs,live_boot_tests.rs}` | If Branch B: synthetic tests for the proven HLE contract | — |
| `crates/nyxia-app/src/{boot_cli,boot_summary}.rs` | Only if a reusable bounded VEH/diagnostic summary improvement is justified and fully tested; otherwise no change (summary JSON schema/order and verbose footer tests must be updated deliberately if fields change) | Temporary VEH snapshot/classification/backing/event enhancements; VEH-visible atomics registration; optional scratch-only probe summary output |
| `crates/nyxia-app/src/*` tests (`boot_cli.rs`/`boot_summary.rs` unit tests) | Tests for any retained permanent diagnostic/VEH changes | — |
| Gantry checkouts, VFS/title-image files, `nyxia-os`/`nyxia-vfs` public signatures | No changes | No changes |

Temporary scratch edits are never committed; before the final commit the Author checks
`git status`/`git diff` and confirms only permanent, justified files remain.

## 6. Invariants and failure modes

- **I1 - Untrusted pointer safety:** no scratch or permanent diagnostic dereferences an
  unvalidated guest pointer. `this`/argument classification uses pointer-value
  registry membership, null/alignment checks, and `VirtualQuery` category queries only.
  Any read of guest stack is preceded per-qword by `VirtualQuery` validation as in the
  existing VEH. No guest instruction bytes are read or decoded.
- **I2 - VEH async-safety:** the VEH remains a stack-buffer, no-allocation, no-panic,
  no-unwinding, no-mutex path; it never reads Rust thread-local state, never takes locks
  held by the faulting thread, never modifies guest `CONTEXT`/registers, and always
  returns `EXCEPTION_CONTINUE_SEARCH` with existing caps preserved. Pre-registered
  atomics are cleared on heap drop so destroyed backing is not inspected.
- **I3 - Backing observation is non-invasive:** snapshot/diff scans only live owned
  descriptor storage, validates the range before reading, bounds its sample size, and
  reports categories/counts only in committed text. Host bytes stay opaque/untouched by
  production code. Any guard-page/write-watch experiment is isolated to a dedicated
  page-aligned scratch allocation, reverted, and abandoned on secondary faults.
- **I4 - No behavior change from diagnostics:** scratch tracing/probing preserves return
  values, output writes, error codes, host call counts/order, and guest-visible state.
  If a probe cannot observe without behavior change, it is omitted and classified by
  safer means.
- **I5 - Trace gating/caps/performance:** every permanent or scratch trace helper checks
  the trace gate before formatting, allocation, locking, or atomic updates; enabled
  paths have per-family/per-method atomic caps and sticky first-hit masks; no unbounded
  formatting on guest-controlled counts; no lock held across host calls; poisoned locks
  recover with `into_inner`.
- **I6 - FFI/portability:** Win64 handlers avoid unwrap/expect/slice-index panics across
  FFI, validate alignment before writes, and use checked arithmetic. Windows-only VEH
  code stays under `cfg(all(windows, target_arch = "x86_64"))`; Linux/cross-platform
  builds and tests remain green; no new dependencies, no Gantry modifications.
- **I7 - Clean-room and privacy:** no disassembly, code-byte inspection, title code/data,
  external emulator/runtime sources, or proprietary layouts. Raw logs stay only under
  the OS temp directory with the `nyxia-` prefix; tracked plan/code/tests/issue/PR text
  contains no raw live addresses, module names/RVAs, title/archive/studio names, machine
  paths, raw log excerpts, or session IDs. Privacy scan must report 0 hits.
- **I8 - Worktree hygiene:** scratch edits all reverted, no temporary files in the
  repository, no untracked probe output, no accidental staging/commit of raw data.

## 7. Formal soundness checklist

- [x] Phase 0 classification re-captures explicit argument-role categories for heap
      slots 8/9/10 and records whether the guest-held handle value matches the CPU base;
      the prior summary is not treated as proof of guest receipt. (Slot 9 classified;
      slots 8/10 not called, remain unclassified for a future slice.)
- [x] Every untraced vtable family and selected HLE thunk in Section 3.2/3.3 is covered
      by bounded sticky/capped probes; repeat calls to already-seen device slots are
      visible; callback/export paths are marked. (Bridge-target recorder covered all
      wrapped HLE exports and COM vtable slots; no post-handle calls observed.)
- [x] CPU backing snapshot/diff uses only live-owned storage, validates ranges, reports
      categories/counts, and is cleared on heap drop; optional guard/watch is isolated
      and safely reverted if used. (Full validated scan reported `unchanged_zero`;
      optional guard/watch not used.)
- [x] VEH enhancement uses lock-free atomics/stack buffers only, does no allocation/
      locking/panics/context modification/code-byte reads, and preserves existing fault
      counters/output caps. (Scratch VEH report reverted.)
- [x] Decision table in Section 3.6 is applied literally; any fix is tied to a proven
      public documented contract and synthetic tests rather than speculation. (Stop row
      applied.)
- [x] If Branch A is taken: N/A under Branch D - Branch A was not taken; only the
      observed slot 9 this-first/`RAX` path and current trigger were classified, and
      slots 8/10 remain unclassified for a future slice.
- [x] If Branch B/C is taken: N/A under Branch D - Branch B/C were not taken; no
      minimal documented HLE/D3D12 behavior change was required for the observed path.
- [x] If the stop branch is taken: no speculative behavior or title-specific handling is
      added; the addendum records privacy-safe classification, branch, and escalation
      decision; no promise of advancement is made.
- [x] All scratch edits are removed (`git diff` review); permanent trace/VEH code has
      gating/caps/disabled-silence tests; full local gate passes; privacy self-test and
      scan report 0 hits; live probe summary is privacy-safe with zero host/external
      faults and zero guest access violations. (No permanent trace/VEH code added.)

## 8. Synthetic test matrix (for any permanent code added)

1. **Dual-convention heap accessors (Branch A):** for slots 8/9/10, call through raw
   function shapes in both `this-first` and `hidden-result-first` orders with synthetic
   live heaps and guarded result buffers; assert exact desc/handle writes, return value
   in `RAX`/result pointer, and trailing guard bytes untouched. For 8-byte handle
   this-first calls pass sentinel/misaligned second arg and assert it is never written.
   Refusal cases: null/misaligned result, both arguments live heaps (distinct and same),
   forged/stale/destroyed heap pointer, non-shader-visible GPU handle returns null,
   descriptor round-trip, CPU base alignment/identity. Update existing heap/QI/refcount/
   trace tests for the raw vtable entries.
2. **Backing range / HLE memory contract (Branch B):** synthetic live descriptor heap
   registers its backing range; `VirtualQueryEx` on base/interior/outside reports
   committed/readable/writable/private with coherent base/region size; `VirtualProtect`
   on the range returns prior protection, updates overlay, and `VirtualQueryEx` reflects
   it; unrelated host addresses remain rejected/unchanged; unregister on heap drop makes
   the range unknown again; multiple live heaps, concurrent create/drop, poisoned locks,
   and zero guest allocation are covered. If a missing export/alias or last-error
   behavior is added, test both success and failure/error paths.
3. **Guest VEH/exception dispatch (Branch B, only if scoped):** synthetic Windows-x64
   test registers a guest vectored handler through the HLE, raises a synthetic guest
   breakpoint/exception, verifies handler invocation with record/context and TLS-bridge
   restoration, tests both continue-execution/continue-search dispositions and handler
   removal; cross-platform builds remain no-ops.
4. **Trace formatter/gating/cap tests:** pure formatters with synthetic values for any
   new trace lines; disabled `NYXIA_TRACE_D3D12`/HLE trace emits nothing (including
   child-process checks where existing tests use that pattern); enabled trace is bounded
   by caps for repeated calls; no-opaque-pointer-deref tested with sentinel/misaligned
   arguments; no raw title data/paths in output.
5. **VEH category helper tests (only if permanent):** pure classification helpers for
   register/stack value categories (CPU base, interior aligned/unaligned, heap/device
   match, guest module RVA, host image, null/unknown) with synthetic spans/values;
   backing-state summary for unchanged/modified sampled slots; thread/TLS/event category
   formatting; disabled/Windows-only gating; existing host-fault cap and counter tests
   remain unchanged.
6. **Regressions:** all existing descriptor-heap, device-133, Xbox device slot-25/26/
   56/68 dual-convention, COM/QI/refcount, command-list, queue/fence, HLE kernel/
   win32-extra/live-boot tests; probe summary JSON schema/order and verbose footer tests
   if the app diagnostic surface changes.

## 9. Local verification gate and privacy-safe live probe plan

### 9.1 Gate (Windows PowerShell 5.1)

PowerShell 5.1 has no `&&`/`||`: run one command per line and check `$LASTEXITCODE`/
`$?` with `if (...) { ...; exit 1 }` blocks. Prepend the Rust MSVC toolchain `bin` and
Vulkan SDK `bin` directories to `PATH`; use MSVC toolchain only; set `CARGO_TARGET_DIR`
to the shared Nyxia Cargo target cache rather than a per-worktree target directory.
Acquire `cpu-heavy.lock` atomically before any `cargo build`/`check`/`test`/`doc` and
release it in a `finally` block; acquire `heavy.lock` atomically before any GPU smoke or
live probe and release in `finally`; one GPU process at a time. Set
`VK_LOADER_LAYERS_DISABLE=~implicit~` during validation runs if implicit Vulkan layers
interfere.

Commands (each in the appropriate lock scope):

```powershell
cargo fmt --all -- --check
$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --workspace --no-deps
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p nyxia-app --locked
# under heavy.lock, with VK_LOADER_LAYERS_DISABLE=~implicit~ if needed:
nyxia-app.exe --smoke --device 0 --validation
python -I tools/privacy_scan.py --self-test
python -I tools/privacy_scan.py .
```

Expected: every command exits 0; release smoke with `--device 0 --validation` reports
`validation_errors=0`; privacy self-test passes and repository scan reports `RESULT PASS`
with 0 hits. Never pin exact test counts in `AGENTS.md` or `README.md`; live counts
belong only in PR descriptions/release notes.

### 9.2 Live scratch probe reporting

- Build debug `nyxia-app` under `cpu-heavy.lock`; launch under `heavy.lock` using the
  local user-supplied title image only through the existing scratch probe CLI with
  `--boot-probe --stage entry --timeout-ms 15000 --trace-hle --trace-d3d12 --verbose`,
  via .NET `ProcessStartInfo` with redirected stdout/stderr and `CreateNoWindow=True`.
- Raw logs stay only in a fresh OS temp file with a `nyxia-` scratch prefix; never copy
  raw logs, raw addresses, module names/RVAs, title names, or host paths into the repo,
  issue, commit message, or PR body.
- Report only privacy-safe facts: status/exit code/timeout, guest/probe fault counts
  (zero host/external, zero guest `ACCESS_VIOLATION`), whether the prior breakpoint was
  cleared or remains, public API names/slots/HRESULT categories around heap creation and
  handle retrieval, argument convention/result category, backing modified/unchanged
  category, guest VEH/handler-registration presence counts, and the next public API
  boundary if reached. After any code change, rerun the probe on the final clean head
  (no scratch edits).

## 10. Expected outcome branches, stop condition, and PR evidence

- **Branch A (return-path mismatch proven):** fix heap accessor conventions with
  synthetic tests; rerun probe; report whether guest advances past the breakpoint or
  stops at the next public API boundary.
- **Branch B (documented HLE memory/exception contract gap proven):** implement the
  minimal documented contract with synthetic tests; rerun probe; report advancement or
  next boundary.
- **Branch C (other documented public D3D12/DXGI gap proven in scope):** implement
  minimal documented behavior with tests; rerun probe; otherwise record next boundary
  as follow-up and stop scope.
- **Branch D (stop - unresolved undocumented guest-side check):** if no observable
  host-side interaction contradicts a public documented contract, document the exact
  privacy-safe evidence and stop; escalate for an owner decision rather than guessing
  handle bits, descriptor bytes, driver layouts, or title behavior.
- **Branch E (new fault/regression):** treat as instrumentation/implementation defect;
  fix/remove before proceeding; never ship with faults.

**Explicit stop condition:** do not disassemble title code, do not inspect code bytes,
do not use raw title data as an implementation source, and do not implement undocumented
behavior merely to advance the probe. If the classification cannot be tied to a public
documented contract, stop after bounded diagnostics and record the unresolved boundary
in the plan/issue addendum. Do not promise advancement if evidence points to an
undocumented guest-side check.

Privacy-safe PR evidence lines (fill with actual branch results; never include raw logs,
addresses, module names, title names, machine paths, or session IDs):

- `Closes #158`
- `Demo:` privacy-safe local scratch `--boot-probe --stage entry` summary (prior vs new
  breakpoint status/next boundary, argument/backing/HLE classification categories, zero
  host/external VEH faults, zero guest `ACCESS_VIOLATION`, live test counts only in PR)
- `Visual: N/A` (no rendering/GUI changes; release smoke validation still required)
- `Reuses:` existing `DescriptorRegistry`/live-heap pointer registry, dual-convention sret
  resolver patterns, bounded D3D12/HLE trace infrastructure, VEH snapshot/fault counters,
  and synthetic D3D12/HLE test harnesses
- `Removes:` all temporary scratch instrumentation (and, if Branch A/C applies, the
  single-convention heap accessor handlers replaced by proven dual-convention behavior;
  if stop branch, state "no production behavior changed; diagnostic plan/addendum only")

## 11. Post-diagnosis addendum (Author, privacy-safe)

Phase 0 ran bounded scratch-only instrumentation on the base head (`963aa32`) and was then
fully reverted. A clean final-head probe (no scratch instrumentation) reproduced the same
boundary. No raw addresses, module names/RVAs, raw log excerpts, title/archive/studio
names, or machine paths are recorded below.

### 11.1 Phase 0 classification (privacy-safe categories)

- **Heap slot argument-role probe (raw Win64 words; pointer-value live-heap membership
  plus `VirtualQuery` categories only, never dereferencing an unregistered word):**
  - `ID3D12DescriptorHeap` slot 8 (`GetDesc`): not called in the bounded window (0 calls).
  - Slot 9 (`GetCPUDescriptorHandleForHeapStart`): 1 call. `arg1` was the live
    descriptor-heap COM pointer; `arg2` was a non-null, non-heap, low unmapped scratch
    word (`MEM_FREE`/`PAGE_NOACCESS`, not a writable result buffer); `arg3`/`arg4` were
    unmapped scratch words. The returned handle was non-null, 32-byte aligned, and equal
    to the heap's published CPU base. At the guest breakpoint, guest `RAX` still equaled
    that exact CPU base, and the guest stack held device/heap COM-pointer categories and
    the descriptor backing byte length. This confirms the ordinary **this-first,
    8-byte-RAX return convention** for the observed slot 9 call and rules out the
    hidden-result-first Branch A hypothesis for that path and current trigger. Slots 8
    (`GetDesc`) and 10 (`GetGPUDescriptorHandleForHeapStart`) were not called and
    remain unclassified for a future slice.
  - Slot 10 (`GetGPUDescriptorHandleForHeapStart`): not called in the bounded window
    (0 calls).
- **Post-handle untraced call coverage:** a bounded scratch recorder on the Win64 TLS
  bridge captured the last target address for every wrapped HLE export and COM vtable
  slot (with scratch-only address/name tables used only in the raw temp log), in addition
  to per-method post-handle device/heap/API probes. At the breakpoint the last bridged
  target matched the `GetCPUDescriptorHandleForHeapStart` wrapper; there were zero
  post-handle D3D12 device/public-slot calls, zero post-handle descriptor-heap methods,
  zero post-handle untraced HLE memory/error/heap/exception/loader calls, no DXGI or other
  COM-family calls, and no host callbacks observed. No further public D3D12, DXGI, or HLE
  call occurred after handle retrieval.
- **CPU descriptor backing observation:** full validated scan of the live owned CPU
  descriptor backing at the breakpoint was `unchanged_zero` (0 nonzero bytes; host code
  never writes these bytes). `VirtualQuery` on the returned handle reported
  `MEM_COMMIT`/`PAGE_READWRITE`/`MEM_PRIVATE` with the region covering the full heap;
  the handle was non-null, 32-byte aligned, and equal to the backing base. No
  `VirtualProtect`, `VirtualQueryEx`, or `XMemVirtualQuery` call occurred after handle
  retrieval. The optional guard-page/read-watch experiment was not needed and was not
  used.
- **Guest exception/registration state:** zero guest vectored-exception-handler
  registrations (`AddVectoredExceptionHandler` count 0). `SetUnhandledExceptionFilter`
  had been called earlier during loader/runtime startup with nonzero guest handlers, so
  the HLE-side stored top-level filter was nonzero; however the real guest `BREAKPOINT`
  (`0x80000003`) was not dispatched to that guest filter because Nyxia's HLE only stores
  it and does not bridge OS-level unhandled-exception dispatch. No guest SEH handler
  caught the breakpoint (process exit code equals the breakpoint code). It was the first
  guest breakpoint, with **0 host/external VEH faults** and **0 guest
  `ACCESS_VIOLATION`** faults. Register-category summary: `RAX` = exact CPU handle base,
  `RDI` = computed descriptor backing byte length, heap/device COM pointers present on
  the stack, RIP inside a guest module.
- **Final clean-head probe (all scratch edits reverted):** same boundary as the base
  head: `CreateDescriptorHeap` -> `S_OK`,
  `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` returns a non-null,
  32-byte-aligned CPU-addressable handle, then the guest executes its own `BREAKPOINT`
  with 0 host/external VEH faults
  and 0 guest `ACCESS_VIOLATION`; no later traced public D3D12 or HLE call.

### 11.2 Decision branch

**Branch D - stop (unresolved undocumented guest-side check).** This matches the
Section 3.6 stop row: no HLE/D3D12 call after handle retrieval, no backing modification,
no protection/query call, guest-held value matches the returned CPU handle, and zero
faults. For the trigger/descriptor-handle path, no observable pre-breakpoint host-side
interaction contradicts a documented public contract that explains the post-handle
breakpoint. The separate observed `SetUnhandledExceptionFilter` dispatch gap remains
explicitly tracked below.

- **Branch A (heap accessor return-path mismatch): ruled out for the observed slot 9
  path/current trigger.** Slot 9 received the live heap in `arg1` with a
  non-pointer/unmapped `arg2`, and the guest held the returned CPU base in `RAX` at the
  breakpoint. Slots 8 and 10 were not reached and remain unclassified for a future
  slice.
- **Branch B (documented HLE memory/addressability or last-error contract): no
  observed call to fix.** The handle is already committed, readable/writable, private,
  and covered by its allocation region; no memory/protection/query/last-error/loader API
  was called after handle retrieval. Backing bytes were untouched.
- **Branch C (other documented D3D12/DXGI gap): no further public call observed.**
  `CreateDescriptorHeap` and `GetCPUDescriptorHandleForHeapStart` both satisfy their
  public behavior for this path, and no later D3D12/DXGI call occurred before the
  breakpoint.
- **Guest VEH/unhandled-filter dispatch observation (escalation item, not implemented):**
  the nonzero `SetUnhandledExceptionFilter` value installed earlier is not bridged to
  real OS unhandled-exception delivery. This is a documented Win32 dispatch gap, but
  Phase 0 shows it cannot explain the *trigger*: the breakpoint is executed inside guest
  code after the last host call returned, no guest VEH is registered, and there is no
  evidence the installed filter would resume execution; delivering the real exception
  record/context with TLS-switch safety is a larger exception-dispatch slice (Section
  4.2 allows recording the proven gap and escalating). Follow-up issue #164 tracks this
  separate owner-scoped documented Windows exception-dispatch slice; it is not proven
  to clear the #158 boundary.
- **Remaining explanation:** a guest-side value/range/alignment/addressability/
  metadata/descriptor-content check or assertion after handle retrieval that is not
  derivable from public documentation and produces no host API interaction or backing
  write. Resolving it would require disassembly/title code inspection, driver-specific
  handle bits or descriptor bytes, or guessing undocumented console behavior, all
  forbidden by the stop condition.

### 11.3 Permanent changes, reversion, final verification

- **Permanent code changes:** none; this PR contains only the diagnostic plan and this
  privacy-safe addendum. Every scratch instrumentation edit was reverted; `git diff`
  after reversion is clean, no scratch markers remain, and no temporary/raw files exist
  in the repository.
- **Final clean-head probe:** verified the same boundary as Section 11.1 with zero
  host/external VEH faults and zero guest `ACCESS_VIOLATION`.
- **Gate:** `cargo fmt --all -- --check` pass; `RUSTDOCFLAGS="-D warnings" cargo doc
  --workspace --no-deps --locked` pass; `cargo check --workspace --all-targets --locked`
  pass; clean full-workspace `cargo test --workspace --locked` pass on the local 16-core
  host with bounded test threads (`RUST_TEST_THREADS=2`; the `RUST_TEST_THREADS=4` run
  hit the known unrelated `nyxia-hle` `live_boot_tests` parallel race; live counts
  recorded in the PR body only); `cargo build --release -p nyxia-app --locked` pass;
  release `nyxia-app.exe --smoke --device 0 --validation` exit 0 with
  `validation_errors=0`; privacy self-test pass and repository scan `RESULT PASS` with
  0 hits.
- **Owner decision:** the owner accepted the Branch D stop on this unresolved guest-side
  boundary with no speculative production behavior change. Follow-up issue #164 tracks
  the separate documented Windows unhandled-exception/VEH dispatch slice for the
  observed `SetUnhandledExceptionFilter` gap (not proven to clear the #158 boundary). If
  further progress on this boundary is desired, the owner must provide a
  public-document-grounded expectation for the post-handle guest check.
